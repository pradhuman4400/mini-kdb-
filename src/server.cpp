#include "mkdb/server.hpp"
#include "mkdb/platform.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  using mkdb_sock_t = SOCKET;
  constexpr mkdb_sock_t kInvalidSock = INVALID_SOCKET;
  static void sock_close(mkdb_sock_t s) { closesocket(s); }
  static void sock_shutdown_both(mkdb_sock_t s) { ::shutdown(s, SD_BOTH); }
  static void ensure_wsa() {
      static int init = []() {
          WSADATA w{};
          return WSAStartup(MAKEWORD(2, 2), &w);
      }();
      (void)init;
  }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <sys/select.h>
  #include <sys/socket.h>
  #include <unistd.h>
  using mkdb_sock_t = int;
  constexpr mkdb_sock_t kInvalidSock = -1;
  static void sock_close(mkdb_sock_t s) { ::close(s); }
  static void sock_shutdown_both(mkdb_sock_t s) { ::shutdown(s, SHUT_RDWR); }
  static void ensure_wsa() {}
#endif

namespace mkdb {

namespace {

bool send_all(mkdb_sock_t s, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = ::send(s, p + sent, static_cast<int>(len - sent), 0);
#else
        ssize_t n = ::send(s, p + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_all(mkdb_sock_t s, void* data, size_t len) {
    char* p = static_cast<char*>(data);
    size_t got = 0;
    while (got < len) {
#ifdef _WIN32
        int n = ::recv(s, p + got, static_cast<int>(len - got), 0);
#else
        ssize_t n = ::recv(s, p + got, len - got, 0);
#endif
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

std::string format_result_json(const QueryResult& r) {
    std::ostringstream oss;
    oss << "{\"elapsed_ms\":" << ns_to_ms(r.elapsed_ns)
        << ",\"rows_scanned\":" << r.rows_scanned
        << ",\"rows_matched\":" << r.rows_matched
        << ",\"backend\":\"" << backend_name(r.backend_used) << "\""
        << ",\"columns\":[";
    for (size_t i = 0; i < r.columns.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_esc(r.columns[i]) << "\"";
    }
    oss << "],\"rows\":[";
    for (size_t ri = 0; ri < r.rows.size(); ++ri) {
        if (ri) oss << ",";
        oss << "[";
        for (size_t ci = 0; ci < r.rows[ri].size(); ++ci) {
            if (ci) oss << ",";
            oss << "\"" << json_esc(r.rows[ri][ci]) << "\"";
        }
        oss << "]";
    }
    oss << "]}";
    return oss.str();
}

void append_bytes(std::string& dst, const void* src, size_t n) {
    if (n > 0) dst.append(static_cast<const char*>(src), n);
}

// Lossless MKIP v2 binary columnar serialization:
//   [IpcBinResultHeader (36B)]
//   For each column:
//     [u16 name_len][u8 kind (0=str,1=i64,2=f64)][u8 pad=0][name bytes]
//     kind==1: n_rows * 8 bytes raw little-endian int64
//     kind==2: n_rows * 8 bytes raw little-endian IEEE-754 double
//     kind==0: n_rows * ([u32 len][utf8 bytes])
std::string format_result_binary(const QueryResult& r) {
    std::string out;
    out.reserve(128 + r.columns.size() * 64);

    if (!r.typed_cols.empty()) {
        uint32_t n_cols = static_cast<uint32_t>(r.typed_cols.size());
        uint32_t n_rows = 0;
        const auto& c0 = r.typed_cols[0];
        if (c0.kind == ResultColKind::Int64) n_rows = static_cast<uint32_t>(c0.i64_vals.size());
        else if (c0.kind == ResultColKind::Double) n_rows = static_cast<uint32_t>(c0.f64_vals.size());
        else n_rows = static_cast<uint32_t>(c0.str_vals.size());

        IpcBinResultHeader hdr{
            r.elapsed_ns, r.rows_scanned, r.rows_matched,
            static_cast<uint32_t>(r.backend_used), n_cols, n_rows
        };
        append_bytes(out, &hdr, sizeof(hdr));
        for (const auto& col : r.typed_cols) {
            uint16_t nlen = static_cast<uint16_t>(std::min<size_t>(col.name.size(), 65535u));
            uint8_t kind = static_cast<uint8_t>(col.kind);
            uint8_t pad = 0;
            append_bytes(out, &nlen, sizeof(nlen));
            append_bytes(out, &kind, sizeof(kind));
            append_bytes(out, &pad, sizeof(pad));
            append_bytes(out, col.name.data(), nlen);
            if (col.kind == ResultColKind::Int64) {
                append_bytes(out, col.i64_vals.data(), static_cast<size_t>(n_rows) * sizeof(int64_t));
            } else if (col.kind == ResultColKind::Double) {
                append_bytes(out, col.f64_vals.data(), static_cast<size_t>(n_rows) * sizeof(double));
            } else {
                for (uint32_t ri = 0; ri < n_rows; ++ri) {
                    const std::string& sv = (ri < col.str_vals.size()) ? col.str_vals[ri] : std::string{};
                    uint32_t slen = static_cast<uint32_t>(sv.size());
                    append_bytes(out, &slen, sizeof(slen));
                    append_bytes(out, sv.data(), slen);
                }
            }
        }
        return out;
    }

    // Fallback: encode display string rows as kind=0 columns
    uint32_t n_cols = static_cast<uint32_t>(r.columns.size());
    uint32_t n_rows = static_cast<uint32_t>(r.rows.size());
    IpcBinResultHeader hdr{
        r.elapsed_ns, r.rows_scanned, r.rows_matched,
        static_cast<uint32_t>(r.backend_used), n_cols, n_rows
    };
    append_bytes(out, &hdr, sizeof(hdr));
    for (uint32_t ci = 0; ci < n_cols; ++ci) {
        uint16_t nlen = static_cast<uint16_t>(std::min<size_t>(r.columns[ci].size(), 65535u));
        uint8_t kind = 0, pad = 0;
        append_bytes(out, &nlen, sizeof(nlen));
        append_bytes(out, &kind, sizeof(kind));
        append_bytes(out, &pad, sizeof(pad));
        append_bytes(out, r.columns[ci].data(), nlen);
        for (uint32_t ri = 0; ri < n_rows; ++ri) {
            const std::string& sv = (ci < r.rows[ri].size()) ? r.rows[ri][ci] : std::string{};
            uint32_t slen = static_cast<uint32_t>(sv.size());
            append_bytes(out, &slen, sizeof(slen));
            append_bytes(out, sv.data(), slen);
        }
    }
    return out;
}

} // namespace

IpcServer::IpcServer(const Database& db, const std::string& bind_host, uint16_t port, size_t max_clients)
    : db_(db), host_(bind_host), req_port_(port), max_clients_(std::max<size_t>(1, max_clients)) {}

IpcServer::~IpcServer() {
    stop();
    reap_finished_clients(true);
    mkdb_sock_t ls = static_cast<mkdb_sock_t>(listen_fd_);
    if (ls != kInvalidSock) {
        sock_close(ls);
        listen_fd_ = static_cast<uintptr_t>(kInvalidSock);
    }
}

void IpcServer::start_listen() {
    ensure_wsa();
    mkdb_sock_t ls = ::socket(AF_INET, SOCK_STREAM, 0);
    if (ls == kInvalidSock) throw std::runtime_error("socket() failed");

    int opt = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(req_port_);
    if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
        sock_close(ls);
        throw std::runtime_error("Invalid bind host: " + host_);
    }
    if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        sock_close(ls);
        throw std::runtime_error("bind() failed on " + host_ + ":" + std::to_string(req_port_));
    }
    if (::listen(ls, 64) != 0) {
        sock_close(ls);
        throw std::runtime_error("listen() failed");
    }

    sockaddr_in actual{};
    socklen_t alen = sizeof(actual);
    if (::getsockname(ls, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    } else {
        bound_port_ = req_port_;
    }
    listen_fd_ = static_cast<uintptr_t>(ls);
}

void IpcServer::reap_finished_clients(bool join_all) {
    std::vector<std::unique_ptr<ClientSlot>> to_join;
    {
        std::lock_guard<std::mutex> lk(clients_mu_);
        if (join_all) {
            to_join.swap(clients_);
        } else {
            size_t write_idx = 0;
            for (size_t i = 0; i < clients_.size(); ++i) {
                if (clients_[i]->done.load(std::memory_order_acquire)) {
                    to_join.push_back(std::move(clients_[i]));
                } else {
                    if (write_idx != i) clients_[write_idx] = std::move(clients_[i]);
                    ++write_idx;
                }
            }
            clients_.resize(write_idx);
        }
    }
    for (auto& slot : to_join) {
        if (slot->thread.joinable()) slot->thread.join();
    }
}

void IpcServer::handle_client(ClientSlot* slot) {
    mkdb_sock_t cs = static_cast<mkdb_sock_t>(slot->sock);
    int nodelay = 1;
    setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

    while (!stop_.load(std::memory_order_acquire)) {
        IpcRequestHeader req{};
        if (!recv_all(cs, &req, sizeof(req))) break;
        if (req.magic != kIpcMagic ||
            (req.version != kIpcVersionJson && req.version != kIpcVersionBin) ||
            req.sql_len > (1u << 20)) {
            std::string err = "{\"error\":\"invalid IPC request header\"}";
            IpcResponseHeader resp{1u, static_cast<uint32_t>(err.size())};
            send_all(cs, &resp, sizeof(resp));
            send_all(cs, err.data(), err.size());
            break;
        }
        std::string sql(req.sql_len, '\0');
        if (req.sql_len > 0 && !recv_all(cs, &sql[0], req.sql_len)) break;

        Backend bk = (req.backend <= 4u) ? static_cast<Backend>(req.backend) : Backend::MtAvx2;
        std::string body;
        uint32_t status = 0;
        try {
            QueryResult r = run_query(db_, sql, bk);
            body = (req.version == kIpcVersionBin) ? format_result_binary(r) : format_result_json(r);
            queries_served_.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception& e) {
            status = 1u;
            body = std::string("{\"error\":\"") + json_esc(e.what()) + "\"}";
        }
        IpcResponseHeader resp{status, static_cast<uint32_t>(body.size())};
        if (!send_all(cs, &resp, sizeof(resp)) || !send_all(cs, body.data(), body.size())) break;
    }

    sock_close(cs);
    active_clients_.fetch_sub(1, std::memory_order_release);
    slot->done.store(true, std::memory_order_release);
}

void IpcServer::serve() {
    mkdb_sock_t ls = static_cast<mkdb_sock_t>(listen_fd_);
    if (ls == kInvalidSock) start_listen();
    ls = static_cast<mkdb_sock_t>(listen_fd_);

    while (!stop_.load(std::memory_order_acquire)) {
        reap_finished_clients(false);

        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ls, &rfds);
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 50000; // 50ms poll for responsive stop()
        int ready = ::select(static_cast<int>(ls + 1), &rfds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        mkdb_sock_t cs = ::accept(ls, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cs == kInvalidSock) continue;

        if (active_clients_.load(std::memory_order_acquire) >= max_clients_) {
            std::string err = "{\"error\":\"server at max_clients\"}";
            IpcResponseHeader resp{1u, static_cast<uint32_t>(err.size())};
            send_all(cs, &resp, sizeof(resp));
            send_all(cs, err.data(), err.size());
            sock_close(cs);
            continue;
        }

        auto slot = std::make_unique<ClientSlot>();
        slot->sock = static_cast<uintptr_t>(cs);
        ClientSlot* raw = slot.get();
        active_clients_.fetch_add(1, std::memory_order_release);
        total_clients_.fetch_add(1, std::memory_order_relaxed);
        slot->thread = std::thread([this, raw]() { handle_client(raw); });
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (stop_.load(std::memory_order_acquire)) {
                sock_shutdown_both(cs);
            }
            clients_.push_back(std::move(slot));
        }
    }

    // Ensure all active client sockets are unblocked and joined cleanly before serve() exits.
    stop();
    reap_finished_clients(true);
}

void IpcServer::stop() {
    bool expected = false;
    if (!stop_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    // Shutdown (do not close) active client sockets so blocked recv() calls wake without fd-reuse races.
    std::lock_guard<std::mutex> lk(clients_mu_);
    for (auto& slot : clients_) {
        if (!slot->done.load(std::memory_order_acquire)) {
            mkdb_sock_t cs = static_cast<mkdb_sock_t>(slot->sock);
            if (cs != kInvalidSock) sock_shutdown_both(cs);
        }
    }
}

std::string ipc_query_once(const std::string& host, uint16_t port,
                           const std::string& sql, Backend backend,
                           uint32_t* out_status, uint32_t version) {
    ensure_wsa();
    mkdb_sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalidSock) throw std::runtime_error("client socket() failed");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        sock_close(s);
        throw std::runtime_error("Invalid server host: " + host);
    }
    if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        sock_close(s);
        throw std::runtime_error("connect() failed to " + host + ":" + std::to_string(port));
    }

    IpcRequestHeader req{kIpcMagic, version, static_cast<uint32_t>(backend), static_cast<uint32_t>(sql.size())};
    if (!send_all(s, &req, sizeof(req)) || (!sql.empty() && !send_all(s, sql.data(), sql.size()))) {
        sock_close(s);
        throw std::runtime_error("send() failed");
    }
    IpcResponseHeader resp{};
    if (!recv_all(s, &resp, sizeof(resp))) {
        sock_close(s);
        throw std::runtime_error("recv() response header failed");
    }
    std::string body(resp.body_len, '\0');
    if (resp.body_len > 0 && !recv_all(s, &body[0], resp.body_len)) {
        sock_close(s);
        throw std::runtime_error("recv() response body failed");
    }
    sock_close(s);
    if (out_status) *out_status = resp.status;
    return body;
}

} // namespace mkdb
