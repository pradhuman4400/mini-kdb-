#include "mkdb/server.hpp"
#include "mkdb/platform.hpp"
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

} // namespace

IpcServer::IpcServer(const Database& db, const std::string& bind_host, uint16_t port)
    : db_(db), host_(bind_host), req_port_(port) {}

IpcServer::~IpcServer() {
    stop();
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
    if (::listen(ls, 16) != 0) {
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

void IpcServer::handle_client(uintptr_t sock_handle) {
    mkdb_sock_t cs = static_cast<mkdb_sock_t>(sock_handle);
    int nodelay = 1;
    setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

    while (!stop_.load(std::memory_order_acquire)) {
        IpcRequestHeader req{};
        if (!recv_all(cs, &req, sizeof(req))) break;
        if (req.magic != kIpcMagic || req.version != kIpcVersion || req.sql_len > (1u << 20)) {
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
            body = format_result_json(r);
            queries_served_.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception& e) {
            status = 1u;
            body = std::string("{\"error\":\"") + json_esc(e.what()) + "\"}";
        }
        IpcResponseHeader resp{status, static_cast<uint32_t>(body.size())};
        if (!send_all(cs, &resp, sizeof(resp)) || !send_all(cs, body.data(), body.size())) break;
    }
    sock_close(cs);
}

void IpcServer::serve() {
    mkdb_sock_t ls = static_cast<mkdb_sock_t>(listen_fd_);
    if (ls == kInvalidSock) start_listen();
    ls = static_cast<mkdb_sock_t>(listen_fd_);

    while (!stop_.load(std::memory_order_acquire)) {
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
        handle_client(static_cast<uintptr_t>(cs));
    }
}

void IpcServer::stop() {
    stop_.store(true, std::memory_order_release);
}

std::string ipc_query_once(const std::string& host, uint16_t port,
                           const std::string& sql, Backend backend,
                           uint32_t* out_status) {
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

    IpcRequestHeader req{kIpcMagic, kIpcVersion, static_cast<uint32_t>(backend), static_cast<uint32_t>(sql.size())};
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
