#include "mkdb/feed_bridge.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  using mkdb_udp_t = SOCKET;
  constexpr mkdb_udp_t kInvalidUdp = INVALID_SOCKET;
  static void udp_close(mkdb_udp_t s) { closesocket(s); }
  static void ensure_wsa_udp() {
      static int init = []() {
          WSADATA w{};
          return WSAStartup(MAKEWORD(2, 2), &w);
      }();
      (void)init;
  }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <sys/select.h>
  #include <sys/socket.h>
  #include <unistd.h>
  using mkdb_udp_t = int;
  constexpr mkdb_udp_t kInvalidUdp = -1;
  static void udp_close(mkdb_udp_t s) { ::close(s); }
  static void ensure_wsa_udp() {}
#endif

namespace mkdb {

namespace {

inline uint16_t load_be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
inline uint32_t load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
            static_cast<uint32_t>(p[3]);
}
inline uint64_t load_be48(const uint8_t* p) noexcept {
    return (static_cast<uint64_t>(p[0]) << 40) |
           (static_cast<uint64_t>(p[1]) << 32) |
           (static_cast<uint64_t>(p[2]) << 24) |
           (static_cast<uint64_t>(p[3]) << 16) |
           (static_cast<uint64_t>(p[4]) << 8)  |
            static_cast<uint64_t>(p[5]);
}
inline uint64_t load_be64(const uint8_t* p) noexcept {
    return (static_cast<uint64_t>(load_be32(p)) << 32) | load_be32(p + 4);
}
inline uint32_t bswap32(uint32_t v) noexcept {
    return ((v & 0xFF000000u) >> 24) | ((v & 0x00FF0000u) >> 8) |
           ((v & 0x0000FF00u) << 8)  | ((v & 0x000000FFu) << 24);
}
inline uint32_t load_u32_dir(const uint8_t* p, bool swap) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return swap ? bswap32(v) : v;
}

inline size_t itch50_msg_size(char t) noexcept {
    switch (t) {
        case 'S': return 12; case 'R': return 39; case 'H': return 25; case 'Y': return 20;
        case 'L': return 26; case 'V': return 35; case 'W': return 12; case 'K': return 28;
        case 'J': return 35; case 'h': return 21; case 'A': return 36; case 'F': return 40;
        case 'E': return 31; case 'C': return 36; case 'X': return 23; case 'D': return 19;
        case 'U': return 35; case 'P': return 44; case 'Q': return 40; case 'B': return 19;
        case 'I': return 50; case 'N': return 20; case 'O': return 49;
        default:  return 0;
    }
}

inline size_t simple_msg_size(char t) noexcept {
    switch (t) {
        case 'S': return 14; case 'A': return 38; case 'X': return 25;
        case 'U': return 37; case 'E': return 33; case 'P': return 46;
        default:  return 0;
    }
}

inline bool extract_eth_ipv4_udp(const uint8_t* frame, size_t len,
                                 const uint8_t*& payload, size_t& payload_len) noexcept {
    if (len < 14) return false;
    size_t off = 12;
    uint16_t ethertype = load_be16(frame + off);
    off += 2;
    for (int vlan = 0; vlan < 2 && (ethertype == 0x8100u || ethertype == 0x88A8u); ++vlan) {
        if (len - off < 4) return false;
        ethertype = load_be16(frame + off + 2);
        off += 4;
    }
    if (ethertype != 0x0800u || len - off < 20) return false;
    uint8_t ver_ihl = frame[off];
    if ((ver_ihl >> 4) != 4u) return false;
    size_t ihl = static_cast<size_t>(ver_ihl & 0x0Fu) * 4u;
    if (ihl < 20 || len - off < ihl) return false;
    uint16_t ip_total = load_be16(frame + off + 2);
    if (ip_total < ihl + 8u || len - off < ip_total) return false;
    if (frame[off + 9] != 17u) return false; // UDP only
    size_t udp_off = off + ihl;
    uint16_t udp_len = load_be16(frame + udp_off + 4);
    if (udp_len < 8u || udp_len > ip_total - ihl) return false;
    payload = frame + udp_off + 8u;
    payload_len = udp_len - 8u;
    return true;
}

inline uint8_t decode_side_u8(uint8_t raw) noexcept {
    if (raw == 'B') return 0; // buy
    if (raw == 'S') return 1; // sell
    return 2;
}

} // namespace

FeedIngestBridge::FeedIngestBridge(LockFreeIngest& ingest, FeedWireMode mode)
    : ingest_(ingest), mode_(mode) {
    orders_.reserve(4096);
}

size_t FeedIngestBridge::trim_stock(const uint8_t* raw, char out[8]) {
    size_t n = 8;
    while (n > 0 && (raw[n - 1] == ' ' || raw[n - 1] == '\0')) --n;
    if (n > 0) std::memcpy(out, raw, n);
    if (n < 8) std::memset(out + n, 0, 8 - n);
    return n;
}

void FeedIngestBridge::emit_trade(int64_t ts_ns, const char* sym, size_t sym_len,
                                  uint32_t price_1e4, uint32_t shares, uint8_t side) {
    double px = static_cast<double>(price_1e4) * 1e-4;
    ingest_.submit_spin(ts_ns, std::string_view(sym, sym_len), px, static_cast<int64_t>(shares), side);
    ++stats_.trades_ingested;
}

bool FeedIngestBridge::decode_itch50_msg(const uint8_t* msg, size_t msg_len) {
    if (msg_len < 1) return false;
    char t = static_cast<char>(msg[0]);
    size_t expected = itch50_msg_size(t);
    if (expected == 0 || msg_len != expected) return false;

    ++stats_.msgs_decoded;
    uint16_t locate = load_be16(msg + 1);
    int64_t ts_ns = static_cast<int64_t>(load_be48(msg + 5));

    switch (t) {
        case 'R': {
            char stock[8];
            size_t slen = trim_stock(msg + 11, stock);
            locate_to_sym_[locate] = std::string(stock, slen);
            return true;
        }
        case 'A':
        case 'F': {
            uint64_t ref = load_be64(msg + 11);
            uint8_t side = decode_side_u8(msg[19]);
            if (side > 1) return false;
            LiveOrder ord{};
            ord.shares = load_be32(msg + 20);
            ord.sym_len = static_cast<uint8_t>(trim_stock(msg + 24, ord.sym));
            ord.price_1e4 = load_be32(msg + 32);
            ord.side = side;
            orders_[ref] = ord;
            ++stats_.add_msgs;
            return true;
        }
        case 'E': {
            uint64_t ref = load_be64(msg + 11);
            uint32_t sh = load_be32(msg + 19);
            ++stats_.exec_e_msgs;
            auto it = orders_.find(ref);
            if (it == orders_.end()) {
                ++stats_.unmatched_execs;
                return true;
            }
            LiveOrder ord = it->second;
            if (sh >= it->second.shares) orders_.erase(it);
            else it->second.shares -= sh;
            emit_trade(ts_ns, ord.sym, ord.sym_len, ord.price_1e4, sh, ord.side);
            return true;
        }
        case 'C': {
            uint64_t ref = load_be64(msg + 11);
            uint32_t sh = load_be32(msg + 19);
            char printable = static_cast<char>(msg[31]);
            uint32_t px = load_be32(msg + 32);
            ++stats_.exec_c_msgs;
            char sym[8] = {};
            size_t slen = 0;
            uint8_t side = 0;
            auto it = orders_.find(ref);
            if (it != orders_.end()) {
                slen = it->second.sym_len;
                std::memcpy(sym, it->second.sym, slen);
                side = it->second.side;
                if (sh >= it->second.shares) orders_.erase(it);
                else it->second.shares -= sh;
            } else {
                auto lit = locate_to_sym_.find(locate);
                if (lit != locate_to_sym_.end()) {
                    slen = std::min<size_t>(lit->second.size(), 8);
                    std::memcpy(sym, lit->second.data(), slen);
                } else {
                    std::memcpy(sym, "UNK", 3);
                    slen = 3;
                }
            }
            if (printable != 'N') emit_trade(ts_ns, sym, slen, px, sh, side);
            return true;
        }
        case 'X': {
            uint64_t ref = load_be64(msg + 11);
            uint32_t sh = load_be32(msg + 19);
            ++stats_.cancel_x_msgs;
            auto it = orders_.find(ref);
            if (it != orders_.end()) {
                if (sh >= it->second.shares) orders_.erase(it);
                else it->second.shares -= sh;
            }
            return true;
        }
        case 'D': {
            uint64_t ref = load_be64(msg + 11);
            ++stats_.delete_d_msgs;
            orders_.erase(ref);
            return true;
        }
        case 'U': {
            uint64_t orig_ref = load_be64(msg + 11);
            uint64_t new_ref = load_be64(msg + 19);
            uint32_t sh = load_be32(msg + 27);
            uint32_t px = load_be32(msg + 31);
            ++stats_.replace_u_msgs;
            auto it = orders_.find(orig_ref);
            if (it != orders_.end()) {
                LiveOrder ord = it->second;
                orders_.erase(it);
                ord.shares = sh;
                ord.price_1e4 = px;
                orders_[new_ref] = ord;
            }
            return true;
        }
        case 'P': {
            uint8_t side = decode_side_u8(msg[19]);
            if (side > 1) return false;
            uint32_t sh = load_be32(msg + 20);
            char sym[8];
            size_t slen = trim_stock(msg + 24, sym);
            uint32_t px = load_be32(msg + 32);
            ++stats_.trade_p_msgs;
            emit_trade(ts_ns, sym, slen, px, sh, side);
            return true;
        }
        case 'S':
            return true;
        default:
            ++stats_.msgs_skipped;
            return true;
    }
}

bool FeedIngestBridge::decode_simple_msg(const uint8_t* msg, size_t msg_len) {
    if (msg_len < 1) return false;
    char t = static_cast<char>(msg[0]);
    size_t expected = simple_msg_size(t);
    if (expected == 0 || msg_len != expected) return false;

    ++stats_.msgs_decoded;
    int64_t ts_ns = static_cast<int64_t>(load_be64(msg + 5));

    switch (t) {
        case 'S':
            return true;
        case 'A': {
            uint64_t ref = load_be64(msg + 13);
            uint8_t side = decode_side_u8(msg[21]);
            if (side > 1) return false;
            LiveOrder ord{};
            ord.shares = load_be32(msg + 22);
            ord.sym_len = static_cast<uint8_t>(trim_stock(msg + 26, ord.sym));
            ord.price_1e4 = load_be32(msg + 34);
            ord.side = side;
            orders_[ref] = ord;
            ++stats_.add_msgs;
            return true;
        }
        case 'X': {
            uint64_t ref = load_be64(msg + 13);
            uint32_t sh = load_be32(msg + 21);
            ++stats_.cancel_x_msgs;
            auto it = orders_.find(ref);
            if (it != orders_.end()) {
                if (sh >= it->second.shares) orders_.erase(it);
                else it->second.shares -= sh;
            }
            return true;
        }
        case 'U': {
            uint64_t orig_ref = load_be64(msg + 13);
            uint64_t new_ref = load_be64(msg + 21);
            uint32_t sh = load_be32(msg + 29);
            uint32_t px = load_be32(msg + 33);
            ++stats_.replace_u_msgs;
            auto it = orders_.find(orig_ref);
            if (it != orders_.end()) {
                LiveOrder ord = it->second;
                orders_.erase(it);
                ord.shares = sh;
                ord.price_1e4 = px;
                orders_[new_ref] = ord;
            }
            return true;
        }
        case 'E': {
            uint64_t ref = load_be64(msg + 13);
            uint32_t sh = load_be32(msg + 21);
            ++stats_.exec_e_msgs;
            auto it = orders_.find(ref);
            if (it == orders_.end()) {
                ++stats_.unmatched_execs;
                return true;
            }
            LiveOrder ord = it->second;
            if (sh >= it->second.shares) orders_.erase(it);
            else it->second.shares -= sh;
            emit_trade(ts_ns, ord.sym, ord.sym_len, ord.price_1e4, sh, ord.side);
            return true;
        }
        case 'P': {
            uint8_t side = decode_side_u8(msg[21]);
            if (side > 1) return false;
            uint32_t sh = load_be32(msg + 22);
            char sym[8];
            size_t slen = trim_stock(msg + 26, sym);
            uint32_t px = load_be32(msg + 34);
            ++stats_.trade_p_msgs;
            emit_trade(ts_ns, sym, slen, px, sh, side);
            return true;
        }
        default:
            return false;
    }
}

bool FeedIngestBridge::process_datagram(const uint8_t* data, size_t len) {
    constexpr size_t kMoldHdr = 20;
    if (len < kMoldHdr) {
        ++stats_.malformed_packets;
        return false;
    }
    ++stats_.packets_rx;
    uint64_t first_seq = load_be64(data + 10);
    uint16_t count = load_be16(data + 18);

    if (count == 0x0000u) {
        if (len != kMoldHdr) { ++stats_.malformed_packets; return false; }
        ++stats_.heartbeats;
        if (first_seq > stats_.expected_seq) ++stats_.gaps_detected;
        return true;
    }
    if (count == 0xFFFFu) {
        if (len != kMoldHdr) { ++stats_.malformed_packets; return false; }
        ++stats_.eos_packets;
        stats_.eos_seen = true;
        return true;
    }

    // Validate exact framing before mutating sequence state or emitting trades.
    size_t pos = kMoldHdr;
    for (uint16_t i = 0; i < count; ++i) {
        if (len - pos < 2) { ++stats_.malformed_packets; return false; }
        size_t mlen = load_be16(data + pos);
        pos += 2;
        if (mlen == 0 || len - pos < mlen) { ++stats_.malformed_packets; return false; }
        pos += mlen;
    }
    if (pos != len) { ++stats_.malformed_packets; return false; }

    uint64_t end_seq = first_seq + count;
    if (end_seq <= stats_.expected_seq) {
        stats_.dups_skipped += count;
        return true;
    }
    if (first_seq > stats_.expected_seq) {
        ++stats_.gaps_detected;
    }

    pos = kMoldHdr;
    for (uint16_t i = 0; i < count; ++i) {
        size_t mlen = load_be16(data + pos);
        pos += 2;
        uint64_t seq = first_seq + i;
        if (seq < stats_.expected_seq) {
            ++stats_.dups_skipped;
        } else {
            bool ok = (mode_ == FeedWireMode::Itch50)
                ? decode_itch50_msg(data + pos, mlen)
                : decode_simple_msg(data + pos, mlen);
            if (!ok) ++stats_.malformed_packets;
        }
        pos += mlen;
    }
    if (end_seq > stats_.expected_seq) stats_.expected_seq = end_seq;
    return true;
}

FeedBridgeStats FeedIngestBridge::replay_pcap(const std::string& pcap_path) {
    std::ifstream ifs(pcap_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open PCAP file: " + pcap_path);

    uint8_t ghdr[24];
    if (!ifs.read(reinterpret_cast<char*>(ghdr), sizeof(ghdr))) {
        throw std::runtime_error("PCAP file truncated (global header): " + pcap_path);
    }
    uint32_t magic = 0;
    std::memcpy(&magic, ghdr, 4);
    bool swap = false;
    if (magic == 0xA1B2C3D4u || magic == 0xA1B23C4Du) swap = false;
    else if (magic == 0xD4C3B2A1u || magic == 0x4D3CB2A1u) swap = true;
    else throw std::runtime_error("Unsupported PCAP magic in " + pcap_path);

    uint32_t link_type = load_u32_dir(ghdr + 20, swap);
    if (link_type != 1u) throw std::runtime_error("PCAP link_type must be Ethernet (1)");

    std::vector<uint8_t> frame;
    uint8_t rhdr[16];
    while (ifs.read(reinterpret_cast<char*>(rhdr), sizeof(rhdr))) {
        uint32_t incl_len = load_u32_dir(rhdr + 8, swap);
        if (incl_len > 65536u) throw std::runtime_error("PCAP frame exceeds 64 KiB sanity limit");
        frame.resize(incl_len);
        if (incl_len > 0 && !ifs.read(reinterpret_cast<char*>(frame.data()), incl_len)) break;
        const uint8_t* payload = nullptr;
        size_t payload_len = 0;
        if (extract_eth_ipv4_udp(frame.data(), frame.size(), payload, payload_len)) {
            process_datagram(payload, payload_len);
        }
    }
    return stats_;
}

UdpFeedReceiver::UdpFeedReceiver(FeedIngestBridge& bridge, const std::string& bind_host, uint16_t port)
    : bridge_(bridge), host_(bind_host), req_port_(port) {}

UdpFeedReceiver::~UdpFeedReceiver() {
    stop();
    mkdb_udp_t s = static_cast<mkdb_udp_t>(sock_fd_);
    if (s != kInvalidUdp) {
        udp_close(s);
        sock_fd_ = static_cast<uintptr_t>(kInvalidUdp);
    }
}

void UdpFeedReceiver::start() {
    ensure_wsa_udp();
    mkdb_udp_t s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s == kInvalidUdp) throw std::runtime_error("UDP socket() failed");

    int rcvbuf = 4 * 1024 * 1024;
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&rcvbuf), sizeof(rcvbuf));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(req_port_);
    if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
        udp_close(s);
        throw std::runtime_error("Invalid UDP bind host: " + host_);
    }
    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        udp_close(s);
        throw std::runtime_error("UDP bind() failed on " + host_ + ":" + std::to_string(req_port_));
    }
    sockaddr_in actual{};
    socklen_t alen = sizeof(actual);
    if (::getsockname(s, reinterpret_cast<sockaddr*>(&actual), &alen) == 0) {
        bound_port_ = ntohs(actual.sin_port);
    } else {
        bound_port_ = req_port_;
    }
    sock_fd_ = static_cast<uintptr_t>(s);
}

void UdpFeedReceiver::run(bool stop_on_eos) {
    mkdb_udp_t s = static_cast<mkdb_udp_t>(sock_fd_);
    if (s == kInvalidUdp) start();
    s = static_cast<mkdb_udp_t>(sock_fd_);

    std::vector<uint8_t> buf(65536);
    while (!stop_.load(std::memory_order_acquire)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(s, &rfds);
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 50000;
        int ready = ::select(static_cast<int>(s + 1), &rfds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;
#ifdef _WIN32
        int n = ::recvfrom(s, reinterpret_cast<char*>(buf.data()), static_cast<int>(buf.size()), 0, nullptr, nullptr);
#else
        ssize_t n = ::recvfrom(s, buf.data(), buf.size(), 0, nullptr, nullptr);
#endif
        if (n <= 0) continue;
        bridge_.process_datagram(buf.data(), static_cast<size_t>(n));
        if (stop_on_eos && bridge_.stats().eos_seen) break;
    }
}

void UdpFeedReceiver::stop() {
    stop_.store(true, std::memory_order_release);
}

void udp_send_datagram(const std::string& host, uint16_t port, const uint8_t* data, size_t len) {
    ensure_wsa_udp();
    mkdb_udp_t s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s == kInvalidUdp) throw std::runtime_error("UDP client socket() failed");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        udp_close(s);
        throw std::runtime_error("Invalid UDP target host: " + host);
    }
#ifdef _WIN32
    int sent = ::sendto(s, reinterpret_cast<const char*>(data), static_cast<int>(len), 0,
                        reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
#else
    ssize_t sent = ::sendto(s, data, len, 0, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
#endif
    udp_close(s);
    if (sent != static_cast<decltype(sent)>(len)) {
        throw std::runtime_error("UDP sendto() failed");
    }
}

} // namespace mkdb
