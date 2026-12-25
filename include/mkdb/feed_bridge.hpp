#pragma once

// Zero-dependency C++17 wire-compatible bridge for
// https://github.com/pradhuman4400/udp-binary-feed-handler (commit a3331f0):
//   - MoldUDP64 20-byte packet framing + heartbeat (0x0000) / EOS (0xFFFF)
//   - Both official NASDAQ TotalView-ITCH 5.0 (48-bit BE timestamps, 'S'/'R'/'A'/'F'/'E'/'C'/'X'/'D'/'U'/'P',
//     non-order skip for all 23 official message types) and simplified ITCH wire ('S'/'A'/'X'/'U'/'E'/'P')
//   - Zero-dependency libpcap reader (LE/BE, usec/nsec, Ethernet II + up to two 802.1Q/QinQ VLAN tags + IPv4 + UDP)
//   - Lightweight active-order tracker so 'E' Order Executed messages (which carry no price/symbol on wire)
//     resolve exact ticker and execution price before pushing into LockFreeIngest (Vyukov MPMC ring -> WAL -> HDB).

#include "mkdb/lockfree_ingest.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace mkdb {

enum class FeedWireMode : uint8_t {
    Itch50     = 0, // Official NASDAQ TotalView-ITCH 5.0 (48-bit BE ts, 23 msg types)
    SimpleItch = 1, // Simplified feed-handler ITCH wire (64-bit BE ts, 'S'/'A'/'X'/'U'/'E'/'P')
};

struct FeedBridgeStats {
    uint64_t packets_rx        = 0;
    uint64_t heartbeats        = 0;
    uint64_t eos_packets       = 0;
    uint64_t msgs_decoded      = 0;
    uint64_t msgs_skipped      = 0;
    uint64_t add_msgs          = 0;
    uint64_t exec_e_msgs       = 0;
    uint64_t exec_c_msgs       = 0;
    uint64_t trade_p_msgs      = 0;
    uint64_t cancel_x_msgs     = 0;
    uint64_t delete_d_msgs     = 0;
    uint64_t replace_u_msgs    = 0;
    uint64_t trades_ingested   = 0;
    uint64_t unmatched_execs   = 0;
    uint64_t dups_skipped      = 0;
    uint64_t gaps_detected     = 0;
    uint64_t malformed_packets = 0;
    uint64_t expected_seq      = 1;
    bool     eos_seen          = false;
};

class FeedIngestBridge {
public:
    explicit FeedIngestBridge(LockFreeIngest& ingest, FeedWireMode mode = FeedWireMode::Itch50);

    // Decode one MoldUDP64 datagram and push resulting trades ('P', 'C', resolved 'E')
    // into LockFreeIngest. Returns true if framing was valid.
    bool process_datagram(const uint8_t* data, size_t len);

    // Replay a libpcap capture containing Ethernet II / (802.1Q) / IPv4 / UDP / MoldUDP64 frames.
    // Throws on file open error or invalid pcap global header.
    FeedBridgeStats replay_pcap(const std::string& pcap_path);

    const FeedBridgeStats& stats() const noexcept { return stats_; }
    size_t live_orders_tracked() const noexcept { return orders_.size(); }

private:
    struct LiveOrder {
        char     sym[8] = {};
        uint8_t  sym_len = 0;
        uint32_t price_1e4 = 0;
        uint32_t shares = 0;
        uint8_t  side = 0;
    };

    bool decode_itch50_msg(const uint8_t* msg, size_t msg_len);
    bool decode_simple_msg(const uint8_t* msg, size_t msg_len);
    void emit_trade(int64_t ts_ns, const char* sym, size_t sym_len,
                    uint32_t price_1e4, uint32_t shares, uint8_t side);
    static size_t trim_stock(const uint8_t* raw, char out[8]);

    LockFreeIngest&                         ingest_;
    FeedWireMode                            mode_;
    FeedBridgeStats                         stats_{};
    std::unordered_map<uint64_t, LiveOrder> orders_;
    std::unordered_map<uint16_t, std::string> locate_to_sym_;
};

// Minimal cross-platform UDP receiver feeding MoldUDP64 datagrams into FeedIngestBridge.
class UdpFeedReceiver {
public:
    explicit UdpFeedReceiver(FeedIngestBridge& bridge,
                             const std::string& bind_host = "127.0.0.1",
                             uint16_t port = 0);
    ~UdpFeedReceiver();

    UdpFeedReceiver(const UdpFeedReceiver&) = delete;
    UdpFeedReceiver& operator=(const UdpFeedReceiver&) = delete;

    void start();
    void run(bool stop_on_eos = true);
    void stop();

    uint16_t bound_port() const noexcept { return bound_port_; }

private:
    FeedIngestBridge&  bridge_;
    std::string        host_;
    uint16_t           req_port_   = 0;
    uint16_t           bound_port_ = 0;
    uintptr_t          sock_fd_    = static_cast<uintptr_t>(~0ULL);
    std::atomic<bool>  stop_{false};
};

// Helper: send one raw UDP datagram (used by tests/tools).
void udp_send_datagram(const std::string& host, uint16_t port, const uint8_t* data, size_t len);

} // namespace mkdb
