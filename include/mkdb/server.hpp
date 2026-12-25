#pragma once

#include "mkdb/query.hpp"
#include "mkdb/types.hpp"
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mkdb {

constexpr uint32_t kIpcMagic        = 0x50494B4DU; // 'MKIP' little-endian
constexpr uint32_t kIpcVersionJson  = 1u;          // v1: JSON response (display strings)
constexpr uint32_t kIpcVersionBin   = 2u;          // v2: raw IEEE-754 / int64 columnar binary payload

struct IpcRequestHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t backend;
    uint32_t sql_len;
};

struct IpcResponseHeader {
    uint32_t status;   // 0 = OK, 1 = Error
    uint32_t body_len;
};

// Header at start of MKIP v2 binary response body (36 bytes, little-endian).
#pragma pack(push, 1)
struct IpcBinResultHeader {
    uint64_t elapsed_ns;
    uint64_t rows_scanned;
    uint64_t rows_matched;
    uint32_t backend;
    uint32_t n_cols;
    uint32_t n_rows;
};
#pragma pack(pop)
static_assert(sizeof(IpcBinResultHeader) == 36, "IpcBinResultHeader must be 36 bytes");

// Zero-dependency multi-client TCP binary IPC server (WinSock2 / POSIX sockets).
//   - Serves up to `max_clients` concurrent keep-alive connections (each on its own worker thread).
//   - Thread-safe against concurrent queries (read-only Database + ThreadPool::dispatch_mu_).
//   - Supports both MKIP v1 (JSON) and MKIP v2 (lossless IEEE-754 / int64 binary columnar wire format).
//   - Clean shutdown: stop() calls shutdown() on active sockets (no cross-thread close fd race) and
//     serve() joins every worker thread before returning.
class IpcServer {
public:
    explicit IpcServer(const Database& db,
                       const std::string& bind_host = "127.0.0.1",
                       uint16_t port = 5000,
                       size_t max_clients = 16);
    ~IpcServer();

    IpcServer(const IpcServer&) = delete;
    IpcServer& operator=(const IpcServer&) = delete;

    // Bind & listen. If port == 0, assigns an ephemeral port readable via bound_port().
    void start_listen();

    // Accept & serve concurrent connections until stop() is called (blocking loop).
    void serve();

    // Stop serving loop cleanly (thread-safe; wakes idle keep-alive clients via shutdown()).
    void stop();

    uint16_t bound_port() const noexcept { return bound_port_; }
    uint64_t queries_served() const noexcept { return queries_served_.load(std::memory_order_relaxed); }
    uint64_t active_clients() const noexcept { return active_clients_.load(std::memory_order_relaxed); }
    uint64_t total_clients_served() const noexcept { return total_clients_.load(std::memory_order_relaxed); }

private:
    struct ClientSlot {
        uintptr_t         sock = static_cast<uintptr_t>(~0ULL);
        std::atomic<bool> done{false};
        std::thread       thread;
    };

    void handle_client(ClientSlot* slot);
    void reap_finished_clients(bool join_all);

    const Database&                       db_;
    std::string                           host_;
    uint16_t                              req_port_    = 5000;
    uint16_t                              bound_port_  = 0;
    size_t                                max_clients_ = 16;
    uintptr_t                             listen_fd_   = static_cast<uintptr_t>(~0ULL);
    std::atomic<bool>                     stop_{false};
    std::atomic<uint64_t>                 queries_served_{0};
    std::atomic<uint64_t>                 active_clients_{0};
    std::atomic<uint64_t>                 total_clients_{0};
    std::mutex                            clients_mu_;
    std::vector<std::unique_ptr<ClientSlot>> clients_;
};

// Send one query over a fresh TCP connection (version = 1 JSON or 2 lossless binary).
std::string ipc_query_once(const std::string& host, uint16_t port,
                           const std::string& sql, Backend backend = Backend::MtAvx2,
                           uint32_t* out_status = nullptr,
                           uint32_t version = kIpcVersionJson);

} // namespace mkdb
