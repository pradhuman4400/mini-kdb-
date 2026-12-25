#pragma once

#include "mkdb/query.hpp"
#include "mkdb/types.hpp"
#include <atomic>
#include <cstdint>
#include <string>

namespace mkdb {

constexpr uint32_t kIpcMagic   = 0x50494B4DU; // 'MKIP' little-endian
constexpr uint32_t kIpcVersion = 1u;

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

// Lightweight zero-dependency TCP binary IPC server (WinSock2 / POSIX sockets).
// Serves persistent keep-alive connections executing queries against a mounted Database
// and returning compact JSON payloads.
class IpcServer {
public:
    explicit IpcServer(const Database& db, const std::string& bind_host = "127.0.0.1", uint16_t port = 5000);
    ~IpcServer();

    IpcServer(const IpcServer&) = delete;
    IpcServer& operator=(const IpcServer&) = delete;

    // Bind & listen. If port == 0, assigns an ephemeral port readable via bound_port().
    void start_listen();

    // Accept & serve connections until stop() is called (blocking loop).
    void serve();

    // Stop serving loop cleanly (thread-safe).
    void stop();

    uint16_t bound_port() const noexcept { return bound_port_; }
    uint64_t queries_served() const noexcept { return queries_served_.load(std::memory_order_relaxed); }

private:
    void handle_client(uintptr_t sock_handle);

    const Database&      db_;
    std::string          host_;
    uint16_t             req_port_   = 5000;
    uint16_t             bound_port_ = 0;
    uintptr_t            listen_fd_  = static_cast<uintptr_t>(~0ULL);
    std::atomic<bool>    stop_{false};
    std::atomic<uint64_t> queries_served_{0};
};

// Send one query over a fresh TCP connection (used by C++ tests / CLI clients).
std::string ipc_query_once(const std::string& host, uint16_t port,
                           const std::string& sql, Backend backend = Backend::MtAvx2,
                           uint32_t* out_status = nullptr);

} // namespace mkdb
