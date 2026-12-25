#pragma once

#include "mkdb/mpmc_ring_buffer.hpp"
#include "mkdb/wal.hpp"
#include "mkdb/types.hpp"
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace mkdb {

// Fixed-size trivially copyable tick message pushed by concurrent feed-handler threads.
struct IngestTick {
    int64_t ts_ns  = 0;
    double  price  = 0.0;
    int64_t volume = 0;
    char    sym[8] = {};
    uint8_t side   = 0;
    uint8_t pad[7] = {};
};

// Immutable published snapshot read concurrently without blocking producers or committer.
struct LiveSnapshot {
    uint64_t row_count = 0;
    double   pv_sum    = 0.0;
    double   vol_sum   = 0.0;
    double   min_price = 0.0;
    double   max_price = 0.0;
    double   price_sum = 0.0;

    double vwap() const { return vol_sum > 0.0 ? (pv_sum / vol_sum) : 0.0; }
    double mean() const { return row_count ? (price_sum / static_cast<double>(row_count)) : 0.0; }
};

// Lock-free multi-producer tick ingestion pipeline:
//   Producers (feed handlers) -> Vyukov MpmcRingBuffer (0 mutex, 0 seq_cst)
//                             -> Dedicated committer thread -> WAL append + LiveSnapshot swap
//                             -> Concurrent readers read immutable snapshots with zero writer stall.
class LockFreeIngest {
public:
    static constexpr std::size_t kRingCapacity = 16384;

    explicit LockFreeIngest(const std::string& wal_path, bool recover = true);
    ~LockFreeIngest();

    LockFreeIngest(const LockFreeIngest&) = delete;
    LockFreeIngest& operator=(const LockFreeIngest&) = delete;

    // Thread-safe, lock-free submission from any number of producer threads.
    bool try_submit(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side = 0);
    void submit_spin(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side = 0);

    // Wait until all currently queued ticks have been committed to WAL and visible in snapshot().
    void drain();

    // Non-blocking snapshot read for concurrent query threads.
    std::shared_ptr<const LiveSnapshot> snapshot() const;

    // Stop committer thread cleanly (also drains pending ticks and syncs WAL).
    void stop();

    // Drain + flush accumulated live ticks into a date-partitioned HDB table and reset WAL.
    void flush_to_hdb(const std::string& hdb_root, const std::string& date_str,
                      const std::string& table_name = "trades",
                      bool build_parted = true, bool decimal64_price = false);

    uint64_t committed_count() const noexcept { return committed_.load(std::memory_order_acquire); }
    uint64_t submitted_count() const noexcept { return submitted_.load(std::memory_order_relaxed); }

private:
    void consumer_loop();
    void apply_tick(const IngestTick& t, LiveSnapshot& next);

    MpmcRingBuffer<IngestTick, kRingCapacity> ring_;
    RdbTable                                  rdb_;
    std::atomic<uint64_t>                     submitted_{0};
    std::atomic<uint64_t>                     committed_{0};
    std::atomic<bool>                         stop_flag_{false};
    std::shared_ptr<const LiveSnapshot>       live_snap_;
    std::thread                               consumer_;
};

} // namespace mkdb
