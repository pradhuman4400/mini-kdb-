#include "mkdb/lockfree_ingest.hpp"
#include "mkdb/platform.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>

namespace mkdb {

LockFreeIngest::LockFreeIngest(const std::string& wal_path, bool recover)
    : rdb_(wal_path, recover) {
    auto init = std::make_shared<LiveSnapshot>();
    if (rdb_.row_count() > 0) {
        auto st = rdb_.price_stats();
        auto vw = rdb_.vwap();
        init->row_count = st.count;
        init->price_sum = st.sum;
        init->min_price = st.min_v;
        init->max_price = st.max_v;
        init->pv_sum    = vw.pv_sum;
        init->vol_sum   = vw.vol_sum;
        submitted_.store(st.count, std::memory_order_relaxed);
        committed_.store(st.count, std::memory_order_relaxed);
    }
    std::atomic_store_explicit(&live_snap_, std::shared_ptr<const LiveSnapshot>(std::move(init)),
                               std::memory_order_release);
    consumer_ = std::thread([this]() { consumer_loop(); });
}

LockFreeIngest::~LockFreeIngest() {
    stop();
}

static IngestTick pack_tick(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side) {
    IngestTick t{};
    t.ts_ns = ts_ns;
    t.price = price;
    t.volume = volume;
    t.side = side;
    size_t len = std::min<size_t>(sym.size(), sizeof(t.sym));
    if (len > 0) std::memcpy(t.sym, sym.data(), len);
    return t;
}

bool LockFreeIngest::try_submit(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side) {
    IngestTick t = pack_tick(ts_ns, sym, price, volume, side);
    if (!ring_.try_push(t)) return false;
    submitted_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void LockFreeIngest::submit_spin(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side) {
    IngestTick t = pack_tick(ts_ns, sym, price, volume, side);
    ring_.push_spin(t);
    submitted_.fetch_add(1, std::memory_order_relaxed);
}

std::shared_ptr<const LiveSnapshot> LockFreeIngest::snapshot() const {
    return std::atomic_load_explicit(&live_snap_, std::memory_order_acquire);
}

void LockFreeIngest::apply_tick(const IngestTick& t, LiveSnapshot& next) {
    size_t slen = 0;
    while (slen < sizeof(t.sym) && t.sym[slen] != '\0') ++slen;
    std::string_view sv(t.sym, slen);
    rdb_.insert(t.ts_ns, sv, t.price, t.volume, t.side);

    double dv = static_cast<double>(t.volume);
    if (next.row_count == 0) {
        next.min_price = next.max_price = t.price;
    } else {
        if (t.price < next.min_price) next.min_price = t.price;
        if (t.price > next.max_price) next.max_price = t.price;
    }
    next.price_sum += t.price;
    next.pv_sum    += t.price * dv;
    next.vol_sum   += dv;
    next.row_count += 1;
}

void LockFreeIngest::consumer_loop() {
    auto cur = *snapshot();
    uint64_t since_sync = 0;

    while (true) {
        IngestTick batch[256];
        size_t got = 0;
        while (got < 256 && ring_.try_pop(batch[got])) {
            ++got;
        }
        if (got > 0) {
            for (size_t i = 0; i < got; ++i) {
                apply_tick(batch[i], cur);
            }
            auto pub = std::make_shared<LiveSnapshot>(cur);
            std::atomic_store_explicit(&live_snap_, std::shared_ptr<const LiveSnapshot>(std::move(pub)),
                                       std::memory_order_release);
            committed_.fetch_add(got, std::memory_order_release);
            since_sync += got;
            if (since_sync >= 4096) {
                rdb_.sync();
                since_sync = 0;
            }
            continue;
        }
        if (stop_flag_.load(std::memory_order_acquire)) {
            if (ring_.size_approx() == 0) break;
            continue;
        }
        std::this_thread::yield();
    }
    rdb_.sync();
}

void LockFreeIngest::drain() {
    uint64_t target = submitted_.load(std::memory_order_relaxed);
    while (committed_.load(std::memory_order_acquire) < target) {
        std::this_thread::yield();
    }
}

void LockFreeIngest::stop() {
    bool expected = false;
    if (!stop_flag_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    if (consumer_.joinable()) consumer_.join();
}

void LockFreeIngest::flush_to_hdb(const std::string& hdb_root, const std::string& date_str,
                                  const std::string& table_name,
                                  bool build_parted, bool decimal64_price) {
    stop();
    rdb_.flush_to_hdb(hdb_root, date_str, table_name, build_parted, decimal64_price, true);
    auto empty_snap = std::make_shared<LiveSnapshot>();
    std::atomic_store_explicit(&live_snap_, std::shared_ptr<const LiveSnapshot>(std::move(empty_snap)),
                               std::memory_order_release);
    submitted_.store(0, std::memory_order_relaxed);
    committed_.store(0, std::memory_order_release);
    stop_flag_.store(false, std::memory_order_release);
    consumer_ = std::thread([this]() { consumer_loop(); });
}

} // namespace mkdb
