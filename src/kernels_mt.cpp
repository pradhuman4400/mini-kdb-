#include "mkdb/kernels.hpp"
#include "mkdb/cpu_features.hpp"
#include "mkdb/codec.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace mkdb {

Backend resolve_backend(Backend requested) {
    const CpuFeatures& cpu = detect_cpu_features();
    if (requested == Backend::Avx512) {
        if (avx512_k::compiled_in() && cpu.supports_avx512_path()) return Backend::Avx512;
        return cpu.supports_avx2_path() ? Backend::Avx2 : Backend::Scalar;
    }
    if (requested == Backend::Avx2 || requested == Backend::MtAvx2) {
        if (!cpu.supports_avx2_path()) return Backend::Scalar;
        return requested;
    }
    return requested;
}

// ======================== Multi-threaded AVX2 Drivers ========================
namespace mt_k {

int default_threads() {
    int c = static_cast<int>(std::thread::hardware_concurrency());
    if (c < 1) c = 1;
    // Cap at 8 by default on hybrid mobile CPUs (12 logical threads) unless overridden;
    // actually let's use physical-friendly count or all logical cores cleanly!
    return c;
}

static inline int pick_threads(size_t n, int req) {
    if (n < 65536) return 1;
    int t = (req > 0) ? req : default_threads();
    size_t max_t = n / 32768;
    if (max_t < 1) max_t = 1;
    return std::max(1, std::min(t, static_cast<int>(max_t)));
}

AggResult scan_stats_f64(const double* data, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::scan_stats_f64(data, n);
    std::vector<AggResult> parts(nt);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    size_t chunk = (n + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(n, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() { parts[t] = avx2_k::scan_stats_f64(data + s, e - s); });
    }
    for (auto& th : pool) th.join();
    AggResult out;
    for (const auto& p : parts) {
        if (p.count == 0) continue;
        if (out.count == 0) { out = p; }
        else {
            out.sum += p.sum;
            out.count += p.count;
            if (p.min_v < out.min_v) out.min_v = p.min_v;
            if (p.max_v > out.max_v) out.max_v = p.max_v;
        }
    }
    return out;
}

uint64_t filter_count_f64(const double* data, size_t n, CmpOp op, double val, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::filter_count_f64(data, n, op, val);
    std::vector<uint64_t> parts(nt, 0);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    size_t chunk = (n + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(n, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() { parts[t] = avx2_k::filter_count_f64(data + s, e - s, op, val); });
    }
    for (auto& th : pool) th.join();
    uint64_t total = 0;
    for (uint64_t c : parts) total += c;
    return total;
}

uint64_t filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::filter_sym_u8_count(codes, n, target);
    std::vector<uint64_t> parts(nt, 0);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    size_t chunk = (n + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(n, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() { parts[t] = avx2_k::filter_sym_u8_count(codes + s, e - s, target); });
    }
    for (auto& th : pool) th.join();
    uint64_t total = 0;
    for (uint64_t c : parts) total += c;
    return total;
}

VwapResult vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::vwap_col_f64_i64(price, vol_col, start, n);
    std::vector<VwapResult> parts(nt);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    for (int t = 0; t < nt; ++t) {
        size_t s = start + t * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() { parts[t] = avx2_k::vwap_col_f64_i64(price, vol_col, s, e - s); });
    }
    for (auto& th : pool) th.join();
    VwapResult out;
    for (const auto& p : parts) {
        out.pv_sum += p.pv_sum;
        out.vol_sum += p.vol_sum;
        out.count += p.count;
    }
    return out;
}

IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::scan_stats_i64_col(col, start, n);
    std::vector<IntAggResult> parts(nt);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    for (int t = 0; t < nt; ++t) {
        size_t s = start + t * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() { parts[t] = avx2_k::scan_stats_i64_col(col, s, e - s); });
    }
    for (auto& th : pool) th.join();
    IntAggResult out;
    for (const auto& p : parts) {
        if (p.count == 0) continue;
        if (out.count == 0) out = p;
        else {
            out.sum += p.sum;
            out.count += p.count;
            if (p.min_v < out.min_v) out.min_v = p.min_v;
            if (p.max_v > out.max_v) out.max_v = p.max_v;
        }
    }
    return out;
}

uint64_t filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between, int threads) {
    const uint64_t n = col.row_count();
    if (col.encoding() == Encoding::Raw) {
        return avx2_k::filter_i64_col_count(col, op, val, hi_val, is_between);
    }
    const uint64_t nb = col.block_count();
    int nt = pick_threads(static_cast<size_t>(n), threads);
    if (nt <= 1 || nb < 64) return avx2_k::filter_i64_col_count(col, op, val, hi_val, is_between);

    const BlockMeta* metas = col.block_meta();
    const ZoneMapEntry* zones = col.zone_maps();
    std::vector<uint64_t> parts(nt, 0);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    uint64_t bchunk = (nb + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        uint64_t bs = t * bchunk;
        uint64_t be = std::min(nb, bs + bchunk);
        if (bs >= be) continue;
        pool.emplace_back([&, t, bs, be]() {
            alignas(32) int64_t buf[kBlockSize];
            uint64_t local = 0;
            for (uint64_t b = bs; b < be; ++b) {
                int64_t bmin = zones[b].min_val.i64;
                int64_t bmax = zones[b].max_val.i64;
                if (is_between) {
                    if (bmax < val || bmin > hi_val) continue;
                    if (bmin >= val && bmax <= hi_val) { local += metas[b].count; continue; }
                } else if (op == CmpOp::Gt) {
                    if (bmax <= val) continue;
                    if (bmin >  val) { local += metas[b].count; continue; }
                } else if (op == CmpOp::Ge) {
                    if (bmax <  val) continue;
                    if (bmin >= val) { local += metas[b].count; continue; }
                } else if (op == CmpOp::Lt) {
                    if (bmin >= val) continue;
                    if (bmax <  val) { local += metas[b].count; continue; }
                } else if (op == CmpOp::Le) {
                    if (bmin >  val) continue;
                    if (bmax <= val) { local += metas[b].count; continue; }
                } else if (op == CmpOp::Eq) {
                    if (val < bmin || val > bmax) continue;
                    if (bmin == val && bmax == val) { local += metas[b].count; continue; }
                }
                decode_block_i64(col.encoding(), col.block_payload(b), metas[b], buf, Backend::Avx2);
                uint16_t cnt = metas[b].count;
                if (is_between) {
                    for (uint16_t i = 0; i < cnt; ++i) if (buf[i] >= val && buf[i] <= hi_val) ++local;
                } else {
                    for (uint16_t i = 0; i < cnt; ++i) {
                        bool ok = false;
                        switch (op) {
                            case CmpOp::Eq: ok = buf[i] == val; break;
                            case CmpOp::Ne: ok = buf[i] != val; break;
                            case CmpOp::Lt: ok = buf[i] <  val; break;
                            case CmpOp::Le: ok = buf[i] <= val; break;
                            case CmpOp::Gt: ok = buf[i] >  val; break;
                            case CmpOp::Ge: ok = buf[i] >= val; break;
                        }
                        if (ok) ++local;
                    }
                }
            }
            parts[t] = local;
        });
    }
    for (auto& th : pool) th.join();
    uint64_t total = 0;
    for (uint64_t c : parts) total += c;
    return total;
}

} // namespace mt_k

// ======================== Unified Dispatch API ========================

AggResult k_scan_stats_f64(const double* data, size_t n, Backend b) {
    b = resolve_backend(b);
    switch (b) {
        case Backend::Scalar:  return scalar_k::scan_stats_f64(data, n);
        case Backend::AutoVec: return autovec_k::scan_stats_f64(data, n);
        case Backend::Avx2:    return avx2_k::scan_stats_f64(data, n);
        case Backend::Avx512:  return avx512_k::scan_stats_f64(data, n);
        case Backend::MtAvx2:  return mt_k::scan_stats_f64(data, n);
    }
    return scalar_k::scan_stats_f64(data, n);
}

double k_scan_sum_f64(const double* data, size_t n, Backend b) {
    b = resolve_backend(b);
    switch (b) {
        case Backend::Scalar:  return scalar_k::scan_sum_f64(data, n);
        case Backend::AutoVec: return autovec_k::scan_sum_f64(data, n);
        case Backend::Avx2:
        case Backend::Avx512:  return avx2_k::scan_sum_f64(data, n);
        case Backend::MtAvx2:  return mt_k::scan_stats_f64(data, n).sum;
    }
    return scalar_k::scan_sum_f64(data, n);
}

uint64_t k_filter_count_f64(const double* data, size_t n, CmpOp op, double val, Backend b) {
    b = resolve_backend(b);
    switch (b) {
        case Backend::Scalar:  return scalar_k::filter_count_f64(data, n, op, val);
        case Backend::AutoVec: return autovec_k::filter_count_f64(data, n, op, val);
        case Backend::Avx2:    return avx2_k::filter_count_f64(data, n, op, val);
        case Backend::Avx512:  return avx512_k::filter_count_f64(data, n, op, val);
        case Backend::MtAvx2:  return mt_k::filter_count_f64(data, n, op, val);
    }
    return scalar_k::filter_count_f64(data, n, op, val);
}

uint64_t k_filter_mask_f64(const double* data, size_t n, CmpOp op, double val, uint64_t* mask_out, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::filter_mask_f64(data, n, op, val, mask_out);
    return avx2_k::filter_mask_f64(data, n, op, val, mask_out);
}

uint64_t k_filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target, Backend b) {
    b = resolve_backend(b);
    switch (b) {
        case Backend::Scalar:  return scalar_k::filter_sym_u8_count(codes, n, target);
        case Backend::AutoVec: return autovec_k::filter_sym_u8_count(codes, n, target);
        case Backend::Avx2:
        case Backend::Avx512:  return avx2_k::filter_sym_u8_count(codes, n, target);
        case Backend::MtAvx2:  return mt_k::filter_sym_u8_count(codes, n, target);
    }
    return scalar_k::filter_sym_u8_count(codes, n, target);
}

uint64_t k_filter_sym_u8_mask(const uint8_t* codes, size_t n, uint8_t target, uint64_t* mask_out, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::filter_sym_u8_mask(codes, n, target, mask_out);
    return avx2_k::filter_sym_u8_mask(codes, n, target, mask_out);
}

uint64_t k_filter_sym_u16_count(const uint16_t* codes, size_t n, uint16_t target, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::filter_sym_u16_count(codes, n, target);
    return avx2_k::filter_sym_u16_count(codes, n, target);
}

size_t k_compress_mask_indices(const uint64_t* mask, size_t n, uint32_t* out_idx, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::compress_mask_indices(mask, n, out_idx);
    return avx2_k::compress_mask_indices(mask, n, out_idx);
}

VwapResult k_vwap_f64_i64(const double* price, const int64_t* vol, size_t n, Backend b) {
    b = resolve_backend(b);
    switch (b) {
        case Backend::Scalar:  return scalar_k::vwap_f64_i64(price, vol, n);
        case Backend::AutoVec: return autovec_k::vwap_f64_i64(price, vol, n);
        case Backend::Avx2:    return avx2_k::vwap_f64_i64(price, vol, n);
        case Backend::Avx512:  return avx512_k::vwap_f64_i64(price, vol, n);
        case Backend::MtAvx2:  return avx2_k::vwap_f64_i64(price, vol, n);
    }
    return scalar_k::vwap_f64_i64(price, vol, n);
}

VwapResult k_vwap_f64_i64_masked(const double* price, const int64_t* vol, const uint64_t* mask, size_t n, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::vwap_f64_i64_masked(price, vol, mask, n);
    return avx2_k::vwap_f64_i64_masked(price, vol, mask, n);
}

VwapResult k_vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, Backend b) {
    b = resolve_backend(b);
    switch (b) {
        case Backend::Scalar:  return scalar_k::vwap_col_f64_i64(price, vol_col, start, n);
        case Backend::AutoVec: return autovec_k::vwap_col_f64_i64(price, vol_col, start, n);
        case Backend::Avx2:
        case Backend::Avx512:  return avx2_k::vwap_col_f64_i64(price, vol_col, start, n);
        case Backend::MtAvx2:  return mt_k::vwap_col_f64_i64(price, vol_col, start, n);
    }
    return scalar_k::vwap_col_f64_i64(price, vol_col, start, n);
}

IntAggResult k_scan_stats_i64_col(const Column& col, size_t start, size_t n, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::scan_stats_i64_col(col, start, n);
    if (b == Backend::MtAvx2) return mt_k::scan_stats_i64_col(col, start, n);
    return avx2_k::scan_stats_i64_col(col, start, n);
}

uint64_t k_filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::filter_i64_col_count(col, op, val, hi_val, is_between);
    if (b == Backend::MtAvx2) return mt_k::filter_i64_col_count(col, op, val, hi_val, is_between);
    return avx2_k::filter_i64_col_count(col, op, val, hi_val, is_between);
}

RollingDigest k_rolling_vwap_col(const double* price, const Column& vol_col, size_t start, size_t n, size_t window, double* out_opt, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::rolling_vwap_col_f64_i64(price, vol_col, start, n, window, out_opt);
    return avx2_k::rolling_vwap_col_f64_i64(price, vol_col, start, n, window, out_opt);
}

EmaDigest k_ema_f64(const double* price, size_t n, double alpha, double* out_opt, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar)  return scalar_k::ema_f64(price, n, alpha, out_opt);
    if (b == Backend::AutoVec) return autovec_k::ema_f64(price, n, alpha, out_opt);
    return avx2_k::ema_f64(price, n, alpha, out_opt);
}

void mask_and(uint64_t* dst, const uint64_t* src, size_t n_words) {
    for (size_t i = 0; i < n_words; ++i) dst[i] &= src[i];
}

void mask_or(uint64_t* dst, const uint64_t* src, size_t n_words) {
    for (size_t i = 0; i < n_words; ++i) dst[i] |= src[i];
}

uint64_t mask_popcount(const uint64_t* mask, size_t n_rows) {
    size_t full_words = n_rows >> 6;
    uint64_t cnt = 0;
    for (size_t i = 0; i < full_words; ++i) cnt += static_cast<uint64_t>(__builtin_popcountll(mask[i]));
    size_t rem = n_rows & 63;
    if (rem) {
        uint64_t tail_mask = (1ULL << rem) - 1ULL;
        cnt += static_cast<uint64_t>(__builtin_popcountll(mask[full_words] & tail_mask));
    }
    return cnt;
}

void k_decode_i64_range(const Column& col, size_t start, size_t n, int64_t* out, Backend b) {
    if (n == 0) return;
    if (col.encoding() == Encoding::Raw) {
        const int64_t* src = col.as_i64() + start;
        for (size_t i = 0; i < n; ++i) out[i] = src[i];
        return;
    }
    alignas(32) int64_t buf[kBlockSize];
    size_t end = start + n;
    size_t pos = start;
    size_t out_pos = 0;
    while (pos < end) {
        uint64_t blk = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        const BlockMeta& meta = col.block_meta()[blk];
        size_t take = std::min<size_t>(meta.count - off, end - pos);
        decode_block_i64(col.encoding(), col.block_payload(blk), meta, buf, b);
        for (size_t i = 0; i < take; ++i) out[out_pos + i] = buf[off + i];
        pos += take;
        out_pos += take;
    }
}

// ======================== OHLCV Bar Aggregation ========================
// Division-free monotonic bar bucketing + SIMD per-bar stats for tape-wide bars,
// and dense sym_id-indexed bar state for per-symbol bars (zero hash tables!).

std::vector<OhlcvBar> k_ohlcv_bars(const Table& trades, int64_t bar_ns,
                                   bool by_sym, int32_t sym_filter,
                                   size_t start_row, size_t end_row, Backend b) {
    b = resolve_backend(b);
    std::vector<OhlcvBar> bars;
    if (bar_ns <= 0 || start_row >= end_row || end_row > trades.row_count()) return bars;

    const Column& ts_col = trades.column("ts");
    const Column& sym_col = trades.column("sym");
    const double* price = trades.column("price").as_double();
    const Column& vol_col = trades.column("volume");

    const uint32_t num_syms = sym_col.dict().size();
    const uint8_t cw = sym_col.code_width();
    const uint8_t* sym8 = (cw == 1) ? sym_col.as_u8() : nullptr;
    const uint16_t* sym16 = (cw == 2) ? sym_col.as_u16() : nullptr;
    const uint32_t* sym32 = (cw == 4) ? sym_col.as_u32() : nullptr;
    auto get_sym = [&](size_t idx) -> uint32_t {
        if (cw == 1) return sym8[idx];
        if (cw == 2) return sym16[idx];
        return sym32[idx];
    };

    const bool raw_ts = (ts_col.encoding() == Encoding::Raw);
    const bool raw_vol = (vol_col.encoding() == Encoding::Raw);
    const int64_t* raw_ts_p = raw_ts ? ts_col.as_i64() : nullptr;
    const int64_t* raw_vol_p = raw_vol ? vol_col.as_i64() : nullptr;

    alignas(32) int64_t ts_buf[kBlockSize];
    alignas(32) int64_t vol_buf[kBlockSize];
    uint64_t cur_ts_blk = ~0ULL;
    uint64_t cur_vol_blk = ~0ULL;

    int64_t cur_bar_ts = -1;
    int64_t next_bar_end = 0;

    // Tape-wide fast path (no symbol filter, not grouped by sym): SIMD segment reductions!
    if (!by_sym && sym_filter < 0) {
        size_t seg_start = start_row;
        bool started = false;
        size_t pos = start_row;
        while (pos < end_row) {
            const int64_t* tp = nullptr;
            size_t take = 0;
            if (raw_ts) {
                tp = raw_ts_p + pos;
                take = std::min<size_t>(kBlockSize, end_row - pos);
            } else {
                uint64_t blk = pos >> kBlockShift;
                size_t off = pos & kBlockMask;
                const BlockMeta& meta = ts_col.block_meta()[blk];
                take = std::min<size_t>(meta.count - off, end_row - pos);
                // Super-fast zone-map block skip BEFORE decompression!
                if (started && ts_col.zone_maps()[blk].max_val.i64 < next_bar_end) {
                    pos += take;
                    continue;
                }
                decode_block_i64(ts_col.encoding(), ts_col.block_payload(blk), meta, ts_buf, b);
                tp = ts_buf + off;
            }
            for (size_t k = 0; k < take; ++k) {
                int64_t t = tp[k];
                size_t row = pos + k;
                if (!started) {
                    cur_bar_ts = (t / bar_ns) * bar_ns;
                    next_bar_end = cur_bar_ts + bar_ns;
                    seg_start = row;
                    started = true;
                } else if (t >= next_bar_end) {
                    // Flush [seg_start, row) using SIMD stats + VWAP!
                    size_t len = row - seg_start;
                    AggResult st = k_scan_stats_f64(price + seg_start, len,
                                                    b == Backend::MtAvx2 ? Backend::Avx2 : b);
                    VwapResult vw = k_vwap_col_f64_i64(price, vol_col, seg_start, len,
                                                       b == Backend::MtAvx2 ? Backend::Avx2 : b);
                    bars.push_back({cur_bar_ts, 0, static_cast<uint32_t>(len),
                                    price[seg_start], st.max_v, st.min_v, price[row - 1],
                                    vw.vol_sum, vw.pv_sum});
                    cur_bar_ts = (t / bar_ns) * bar_ns;
                    next_bar_end = cur_bar_ts + bar_ns;
                    seg_start = row;
                }
            }
            pos += take;
        }
        if (started && seg_start < end_row) {
            size_t len = end_row - seg_start;
            AggResult st = k_scan_stats_f64(price + seg_start, len,
                                            b == Backend::MtAvx2 ? Backend::Avx2 : b);
            VwapResult vw = k_vwap_col_f64_i64(price, vol_col, seg_start, len,
                                               b == Backend::MtAvx2 ? Backend::Avx2 : b);
            bars.push_back({cur_bar_ts, 0, static_cast<uint32_t>(len),
                            price[seg_start], st.max_v, st.min_v, price[end_row - 1],
                            vw.vol_sum, vw.pv_sum});
        }
        return bars;
    }

    // Single-symbol or GROUP BY sym path using dense sym_id-indexed arrays (zero hash maps!)
    std::vector<OhlcvBar> active(num_syms);
    std::vector<uint8_t> has_bar(num_syms, 0);
    std::vector<uint32_t> touched;
    touched.reserve(num_syms);

    auto flush_sym_bars = [&]() {
        for (uint32_t s : touched) {
            bars.push_back(active[s]);
            has_bar[s] = 0;
        }
        touched.clear();
    };

    bool started = false;
    size_t pos = start_row;
    while (pos < end_row) {
        uint64_t blk = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        size_t take = 0;
        const int64_t* tp = nullptr;
        const int64_t* vp = nullptr;

        if (raw_ts) {
            tp = raw_ts_p + pos;
            take = std::min<size_t>(kBlockSize - off, end_row - pos);
        } else {
            if (cur_ts_blk != blk) {
                decode_block_i64(ts_col.encoding(), ts_col.block_payload(blk), ts_col.block_meta()[blk], ts_buf, b);
                cur_ts_blk = blk;
            }
            tp = ts_buf + off;
            take = std::min<size_t>(ts_col.block_meta()[blk].count - off, end_row - pos);
        }
        if (raw_vol) {
            vp = raw_vol_p + pos;
        } else {
            if (cur_vol_blk != blk) {
                decode_block_i64(vol_col.encoding(), vol_col.block_payload(blk), vol_col.block_meta()[blk], vol_buf, b);
                cur_vol_blk = blk;
            }
            vp = vol_buf + off;
        }

        for (size_t k = 0; k < take; ++k) {
            size_t row = pos + k;
            uint32_t s = get_sym(row);
            if (sym_filter >= 0 && static_cast<int32_t>(s) != sym_filter) continue;
            int64_t t = tp[k];
            if (!started) {
                cur_bar_ts = (t / bar_ns) * bar_ns;
                next_bar_end = cur_bar_ts + bar_ns;
                started = true;
            } else if (t >= next_bar_end) {
                flush_sym_bars();
                cur_bar_ts = (t / bar_ns) * bar_ns;
                next_bar_end = cur_bar_ts + bar_ns;
            }
            double p = price[row];
            double v = static_cast<double>(vp[k]);
            if (!has_bar[s]) {
                has_bar[s] = 1;
                touched.push_back(s);
                active[s] = {cur_bar_ts, s, 1, p, p, p, p, v, p * v};
            } else {
                OhlcvBar& br = active[s];
                br.trades++;
                if (p > br.high) br.high = p;
                if (p < br.low)  br.low = p;
                br.close = p;
                br.volume += v;
                br.pv_sum += p * v;
            }
        }
        pos += take;
    }
    if (started) flush_sym_bars();
    return bars;
}

// ======================== ASOF Join (kdb+ `aj`) ========================
// O(N_trades + N_quotes) streaming linear merge with unified dense sym_id cursor arrays
// and L1-batched AVX2 spread / mid / effective half-spread accumulation.

AjSummary k_asof_join(const Table& trades, const Table& quotes,
                      int32_t trade_sym_filter,
                      size_t max_rows_out, std::vector<AjRow>* rows_out,
                      Backend b) {
    b = resolve_backend(b);
    AjSummary summary;
    const size_t n_t = trades.row_count();
    const size_t n_q = quotes.row_count();
    if (n_t == 0) return summary;

    const Column& t_ts_col  = trades.column("ts");
    const Column& t_sym_col = trades.column("sym");
    const double* t_price   = trades.column("price").as_double();

    const Column& q_ts_col  = quotes.column("ts");
    const Column& q_sym_col = quotes.column("sym");
    const double* q_bid     = quotes.column("bid").as_double();
    const double* q_ask     = quotes.column("ask").as_double();

    const uint32_t n_t_syms = t_sym_col.dict().size();
    const uint32_t n_q_syms = q_sym_col.dict().size();

    // Map quote symbol IDs -> trade symbol IDs once (handles independent dictionaries!)
    std::vector<int32_t> q_to_t(n_q_syms, -1);
    for (uint32_t qs = 0; qs < n_q_syms; ++qs) {
        int32_t ts_id = t_sym_col.dict().find_or_neg(q_sym_col.dict().get(qs));
        q_to_t[qs] = ts_id;
    }

    std::vector<double> last_bid(n_t_syms, 0.0);
    std::vector<double> last_ask(n_t_syms, 0.0);
    std::vector<uint8_t> has_q(n_t_syms, 0);

    const uint8_t t_cw = t_sym_col.code_width();
    const uint8_t q_cw = q_sym_col.code_width();
    const uint8_t* t_s8 = t_sym_col.as_u8();
    const uint16_t* t_s16 = t_sym_col.as_u16();
    const uint32_t* t_s32 = t_sym_col.as_u32();
    const uint8_t* q_s8 = q_sym_col.as_u8();
    const uint16_t* q_s16 = q_sym_col.as_u16();
    const uint32_t* q_s32 = q_sym_col.as_u32();
    auto get_tsym = [&](size_t i) -> uint32_t {
        return t_cw == 1 ? t_s8[i] : (t_cw == 2 ? t_s16[i] : t_s32[i]);
    };
    auto get_qsym = [&](size_t i) -> uint32_t {
        return q_cw == 1 ? q_s8[i] : (q_cw == 2 ? q_s16[i] : q_s32[i]);
    };

    const bool t_raw = (t_ts_col.encoding() == Encoding::Raw);
    const bool q_raw = (q_ts_col.encoding() == Encoding::Raw);
    const int64_t* t_raw_p = t_raw ? t_ts_col.as_i64() : nullptr;
    const int64_t* q_raw_p = q_raw ? q_ts_col.as_i64() : nullptr;

    alignas(32) int64_t t_buf[kBlockSize];
    alignas(32) int64_t q_buf[kBlockSize];
    size_t t_pos = 0, q_pos = 0;
    size_t t_end = 0, q_end = 0;
    size_t t_blk_start = 0, q_blk_start = 0;

    auto refill_t = [&]() {
        if (t_raw) {
            t_blk_start = t_pos;
            t_end = std::min<size_t>(t_pos + kBlockSize, n_t);
            return;
        }
        uint64_t blk = t_pos >> kBlockShift;
        t_blk_start = blk << kBlockShift;
        const BlockMeta& meta = t_ts_col.block_meta()[blk];
        decode_block_i64(t_ts_col.encoding(), t_ts_col.block_payload(blk), meta, t_buf, b);
        t_end = t_blk_start + meta.count;
    };
    auto refill_q = [&]() {
        if (q_raw) {
            q_blk_start = q_pos;
            q_end = std::min<size_t>(q_pos + kBlockSize, n_q);
            return;
        }
        uint64_t blk = q_pos >> kBlockShift;
        q_blk_start = blk << kBlockShift;
        const BlockMeta& meta = q_ts_col.block_meta()[blk];
        decode_block_i64(q_ts_col.encoding(), q_ts_col.block_payload(blk), meta, q_buf, b);
        q_end = q_blk_start + meta.count;
    };

    const int64_t* t_src = t_raw ? t_raw_p : t_buf;
    const int64_t* q_src = q_raw ? q_raw_p : q_buf;

    if (n_q > 0) refill_q();

    // Batch buffer for SIMD spread/mid/eff_half accumulation
    constexpr size_t kBatch = 1024;
    alignas(32) double bp[kBatch], bb[kBatch], ba[kBatch];
    alignas(32) uint8_t bok[kBatch];
    size_t bn = 0;

    auto flush_batch = [&]() {
        if (bn == 0) return;
        if (b == Backend::Scalar) scalar_k::batch_aj_accum(bp, bb, ba, bok, bn, summary);
        else                      avx2_k::batch_aj_accum(bp, bb, ba, bok, bn, summary);
        bn = 0;
    };

    if (rows_out) {
        rows_out->clear();
        if (max_rows_out > 0) rows_out->reserve(std::min<size_t>(max_rows_out, n_t));
    }

    // Track whether the quote tape is exhausted
    int64_t cur_q_ts = (n_q > 0) ? q_src[q_pos - q_blk_start] : 0;

    while (t_pos < n_t) {
        if (t_pos >= t_end) refill_t();
        while (t_pos < t_end) {
            uint32_t ts_sym = get_tsym(t_pos);
            if (trade_sym_filter >= 0 && static_cast<int32_t>(ts_sym) != trade_sym_filter) {
                ++t_pos;
                continue;
            }
            int64_t tt = t_src[t_pos - t_blk_start];

            // Advance quote cursor while q.ts <= trade.ts
            while (q_pos < n_q && cur_q_ts <= tt) {
                uint32_t qs = get_qsym(q_pos);
                int32_t mapped = q_to_t[qs];
                if (mapped >= 0 && (trade_sym_filter < 0 || mapped == trade_sym_filter)) {
                    last_bid[mapped] = q_bid[q_pos];
                    last_ask[mapped] = q_ask[q_pos];
                    has_q[mapped] = 1;
                }
                ++q_pos;
                if (q_pos < n_q) {
                    if (q_pos >= q_end) refill_q();
                    cur_q_ts = q_src[q_pos - q_blk_start];
                }
            }

            double p = t_price[t_pos];
            uint8_t ok = has_q[ts_sym];
            double bd = ok ? last_bid[ts_sym] : 0.0;
            double ak = ok ? last_ask[ts_sym] : 0.0;

            bp[bn] = p;
            bb[bn] = bd;
            ba[bn] = ak;
            bok[bn] = ok;
            ++bn;
            if (bn == kBatch) flush_batch();

            if (rows_out && rows_out->size() < max_rows_out) {
                rows_out->push_back({tt, ts_sym, p, bd, ak, ok});
            }
            ++t_pos;
        }
    }
    flush_batch();
    return summary;
}

} // namespace mkdb
