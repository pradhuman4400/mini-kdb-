#include "mkdb/kernels.hpp"
#include "mkdb/cpu_features.hpp"
#include "mkdb/codec.hpp"
#include "mkdb/thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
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
// Uses persistent ThreadPool::instance() — zero per-query OS thread spawn/join overhead!
namespace mt_k {

int default_threads() {
    return ThreadPool::instance().size();
}

static inline int pick_threads(size_t n, int req, size_t min_per_thread = 32768) {
    if (n < min_per_thread * 2) return 1;
    int t = (req > 0) ? req : default_threads();
    size_t max_t = n / min_per_thread;
    if (max_t < 1) max_t = 1;
    return std::max(1, std::min(t, static_cast<int>(max_t)));
}

AggResult scan_stats_f64(const double* data, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::scan_stats_f64(data, n);
    std::vector<AggResult> parts(nt);
    size_t chunk = (n + nt - 1) / nt;
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = static_cast<size_t>(t) * chunk;
        size_t e = std::min(n, s + chunk);
        if (s < e) parts[t] = avx2_k::scan_stats_f64(data + s, e - s);
    });
    AggResult out;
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

uint64_t filter_count_f64(const double* data, size_t n, CmpOp op, double val, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::filter_count_f64(data, n, op, val);
    std::vector<uint64_t> parts(nt, 0);
    size_t chunk = (n + nt - 1) / nt;
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = static_cast<size_t>(t) * chunk;
        size_t e = std::min(n, s + chunk);
        if (s < e) parts[t] = avx2_k::filter_count_f64(data + s, e - s, op, val);
    });
    uint64_t total = 0;
    for (uint64_t c : parts) total += c;
    return total;
}

uint64_t filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::filter_sym_u8_count(codes, n, target);
    std::vector<uint64_t> parts(nt, 0);
    size_t chunk = (n + nt - 1) / nt;
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = static_cast<size_t>(t) * chunk;
        size_t e = std::min(n, s + chunk);
        if (s < e) parts[t] = avx2_k::filter_sym_u8_count(codes + s, e - s, target);
    });
    uint64_t total = 0;
    for (uint64_t c : parts) total += c;
    return total;
}

VwapResult vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::vwap_col_f64_i64(price, vol_col, start, n);
    std::vector<VwapResult> parts(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = start + static_cast<size_t>(t) * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s < e) parts[t] = avx2_k::vwap_col_f64_i64(price, vol_col, s, e - s);
    });
    VwapResult out;
    for (const auto& p : parts) {
        out.pv_sum += p.pv_sum;
        out.vol_sum += p.vol_sum;
        out.count += p.count;
    }
    return out;
}

FullAggResult full_agg_col_f64_i64(const double* price, const Column* vol_col, size_t start, size_t n, double ref, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::full_agg_col_f64_i64(price, vol_col, start, n, ref);
    std::vector<FullAggResult> parts(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = start + static_cast<size_t>(t) * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s < e) parts[t] = avx2_k::full_agg_col_f64_i64(price, vol_col, s, e - s, ref);
    });
    FullAggResult out;
    out.ref = ref;
    for (const auto& p : parts) {
        if (p.count == 0) continue;
        if (out.count == 0) out = p;
        else {
            out.sum += p.sum; out.sum_d += p.sum_d; out.sum_d2 += p.sum_d2;
            out.pv_sum += p.pv_sum; out.vol_sum += p.vol_sum;
            if (p.min_v < out.min_v) out.min_v = p.min_v;
            if (p.max_v > out.max_v) out.max_v = p.max_v;
            out.count += p.count;
        }
    }
    return out;
}

VwapResult filtered_vwap_sym_u8_col(const double* price, const uint8_t* sym_u8, const Column& vol_col,
                                    size_t start, size_t n, uint8_t target, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::filtered_vwap_sym_u8_col(price, sym_u8, vol_col, start, n, target);
    std::vector<VwapResult> parts(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = start + static_cast<size_t>(t) * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s < e) parts[t] = avx2_k::filtered_vwap_sym_u8_col(price, sym_u8, vol_col, s, e - s, target);
    });
    VwapResult out;
    for (const auto& p : parts) {
        out.pv_sum += p.pv_sum; out.vol_sum += p.vol_sum; out.count += p.count;
    }
    return out;
}

RollingDigest rolling_vwap_col(const double* price, const Column& vol_col, size_t start, size_t n,
                               size_t window, double* out_opt, int threads) {
    if (n == 0 || window == 0) return {};
    if (window > n) window = n;
    int nt = pick_threads(n, threads, 65536);
    if (nt <= 1 || window > kBlockSize) {
        return avx2_k::rolling_vwap_col_f64_i64(price, vol_col, start, n, window, out_opt);
    }
    std::vector<RollingDigest> parts(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t rel_s = static_cast<size_t>(t) * chunk;
        size_t rel_e = std::min(n, rel_s + chunk);
        if (rel_s >= rel_e) return;
        size_t calc_s = start + rel_s;
        size_t warm_s = (rel_s >= (window - 1)) ? (calc_s - (window - 1)) : start;
        parts[t] = avx2_k::rolling_vwap_seeded(price, vol_col, warm_s, calc_s, rel_e - rel_s, window,
                                               out_opt ? (out_opt + rel_s) : nullptr);
    });
    RollingDigest out;
    for (const auto& p : parts) {
        if (p.count == 0) continue;
        if (out.count == 0) out = p;
        else {
            out.sum += p.sum;
            out.count += p.count;
            if (p.min_v < out.min_v) out.min_v = p.min_v;
            if (p.max_v > out.max_v) out.max_v = p.max_v;
            out.last = p.last;
        }
    }
    return out;
}

EmaDigest ema_f64(const double* price, size_t n, double alpha, double* out_opt, int threads) {
    if (n == 0) return {};
    int nt = pick_threads(n, threads, 65536);
    if (nt <= 1 || alpha >= 1.0) return avx2_k::ema_f64(price, n, alpha, out_opt);

    double log_b = std::log(1.0 - alpha);
    size_t warmup = (log_b < -1e-12) ? static_cast<size_t>(std::ceil(-38.0 / log_b)) : (n + 1);
    size_t chunk = (n + nt - 1) / nt;
    std::vector<EmaDigest> parts(nt);

    if (warmup <= 4096 && warmup < chunk) {
        ThreadPool::instance().parallel_run(nt, [&](int t, int) {
            size_t s = static_cast<size_t>(t) * chunk;
            size_t e = std::min(n, s + chunk);
            if (s >= e) return;
            if (t == 0) {
                parts[0] = avx2_k::ema_f64(price, e, alpha, out_opt);
            } else {
                size_t ws = s - warmup;
                EmaDigest wd = avx2_k::ema_f64_seeded(price + ws, warmup, alpha, price[ws], nullptr);
                parts[t] = avx2_k::ema_f64_seeded(price + s, e - s, alpha, wd.last, out_opt ? (out_opt + s) : nullptr);
            }
        });
    } else {
        std::vector<EmaAffineSummary> aff(nt);
        ThreadPool::instance().parallel_run(nt, [&](int t, int) {
            size_t s = static_cast<size_t>(t) * chunk;
            size_t e = std::min(n, s + chunk);
            if (s < e) aff[t] = avx2_k::ema_affine_summary(price + s, e - s, alpha);
        });
        std::vector<double> y_seed(nt, 0.0);
        EmaDigest d0 = avx2_k::ema_f64(price, std::min(n, chunk), alpha, out_opt);
        parts[0] = d0;
        double y_cur = d0.last;
        for (int t = 1; t < nt; ++t) {
            size_t s = static_cast<size_t>(t) * chunk;
            if (s >= n) break;
            y_seed[t] = y_cur;
            y_cur = aff[t].mul * y_cur + aff[t].add;
        }
        ThreadPool::instance().parallel_run(nt, [&](int t, int) {
            if (t == 0) return;
            size_t s = static_cast<size_t>(t) * chunk;
            size_t e = std::min(n, s + chunk);
            if (s < e) parts[t] = avx2_k::ema_f64_seeded(price + s, e - s, alpha, y_seed[t], out_opt ? (out_opt + s) : nullptr);
        });
    }

    EmaDigest out;
    for (const auto& p : parts) {
        if (p.count == 0) continue;
        if (out.count == 0) out = p;
        else {
            out.sum += p.sum;
            out.count += p.count;
            if (p.min_v < out.min_v) out.min_v = p.min_v;
            if (p.max_v > out.max_v) out.max_v = p.max_v;
            out.last = p.last;
        }
    }
    return out;
}

IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::scan_stats_i64_col(col, start, n);
    std::vector<IntAggResult> parts(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = start + static_cast<size_t>(t) * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s < e) parts[t] = avx2_k::scan_stats_i64_col(col, s, e - s);
    });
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
    const BlockMeta* metas = col.block_meta();
    const ZoneMapEntry* zones = col.zone_maps();
    uint64_t fast_cnt = 0;
    uint64_t dirty_blocks = 0;
    for (uint64_t b = 0; b < nb; ++b) {
        int64_t bmin = zones[b].min_val.i64, bmax = zones[b].max_val.i64;
        if (is_between) {
            if (bmax < val || bmin > hi_val) continue;
            if (bmin >= val && bmax <= hi_val) { fast_cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Gt) {
            if (bmax <= val) continue;
            if (bmin >  val) { fast_cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Ge) {
            if (bmax <  val) continue;
            if (bmin >= val) { fast_cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Lt) {
            if (bmin >= val) continue;
            if (bmax <  val) { fast_cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Le) {
            if (bmin >  val) continue;
            if (bmax <= val) { fast_cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Eq) {
            if (val < bmin || val > bmax) continue;
            if (bmin == val && bmax == val) { fast_cnt += metas[b].count; continue; }
        }
        ++dirty_blocks;
    }
    if (dirty_blocks < 64) {
        alignas(32) int64_t buf[kBlockSize];
        for (uint64_t b = 0; b < nb; ++b) {
            int64_t bmin = zones[b].min_val.i64, bmax = zones[b].max_val.i64;
            bool skip = false, all = false;
            if (is_between) { skip = (bmax < val || bmin > hi_val); all = (bmin >= val && bmax <= hi_val); }
            else if (op == CmpOp::Gt) { skip = (bmax <= val); all = (bmin > val); }
            else if (op == CmpOp::Ge) { skip = (bmax < val); all = (bmin >= val); }
            else if (op == CmpOp::Lt) { skip = (bmin >= val); all = (bmax < val); }
            else if (op == CmpOp::Le) { skip = (bmin > val); all = (bmax <= val); }
            else if (op == CmpOp::Eq) { skip = (val < bmin || val > bmax); all = (bmin == val && bmax == val); }
            if (skip || all) continue;
            decode_block_i64(col.encoding(), col.block_payload(b), metas[b], buf, Backend::Avx2);
            uint16_t cnt = metas[b].count;
            if (is_between) { for (uint16_t i = 0; i < cnt; ++i) if (buf[i] >= val && buf[i] <= hi_val) ++fast_cnt; }
            else {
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
                    if (ok) ++fast_cnt;
                }
            }
        }
        return fast_cnt;
    }

    int nt = pick_threads(static_cast<size_t>(n), threads);
    std::vector<uint64_t> parts(nt, 0);
    uint64_t bchunk = (nb + nt - 1) / nt;
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        uint64_t bs = static_cast<uint64_t>(t) * bchunk;
        uint64_t be = std::min(nb, bs + bchunk);
        if (bs >= be) return;
        alignas(32) int64_t buf[kBlockSize];
        uint64_t local = 0;
        for (uint64_t b = bs; b < be; ++b) {
            int64_t bmin = zones[b].min_val.i64, bmax = zones[b].max_val.i64;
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
            if (is_between) { for (uint16_t i = 0; i < cnt; ++i) if (buf[i] >= val && buf[i] <= hi_val) ++local; }
            else {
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
    uint64_t total = 0;
    for (uint64_t c : parts) total += c;
    return total;
}

VwapResult vwap_scaled_cols(const Column& price_col, const Column& vol_col, double scale, size_t start, size_t n, int threads) {
    int nt = pick_threads(n, threads);
    if (nt <= 1) return avx2_k::vwap_scaled_cols(price_col, vol_col, scale, start, n);
    std::vector<VwapResult> parts(nt);
    size_t chunk = ((n + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = start + static_cast<size_t>(t) * chunk;
        size_t e = std::min(start + n, s + chunk);
        if (s < e) parts[t] = avx2_k::vwap_scaled_cols(price_col, vol_col, scale, s, e - s);
    });
    VwapResult out;
    for (const auto& p : parts) {
        out.pv_sum += p.pv_sum; out.vol_sum += p.vol_sum; out.count += p.count;
    }
    return out;
}

AggResult scan_stats_scaled_col(const Column& price_col, double scale, size_t start, size_t n, int threads) {
    IntAggResult ir = scan_stats_i64_col(price_col, start, n, threads);
    return {ir.sum * scale, static_cast<double>(ir.min_v) * scale, static_cast<double>(ir.max_v) * scale, ir.count};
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
        case Backend::Avx2:
        case Backend::MtAvx2:  return avx2_k::vwap_f64_i64(price, vol, n);
        case Backend::Avx512:  return avx512_k::vwap_f64_i64(price, vol, n);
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

FullAggResult k_full_agg_col(const double* price, const Column* vol_col, size_t start, size_t n, Backend b) {
    if (n == 0) return {};
    b = resolve_backend(b);
    double ref = price[start];
    if (b == Backend::Scalar) {
        if (!vol_col) return scalar_k::full_agg_f64_i64(price + start, nullptr, n, ref, false);
        FullAggResult acc; acc.ref = ref;
        alignas(32) int64_t vbuf[kBlockSize];
        size_t end = start + n, pos = start;
        while (pos < end) {
            size_t take = std::min<size_t>(kBlockSize, end - pos);
            k_decode_i64_range(*vol_col, pos, take, vbuf, Backend::Scalar);
            FullAggResult p = scalar_k::full_agg_f64_i64(price + pos, vbuf, take, ref, true);
            if (acc.count == 0) acc = p;
            else {
                acc.sum += p.sum; acc.sum_d += p.sum_d; acc.sum_d2 += p.sum_d2;
                acc.pv_sum += p.pv_sum; acc.vol_sum += p.vol_sum;
                if (p.min_v < acc.min_v) acc.min_v = p.min_v;
                if (p.max_v > acc.max_v) acc.max_v = p.max_v;
                acc.count += p.count;
            }
            pos += take;
        }
        return acc;
    }
    if (b == Backend::MtAvx2) return mt_k::full_agg_col_f64_i64(price, vol_col, start, n, ref);
    return avx2_k::full_agg_col_f64_i64(price, vol_col, start, n, ref);
}

VwapResult k_filtered_vwap_sym_u8(const double* price, const uint8_t* sym_u8, const Column& vol_col,
                                  size_t start, size_t n, uint8_t target, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar) return scalar_k::filtered_vwap_sym_u8_col(price, sym_u8, vol_col, start, n, target);
    if (b == Backend::MtAvx2) return mt_k::filtered_vwap_sym_u8_col(price, sym_u8, vol_col, start, n, target);
    return avx2_k::filtered_vwap_sym_u8_col(price, sym_u8, vol_col, start, n, target);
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
    if (b == Backend::MtAvx2) return mt_k::rolling_vwap_col(price, vol_col, start, n, window, out_opt);
    return avx2_k::rolling_vwap_col_f64_i64(price, vol_col, start, n, window, out_opt);
}

RollingDigest k_rolling_vwap_time_ns(const Table& trades, int64_t window_ns, size_t start_row, size_t end_row, int32_t sym_filter, Backend b) {
    b = resolve_backend(b);
    RollingDigest d;
    if (window_ns <= 0 || start_row >= end_row) return d;

    const Column& ts_col = trades.column("ts");
    const Column& vol_col = trades.column("volume");
    const double* price = trades.column("price").as_double();
    const Column* sym_col = (sym_filter >= 0 && trades.has_column("sym")) ? &trades.column("sym") : nullptr;

    std::vector<int64_t> q_ts;
    std::vector<double>  q_pv;
    std::vector<double>  q_v;
    size_t head = 0;
    const size_t compact_thresh = 65536;

    double pv_win = 0.0, v_win = 0.0;
    size_t since_reset = 0;
    alignas(32) int64_t ts_buf[kBlockSize];
    alignas(32) int64_t vol_buf[kBlockSize];

    size_t pos = start_row;
    while (pos < end_row) {
        size_t take = std::min<size_t>(kBlockSize, end_row - pos);
        k_decode_i64_range(ts_col, pos, take, ts_buf, b == Backend::MtAvx2 ? Backend::Avx2 : b);
        k_decode_i64_range(vol_col, pos, take, vol_buf, b == Backend::MtAvx2 ? Backend::Avx2 : b);
        for (size_t k = 0; k < take; ++k) {
            size_t row = pos + k;
            if (sym_col && static_cast<int32_t>(sym_col->get_sym_code_at(row)) != sym_filter) continue;
            int64_t t = ts_buf[k];
            double v = static_cast<double>(vol_buf[k]);
            double pv = price[row] * v;
            q_ts.push_back(t);
            q_pv.push_back(pv);
            q_v.push_back(v);
            pv_win += pv;
            v_win += v;
            while (head < q_ts.size() && (t - q_ts[head]) > window_ns) {
                pv_win -= q_pv[head];
                v_win -= q_v[head];
                ++head;
            }
            if (++since_reset >= 8192) {
                since_reset = 0;
                double rp = 0.0, rv = 0.0;
                for (size_t j = head; j < q_ts.size(); ++j) { rp += q_pv[j]; rv += q_v[j]; }
                pv_win = rp; v_win = rv;
            }
            if (head >= compact_thresh) {
                q_ts.erase(q_ts.begin(), q_ts.begin() + static_cast<ptrdiff_t>(head));
                q_pv.erase(q_pv.begin(), q_pv.begin() + static_cast<ptrdiff_t>(head));
                q_v.erase(q_v.begin(), q_v.begin() + static_cast<ptrdiff_t>(head));
                head = 0;
            }
            double vw = v_win > 0.0 ? (pv_win / v_win) : 0.0;
            if (d.count == 0) { d.min_v = d.max_v = vw; }
            else { if (vw < d.min_v) d.min_v = vw; if (vw > d.max_v) d.max_v = vw; }
            d.sum += vw;
            d.last = vw;
            ++d.count;
        }
        pos += take;
    }
    return d;
}

TwapResult k_twap(const Table& trades, size_t start_row, size_t end_row, Backend b) {
    TwapResult out;
    if (end_row <= start_row + 1) return out;
    b = resolve_backend(b);
    const Column& ts_col = trades.column("ts");
    const double* price = trades.column("price").as_double();

    auto worker = [&](size_t s, size_t e) -> TwapResult {
        TwapResult local;
        alignas(32) int64_t ts_buf[kBlockSize];
        double wsum = 0.0, tdt = 0.0;
        int64_t prev_t = 0;
        double prev_p = 0.0;
        bool has_prev = false;
        size_t pos = s;
        while (pos < e) {
            size_t take = std::min<size_t>(kBlockSize, e - pos);
            k_decode_i64_range(ts_col, pos, take, ts_buf, b == Backend::MtAvx2 ? Backend::Avx2 : b);
            for (size_t k = 0; k < take; ++k) {
                int64_t t = ts_buf[k];
                double p = price[pos + k];
                if (has_prev) {
                    double dt = static_cast<double>(t - prev_t);
                    if (dt > 0.0) { wsum += prev_p * dt; tdt += dt; }
                }
                prev_t = t; prev_p = p; has_prev = true;
            }
            pos += take;
        }
        local.weighted_sum = wsum;
        local.total_dt = tdt;
        local.count = e - s;
        return local;
    };

    size_t n = end_row - start_row;
    if (b != Backend::MtAvx2 || n < 131072) return worker(start_row, end_row);

    int nt = mt_k::pick_threads(n, 0, 65536);
    std::vector<TwapResult> parts(nt);
    size_t chunk = (n + nt - 1) / nt;
    ThreadPool::instance().parallel_run(nt, [&](int t, int) {
        size_t s = start_row + static_cast<size_t>(t) * chunk;
        size_t e = std::min(end_row, s + chunk + 1);
        if (s + 1 < e) parts[t] = worker(s, e);
    });
    for (const auto& p : parts) {
        out.weighted_sum += p.weighted_sum;
        out.total_dt += p.total_dt;
    }
    out.count = n;
    return out;
}

EmaDigest k_ema_f64(const double* price, size_t n, double alpha, double* out_opt, Backend b) {
    b = resolve_backend(b);
    if (b == Backend::Scalar)  return scalar_k::ema_f64(price, n, alpha, out_opt);
    if (b == Backend::AutoVec) return autovec_k::ema_f64(price, n, alpha, out_opt);
    if (b == Backend::MtAvx2)  return mt_k::ema_f64(price, n, alpha, out_opt);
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

static std::vector<OhlcvBar> ohlcv_tape_wide_slice(const Column& ts_col, const double* price,
                                                   const Column& vol_col, int64_t bar_ns,
                                                   size_t start_row, size_t end_row, Backend b) {
    std::vector<OhlcvBar> bars;
    if (start_row >= end_row) return bars;
    const bool raw_ts = (ts_col.encoding() == Encoding::Raw);
    const int64_t* raw_ts_p = raw_ts ? ts_col.as_i64() : nullptr;
    alignas(32) int64_t ts_buf[kBlockSize];

    size_t seg_start = start_row;
    bool started = false;
    int64_t cur_bar_ts = -1, next_bar_end = 0;
    size_t pos = start_row;
    Backend inner_b = (b == Backend::MtAvx2) ? Backend::Avx2 : b;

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
            if (started && ts_col.zone_maps()[blk].max_val.i64 < next_bar_end) {
                pos += take;
                continue;
            }
            decode_block_i64(ts_col.encoding(), ts_col.block_payload(blk), meta, ts_buf, inner_b);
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
                size_t len = row - seg_start;
                FullAggResult fa = k_full_agg_col(price, &vol_col, seg_start, len, inner_b);
                bars.push_back({cur_bar_ts, 0, static_cast<uint32_t>(len),
                                price[seg_start], fa.max_v, fa.min_v, price[row - 1],
                                fa.vol_sum, fa.pv_sum});
                cur_bar_ts = (t / bar_ns) * bar_ns;
                next_bar_end = cur_bar_ts + bar_ns;
                seg_start = row;
            }
        }
        pos += take;
    }
    if (started && seg_start < end_row) {
        size_t len = end_row - seg_start;
        FullAggResult fa = k_full_agg_col(price, &vol_col, seg_start, len, inner_b);
        bars.push_back({cur_bar_ts, 0, static_cast<uint32_t>(len),
                        price[seg_start], fa.max_v, fa.min_v, price[end_row - 1],
                        fa.vol_sum, fa.pv_sum});
    }
    return bars;
}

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

    if (!by_sym && sym_filter < 0) {
        size_t n = end_row - start_row;
        if (b == Backend::MtAvx2 && n >= 262144 && ts_col.is_sorted()) {
            int64_t t_first = ts_col.get_i64_at(start_row, Backend::Avx2);
            int64_t t_last  = ts_col.get_i64_at(end_row - 1, Backend::Avx2);
            int64_t b0 = (t_first / bar_ns) * bar_ns;
            int64_t b_end = (t_last / bar_ns) * bar_ns + bar_ns;
            int64_t n_bar_slots = (b_end - b0) / bar_ns;
            int nt = mt_k::pick_threads(n, 0, 65536);
            if (nt > 1 && n_bar_slots >= nt * 2) {
                std::vector<size_t> cuts(nt + 1, start_row);
                cuts[nt] = end_row;
                for (int t = 1; t < nt; ++t) {
                    int64_t target_bar = b0 + (n_bar_slots * t / nt) * bar_ns;
                    size_t row = static_cast<size_t>(ts_col.lower_bound_i64(target_bar, Backend::Avx2));
                    cuts[t] = std::max(cuts[t - 1], std::min(end_row, row));
                }
                std::vector<std::vector<OhlcvBar>> parts(nt);
                ThreadPool::instance().parallel_run(nt, [&](int t, int) {
                    if (cuts[t] < cuts[t + 1]) {
                        parts[t] = ohlcv_tape_wide_slice(ts_col, price, vol_col, bar_ns, cuts[t], cuts[t + 1], Backend::Avx2);
                    }
                });
                size_t total = 0;
                for (const auto& p : parts) total += p.size();
                bars.reserve(total);
                for (auto& p : parts) bars.insert(bars.end(), p.begin(), p.end());
                return bars;
            }
        }
        return ohlcv_tape_wide_slice(ts_col, price, vol_col, bar_ns, start_row, end_row, b);
    }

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
    uint64_t cur_ts_blk = ~0ULL, cur_vol_blk = ~0ULL;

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
    int64_t cur_bar_ts = -1, next_bar_end = 0;
    size_t pos = start_row;
    Backend inner_b = (b == Backend::MtAvx2) ? Backend::Avx2 : b;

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
                decode_block_i64(ts_col.encoding(), ts_col.block_payload(blk), ts_col.block_meta()[blk], ts_buf, inner_b);
                cur_ts_blk = blk;
            }
            tp = ts_buf + off;
            take = std::min<size_t>(ts_col.block_meta()[blk].count - off, end_row - pos);
        }
        if (raw_vol) vp = raw_vol_p + pos;
        else {
            if (cur_vol_blk != blk) {
                decode_block_i64(vol_col.encoding(), vol_col.block_payload(blk), vol_col.block_meta()[blk], vol_buf, inner_b);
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

template <bool IdentityDict, bool HasSym1B>
static AjSummary aj_worker(const Table& trades, const Table& quotes,
                           const std::vector<int32_t>& q_to_t,
                           size_t t_start, size_t t_end_row,
                           int32_t trade_sym_filter, int64_t tolerance_ns,
                           size_t max_rows_out, std::vector<AjRow>* rows_out,
                           Backend b, bool warm_quotes) {
    AjSummary summary;
    const size_t n_q = quotes.row_count();
    if (t_start >= t_end_row) return summary;

    const Column& t_ts_col  = trades.column("ts");
    const Column& t_sym_col = trades.column("sym");
    const double* t_price   = trades.column("price").as_double();

    const Column& q_ts_col  = quotes.column("ts");
    const Column& q_sym_col = quotes.column("sym");
    const double* q_bid     = quotes.column("bid").as_double();
    const double* q_ask     = quotes.column("ask").as_double();

    const uint32_t n_t_syms = t_sym_col.dict().size();
    std::vector<double> last_bid(n_t_syms, 0.0);
    std::vector<double> last_ask(n_t_syms, 0.0);
    std::vector<int64_t> last_qts(n_t_syms, 0);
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
        if constexpr (HasSym1B) return t_s8[i];
        return t_cw == 1 ? t_s8[i] : (t_cw == 2 ? t_s16[i] : t_s32[i]);
    };
    auto get_qsym = [&](size_t i) -> uint32_t {
        if constexpr (HasSym1B) return q_s8[i];
        return q_cw == 1 ? q_s8[i] : (q_cw == 2 ? q_s16[i] : q_s32[i]);
    };

    const bool t_raw = (t_ts_col.encoding() == Encoding::Raw);
    const bool q_raw = (q_ts_col.encoding() == Encoding::Raw);
    const int64_t* t_raw_p = t_raw ? t_ts_col.as_i64() : nullptr;
    const int64_t* q_raw_p = q_raw ? q_ts_col.as_i64() : nullptr;
    alignas(32) int64_t t_buf[kBlockSize];
    alignas(32) int64_t q_buf[kBlockSize];

    size_t q_pos = 0;
    Backend inner_b = (b == Backend::MtAvx2) ? Backend::Avx2 : b;

    if (warm_quotes && n_q > 0 && t_start > 0) {
        int64_t first_tt = t_ts_col.get_i64_at(t_start, inner_b);
        q_pos = static_cast<size_t>(q_ts_col.upper_bound_i64(first_tt, inner_b));
        uint32_t remaining = (trade_sym_filter >= 0) ? 1u : n_t_syms;
        size_t back = q_pos;
        alignas(32) int64_t wb_buf[kBlockSize];
        while (back > 0 && remaining > 0) {
            size_t blk_start = ((back - 1) >> kBlockShift) << kBlockShift;
            size_t cnt = back - blk_start;
            const int64_t* wp = nullptr;
            if (q_raw) wp = q_raw_p + blk_start;
            else {
                decode_block_i64(q_ts_col.encoding(), q_ts_col.block_payload(blk_start >> kBlockShift),
                                 q_ts_col.block_meta()[blk_start >> kBlockShift], wb_buf, inner_b);
                wp = wb_buf;
            }
            for (size_t k = cnt; k-- > 0; ) {
                size_t qi = blk_start + k;
                if (tolerance_ns >= 0 && (first_tt - wp[k]) > tolerance_ns) {
                    remaining = 0;
                    break;
                }
                uint32_t qs = get_qsym(qi);
                int32_t m = IdentityDict ? static_cast<int32_t>(qs) : q_to_t[qs];
                if (m >= 0 && !has_q[m] && (trade_sym_filter < 0 || m == trade_sym_filter)) {
                    last_bid[m] = q_bid[qi];
                    last_ask[m] = q_ask[qi];
                    last_qts[m] = wp[k];
                    has_q[m] = 1;
                    if (--remaining == 0) break;
                }
            }
            back = blk_start;
        }
    }

    size_t t_pos = t_start;
    size_t t_blk_start = 0, t_end = 0;
    size_t q_blk_start = 0, q_end = 0;
    const int64_t* t_src = t_raw ? t_raw_p : t_buf;
    const int64_t* q_src = q_raw ? q_raw_p : q_buf;

    auto refill_t = [&]() {
        if (t_raw) { t_blk_start = t_pos; t_end = std::min<size_t>(t_pos + kBlockSize, t_end_row); return; }
        uint64_t blk = t_pos >> kBlockShift;
        t_blk_start = blk << kBlockShift;
        const BlockMeta& meta = t_ts_col.block_meta()[blk];
        decode_block_i64(t_ts_col.encoding(), t_ts_col.block_payload(blk), meta, t_buf, inner_b);
        t_end = std::min<size_t>(t_blk_start + meta.count, t_end_row);
    };
    auto refill_q = [&]() {
        if (q_raw) { q_blk_start = q_pos; q_end = std::min<size_t>(q_pos + kBlockSize, n_q); return; }
        uint64_t blk = q_pos >> kBlockShift;
        q_blk_start = blk << kBlockShift;
        const BlockMeta& meta = q_ts_col.block_meta()[blk];
        decode_block_i64(q_ts_col.encoding(), q_ts_col.block_payload(blk), meta, q_buf, inner_b);
        q_end = q_blk_start + meta.count;
    };

    if (q_pos < n_q) refill_q();
    int64_t cur_q_ts = (q_pos < n_q) ? q_src[q_pos - q_blk_start] : 0;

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
        if (max_rows_out > 0) rows_out->reserve(std::min<size_t>(max_rows_out, t_end_row - t_start));
    }

    const bool has_tol = (tolerance_ns >= 0);

    while (t_pos < t_end_row) {
        if (t_pos >= t_end) refill_t();
        while (t_pos < t_end) {
            uint32_t ts_sym = get_tsym(t_pos);
            if (trade_sym_filter >= 0 && static_cast<int32_t>(ts_sym) != trade_sym_filter) {
                ++t_pos;
                continue;
            }
            int64_t tt = t_src[t_pos - t_blk_start];

            while (q_pos < n_q && cur_q_ts <= tt) {
                uint32_t qs = get_qsym(q_pos);
                int32_t mapped = IdentityDict ? static_cast<int32_t>(qs) : q_to_t[qs];
                if (mapped >= 0 && (trade_sym_filter < 0 || mapped == trade_sym_filter)) {
                    last_bid[mapped] = q_bid[q_pos];
                    last_ask[mapped] = q_ask[q_pos];
                    last_qts[mapped] = cur_q_ts;
                    has_q[mapped] = 1;
                }
                ++q_pos;
                if (q_pos < n_q) {
                    if (q_pos >= q_end) refill_q();
                    cur_q_ts = q_src[q_pos - q_blk_start];
                }
            }

            if (t_pos + 16 < t_end) __builtin_prefetch(t_price + t_pos + 16, 0, 1);

            double p = t_price[t_pos];
            uint8_t ok = has_q[ts_sym];
            if (ok && has_tol && (tt - last_qts[ts_sym]) > tolerance_ns) ok = 0;
            double bd = ok ? last_bid[ts_sym] : 0.0;
            double ak = ok ? last_ask[ts_sym] : 0.0;

            bp[bn] = p; bb[bn] = bd; ba[bn] = ak; bok[bn] = ok;
            if (++bn == kBatch) flush_batch();

            if (rows_out && rows_out->size() < max_rows_out) {
                rows_out->push_back({tt, ts_sym, p, bd, ak, ok});
            }
            ++t_pos;
        }
    }
    flush_batch();
    return summary;
}

AjSummary k_asof_join(const Table& trades, const Table& quotes,
                      int32_t trade_sym_filter,
                      size_t max_rows_out, std::vector<AjRow>* rows_out,
                      Backend b, int64_t tolerance_ns) {
    b = resolve_backend(b);
    const size_t n_t = trades.row_count();
    if (n_t == 0) return {};

    const Column& t_sym_col = trades.column("sym");
    const Column& q_sym_col = quotes.column("sym");
    const uint32_t n_q_syms = q_sym_col.dict().size();
    const uint32_t n_t_syms = t_sym_col.dict().size();

    std::vector<int32_t> q_to_t(n_q_syms, -1);
    bool identity = (n_q_syms == n_t_syms);
    for (uint32_t qs = 0; qs < n_q_syms; ++qs) {
        int32_t ts_id = t_sym_col.dict().find_or_neg(q_sym_col.dict().get(qs));
        q_to_t[qs] = ts_id;
        if (ts_id != static_cast<int32_t>(qs)) identity = false;
    }
    bool sym1b = (t_sym_col.code_width() == 1 && q_sym_col.code_width() == 1);

    auto run_slice = [&](size_t s, size_t e, size_t max_r, std::vector<AjRow>* out, bool warm) -> AjSummary {
        if (identity && sym1b) return aj_worker<true, true>(trades, quotes, q_to_t, s, e, trade_sym_filter, tolerance_ns, max_r, out, b, warm);
        if (identity)          return aj_worker<true, false>(trades, quotes, q_to_t, s, e, trade_sym_filter, tolerance_ns, max_r, out, b, warm);
        if (sym1b)             return aj_worker<false, true>(trades, quotes, q_to_t, s, e, trade_sym_filter, tolerance_ns, max_r, out, b, warm);
        return                        aj_worker<false, false>(trades, quotes, q_to_t, s, e, trade_sym_filter, tolerance_ns, max_r, out, b, warm);
    };

    if (b == Backend::MtAvx2 && rows_out == nullptr && n_t >= 262144 && trades.column("ts").is_sorted()) {
        int nt = mt_k::pick_threads(n_t, 0, 131072);
        std::vector<AjSummary> parts(nt);
        size_t chunk = ((n_t + nt - 1) / nt + kBlockMask) & ~size_t(kBlockMask);
        ThreadPool::instance().parallel_run(nt, [&](int t, int) {
            size_t s = static_cast<size_t>(t) * chunk;
            size_t e = std::min(n_t, s + chunk);
            if (s < e) parts[t] = run_slice(s, e, 0, nullptr, t > 0);
        });
        AjSummary total;
        for (const auto& p : parts) {
            total.matched += p.matched;
            total.unmatched += p.unmatched;
            total.mid_sum += p.mid_sum;
            total.spread_sum += p.spread_sum;
            total.eff_half_sum += p.eff_half_sum;
        }
        return total;
    }

    return run_slice(0, n_t, max_rows_out, rows_out, false);
}

} // namespace mkdb
