#include "mkdb/kernels.hpp"
#include "mkdb/codec.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

// Compiled with: -O3 -fno-tree-vectorize -fno-tree-slp-vectorize
// Strict scalar C++ baseline so compiler auto-vectorization cannot mask SIMD speedups.

namespace mkdb::scalar_k {

static inline bool cmp_f64(double a, CmpOp op, double b) {
    switch (op) {
        case CmpOp::Eq: return a == b;
        case CmpOp::Ne: return a != b;
        case CmpOp::Lt: return a <  b;
        case CmpOp::Le: return a <= b;
        case CmpOp::Gt: return a >  b;
        case CmpOp::Ge: return a >= b;
    }
    return false;
}

static inline bool cmp_i64(int64_t a, CmpOp op, int64_t b) {
    switch (op) {
        case CmpOp::Eq: return a == b;
        case CmpOp::Ne: return a != b;
        case CmpOp::Lt: return a <  b;
        case CmpOp::Le: return a <= b;
        case CmpOp::Gt: return a >  b;
        case CmpOp::Ge: return a >= b;
    }
    return false;
}

AggResult scan_stats_f64(const double* data, size_t n) {
    AggResult r;
    if (n == 0) return r;
    double sum = 0.0;
    double mn = data[0];
    double mx = data[0];
    for (size_t i = 0; i < n; ++i) {
        double v = data[i];
        sum += v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    r.sum = sum;
    r.min_v = mn;
    r.max_v = mx;
    r.count = n;
    return r;
}

double scan_sum_f64(const double* data, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += data[i];
    return sum;
}

uint64_t filter_count_f64(const double* data, size_t n, CmpOp op, double val) {
    uint64_t cnt = 0;
    switch (op) {
        case CmpOp::Gt: for (size_t i = 0; i < n; ++i) if (data[i] >  val) ++cnt; break;
        case CmpOp::Ge: for (size_t i = 0; i < n; ++i) if (data[i] >= val) ++cnt; break;
        case CmpOp::Lt: for (size_t i = 0; i < n; ++i) if (data[i] <  val) ++cnt; break;
        case CmpOp::Le: for (size_t i = 0; i < n; ++i) if (data[i] <= val) ++cnt; break;
        case CmpOp::Eq: for (size_t i = 0; i < n; ++i) if (data[i] == val) ++cnt; break;
        case CmpOp::Ne: for (size_t i = 0; i < n; ++i) if (data[i] != val) ++cnt; break;
    }
    return cnt;
}

uint64_t filter_mask_f64(const double* data, size_t n, CmpOp op, double val, uint64_t* mask_out) {
    uint64_t cnt = 0;
    size_t n_words = (n + 63) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        size_t base = w << 6;
        size_t lim = (base + 64 <= n) ? 64 : (n - base);
        uint64_t word = 0;
        for (size_t b = 0; b < lim; ++b) {
            if (cmp_f64(data[base + b], op, val)) {
                word |= (1ULL << b);
                ++cnt;
            }
        }
        mask_out[w] = word;
    }
    return cnt;
}

uint64_t filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target) {
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (codes[i] == target) ++cnt;
    }
    return cnt;
}

uint64_t filter_sym_u8_mask(const uint8_t* codes, size_t n, uint8_t target, uint64_t* mask_out) {
    uint64_t cnt = 0;
    size_t n_words = (n + 63) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        size_t base = w << 6;
        size_t lim = (base + 64 <= n) ? 64 : (n - base);
        uint64_t word = 0;
        for (size_t b = 0; b < lim; ++b) {
            if (codes[base + b] == target) {
                word |= (1ULL << b);
                ++cnt;
            }
        }
        mask_out[w] = word;
    }
    return cnt;
}

uint64_t filter_sym_u16_count(const uint16_t* codes, size_t n, uint16_t target) {
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (codes[i] == target) ++cnt;
    }
    return cnt;
}

uint64_t filter_sym_u16_mask(const uint16_t* codes, size_t n, uint16_t target, uint64_t* mask_out) {
    uint64_t cnt = 0;
    size_t n_words = (n + 63) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        size_t base = w << 6;
        size_t lim = (base + 64 <= n) ? 64 : (n - base);
        uint64_t word = 0;
        for (size_t b = 0; b < lim; ++b) {
            if (codes[base + b] == target) {
                word |= (1ULL << b);
                ++cnt;
            }
        }
        mask_out[w] = word;
    }
    return cnt;
}

size_t compress_mask_indices(const uint64_t* mask, size_t n, uint32_t* out_idx) {
    size_t out_n = 0;
    size_t n_words = (n + 63) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        uint64_t word = mask[w];
        if (word == 0) continue;
        size_t base = w << 6;
        size_t lim = (base + 64 <= n) ? 64 : (n - base);
        for (size_t b = 0; b < lim; ++b) {
            if (word & (1ULL << b)) {
                out_idx[out_n++] = static_cast<uint32_t>(base + b);
            }
        }
    }
    return out_n;
}

VwapResult vwap_f64_i64(const double* price, const int64_t* vol, size_t n) {
    double pv = 0.0, vs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(vol[i]);
        pv += price[i] * v;
        vs += v;
    }
    return {pv, vs, n};
}

VwapResult vwap_f64_i64_masked(const double* price, const int64_t* vol, const uint64_t* mask, size_t n) {
    double pv = 0.0, vs = 0.0;
    uint64_t cnt = 0;
    size_t n_words = (n + 63) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        uint64_t word = mask[w];
        if (!word) continue;
        size_t base = w << 6;
        size_t lim = (base + 64 <= n) ? 64 : (n - base);
        for (size_t b = 0; b < lim; ++b) {
            if (word & (1ULL << b)) {
                size_t idx = base + b;
                double v = static_cast<double>(vol[idx]);
                pv += price[idx] * v;
                vs += v;
                ++cnt;
            }
        }
    }
    return {pv, vs, cnt};
}

VwapResult vwap_f64_f64(const double* price, const double* vol, size_t n) {
    double pv = 0.0, vs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double v = vol[i];
        pv += price[i] * v;
        vs += v;
    }
    return {pv, vs, n};
}

VwapResult vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n) {
    if (n == 0) return {};
    if (vol_col.encoding() == Encoding::Raw) {
        return vwap_f64_i64(price + start, vol_col.as_i64() + start, n);
    }
    int64_t buf[kBlockSize];
    double pv = 0.0, vs = 0.0;
    size_t end = start + n;
    size_t pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        uint16_t bcnt = vol_col.block_meta()[b].count;
        size_t take = std::min<size_t>(bcnt - off, end - pos);
        decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), vol_col.block_meta()[b], buf, Backend::Scalar);
        VwapResult part = vwap_f64_i64(price + pos, buf + off, take);
        pv += part.pv_sum;
        vs += part.vol_sum;
        pos += take;
    }
    return {pv, vs, n};
}

IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n) {
    IntAggResult r;
    if (n == 0) return r;
    int64_t mn = std::numeric_limits<int64_t>::max();
    int64_t mx = std::numeric_limits<int64_t>::min();
    double sum = 0.0;

    if (col.encoding() == Encoding::Raw) {
        const int64_t* p = col.as_i64() + start;
        for (size_t i = 0; i < n; ++i) {
            int64_t v = p[i];
            sum += static_cast<double>(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    } else {
        int64_t buf[kBlockSize];
        size_t end = start + n;
        size_t pos = start;
        while (pos < end) {
            uint64_t b = pos >> kBlockShift;
            size_t off = pos & kBlockMask;
            uint16_t bcnt = col.block_meta()[b].count;
            size_t take = std::min<size_t>(bcnt - off, end - pos);
            decode_block_i64(col.encoding(), col.block_payload(b), col.block_meta()[b], buf, Backend::Scalar);
            for (size_t i = 0; i < take; ++i) {
                int64_t v = buf[off + i];
                sum += static_cast<double>(v);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            pos += take;
        }
    }
    r.min_v = mn;
    r.max_v = mx;
    r.sum = sum;
    r.count = n;
    return r;
}

uint64_t filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between) {
    uint64_t cnt = 0;
    const uint64_t n = col.row_count();
    if (n == 0) return 0;

    if (col.encoding() == Encoding::Raw) {
        const int64_t* p = col.as_i64();
        if (is_between) {
            for (uint64_t i = 0; i < n; ++i) if (p[i] >= val && p[i] <= hi_val) ++cnt;
        } else {
            for (uint64_t i = 0; i < n; ++i) if (cmp_i64(p[i], op, val)) ++cnt;
        }
        return cnt;
    }

    const uint64_t nb = col.block_count();
    const BlockMeta* metas = col.block_meta();
    const ZoneMapEntry* zones = col.zone_maps();
    int64_t buf[kBlockSize];

    for (uint64_t b = 0; b < nb; ++b) {
        int64_t bmin = zones[b].min_val.i64;
        int64_t bmax = zones[b].max_val.i64;
        if (is_between) {
            if (bmax < val || bmin > hi_val) continue;       // zone-map skip
            if (bmin >= val && bmax <= hi_val) { cnt += metas[b].count; continue; } // all match!
        } else if (op == CmpOp::Gt) {
            if (bmax <= val) continue;
            if (bmin >  val) { cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Ge) {
            if (bmax <  val) continue;
            if (bmin >= val) { cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Lt) {
            if (bmin >= val) continue;
            if (bmax <  val) { cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Le) {
            if (bmin >  val) continue;
            if (bmax <= val) { cnt += metas[b].count; continue; }
        } else if (op == CmpOp::Eq) {
            if (val < bmin || val > bmax) continue;
            if (bmin == val && bmax == val) { cnt += metas[b].count; continue; }
        }
        decode_block_i64(col.encoding(), col.block_payload(b), metas[b], buf, Backend::Scalar);
        uint16_t bcnt = metas[b].count;
        if (is_between) {
            for (uint16_t i = 0; i < bcnt; ++i) if (buf[i] >= val && buf[i] <= hi_val) ++cnt;
        } else {
            for (uint16_t i = 0; i < bcnt; ++i) if (cmp_i64(buf[i], op, val)) ++cnt;
        }
    }
    return cnt;
}

static inline void update_digest(RollingDigest& d, double v) {
    if (d.count == 0) { d.min_v = d.max_v = v; }
    else { if (v < d.min_v) d.min_v = v; if (v > d.max_v) d.max_v = v; }
    d.sum += v;
    d.last = v;
    ++d.count;
}

RollingDigest rolling_vwap_f64_i64(const double* price, const int64_t* vol, size_t n, size_t window, double* out_opt) {
    RollingDigest d;
    if (n == 0 || window == 0) return d;
    if (window > n) window = n;

    double pv_win = 0.0, v_win = 0.0;
    const size_t drift_reset = 4096;
    size_t since_reset = 0;

    for (size_t i = 0; i < n; ++i) {
        double vi = static_cast<double>(vol[i]);
        pv_win += price[i] * vi;
        v_win += vi;
        if (i >= window) {
            size_t o = i - window;
            double vo = static_cast<double>(vol[o]);
            pv_win -= price[o] * vo;
            v_win -= vo;
            if (++since_reset >= drift_reset) {
                since_reset = 0;
                double rp = 0.0, rv = 0.0;
                for (size_t j = i + 1 - window; j <= i; ++j) {
                    double vj = static_cast<double>(vol[j]);
                    rp += price[j] * vj;
                    rv += vj;
                }
                pv_win = rp;
                v_win = rv;
            }
        }
        double vw = (v_win > 0.0) ? (pv_win / v_win) : 0.0;
        if (out_opt) out_opt[i] = vw;
        update_digest(d, vw);
    }
    return d;
}

RollingDigest rolling_vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, size_t window, double* out_opt) {
    RollingDigest d;
    if (n == 0 || window == 0) return d;
    if (vol_col.encoding() == Encoding::Raw) {
        return rolling_vwap_f64_i64(price + start, vol_col.as_i64() + start, n, window, out_opt);
    }
    if (window > n) window = n;

    // Power-of-two ring buffer holding decoded (vol, pv) for sliding subtraction
    size_t ring_cap = 1;
    while (ring_cap < window) ring_cap <<= 1;
    size_t ring_mask = ring_cap - 1;
    std::vector<double> ring_v(ring_cap, 0.0);
    std::vector<double> ring_pv(ring_cap, 0.0);

    int64_t buf[kBlockSize];
    double pv_win = 0.0, v_win = 0.0;
    size_t produced = 0;
    size_t since_reset = 0;
    const size_t drift_reset = 4096;

    size_t end = start + n;
    size_t pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        uint16_t bcnt = vol_col.block_meta()[b].count;
        size_t take = std::min<size_t>(bcnt - off, end - pos);
        decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), vol_col.block_meta()[b], buf, Backend::Scalar);

        for (size_t k = 0; k < take; ++k) {
            double p = price[pos + k];
            double v = static_cast<double>(buf[off + k]);
            double pv = p * v;
            size_t slot = produced & ring_mask;
            if (produced >= window) {
                size_t old_slot = (produced - window) & ring_mask;
                pv_win -= ring_pv[old_slot];
                v_win -= ring_v[old_slot];
            }
            ring_v[slot] = v;
            ring_pv[slot] = pv;
            pv_win += pv;
            v_win += v;

            if (produced >= window && ++since_reset >= drift_reset) {
                since_reset = 0;
                double rp = 0.0, rv = 0.0;
                for (size_t j = 0; j < window; ++j) {
                    size_t s = (produced + 1 - window + j) & ring_mask;
                    rp += ring_pv[s];
                    rv += ring_v[s];
                }
                pv_win = rp;
                v_win = rv;
            }
            double vw = (v_win > 0.0) ? (pv_win / v_win) : 0.0;
            if (out_opt) out_opt[produced] = vw;
            update_digest(d, vw);
            ++produced;
        }
        pos += take;
    }
    return d;
}

EmaDigest ema_f64(const double* price, size_t n, double alpha, double* out_opt) {
    EmaDigest d;
    if (n == 0) return d;
    double one_minus = 1.0 - alpha;
    double y = price[0];
    double mn = y, mx = y, sum = y;
    if (out_opt) out_opt[0] = y;
    for (size_t i = 1; i < n; ++i) {
        y = alpha * price[i] + one_minus * y;
        if (out_opt) out_opt[i] = y;
        sum += y;
        if (y < mn) mn = y;
        if (y > mx) mx = y;
    }
    d.count = n;
    d.sum = sum;
    d.min_v = mn;
    d.max_v = mx;
    d.last = y;
    return d;
}

void ema_batch4_f64(const double* const x[4], size_t n, double alpha, double* out[4]) {
    if (n == 0) return;
    double b = 1.0 - alpha;
    double y[4] = {x[0][0], x[1][0], x[2][0], x[3][0]};
    for (int k = 0; k < 4; ++k) if (out[k]) out[k][0] = y[k];
    for (size_t i = 1; i < n; ++i) {
        for (int k = 0; k < 4; ++k) {
            y[k] = alpha * x[k][i] + b * y[k];
            if (out[k]) out[k][i] = y[k];
        }
    }
}

void batch_aj_accum(const double* price, const double* bid, const double* ask,
                    const uint8_t* ok, size_t n, AjSummary& acc) {
    for (size_t i = 0; i < n; ++i) {
        if (!ok[i]) {
            acc.unmatched++;
            continue;
        }
        double mid = 0.5 * (bid[i] + ask[i]);
        double spread = ask[i] - bid[i];
        double diff = price[i] - mid;
        if (diff < 0.0) diff = -diff;
        acc.matched++;
        acc.mid_sum += mid;
        acc.spread_sum += spread;
        acc.eff_half_sum += diff;
    }
}

FullAggResult full_agg_f64_i64(const double* price, const int64_t* vol, size_t n, double ref, bool with_vol) {
    FullAggResult r;
    r.ref = ref;
    if (n == 0) return r;
    double mn = price[0], mx = price[0], sum = 0.0, sd = 0.0, sd2 = 0.0, pv = 0.0, vs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = price[i];
        sum += p;
        double d = p - ref;
        sd += d;
        sd2 += d * d;
        if (p < mn) mn = p;
        if (p > mx) mx = p;
        if (with_vol && vol) {
            double v = static_cast<double>(vol[i]);
            pv += p * v;
            vs += v;
        }
    }
    r.sum_d = sd; r.sum_d2 = sd2; r.sum = sum;
    r.min_v = mn; r.max_v = mx; r.pv_sum = pv; r.vol_sum = vs;
    r.count = n;
    return r;
}

VwapResult filtered_vwap_sym_u8_col(const double* price, const uint8_t* sym_u8, const Column& vol_col,
                                    size_t start, size_t n, uint8_t target) {
    if (n == 0) return {};
    alignas(32) int64_t vbuf[kBlockSize];
    double pv = 0.0, vs = 0.0;
    uint64_t cnt = 0;
    size_t end = start + n;
    size_t pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        size_t take = (vol_col.encoding() == Encoding::Raw)
                    ? std::min<size_t>(kBlockSize - off, end - pos)
                    : std::min<size_t>(vol_col.block_meta()[b].count - off, end - pos);
        bool any = false;
        for (size_t k = 0; k < take; ++k) {
            if (sym_u8[pos + k] == target) { any = true; break; }
        }
        if (!any) { pos += take; continue; }
        const int64_t* vp = nullptr;
        if (vol_col.encoding() == Encoding::Raw) {
            vp = vol_col.as_i64() + pos;
        } else {
            decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), vol_col.block_meta()[b], vbuf, Backend::Scalar);
            vp = vbuf + off;
        }
        for (size_t k = 0; k < take; ++k) {
            if (sym_u8[pos + k] == target) {
                double dv = static_cast<double>(vp[k]);
                pv += price[pos + k] * dv;
                vs += dv;
                ++cnt;
            }
        }
        pos += take;
    }
    return {pv, vs, cnt};
}

} // namespace mkdb::scalar_k
