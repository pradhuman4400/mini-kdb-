#include "mkdb/kernels.hpp"
#include "mkdb/codec.hpp"
#include <algorithm>

// Compiled with: -O3 -march=alderlake (full GCC auto-vectorization enabled)
// Serves as an honest baseline comparing hand-crafted AVX2 intrinsics vs compiler auto-vec.

namespace mkdb::autovec_k {

AggResult scan_stats_f64(const double* data, size_t n) {
    AggResult r;
    if (n == 0) return r;
    double sum = 0.0;
    double mn = data[0];
    double mx = data[0];
    for (size_t i = 0; i < n; ++i) {
        double v = data[i];
        sum += v;
        mn = v < mn ? v : mn;
        mx = v > mx ? v : mx;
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
        case CmpOp::Gt: for (size_t i = 0; i < n; ++i) cnt += (data[i] >  val); break;
        case CmpOp::Ge: for (size_t i = 0; i < n; ++i) cnt += (data[i] >= val); break;
        case CmpOp::Lt: for (size_t i = 0; i < n; ++i) cnt += (data[i] <  val); break;
        case CmpOp::Le: for (size_t i = 0; i < n; ++i) cnt += (data[i] <= val); break;
        case CmpOp::Eq: for (size_t i = 0; i < n; ++i) cnt += (data[i] == val); break;
        case CmpOp::Ne: for (size_t i = 0; i < n; ++i) cnt += (data[i] != val); break;
    }
    return cnt;
}

uint64_t filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target) {
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) cnt += (codes[i] == target);
    return cnt;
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
        decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), vol_col.block_meta()[b], buf, Backend::AutoVec);
        VwapResult part = vwap_f64_i64(price + pos, buf + off, take);
        pv += part.pv_sum;
        vs += part.vol_sum;
        pos += take;
    }
    return {pv, vs, n};
}

EmaDigest ema_f64(const double* price, size_t n, double alpha, double* out_opt) {
    EmaDigest d;
    if (n == 0) return d;
    double b = 1.0 - alpha;
    double y = price[0];
    double mn = y, mx = y, sum = y;
    if (out_opt) out_opt[0] = y;
    for (size_t i = 1; i < n; ++i) {
        y = alpha * price[i] + b * y;
        if (out_opt) out_opt[i] = y;
        sum += y;
        mn = y < mn ? y : mn;
        mx = y > mx ? y : mx;
    }
    d.count = n;
    d.sum = sum;
    d.min_v = mn;
    d.max_v = mx;
    d.last = y;
    return d;
}

} // namespace mkdb::autovec_k
