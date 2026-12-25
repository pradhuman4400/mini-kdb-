#include "mkdb/kernels.hpp"

// Compile-guarded AVX-512F + DQ + BW + VL kernels for Xeon / Zen4 / Sapphire Rapids targets.
// Host CPU (i5-13420H Alder Lake) does not expose AVX-512; runtime CPUID safely routes to AVX2.

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>

namespace mkdb::avx512_k {

bool compiled_in() { return true; }

AggResult scan_stats_f64(const double* data, size_t n) {
    AggResult r;
    if (n == 0) return r;
    size_t i = 0;
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    __m512d mn = _mm512_set1_pd(data[0]), mx = _mm512_set1_pd(data[0]);
    for (; i + 16 <= n; i += 16) {
        __m512d v0 = _mm512_loadu_pd(data + i);
        __m512d v1 = _mm512_loadu_pd(data + i + 8);
        s0 = _mm512_add_pd(s0, v0);
        s1 = _mm512_add_pd(s1, v1);
        mn = _mm512_min_pd(mn, _mm512_min_pd(v0, v1));
        mx = _mm512_max_pd(mx, _mm512_max_pd(v0, v1));
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    double minv = _mm512_reduce_min_pd(mn);
    double maxv = _mm512_reduce_max_pd(mx);
    for (; i < n; ++i) {
        sum += data[i];
        if (data[i] < minv) minv = data[i];
        if (data[i] > maxv) maxv = data[i];
    }
    return {sum, minv, maxv, n};
}

uint64_t filter_count_f64(const double* data, size_t n, CmpOp op, double val) {
    const __m512d thr = _mm512_set1_pd(val);
    uint64_t cnt = 0;
    size_t i = 0;
    int imm = _CMP_GT_OQ;
    switch (op) {
        case CmpOp::Eq: imm = _CMP_EQ_OQ; break;
        case CmpOp::Ne: imm = _CMP_NEQ_UQ; break;
        case CmpOp::Lt: imm = _CMP_LT_OQ; break;
        case CmpOp::Le: imm = _CMP_LE_OQ; break;
        case CmpOp::Gt: imm = _CMP_GT_OQ; break;
        case CmpOp::Ge: imm = _CMP_GE_OQ; break;
    }
    for (; i + 8 <= n; i += 8) {
        __mmask8 m = _mm512_cmp_pd_mask(_mm512_loadu_pd(data + i), thr, imm);
        cnt += static_cast<uint64_t>(__builtin_popcount(m));
    }
    for (; i < n; ++i) {
        double v = data[i];
        bool ok = false;
        switch (op) {
            case CmpOp::Eq: ok = v == val; break;
            case CmpOp::Ne: ok = v != val; break;
            case CmpOp::Lt: ok = v <  val; break;
            case CmpOp::Le: ok = v <= val; break;
            case CmpOp::Gt: ok = v >  val; break;
            case CmpOp::Ge: ok = v >= val; break;
        }
        cnt += ok ? 1 : 0;
    }
    return cnt;
}

VwapResult vwap_f64_i64(const double* price, const int64_t* vol, size_t n) {
    __m512d pv0 = _mm512_setzero_pd(), vs0 = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d p = _mm512_loadu_pd(price + i);
        __m512d v = _mm512_cvtepi64_pd(_mm512_loadu_si512(vol + i));
        pv0 = _mm512_fmadd_pd(p, v, pv0);
        vs0 = _mm512_add_pd(vs0, v);
    }
    double pv = _mm512_reduce_add_pd(pv0);
    double vs = _mm512_reduce_add_pd(vs0);
    for (; i < n; ++i) {
        double v = static_cast<double>(vol[i]);
        pv += price[i] * v;
        vs += v;
    }
    return {pv, vs, n};
}

} // namespace mkdb::avx512_k

#else

namespace mkdb::avx512_k {
bool compiled_in() { return false; }
AggResult scan_stats_f64(const double* data, size_t n) { return avx2_k::scan_stats_f64(data, n); }
uint64_t filter_count_f64(const double* data, size_t n, CmpOp op, double val) { return avx2_k::filter_count_f64(data, n, op, val); }
VwapResult vwap_f64_i64(const double* price, const int64_t* vol, size_t n) { return avx2_k::vwap_f64_i64(price, vol, n); }
} // namespace mkdb::avx512_k

#endif
