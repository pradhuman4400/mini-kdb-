#include "mkdb/kernels.hpp"
#include "mkdb/codec.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// Compiled with: -O3 -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpopcnt -mtune=alderlake

namespace mkdb::avx2_k {

namespace {

inline double hsum_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

inline double hmin_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_min_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_min_sd(s, sh));
}

inline double hmax_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_max_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_max_sd(s, sh));
}

// Fast exact conversion of 4 signed int64_t -> 4 double in AVX2 (no AVX-512DQ needed!)
// Valid for |x| < 2^52 (covers all stock volumes, sizes, share counts, and cent-prices exactly!).
// Uses the IEEE-754 magic bias trick: 2^52 = 0x4330000000000000.
inline __m256d cvti64_to_pd_fast(__m256i v) {
    // Handles signed integers in [-2^51, 2^51):
    // add 2^51 so value is in [0, 2^52), OR with 2^52 exponent bits, subtract (2^52 + 2^51)!
    const __m256i magic_i = _mm256_set1_epi64x(0x4338000000000000LL); // double 2^52 + 2^51 = 6755399441055744.0
    const __m256d magic_d = _mm256_set1_pd(6755399441055744.0);
    __m256i biased = _mm256_add_epi64(v, magic_i);
    return _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_d);
}

template <CmpOp Op>
inline __m256d cmp_pd_vec(__m256d a, __m256d b) {
    if constexpr (Op == CmpOp::Eq) return _mm256_cmp_pd(a, b, _CMP_EQ_OQ);
    if constexpr (Op == CmpOp::Ne) return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ);
    if constexpr (Op == CmpOp::Lt) return _mm256_cmp_pd(a, b, _CMP_LT_OQ);
    if constexpr (Op == CmpOp::Le) return _mm256_cmp_pd(a, b, _CMP_LE_OQ);
    if constexpr (Op == CmpOp::Gt) return _mm256_cmp_pd(a, b, _CMP_GT_OQ);
    if constexpr (Op == CmpOp::Ge) return _mm256_cmp_pd(a, b, _CMP_GE_OQ);
}

template <CmpOp Op>
inline uint64_t filter_count_f64_impl(const double* data, size_t n, double val) {
    // Branchless SIMD lane-accumulator counting (no per-iteration movemask/popcnt GPR stall!).
    // cmp_pd_vec returns 0xFFFFFFFFFFFFFFFF (-1) for true, 0 for false.
    // Subtracting -1 adds +1 to each 64-bit lane counter in parallel!
    const __m256d thr = _mm256_set1_pd(val);
    __m256i c0 = _mm256_setzero_si256();
    __m256i c1 = _mm256_setzero_si256();
    __m256i c2 = _mm256_setzero_si256();
    __m256i c3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i m0 = _mm256_castpd_si256(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i + 0),  thr));
        __m256i m1 = _mm256_castpd_si256(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i + 4),  thr));
        __m256i m2 = _mm256_castpd_si256(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i + 8),  thr));
        __m256i m3 = _mm256_castpd_si256(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i + 12), thr));
        c0 = _mm256_sub_epi64(c0, m0);
        c1 = _mm256_sub_epi64(c1, m1);
        c2 = _mm256_sub_epi64(c2, m2);
        c3 = _mm256_sub_epi64(c3, m3);
    }
    for (; i + 4 <= n; i += 4) {
        __m256i m0 = _mm256_castpd_si256(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i), thr));
        c0 = _mm256_sub_epi64(c0, m0);
    }
    __m256i sum_v = _mm256_add_epi64(_mm256_add_epi64(c0, c1), _mm256_add_epi64(c2, c3));
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum_v);
    uint64_t cnt = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) {
        double v = data[i];
        bool ok = false;
        if constexpr (Op == CmpOp::Eq) ok = (v == val);
        if constexpr (Op == CmpOp::Ne) ok = (v != val);
        if constexpr (Op == CmpOp::Lt) ok = (v <  val);
        if constexpr (Op == CmpOp::Le) ok = (v <= val);
        if constexpr (Op == CmpOp::Gt) ok = (v >  val);
        if constexpr (Op == CmpOp::Ge) ok = (v >= val);
        cnt += ok ? 1 : 0;
    }
    return cnt;
}

template <CmpOp Op>
inline uint64_t filter_mask_f64_impl(const double* data, size_t n, double val, uint64_t* mask_out) {
    const __m256d thr = _mm256_set1_pd(val);
    uint64_t cnt = 0;
    size_t i = 0;
    size_t w = 0;
    // Process 64 doubles -> 1 uint64_t mask word per iteration!
    for (; i + 64 <= n; i += 64, ++w) {
        uint64_t word = 0;
        for (int g = 0; g < 16; ++g) {
            int m = _mm256_movemask_pd(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i + g * 4), thr));
            word |= (static_cast<uint64_t>(m) << (g * 4));
        }
        mask_out[w] = word;
        cnt += static_cast<uint64_t>(_mm_popcnt_u64(word));
    }
    if (i < n) {
        uint64_t word = 0;
        size_t rem = n - i;
        size_t b = 0;
        for (; b + 4 <= rem; b += 4) {
            int m = _mm256_movemask_pd(cmp_pd_vec<Op>(_mm256_loadu_pd(data + i + b), thr));
            word |= (static_cast<uint64_t>(m) << b);
        }
        for (; b < rem; ++b) {
            double v = data[i + b];
            bool ok = false;
            if constexpr (Op == CmpOp::Eq) ok = (v == val);
            if constexpr (Op == CmpOp::Ne) ok = (v != val);
            if constexpr (Op == CmpOp::Lt) ok = (v <  val);
            if constexpr (Op == CmpOp::Le) ok = (v <= val);
            if constexpr (Op == CmpOp::Gt) ok = (v >  val);
            if constexpr (Op == CmpOp::Ge) ok = (v >= val);
            if (ok) word |= (1ULL << b);
        }
        mask_out[w] = word;
        cnt += static_cast<uint64_t>(_mm_popcnt_u64(word));
    }
    return cnt;
}

inline int64_t hmin_i64(__m256i v) {
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v);
    int64_t m = tmp[0];
    if (tmp[1] < m) m = tmp[1];
    if (tmp[2] < m) m = tmp[2];
    if (tmp[3] < m) m = tmp[3];
    return m;
}

inline int64_t hmax_i64(__m256i v) {
    alignas(32) int64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v);
    int64_t m = tmp[0];
    if (tmp[1] > m) m = tmp[1];
    if (tmp[2] > m) m = tmp[2];
    if (tmp[3] > m) m = tmp[3];
    return m;
}

inline void scan_i64_chunk_avx2(const int64_t* p, size_t n, int64_t& mn, int64_t& mx, double& sum) {
    size_t i = 0;
    if (n >= 4) {
        __m256i vmin = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        __m256i vmax = vmin;
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 4));
            __m256i lt0 = _mm256_cmpgt_epi64(vmin, v0);
            vmin = _mm256_blendv_epi8(vmin, v0, lt0);
            __m256i gt0 = _mm256_cmpgt_epi64(v0, vmax);
            vmax = _mm256_blendv_epi8(vmax, v0, gt0);

            __m256i lt1 = _mm256_cmpgt_epi64(vmin, v1);
            vmin = _mm256_blendv_epi8(vmin, v1, lt1);
            __m256i gt1 = _mm256_cmpgt_epi64(v1, vmax);
            vmax = _mm256_blendv_epi8(vmax, v1, gt1);

            s0 = _mm256_add_pd(s0, cvti64_to_pd_fast(v0));
            s1 = _mm256_add_pd(s1, cvti64_to_pd_fast(v1));
        }
        for (; i + 4 <= n; i += 4) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            vmin = _mm256_blendv_epi8(vmin, v0, _mm256_cmpgt_epi64(vmin, v0));
            vmax = _mm256_blendv_epi8(vmax, v0, _mm256_cmpgt_epi64(v0, vmax));
            s0 = _mm256_add_pd(s0, cvti64_to_pd_fast(v0));
        }
        int64_t lmin = hmin_i64(vmin);
        int64_t lmax = hmax_i64(vmax);
        if (lmin < mn) mn = lmin;
        if (lmax > mx) mx = lmax;
        sum += hsum_pd(_mm256_add_pd(s0, s1));
    }
    for (; i < n; ++i) {
        int64_t v = p[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += static_cast<double>(v);
    }
}

inline uint64_t filter_i64_buf_avx2(const int64_t* buf, size_t n, CmpOp op, int64_t val, int64_t hi_val, bool is_between) {
    uint64_t cnt = 0;
    size_t i = 0;
    if (is_between) {
        const __m256i lo_m = _mm256_set1_epi64x(val - 1);  // x > val-1 <=> x >= val (watch INT64_MIN!)
        const __m256i hi_m = _mm256_set1_epi64x(hi_val + 1);
        if (val > std::numeric_limits<int64_t>::min() && hi_val < std::numeric_limits<int64_t>::max()) {
            for (; i + 4 <= n; i += 4) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
                __m256i ge = _mm256_cmpgt_epi64(v, lo_m);
                __m256i le = _mm256_cmpgt_epi64(hi_m, v);
                int m = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_and_si256(ge, le)));
                cnt += static_cast<uint64_t>(_mm_popcnt_u32(static_cast<uint32_t>(m)));
            }
        }
        for (; i < n; ++i) if (buf[i] >= val && buf[i] <= hi_val) ++cnt;
        return cnt;
    }

    const __m256i tv = _mm256_set1_epi64x(val);
    if (op == CmpOp::Gt) {
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 4));
            int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v0, tv)));
            int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v1, tv)));
            cnt += static_cast<uint64_t>(_mm_popcnt_u32(static_cast<uint32_t>(m0 | (m1 << 4))));
        }
        for (; i < n; ++i) if (buf[i] > val) ++cnt;
    } else if (op == CmpOp::Ge && val > std::numeric_limits<int64_t>::min()) {
        const __m256i tvm1 = _mm256_set1_epi64x(val - 1);
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 4));
            int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v0, tvm1)));
            int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v1, tvm1)));
            cnt += static_cast<uint64_t>(_mm_popcnt_u32(static_cast<uint32_t>(m0 | (m1 << 4))));
        }
        for (; i < n; ++i) if (buf[i] >= val) ++cnt;
    } else if (op == CmpOp::Lt) {
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 4));
            int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(tv, v0)));
            int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(tv, v1)));
            cnt += static_cast<uint64_t>(_mm_popcnt_u32(static_cast<uint32_t>(m0 | (m1 << 4))));
        }
        for (; i < n; ++i) if (buf[i] < val) ++cnt;
    } else if (op == CmpOp::Le && val < std::numeric_limits<int64_t>::max()) {
        const __m256i tvp1 = _mm256_set1_epi64x(val + 1);
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 4));
            int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(tvp1, v0)));
            int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(tvp1, v1)));
            cnt += static_cast<uint64_t>(_mm_popcnt_u32(static_cast<uint32_t>(m0 | (m1 << 4))));
        }
        for (; i < n; ++i) if (buf[i] <= val) ++cnt;
    } else if (op == CmpOp::Eq) {
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 4));
            int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, tv)));
            int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, tv)));
            cnt += static_cast<uint64_t>(_mm_popcnt_u32(static_cast<uint32_t>(m0 | (m1 << 4))));
        }
        for (; i < n; ++i) if (buf[i] == val) ++cnt;
    } else {
        for (; i < n; ++i) {
            bool ok = false;
            switch (op) {
                case CmpOp::Eq: ok = (buf[i] == val); break;
                case CmpOp::Ne: ok = (buf[i] != val); break;
                case CmpOp::Lt: ok = (buf[i] <  val); break;
                case CmpOp::Le: ok = (buf[i] <= val); break;
                case CmpOp::Gt: ok = (buf[i] >  val); break;
                case CmpOp::Ge: ok = (buf[i] >= val); break;
            }
            if (ok) ++cnt;
        }
    }
    return cnt;
}

} // namespace

AggResult scan_stats_f64(const double* data, size_t n) {
    AggResult r;
    if (n == 0) return r;
    size_t i = 0;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    __m256d mn0 = _mm256_set1_pd(data[0]);
    __m256d mn1 = mn0;
    __m256d mx0 = mn0;
    __m256d mx1 = mn0;

    for (; i + 16 <= n; i += 16) {
        __m256d v0 = _mm256_loadu_pd(data + i + 0);
        __m256d v1 = _mm256_loadu_pd(data + i + 4);
        __m256d v2 = _mm256_loadu_pd(data + i + 8);
        __m256d v3 = _mm256_loadu_pd(data + i + 12);
        s0 = _mm256_add_pd(s0, v0);
        s1 = _mm256_add_pd(s1, v1);
        s2 = _mm256_add_pd(s2, v2);
        s3 = _mm256_add_pd(s3, v3);
        mn0 = _mm256_min_pd(mn0, v0);
        mn1 = _mm256_min_pd(mn1, v1);
        mn0 = _mm256_min_pd(mn0, v2);
        mn1 = _mm256_min_pd(mn1, v3);
        mx0 = _mm256_max_pd(mx0, v0);
        mx1 = _mm256_max_pd(mx1, v1);
        mx0 = _mm256_max_pd(mx0, v2);
        mx1 = _mm256_max_pd(mx1, v3);
    }
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(data + i);
        s0 = _mm256_add_pd(s0, v);
        mn0 = _mm256_min_pd(mn0, v);
        mx0 = _mm256_max_pd(mx0, v);
    }
    double sum = hsum_pd(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
    double mn = hmin_pd(_mm256_min_pd(mn0, mn1));
    double mx = hmax_pd(_mm256_max_pd(mx0, mx1));
    for (; i < n; ++i) {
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
    size_t i = 0;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(data + i + 0));
        s1 = _mm256_add_pd(s1, _mm256_loadu_pd(data + i + 4));
        s2 = _mm256_add_pd(s2, _mm256_loadu_pd(data + i + 8));
        s3 = _mm256_add_pd(s3, _mm256_loadu_pd(data + i + 12));
    }
    for (; i + 4 <= n; i += 4) {
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(data + i));
    }
    double sum = hsum_pd(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
    for (; i < n; ++i) sum += data[i];
    return sum;
}

uint64_t filter_count_f64(const double* data, size_t n, CmpOp op, double val) {
    switch (op) {
        case CmpOp::Eq: return filter_count_f64_impl<CmpOp::Eq>(data, n, val);
        case CmpOp::Ne: return filter_count_f64_impl<CmpOp::Ne>(data, n, val);
        case CmpOp::Lt: return filter_count_f64_impl<CmpOp::Lt>(data, n, val);
        case CmpOp::Le: return filter_count_f64_impl<CmpOp::Le>(data, n, val);
        case CmpOp::Gt: return filter_count_f64_impl<CmpOp::Gt>(data, n, val);
        case CmpOp::Ge: return filter_count_f64_impl<CmpOp::Ge>(data, n, val);
    }
    return 0;
}

uint64_t filter_mask_f64(const double* data, size_t n, CmpOp op, double val, uint64_t* mask_out) {
    switch (op) {
        case CmpOp::Eq: return filter_mask_f64_impl<CmpOp::Eq>(data, n, val, mask_out);
        case CmpOp::Ne: return filter_mask_f64_impl<CmpOp::Ne>(data, n, val, mask_out);
        case CmpOp::Lt: return filter_mask_f64_impl<CmpOp::Lt>(data, n, val, mask_out);
        case CmpOp::Le: return filter_mask_f64_impl<CmpOp::Le>(data, n, val, mask_out);
        case CmpOp::Gt: return filter_mask_f64_impl<CmpOp::Gt>(data, n, val, mask_out);
        case CmpOp::Ge: return filter_mask_f64_impl<CmpOp::Ge>(data, n, val, mask_out);
    }
    return 0;
}

uint64_t filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target) {
    const __m256i tv = _mm256_set1_epi8(static_cast<char>(target));
    uint64_t cnt = 0;
    size_t i = 0;
    // 128 symbols per loop iteration = 4 x 32-byte AVX2 compares!
    for (; i + 128 <= n; i += 128) {
        uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)), tv)));
        uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 32)), tv)));
        uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 64)), tv)));
        uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 96)), tv)));
        cnt += static_cast<uint64_t>(_mm_popcnt_u32(m0)) + static_cast<uint64_t>(_mm_popcnt_u32(m1)) +
               static_cast<uint64_t>(_mm_popcnt_u32(m2)) + static_cast<uint64_t>(_mm_popcnt_u32(m3));
    }
    for (; i + 32 <= n; i += 32) {
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)), tv)));
        cnt += static_cast<uint64_t>(_mm_popcnt_u32(m));
    }
    for (; i < n; ++i) if (codes[i] == target) ++cnt;
    return cnt;
}

uint64_t filter_sym_u8_mask(const uint8_t* codes, size_t n, uint8_t target, uint64_t* mask_out) {
    const __m256i tv = _mm256_set1_epi8(static_cast<char>(target));
    uint64_t cnt = 0;
    size_t i = 0, w = 0;
    for (; i + 64 <= n; i += 64, ++w) {
        uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)), tv)));
        uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 32)), tv)));
        uint64_t word = static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
        mask_out[w] = word;
        cnt += static_cast<uint64_t>(_mm_popcnt_u64(word));
    }
    if (i < n) {
        uint64_t word = 0;
        size_t rem = n - i;
        for (size_t b = 0; b < rem; ++b) {
            if (codes[i + b] == target) word |= (1ULL << b);
        }
        mask_out[w] = word;
        cnt += static_cast<uint64_t>(_mm_popcnt_u64(word));
    }
    return cnt;
}

uint64_t filter_sym_u16_count(const uint16_t* codes, size_t n, uint16_t target) {
    const __m256i tv = _mm256_set1_epi16(static_cast<short>(target));
    uint64_t cnt = 0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i)), tv)));
        uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_cmpeq_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + 16)), tv)));
        cnt += (static_cast<uint64_t>(_mm_popcnt_u32(m0)) + static_cast<uint64_t>(_mm_popcnt_u32(m1))) >> 1;
    }
    for (; i < n; ++i) if (codes[i] == target) ++cnt;
    return cnt;
}

uint64_t filter_sym_u16_mask(const uint16_t* codes, size_t n, uint16_t target, uint64_t* mask_out) {
    // 16 uint16 compares per AVX2 vector -> pack pairs of bytes using _pext_u32 (BMI2!)
    const __m256i tv = _mm256_set1_epi16(static_cast<short>(target));
    uint64_t cnt = 0;
    size_t i = 0, w = 0;
    for (; i + 64 <= n; i += 64, ++w) {
        uint64_t word = 0;
        for (int g = 0; g < 4; ++g) {
            uint32_t bm = static_cast<uint32_t>(_mm256_movemask_epi8(
                _mm256_cmpeq_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + i + g * 16)), tv)));
            uint64_t packed = _pext_u32(bm, 0x55555555u);
            word |= (packed << (g * 16));
        }
        mask_out[w] = word;
        cnt += static_cast<uint64_t>(_mm_popcnt_u64(word));
    }
    if (i < n) {
        uint64_t word = 0;
        size_t rem = n - i;
        for (size_t b = 0; b < rem; ++b) {
            if (codes[i + b] == target) word |= (1ULL << b);
        }
        mask_out[w] = word;
        cnt += static_cast<uint64_t>(_mm_popcnt_u64(word));
    }
    return cnt;
}

size_t compress_mask_indices(const uint64_t* mask, size_t n, uint32_t* out_idx) {
    size_t out_n = 0;
    size_t n_words = (n + 63) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        uint64_t word = mask[w];
        uint32_t base = static_cast<uint32_t>(w << 6);
        while (word != 0) {
            uint64_t tz = _tzcnt_u64(word);
            uint32_t idx = base + static_cast<uint32_t>(tz);
            if (idx < n) out_idx[out_n++] = idx;
            word = _blsr_u64(word); // clear lowest set bit
        }
    }
    return out_n;
}

VwapResult vwap_f64_i64(const double* price, const int64_t* vol, size_t n) {
    size_t i = 0;
    __m256d pv0 = _mm256_setzero_pd(), pv1 = _mm256_setzero_pd();
    __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd();
    __m256d pv2 = _mm256_setzero_pd(), pv3 = _mm256_setzero_pd();
    __m256d vs2 = _mm256_setzero_pd(), vs3 = _mm256_setzero_pd();

    for (; i + 16 <= n; i += 16) {
        __m256d p0 = _mm256_loadu_pd(price + i + 0);
        __m256d p1 = _mm256_loadu_pd(price + i + 4);
        __m256d p2 = _mm256_loadu_pd(price + i + 8);
        __m256d p3 = _mm256_loadu_pd(price + i + 12);

        __m256d v0 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 0)));
        __m256d v1 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 4)));
        __m256d v2 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 8)));
        __m256d v3 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 12)));

        pv0 = _mm256_fmadd_pd(p0, v0, pv0); vs0 = _mm256_add_pd(vs0, v0);
        pv1 = _mm256_fmadd_pd(p1, v1, pv1); vs1 = _mm256_add_pd(vs1, v1);
        pv2 = _mm256_fmadd_pd(p2, v2, pv2); vs2 = _mm256_add_pd(vs2, v2);
        pv3 = _mm256_fmadd_pd(p3, v3, pv3); vs3 = _mm256_add_pd(vs3, v3);
    }
    for (; i + 4 <= n; i += 4) {
        __m256d p = _mm256_loadu_pd(price + i);
        __m256d v = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i)));
        pv0 = _mm256_fmadd_pd(p, v, pv0);
        vs0 = _mm256_add_pd(vs0, v);
    }
    double pv = hsum_pd(_mm256_add_pd(_mm256_add_pd(pv0, pv1), _mm256_add_pd(pv2, pv3)));
    double vs = hsum_pd(_mm256_add_pd(_mm256_add_pd(vs0, vs1), _mm256_add_pd(vs2, vs3)));
    for (; i < n; ++i) {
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
        if (word == ~0ULL && base + 64 <= n) {
            VwapResult part = vwap_f64_i64(price + base, vol + base, 64);
            pv += part.pv_sum; vs += part.vol_sum; cnt += 64;
            continue;
        }
        while (word) {
            uint64_t tz = _tzcnt_u64(word);
            size_t idx = base + static_cast<size_t>(tz);
            if (idx < n) {
                double v = static_cast<double>(vol[idx]);
                pv += price[idx] * v;
                vs += v;
                ++cnt;
            }
            word = _blsr_u64(word);
        }
    }
    return {pv, vs, cnt};
}

VwapResult vwap_f64_f64(const double* price, const double* vol, size_t n) {
    size_t i = 0;
    __m256d pv0 = _mm256_setzero_pd(), pv1 = _mm256_setzero_pd();
    __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256d p0 = _mm256_loadu_pd(price + i + 0);
        __m256d p1 = _mm256_loadu_pd(price + i + 4);
        __m256d v0 = _mm256_loadu_pd(vol + i + 0);
        __m256d v1 = _mm256_loadu_pd(vol + i + 4);
        pv0 = _mm256_fmadd_pd(p0, v0, pv0); vs0 = _mm256_add_pd(vs0, v0);
        pv1 = _mm256_fmadd_pd(p1, v1, pv1); vs1 = _mm256_add_pd(vs1, v1);
    }
    double pv = hsum_pd(_mm256_add_pd(pv0, pv1));
    double vs = hsum_pd(_mm256_add_pd(vs0, vs1));
    for (; i < n; ++i) {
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
    alignas(32) int64_t buf[kBlockSize];
    double pv = 0.0, vs = 0.0;
    size_t end = start + n;
    size_t pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        const BlockMeta& meta = vol_col.block_meta()[b];
        size_t take = std::min<size_t>(meta.count - off, end - pos);
        decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), meta, buf, Backend::Avx2);
        VwapResult part = vwap_f64_i64(price + pos, buf + off, take);
        pv += part.pv_sum;
        vs += part.vol_sum;
        pos += take;
    }
    return {pv, vs, n};
}

inline void scan_i64_chunk_avx2_shifted(const int64_t* p, size_t n, int64_t base,
                                        int64_t& mn, int64_t& mx, double& sum, bool is_sorted) {
    if (n == 0) return;
    if (is_sorted) {
        if (p[0] < mn) mn = p[0];
        if (p[n - 1] > mx) mx = p[n - 1];
    }
    const __m256i vbase = _mm256_set1_epi64x(base);
    size_t i = 0;
    if (n >= 4) {
        __m256i vmin = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        __m256i vmax = vmin;
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        for (; i + 8 <= n; i += 8) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + 4));
            if (!is_sorted) {
                vmin = _mm256_blendv_epi8(vmin, v0, _mm256_cmpgt_epi64(vmin, v0));
                vmax = _mm256_blendv_epi8(vmax, v0, _mm256_cmpgt_epi64(v0, vmax));
                vmin = _mm256_blendv_epi8(vmin, v1, _mm256_cmpgt_epi64(vmin, v1));
                vmax = _mm256_blendv_epi8(vmax, v1, _mm256_cmpgt_epi64(v1, vmax));
            }
            s0 = _mm256_add_pd(s0, cvti64_to_pd_fast(_mm256_sub_epi64(v0, vbase)));
            s1 = _mm256_add_pd(s1, cvti64_to_pd_fast(_mm256_sub_epi64(v1, vbase)));
        }
        for (; i + 4 <= n; i += 4) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            if (!is_sorted) {
                vmin = _mm256_blendv_epi8(vmin, v0, _mm256_cmpgt_epi64(vmin, v0));
                vmax = _mm256_blendv_epi8(vmax, v0, _mm256_cmpgt_epi64(v0, vmax));
            }
            s0 = _mm256_add_pd(s0, cvti64_to_pd_fast(_mm256_sub_epi64(v0, vbase)));
        }
        if (!is_sorted) {
            int64_t lmin = hmin_i64(vmin);
            int64_t lmax = hmax_i64(vmax);
            if (lmin < mn) mn = lmin;
            if (lmax > mx) mx = lmax;
        }
        sum += static_cast<double>(i) * static_cast<double>(base) + hsum_pd(_mm256_add_pd(s0, s1));
    }
    for (; i < n; ++i) {
        int64_t v = p[i];
        if (!is_sorted) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        sum += static_cast<double>(v);
    }
}

IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n) {
    IntAggResult r;
    if (n == 0) return r;
    int64_t mn = std::numeric_limits<int64_t>::max();
    int64_t mx = std::numeric_limits<int64_t>::min();
    double sum = 0.0;
    const bool sorted = col.is_sorted();

    if (col.encoding() == Encoding::Raw) {
        const int64_t* p = col.as_i64() + start;
        const int64_t gmax_abs = std::max(
            col.header().global_min.i64 == std::numeric_limits<int64_t>::min() ? std::numeric_limits<int64_t>::max() : std::llabs(col.header().global_min.i64),
            std::llabs(col.header().global_max.i64));
        if (gmax_abs < (1LL << 50)) {
            scan_i64_chunk_avx2(p, n, mn, mx, sum);
        } else {
            for (size_t i = 0; i < n; ++i) {
                int64_t v = p[i];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += static_cast<double>(v);
            }
        }
    } else {
        alignas(32) int64_t buf[kBlockSize];
        const ZoneMapEntry* zones = col.zone_maps();
        size_t end = start + n;
        size_t pos = start;
        while (pos < end) {
            uint64_t b = pos >> kBlockShift;
            size_t off = pos & kBlockMask;
            const BlockMeta& meta = col.block_meta()[b];
            size_t take = std::min<size_t>(meta.count - off, end - pos);
            decode_block_i64(col.encoding(), col.block_payload(b), meta, buf, Backend::Avx2);
            int64_t bmin = zones[b].min_val.i64;
            int64_t bmax = zones[b].max_val.i64;
            if (bmin > -(1LL << 50) && bmax < (1LL << 50)) {
                scan_i64_chunk_avx2(buf + off, take, mn, mx, sum);
            } else if (static_cast<uint64_t>(bmax) - static_cast<uint64_t>(bmin) < (1ULL << 50)) {
                // Shift by bmin so relative offsets fit losslessly in AVX2 cvti64_to_pd_fast!
                scan_i64_chunk_avx2_shifted(buf + off, take, bmin, mn, mx, sum, sorted);
            } else {
                for (size_t i = 0; i < take; ++i) {
                    int64_t v = buf[off + i];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sum += static_cast<double>(v);
                }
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
        return filter_i64_buf_avx2(col.as_i64(), n, op, val, hi_val, is_between);
    }

    const uint64_t nb = col.block_count();
    const BlockMeta* metas = col.block_meta();
    const ZoneMapEntry* zones = col.zone_maps();
    alignas(32) int64_t buf[kBlockSize];

    for (uint64_t b = 0; b < nb; ++b) {
        int64_t bmin = zones[b].min_val.i64;
        int64_t bmax = zones[b].max_val.i64;
        if (is_between) {
            if (bmax < val || bmin > hi_val) continue;
            if (bmin >= val && bmax <= hi_val) { cnt += metas[b].count; continue; }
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
        decode_block_i64(col.encoding(), col.block_payload(b), metas[b], buf, Backend::Avx2);
        cnt += filter_i64_buf_avx2(buf, metas[b].count, op, val, hi_val, is_between);
    }
    return cnt;
}

static inline void compute_pv_block_avx2(const double* price, const int64_t* vol, double* v_out, double* pv_out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d p0 = _mm256_loadu_pd(price + i + 0);
        __m256d p1 = _mm256_loadu_pd(price + i + 4);
        __m256d v0 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 0)));
        __m256d v1 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 4)));
        _mm256_storeu_pd(v_out + i + 0, v0);
        _mm256_storeu_pd(v_out + i + 4, v1);
        _mm256_storeu_pd(pv_out + i + 0, _mm256_mul_pd(p0, v0));
        _mm256_storeu_pd(pv_out + i + 4, _mm256_mul_pd(p1, v1));
    }
    for (; i + 4 <= n; i += 4) {
        __m256d p = _mm256_loadu_pd(price + i);
        __m256d v = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i)));
        _mm256_storeu_pd(v_out + i, v);
        _mm256_storeu_pd(pv_out + i, _mm256_mul_pd(p, v));
    }
    for (; i < n; ++i) {
        double v = static_cast<double>(vol[i]);
        v_out[i] = v;
        pv_out[i] = price[i] * v;
    }
}

static inline void sum_pair_avx2(const double* a, const double* b, size_t n, double& sa, double& sb) {
    size_t i = 0;
    __m256d a0 = _mm256_setzero_pd(), b0 = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        a0 = _mm256_add_pd(a0, _mm256_loadu_pd(a + i));
        b0 = _mm256_add_pd(b0, _mm256_loadu_pd(b + i));
    }
    sa = hsum_pd(a0);
    sb = hsum_pd(b0);
    for (; i < n; ++i) { sa += a[i]; sb += b[i]; }
}

static inline void update_digest_stats(RollingDigest& d, const double* vals, size_t n) {
    AggResult st = scan_stats_f64(vals, n);
    if (d.count == 0) {
        d.min_v = st.min_v;
        d.max_v = st.max_v;
    } else {
        if (st.min_v < d.min_v) d.min_v = st.min_v;
        if (st.max_v > d.max_v) d.max_v = st.max_v;
    }
    d.sum += st.sum;
    d.count += n;
    d.last = vals[n - 1];
}

// Ultra-compact L1-resident AVX2 rolling VWAP kernel (working set < 28 KB inside 48 KB L1d!):
// Eliminates temporary v_tile/pv_tile/num_buf/den_buf arrays completely.
// Uses block-local prefix sums (zero cross-block drift) + 4-wide AVX2 _mm256_sub_pd / _mm256_div_pd
// + fused YMM min/max/sum reductions directly from registers.
static inline void rolling_vwap_from_i64_avx2(const double* price, const int64_t* vol,
                                              double* prev_v, double* prev_pv,
                                              size_t window, size_t take, size_t produced_before,
                                              double* out_opt, RollingDigest& d) {
    constexpr size_t kTile = kBlockSize;
    alignas(32) double ps_v[kTile + 1];
    alignas(32) double ps_pv[kTile + 1];

    // Pass 1: fused int64->double + price*vol + block-local prefix sum (single sequential scan, zero drift)
    double sv = 0.0, spv = 0.0;
    ps_v[0] = 0.0;
    ps_pv[0] = 0.0;
    for (size_t k = 0; k < take; ++k) {
        double v = static_cast<double>(vol[k]);
        sv += v;
        spv += price[k] * v;
        ps_v[k + 1] = sv;
        ps_pv[k + 1] = spv;
    }

    // Pass 2: 4-wide AVX2 window differences + _mm256_div_pd + register reductions (no scratch buffers!)
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one  = _mm256_set1_pd(1.0);
    __m256d vsum = zero;
    __m256d vmin = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    __m256d vmax = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
    double lsum = 0.0, lmin = std::numeric_limits<double>::infinity(), lmax = -std::numeric_limits<double>::infinity();
    double last = 0.0;

    size_t overlap = std::min<size_t>(window - 1, take);
    for (size_t k = 0; k < overlap; ++k) {
        size_t global_idx = produced_before + k;
        double dv = ps_v[k + 1];
        double dpv = ps_pv[k + 1];
        if (global_idx >= window) {
            size_t need_prev = window - (k + 1);
            dv += prev_v[window - 1] - prev_v[window - 1 - need_prev];
            dpv += prev_pv[window - 1] - prev_pv[window - 1 - need_prev];
        } else if (produced_before > 0) {
            dv += prev_v[window - 1];
            dpv += prev_pv[window - 1];
        }
        double q = dv > 0.0 ? (dpv / dv) : 0.0;
        if (out_opt) out_opt[k] = q;
        lsum += q;
        if (q < lmin) lmin = q;
        if (q > lmax) lmax = q;
        last = q;
    }

    size_t k = overlap;
    for (; k + 4 <= take; k += 4) {
        __m256d num = _mm256_sub_pd(_mm256_loadu_pd(ps_pv + k + 1), _mm256_loadu_pd(ps_pv + k + 1 - window));
        __m256d den = _mm256_sub_pd(_mm256_loadu_pd(ps_v + k + 1),  _mm256_loadu_pd(ps_v + k + 1 - window));
        __m256d pos_m = _mm256_cmp_pd(den, zero, _CMP_GT_OQ);
        __m256d safe_den = _mm256_blendv_pd(one, den, pos_m);
        __m256d q = _mm256_and_pd(_mm256_div_pd(num, safe_den), pos_m);
        if (out_opt) _mm256_storeu_pd(out_opt + k, q);
        vsum = _mm256_add_pd(vsum, q);
        vmin = _mm256_min_pd(vmin, q);
        vmax = _mm256_max_pd(vmax, q);
    }
    lsum += hsum_pd(vsum);
    double vmn = hmin_pd(vmin), vmx = hmax_pd(vmax);
    if (vmn < lmin) lmin = vmn;
    if (vmx > lmax) lmax = vmx;
    for (; k < take; ++k) {
        double dpv = ps_pv[k + 1] - ps_pv[k + 1 - window];
        double dv  = ps_v[k + 1]  - ps_v[k + 1 - window];
        double q = dv > 0.0 ? (dpv / dv) : 0.0;
        if (out_opt) out_opt[k] = q;
        lsum += q;
        if (q < lmin) lmin = q;
        if (q > lmax) lmax = q;
        last = q;
    }
    if (take > overlap) {
        double dpv = ps_pv[take] - ps_pv[take - window];
        double dv  = ps_v[take]  - ps_v[take - window];
        last = dv > 0.0 ? (dpv / dv) : 0.0;
    }

    if (d.count == 0) { d.min_v = lmin; d.max_v = lmax; }
    else { if (lmin < d.min_v) d.min_v = lmin; if (lmax > d.max_v) d.max_v = lmax; }
    d.sum += lsum;
    d.count += take;
    d.last = last;

    if (window > 1) {
        prev_v[0] = 0.0;
        prev_pv[0] = 0.0;
        if (take >= window - 1) {
            double base_v = ps_v[take - (window - 1)];
            double base_pv = ps_pv[take - (window - 1)];
            for (size_t t = 0; t < window - 1; ++t) {
                prev_v[t + 1] = ps_v[take - (window - 1) + t + 1] - base_v;
                prev_pv[t + 1] = ps_pv[take - (window - 1) + t + 1] - base_pv;
            }
        } else {
            size_t keep = (window - 1) - take;
            double old_base_v = prev_v[take];
            double old_base_pv = prev_pv[take];
            for (size_t t = 0; t < keep; ++t) {
                prev_v[t + 1] = prev_v[take + t + 1] - old_base_v;
                prev_pv[t + 1] = prev_pv[take + t + 1] - old_base_pv;
            }
            double cv = prev_v[keep], cpv = prev_pv[keep];
            for (size_t t = 0; t < take; ++t) {
                prev_v[keep + 1 + t] = cv + ps_v[t + 1];
                prev_pv[keep + 1 + t] = cpv + ps_pv[t + 1];
            }
        }
    }
}

RollingDigest rolling_vwap_f64_i64(const double* price, const int64_t* vol, size_t n, size_t window, double* out_opt) {
    RollingDigest d;
    if (n == 0 || window == 0) return d;
    if (window > n) window = n;

    if (window <= kBlockSize) {
        constexpr size_t kTile = kBlockSize;
        alignas(32) double prev_v[kTile + 1] = {};
        alignas(32) double prev_pv[kTile + 1] = {};
        size_t produced = 0;
        for (size_t pos = 0; pos < n; pos += kTile) {
            size_t take = std::min<size_t>(kTile, n - pos);
            rolling_vwap_from_i64_avx2(price + pos, vol + pos, prev_v, prev_pv, window, take, produced,
                                       out_opt ? (out_opt + pos) : nullptr, d);
            produced += take;
        }
        return d;
    }

    // Fallback ring-buffer path for very large windows (W > 1024)
    constexpr size_t kTile = kBlockSize;
    alignas(32) double v_tile[kTile];
    alignas(32) double pv_tile[kTile];
    alignas(32) double out_tile[kTile];
    size_t ring_cap = 1;
    while (ring_cap < window) ring_cap <<= 1;
    size_t ring_mask = ring_cap - 1;
    std::vector<double> ring_v(ring_cap, 0.0);
    std::vector<double> ring_pv(ring_cap, 0.0);
    double pv_win = 0.0, v_win = 0.0;
    size_t produced = 0, since_reset = 0;
    const size_t drift_reset = 4096;
    for (size_t pos = 0; pos < n; pos += kTile) {
        size_t take = std::min<size_t>(kTile, n - pos);
        compute_pv_block_avx2(price + pos, vol + pos, v_tile, pv_tile, take);
        double* dst = out_opt ? (out_opt + pos) : out_tile;
        for (size_t k = 0; k < take; ++k) {
            size_t slot = produced & ring_mask;
            if (produced >= window) {
                size_t old_slot = (produced - window) & ring_mask;
                pv_win -= ring_pv[old_slot];
                v_win -= ring_v[old_slot];
            }
            ring_v[slot] = v_tile[k];
            ring_pv[slot] = pv_tile[k];
            pv_win += pv_tile[k];
            v_win += v_tile[k];
            if (produced >= window && ++since_reset >= drift_reset) {
                since_reset = 0;
                double rp = 0.0, rv = 0.0;
                size_t start_s = (produced + 1 - window) & ring_mask;
                if (start_s + window <= ring_cap) sum_pair_avx2(ring_pv.data() + start_s, ring_v.data() + start_s, window, rp, rv);
                else {
                    size_t first = ring_cap - start_s;
                    double rp1 = 0.0, rv1 = 0.0, rp2 = 0.0, rv2 = 0.0;
                    sum_pair_avx2(ring_pv.data() + start_s, ring_v.data() + start_s, first, rp1, rv1);
                    sum_pair_avx2(ring_pv.data(), ring_v.data(), window - first, rp2, rv2);
                    rp = rp1 + rp2; rv = rv1 + rv2;
                }
                pv_win = rp; v_win = rv;
            }
            dst[k] = (v_win > 0.0) ? (pv_win / v_win) : 0.0;
            ++produced;
        }
        update_digest_stats(d, dst, take);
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

    if (window <= kBlockSize) {
        alignas(32) int64_t vol_buf[kBlockSize];
        alignas(32) double prev_v[kBlockSize + 1] = {};
        alignas(32) double prev_pv[kBlockSize + 1] = {};
        size_t produced = 0;
        size_t end = start + n;
        size_t pos = start;
        while (pos < end) {
            uint64_t b = pos >> kBlockShift;
            size_t off = pos & kBlockMask;
            const BlockMeta& meta = vol_col.block_meta()[b];
            size_t take = std::min<size_t>(meta.count - off, end - pos);
            decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), meta, vol_buf, Backend::Avx2);
            rolling_vwap_from_i64_avx2(price + pos, vol_buf + off, prev_v, prev_pv, window, take, produced,
                                       out_opt ? (out_opt + produced) : nullptr, d);
            produced += take;
            pos += take;
        }
        return d;
    }

    // Large window fallback
    alignas(32) int64_t vol_buf[kBlockSize];
    alignas(32) double v_tile[kBlockSize];
    alignas(32) double pv_tile[kBlockSize];
    alignas(32) double out_tile[kBlockSize];
    size_t ring_cap = 1;
    while (ring_cap < window) ring_cap <<= 1;
    size_t ring_mask = ring_cap - 1;
    std::vector<double> ring_v(ring_cap, 0.0);
    std::vector<double> ring_pv(ring_cap, 0.0);
    double pv_win = 0.0, v_win = 0.0;
    size_t produced = 0, since_reset = 0;
    const size_t drift_reset = 4096;
    size_t end = start + n;
    size_t pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        const BlockMeta& meta = vol_col.block_meta()[b];
        size_t take = std::min<size_t>(meta.count - off, end - pos);
        decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), meta, vol_buf, Backend::Avx2);
        compute_pv_block_avx2(price + pos, vol_buf + off, v_tile, pv_tile, take);
        double* dst = out_opt ? (out_opt + produced) : out_tile;
        for (size_t k = 0; k < take; ++k) {
            size_t slot = produced & ring_mask;
            if (produced >= window) {
                size_t old_slot = (produced - window) & ring_mask;
                pv_win -= ring_pv[old_slot];
                v_win -= ring_v[old_slot];
            }
            ring_v[slot] = v_tile[k];
            ring_pv[slot] = pv_tile[k];
            pv_win += pv_tile[k];
            v_win += v_tile[k];
            if (produced >= window && ++since_reset >= drift_reset) {
                since_reset = 0;
                double rp = 0.0, rv = 0.0;
                size_t start_s = (produced + 1 - window) & ring_mask;
                if (start_s + window <= ring_cap) sum_pair_avx2(ring_pv.data() + start_s, ring_v.data() + start_s, window, rp, rv);
                else {
                    size_t first = ring_cap - start_s;
                    double rp1 = 0.0, rv1 = 0.0, rp2 = 0.0, rv2 = 0.0;
                    sum_pair_avx2(ring_pv.data() + start_s, ring_v.data() + start_s, first, rp1, rv1);
                    sum_pair_avx2(ring_pv.data(), ring_v.data(), window - first, rp2, rv2);
                    rp = rp1 + rp2; rv = rv1 + rv2;
                }
                pv_win = rp; v_win = rv;
            }
            dst[k] = (v_win > 0.0) ? (pv_win / v_win) : 0.0;
            ++produced;
        }
        update_digest_stats(d, dst, take);
        pos += take;
    }
    return d;
}

// 4-wide AVX2 affine prefix-scan EMA!
// y[i] = alpha * x[i] + b * y[i-1], where b = 1 - alpha.
EmaDigest ema_f64(const double* price, size_t n, double alpha, double* out_opt) {
    EmaDigest d;
    if (n == 0) return d;
    const double b = 1.0 - alpha;
    const double b2 = b * b;
    const double b3 = b2 * b;
    const double b4 = b2 * b2;

    const __m256d va = _mm256_set1_pd(alpha);
    const __m256d vb_lo = _mm256_set_pd(b, 0.0, b, 0.0);    // [0, b, 0, b]
    const __m256d vb_hi = _mm256_set_pd(b2, b, 0.0, 0.0);   // [0, 0, b, b^2]
    const __m256d vbp = _mm256_set_pd(b4, b3, b2, b);       // [b, b^2, b^3, b^4]

    double y_prev = price[0];
    if (out_opt) out_opt[0] = y_prev;

    __m256d vsum = _mm256_setzero_pd();
    __m256d vmin = _mm256_set1_pd(y_prev);
    __m256d vmax = _mm256_set1_pd(y_prev);
    double sum_s = y_prev;
    double mn_s = y_prev;
    double mx_s = y_prev;

    size_t i = 1;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_mul_pd(va, _mm256_loadu_pd(price + i));
        // Step 1: lane-local prefix: [v0, b*v0+v1, v2, b*v2+v3]
        __m256d s1 = _mm256_unpacklo_pd(_mm256_setzero_pd(), v); // [0, v0, 0, v2]
        v = _mm256_fmadd_pd(vb_lo, s1, v);
        // Step 2: carry lane 1 into lanes 2 and 3 scaled by [b, b^2]
        __m256d c1 = _mm256_permute4x64_pd(v, 0x55); // [v1, v1, v1, v1]
        v = _mm256_fmadd_pd(vb_hi, c1, v);
        // Step 3: add y_prev * [b, b^2, b^3, b^4]
        __m256d yp = _mm256_set1_pd(y_prev);
        v = _mm256_fmadd_pd(yp, vbp, v);

        if (out_opt) _mm256_storeu_pd(out_opt + i, v);
        vsum = _mm256_add_pd(vsum, v);
        vmin = _mm256_min_pd(vmin, v);
        vmax = _mm256_max_pd(vmax, v);

        // Extract lane 3 as next y_prev
        y_prev = _mm_cvtsd_f64(_mm256_extractf128_pd(_mm256_permute4x64_pd(v, 0xFF), 0));
    }

    sum_s += hsum_pd(vsum);
    double vmn = hmin_pd(vmin);
    double vmx = hmax_pd(vmax);
    if (vmn < mn_s) mn_s = vmn;
    if (vmx > mx_s) mx_s = vmx;

    for (; i < n; ++i) {
        y_prev = alpha * price[i] + b * y_prev;
        if (out_opt) out_opt[i] = y_prev;
        sum_s += y_prev;
        if (y_prev < mn_s) mn_s = y_prev;
        if (y_prev > mx_s) mx_s = y_prev;
    }

    d.count = n;
    d.sum = sum_s;
    d.min_v = mn_s;
    d.max_v = mx_s;
    d.last = y_prev;
    return d;
}

// 4 independent ticker series updated simultaneously per single FMA instruction!
void ema_batch4_f64(const double* const x[4], size_t n, double alpha, double* out[4]) {
    if (n == 0) return;
    const __m256d va = _mm256_set1_pd(alpha);
    const __m256d vb = _mm256_set1_pd(1.0 - alpha);
    __m256d y = _mm256_set_pd(x[3][0], x[2][0], x[1][0], x[0][0]);
    if (out[0]) out[0][0] = x[0][0];
    if (out[1]) out[1][0] = x[1][0];
    if (out[2]) out[2][0] = x[2][0];
    if (out[3]) out[3][0] = x[3][0];

    for (size_t i = 1; i < n; ++i) {
        __m256d xi = _mm256_set_pd(x[3][i], x[2][i], x[1][i], x[0][i]);
        y = _mm256_fmadd_pd(va, xi, _mm256_mul_pd(vb, y));
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, y);
        if (out[0]) out[0][i] = tmp[0];
        if (out[1]) out[1][i] = tmp[1];
        if (out[2]) out[2][i] = tmp[2];
        if (out[3]) out[3][i] = tmp[3];
    }
}

void batch_aj_accum(const double* price, const double* bid, const double* ask,
                    const uint8_t* ok, size_t n, AjSummary& acc) {
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
    const __m256d zero = _mm256_setzero_pd();
    __m256d mid_s = zero, spr_s = zero, eff_s = zero;
    uint64_t matched = 0, unmatched = 0;

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t m = static_cast<uint32_t>(ok[i] | (ok[i + 1] << 1) | (ok[i + 2] << 2) | (ok[i + 3] << 3));
        if (m == 0) { unmatched += 4; continue; }

        __m256d p = _mm256_loadu_pd(price + i);
        __m256d b = _mm256_loadu_pd(bid + i);
        __m256d a = _mm256_loadu_pd(ask + i);
        __m256d mid = _mm256_mul_pd(half, _mm256_add_pd(b, a));
        __m256d spr = _mm256_sub_pd(a, b);
        __m256d eff = _mm256_and_pd(_mm256_sub_pd(p, mid), abs_mask);

        if (m == 0xF) {
            matched += 4;
            mid_s = _mm256_add_pd(mid_s, mid);
            spr_s = _mm256_add_pd(spr_s, spr);
            eff_s = _mm256_add_pd(eff_s, eff);
        } else {
            __m256d lane_mask = _mm256_castsi256_pd(_mm256_set_epi64x(
                ok[i + 3] ? -1LL : 0LL, ok[i + 2] ? -1LL : 0LL,
                ok[i + 1] ? -1LL : 0LL, ok[i + 0] ? -1LL : 0LL));
            uint64_t pop = static_cast<uint64_t>(_mm_popcnt_u32(m));
            matched += pop;
            unmatched += (4 - pop);
            mid_s = _mm256_add_pd(mid_s, _mm256_and_pd(mid, lane_mask));
            spr_s = _mm256_add_pd(spr_s, _mm256_and_pd(spr, lane_mask));
            eff_s = _mm256_add_pd(eff_s, _mm256_and_pd(eff, lane_mask));
        }
    }
    acc.matched += matched;
    acc.unmatched += unmatched;
    acc.mid_sum += hsum_pd(mid_s);
    acc.spread_sum += hsum_pd(spr_s);
    acc.eff_half_sum += hsum_pd(eff_s);

    for (; i < n; ++i) {
        if (!ok[i]) { acc.unmatched++; continue; }
        double mid = 0.5 * (bid[i] + ask[i]);
        double spr = ask[i] - bid[i];
        double diff = std::fabs(price[i] - mid);
        acc.matched++;
        acc.mid_sum += mid;
        acc.spread_sum += spr;
        acc.eff_half_sum += diff;
    }
}

// Seeded 4-wide affine prefix-scan EMA: computes y[i] = alpha*x[i] + (1-alpha)*y[i-1] with y[-1] = y_init.
EmaDigest ema_f64_seeded(const double* price, size_t n, double alpha, double y_init, double* out_opt) {
    EmaDigest d;
    if (n == 0) return d;
    const double b = 1.0 - alpha;
    const double b2 = b * b, b3 = b2 * b, b4 = b2 * b2;
    const __m256d va = _mm256_set1_pd(alpha);
    const __m256d vb_lo = _mm256_set_pd(b, 0.0, b, 0.0);
    const __m256d vb_hi = _mm256_set_pd(b2, b, 0.0, 0.0);
    const __m256d vbp = _mm256_set_pd(b4, b3, b2, b);

    double y_prev = y_init;
    __m256d vsum = _mm256_setzero_pd();
    __m256d vmin = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    __m256d vmax = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_mul_pd(va, _mm256_loadu_pd(price + i));
        __m256d s1 = _mm256_unpacklo_pd(_mm256_setzero_pd(), v);
        v = _mm256_fmadd_pd(vb_lo, s1, v);
        __m256d c1 = _mm256_permute4x64_pd(v, 0x55);
        v = _mm256_fmadd_pd(vb_hi, c1, v);
        v = _mm256_fmadd_pd(_mm256_set1_pd(y_prev), vbp, v);
        if (out_opt) _mm256_storeu_pd(out_opt + i, v);
        vsum = _mm256_add_pd(vsum, v);
        vmin = _mm256_min_pd(vmin, v);
        vmax = _mm256_max_pd(vmax, v);
        y_prev = _mm_cvtsd_f64(_mm256_extractf128_pd(_mm256_permute4x64_pd(v, 0xFF), 0));
    }
    double sum_s = hsum_pd(vsum);
    double mn_s = hmin_pd(vmin);
    double mx_s = hmax_pd(vmax);
    for (; i < n; ++i) {
        y_prev = alpha * price[i] + b * y_prev;
        if (out_opt) out_opt[i] = y_prev;
        sum_s += y_prev;
        if (y_prev < mn_s) mn_s = y_prev;
        if (y_prev > mx_s) mx_s = y_prev;
    }
    d.count = n; d.sum = sum_s; d.min_v = mn_s; d.max_v = mx_s; d.last = y_prev;
    return d;
}

// Compute exact chunk affine transform: y_end = mul * y_in + add (where mul = (1-alpha)^n).
EmaAffineSummary ema_affine_summary(const double* price, size_t n, double alpha) {
    const double b = 1.0 - alpha;
    EmaDigest d = ema_f64_seeded(price, n, alpha, 0.0, nullptr);
    double mul = std::pow(b, static_cast<double>(n));
    return {mul, d.last};
}

// Single-pass fused stats + shifted variance + optional VWAP!
FullAggResult full_agg_f64_i64(const double* price, const int64_t* vol, size_t n, double ref, bool with_vol) {
    FullAggResult r;
    r.ref = ref;
    if (n == 0) return r;
    const __m256d vref = _mm256_set1_pd(ref);
    __m256d sum0 = _mm256_setzero_pd(), sum1 = _mm256_setzero_pd();
    __m256d sd0 = _mm256_setzero_pd(), sd1 = _mm256_setzero_pd();
    __m256d sd20 = _mm256_setzero_pd(), sd21 = _mm256_setzero_pd();
    __m256d mn0 = _mm256_set1_pd(price[0]), mn1 = mn0;
    __m256d mx0 = mn0, mx1 = mn0;
    __m256d pv0 = _mm256_setzero_pd(), pv1 = _mm256_setzero_pd();
    __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd();

    size_t i = 0;
    if (with_vol && vol) {
        for (; i + 8 <= n; i += 8) {
            __m256d p0 = _mm256_loadu_pd(price + i);
            __m256d p1 = _mm256_loadu_pd(price + i + 4);
            __m256d v0 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i)));
            __m256d v1 = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vol + i + 4)));
            __m256d d0 = _mm256_sub_pd(p0, vref);
            __m256d d1 = _mm256_sub_pd(p1, vref);
            sum0 = _mm256_add_pd(sum0, p0); sum1 = _mm256_add_pd(sum1, p1);
            sd0 = _mm256_add_pd(sd0, d0);   sd1 = _mm256_add_pd(sd1, d1);
            sd20 = _mm256_fmadd_pd(d0, d0, sd20); sd21 = _mm256_fmadd_pd(d1, d1, sd21);
            mn0 = _mm256_min_pd(mn0, p0); mn1 = _mm256_min_pd(mn1, p1);
            mx0 = _mm256_max_pd(mx0, p0); mx1 = _mm256_max_pd(mx1, p1);
            pv0 = _mm256_fmadd_pd(p0, v0, pv0); pv1 = _mm256_fmadd_pd(p1, v1, pv1);
            vs0 = _mm256_add_pd(vs0, v0);       vs1 = _mm256_add_pd(vs1, v1);
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256d p0 = _mm256_loadu_pd(price + i);
            __m256d p1 = _mm256_loadu_pd(price + i + 4);
            __m256d d0 = _mm256_sub_pd(p0, vref);
            __m256d d1 = _mm256_sub_pd(p1, vref);
            sum0 = _mm256_add_pd(sum0, p0); sum1 = _mm256_add_pd(sum1, p1);
            sd0 = _mm256_add_pd(sd0, d0);   sd1 = _mm256_add_pd(sd1, d1);
            sd20 = _mm256_fmadd_pd(d0, d0, sd20); sd21 = _mm256_fmadd_pd(d1, d1, sd21);
            mn0 = _mm256_min_pd(mn0, p0); mn1 = _mm256_min_pd(mn1, p1);
            mx0 = _mm256_max_pd(mx0, p0); mx1 = _mm256_max_pd(mx1, p1);
        }
    }
    double sum = hsum_pd(_mm256_add_pd(sum0, sum1));
    double sd  = hsum_pd(_mm256_add_pd(sd0, sd1));
    double sd2 = hsum_pd(_mm256_add_pd(sd20, sd21));
    double mn  = hmin_pd(_mm256_min_pd(mn0, mn1));
    double mx  = hmax_pd(_mm256_max_pd(mx0, mx1));
    double pv  = hsum_pd(_mm256_add_pd(pv0, pv1));
    double vs  = hsum_pd(_mm256_add_pd(vs0, vs1));
    for (; i < n; ++i) {
        double p = price[i];
        double d = p - ref;
        sum += p; sd += d; sd2 += d * d;
        if (p < mn) mn = p;
        if (p > mx) mx = p;
        if (with_vol && vol) {
            double v = static_cast<double>(vol[i]);
            pv += p * v; vs += v;
        }
    }
    r.sum = sum; r.sum_d = sd; r.sum_d2 = sd2;
    r.min_v = mn; r.max_v = mx; r.pv_sum = pv; r.vol_sum = vs;
    r.count = n;
    return r;
}

FullAggResult full_agg_col_f64_i64(const double* price, const Column* vol_col, size_t start, size_t n, double ref) {
    FullAggResult acc;
    acc.ref = ref;
    if (n == 0) return acc;
    if (!vol_col) return full_agg_f64_i64(price + start, nullptr, n, ref, false);
    if (vol_col->encoding() == Encoding::Raw) {
        return full_agg_f64_i64(price + start, vol_col->as_i64() + start, n, ref, true);
    }
    alignas(32) int64_t vbuf[kBlockSize];
    size_t end = start + n, pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        const BlockMeta& meta = vol_col->block_meta()[b];
        size_t take = std::min<size_t>(meta.count - off, end - pos);
        decode_block_i64(vol_col->encoding(), vol_col->block_payload(b), meta, vbuf, Backend::Avx2);
        FullAggResult p = full_agg_f64_i64(price + pos, vbuf + off, take, ref, true);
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

// Zero-materialization fused sym == target + lazy volume block decode + VWAP!
// Scans sym in 32B AVX2 chunks straight into registers (NO 12.5 MB bitmask allocation!).
VwapResult filtered_vwap_sym_u8_col(const double* price, const uint8_t* sym_u8, const Column& vol_col,
                                    size_t start, size_t n, uint8_t target) {
    if (n == 0) return {};
    const __m256i tv = _mm256_set1_epi8(static_cast<char>(target));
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

        // Quick 32B-at-a-time AVX2 scan to collect bitmasks of matching rows inside this block
        uint32_t masks[32];
        size_t g_cnt = 0;
        uint32_t any_mask = 0;
        size_t k = 0;
        for (; k + 32 <= take; k += 32) {
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(
                _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sym_u8 + pos + k)), tv)));
            masks[g_cnt++] = m;
            any_mask |= m;
        }
        uint32_t tail_m = 0;
        for (size_t t = 0; k + t < take; ++t) {
            if (sym_u8[pos + k + t] == target) tail_m |= (1u << t);
        }
        any_mask |= tail_m;
        if (any_mask == 0) { pos += take; continue; } // skip volume decompression entirely!

        const int64_t* vp = nullptr;
        if (vol_col.encoding() == Encoding::Raw) {
            vp = vol_col.as_i64() + pos;
        } else {
            decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), vol_col.block_meta()[b], vbuf, Backend::Avx2);
            vp = vbuf + off;
        }
        for (size_t g = 0; g < g_cnt; ++g) {
            uint32_t m = masks[g];
            size_t base = g * 32;
            while (m) {
                uint32_t tz = _tzcnt_u32(m);
                size_t idx = base + tz;
                double dv = static_cast<double>(vp[idx]);
                pv += price[pos + idx] * dv;
                vs += dv;
                ++cnt;
                m = _blsr_u32(m);
            }
        }
        size_t tbase = g_cnt * 32;
        while (tail_m) {
            uint32_t tz = _tzcnt_u32(tail_m);
            size_t idx = tbase + tz;
            double dv = static_cast<double>(vp[idx]);
            pv += price[pos + idx] * dv;
            vs += dv;
            ++cnt;
            tail_m = _blsr_u32(tail_m);
        }
        pos += take;
    }
    return {pv, vs, cnt};
}

// Seeded rolling VWAP for parallel chunk execution: warms ring/tail on [warm_start, calc_start),
// then emits digest/output strictly over [calc_start, calc_start + calc_n)!
RollingDigest rolling_vwap_seeded(const double* price, const Column& vol_col,
                                  size_t warm_start, size_t calc_start, size_t calc_n,
                                  size_t window, double* out_opt) {
    RollingDigest d;
    if (calc_n == 0 || window == 0) return d;
    if (window <= kBlockSize) {
        alignas(32) int64_t vol_buf[kBlockSize];
        alignas(32) double prev_v[kBlockSize + 1] = {};
        alignas(32) double prev_pv[kBlockSize + 1] = {};

        // Seed prev_v/prev_pv from [warm_start, calc_start) (at most window - 1 rows)
        size_t warm_n = calc_start - warm_start;
        if (warm_n > 0) {
            alignas(32) int64_t wbuf[kBlockSize];
            std::vector<int64_t> wv(warm_n);
            k_decode_i64_range(vol_col, warm_start, warm_n, wv.data(), Backend::Avx2);
            (void)wbuf;
            double cv = 0.0, cpv = 0.0;
            prev_v[0] = 0.0; prev_pv[0] = 0.0;
            // Fill tail slot indices so prev_v[window - 1] is the newest warm element
            size_t offset = (window - 1) - warm_n;
            for (size_t i = 0; i < warm_n; ++i) {
                double v = static_cast<double>(wv[i]);
                cv += v;
                cpv += price[warm_start + i] * v;
                prev_v[offset + 1 + i] = cv;
                prev_pv[offset + 1 + i] = cpv;
            }
        }

        size_t produced = warm_n;
        size_t end = calc_start + calc_n;
        size_t pos = calc_start;
        size_t out_pos = 0;
        while (pos < end) {
            uint64_t b = pos >> kBlockShift;
            size_t off = pos & kBlockMask;
            const int64_t* vp = nullptr;
            size_t take = 0;
            if (vol_col.encoding() == Encoding::Raw) {
                take = std::min<size_t>(kBlockSize - off, end - pos);
                vp = vol_col.as_i64() + pos;
            } else {
                const BlockMeta& meta = vol_col.block_meta()[b];
                take = std::min<size_t>(meta.count - off, end - pos);
                decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), meta, vol_buf, Backend::Avx2);
                vp = vol_buf + off;
            }
            rolling_vwap_from_i64_avx2(price + pos, vp, prev_v, prev_pv, window, take, produced,
                                       out_opt ? (out_opt + out_pos) : nullptr, d);
            produced += take;
            pos += take;
            out_pos += take;
        }
        return d;
    }
    return rolling_vwap_col_f64_i64(price, vol_col, calc_start, calc_n, window, out_opt);
}

// Decimal64 scaled-int64 price VWAP (e.g. price_cents FOR_BP, scale = 0.01)
VwapResult vwap_scaled_cols(const Column& price_col, const Column& vol_col, double scale, size_t start, size_t n) {
    if (n == 0) return {};
    alignas(32) int64_t pbuf[kBlockSize];
    alignas(32) int64_t vbuf[kBlockSize];
    double pv_int = 0.0, vs = 0.0;
    size_t end = start + n, pos = start;
    while (pos < end) {
        uint64_t b = pos >> kBlockShift;
        size_t off = pos & kBlockMask;
        size_t take = std::min<size_t>(kBlockSize - off, end - pos);
        const int64_t* pp = nullptr;
        const int64_t* vp = nullptr;
        if (price_col.encoding() == Encoding::Raw) pp = price_col.as_i64() + pos;
        else {
            const BlockMeta& pm = price_col.block_meta()[b];
            take = std::min<size_t>(take, pm.count - off);
            decode_block_i64(price_col.encoding(), price_col.block_payload(b), pm, pbuf, Backend::Avx2);
            pp = pbuf + off;
        }
        if (vol_col.encoding() == Encoding::Raw) vp = vol_col.as_i64() + pos;
        else {
            const BlockMeta& vm = vol_col.block_meta()[b];
            take = std::min<size_t>(take, vm.count - off);
            decode_block_i64(vol_col.encoding(), vol_col.block_payload(b), vm, vbuf, Backend::Avx2);
            vp = vbuf + off;
        }
        __m256d pv0 = _mm256_setzero_pd(), vs0 = _mm256_setzero_pd();
        size_t i = 0;
        for (; i + 4 <= take; i += 4) {
            __m256d p = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pp + i)));
            __m256d v = cvti64_to_pd_fast(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + i)));
            pv0 = _mm256_fmadd_pd(p, v, pv0);
            vs0 = _mm256_add_pd(vs0, v);
        }
        pv_int += hsum_pd(pv0);
        vs += hsum_pd(vs0);
        for (; i < take; ++i) {
            double v = static_cast<double>(vp[i]);
            pv_int += static_cast<double>(pp[i]) * v;
            vs += v;
        }
        pos += take;
    }
    return {pv_int * scale, vs, n};
}

AggResult scan_stats_scaled_col(const Column& price_col, double scale, size_t start, size_t n) {
    IntAggResult ir = scan_stats_i64_col(price_col, start, n);
    return {ir.sum * scale, static_cast<double>(ir.min_v) * scale, static_cast<double>(ir.max_v) * scale, ir.count};
}

} // namespace mkdb::avx2_k
