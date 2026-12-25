#include "mkdb/codec.hpp"
#include <immintrin.h>
#include <cstring>

namespace mkdb {

namespace {

inline __m256i prefix_sum_epi64(__m256i v, __m256i& carry) {
    // v = [d0, d1, d2, d3]
    __m256i s1 = _mm256_slli_si256(v, 8);               // [0, d0, 0, d2]
    v = _mm256_add_epi64(v, s1);                        // [d0, d0+d1, d2, d2+d3]
    __m256i lo_to_hi = _mm256_permute2x128_si256(v, v, 0x08); // [0, 0, d0, d0+d1]
    __m256i hi_bcast = _mm256_unpackhi_epi64(lo_to_hi, lo_to_hi); // [0, 0, d0+d1, d0+d1]
    v = _mm256_add_epi64(v, hi_bcast);                  // [d0, d0+d1, d0+d1+d2, d0+d1+d2+d3]
    v = _mm256_add_epi64(v, carry);
    carry = _mm256_permute4x64_epi64(v, 0xFF);          // broadcast lane 3
    return v;
}

inline void unpack_bp256_add_base_avx2(const uint8_t* src, uint8_t bw, __m256i base_v, int64_t* dst) {
    if (bw == 0) {
        for (int g = 0; g < 64; g += 4) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (g + 0) * 4), base_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (g + 1) * 4), base_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (g + 2) * 4), base_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (g + 3) * 4), base_v);
        }
        return;
    }
    const auto* src_v = reinterpret_cast<const __m256i*>(src);
    if (bw == 64) {
        for (int g = 0; g < 64; ++g) {
            __m256i v = _mm256_loadu_si256(src_v + g);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), _mm256_add_epi64(v, base_v));
        }
        return;
    }
    const uint64_t mask_s = (1ULL << bw) - 1ULL;
    const __m256i mask_v = _mm256_set1_epi64x(static_cast<long long>(mask_s));

    // Power-of-two aligned fast paths (zero cross-word shift/OR)
    if (bw == 8 || bw == 16 || bw == 32) {
        const uint32_t step = 64u / bw;
        for (uint32_t g = 0; g < 64; ++g) {
            const uint32_t w = g / step;
            const uint32_t off = (g % step) * bw;
            __m256i lo = _mm256_loadu_si256(src_v + w);
            __m256i v = _mm256_and_si256(_mm256_srli_epi64(lo, static_cast<int>(off)), mask_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), _mm256_add_epi64(v, base_v));
        }
        return;
    }

    // Branchless general path for any bw in [1..63]
    for (uint32_t g = 0; g < 64; ++g) {
        const uint32_t bit_pos = g * bw;
        const uint32_t w = bit_pos >> 6;
        const uint32_t off = bit_pos & 63;
        const bool cross = (off + bw > 64);
        __m256i lo = _mm256_loadu_si256(src_v + w);
        __m256i hi = _mm256_loadu_si256(src_v + w + (cross ? 1 : 0));
        __m256i s_lo = _mm256_srli_epi64(lo, static_cast<int>(off));
        __m256i s_hi = _mm256_slli_epi64(hi, static_cast<int>(cross ? (64 - off) : 64));
        __m256i v = _mm256_and_si256(_mm256_or_si256(s_lo, s_hi), mask_v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), _mm256_add_epi64(v, base_v));
    }
}

inline void unpack_bp256_delta_avx2(const uint8_t* src, uint8_t bw, __m256i min_d_v,
                                    __m256i& carry, int64_t* dst) {
    if (bw == 0) {
        for (int g = 0; g < 64; ++g) {
            __m256i v = prefix_sum_epi64(min_d_v, carry);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), v);
        }
        return;
    }
    const auto* src_v = reinterpret_cast<const __m256i*>(src);
    if (bw == 64) {
        for (int g = 0; g < 64; ++g) {
            __m256i d = _mm256_add_epi64(_mm256_loadu_si256(src_v + g), min_d_v);
            __m256i v = prefix_sum_epi64(d, carry);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), v);
        }
        return;
    }
    const uint64_t mask_s = (1ULL << bw) - 1ULL;
    const __m256i mask_v = _mm256_set1_epi64x(static_cast<long long>(mask_s));

    if (bw == 8 || bw == 16 || bw == 32) {
        const uint32_t step = 64u / bw;
        for (uint32_t g = 0; g < 64; ++g) {
            const uint32_t w = g / step;
            const uint32_t off = (g % step) * bw;
            __m256i lo = _mm256_loadu_si256(src_v + w);
            __m256i d = _mm256_and_si256(_mm256_srli_epi64(lo, static_cast<int>(off)), mask_v);
            d = _mm256_add_epi64(d, min_d_v);
            __m256i v = prefix_sum_epi64(d, carry);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), v);
        }
        return;
    }

    for (uint32_t g = 0; g < 64; ++g) {
        const uint32_t bit_pos = g * bw;
        const uint32_t w = bit_pos >> 6;
        const uint32_t off = bit_pos & 63;
        const bool cross = (off + bw > 64);
        __m256i lo = _mm256_loadu_si256(src_v + w);
        __m256i hi = _mm256_loadu_si256(src_v + w + (cross ? 1 : 0));
        __m256i s_lo = _mm256_srli_epi64(lo, static_cast<int>(off));
        __m256i s_hi = _mm256_slli_epi64(hi, static_cast<int>(cross ? (64 - off) : 64));
        __m256i d = _mm256_and_si256(_mm256_or_si256(s_lo, s_hi), mask_v);
        d = _mm256_add_epi64(d, min_d_v);
        __m256i v = prefix_sum_epi64(d, carry);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), v);
    }
}

inline void unpack_bp256_dod_avx2(const uint8_t* src, uint8_t bw, __m256i min_dd_v,
                                  __m256i& carry_d, __m256i& carry_v, int64_t* dst) {
    const auto* src_v = reinterpret_cast<const __m256i*>(src);
    const uint64_t mask_s = (bw >= 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
    const __m256i mask_v = _mm256_set1_epi64x(static_cast<long long>(mask_s));

    for (uint32_t g = 0; g < 64; ++g) {
        __m256i dd;
        if (bw == 0) {
            dd = min_dd_v;
        } else if (bw == 64) {
            dd = _mm256_add_epi64(_mm256_loadu_si256(src_v + g), min_dd_v);
        } else {
            const uint32_t bit_pos = g * bw;
            const uint32_t w = bit_pos >> 6;
            const uint32_t off = bit_pos & 63;
            const bool cross = (off + bw > 64);
            __m256i lo = _mm256_loadu_si256(src_v + w);
            __m256i hi = _mm256_loadu_si256(src_v + w + (cross ? 1 : 0));
            __m256i s_lo = _mm256_srli_epi64(lo, static_cast<int>(off));
            __m256i s_hi = _mm256_slli_epi64(hi, static_cast<int>(cross ? (64 - off) : 64));
            dd = _mm256_add_epi64(_mm256_and_si256(_mm256_or_si256(s_lo, s_hi), mask_v), min_dd_v);
        }
        __m256i d = prefix_sum_epi64(dd, carry_d);
        __m256i v = prefix_sum_epi64(d, carry_v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + g * 4), v);
    }
}

} // namespace

void decode_for_bp_block_avx2(const uint8_t* src, const BlockMeta& meta, int64_t* dst) {
    if (!(meta.flags & 1)) {
        decode_for_bp_block_scalar(src, meta, dst);
        return;
    }
    const __m256i base_v = _mm256_set1_epi64x(meta.base);
    const size_t mb_bytes = static_cast<size_t>(meta.bit_width) * 32;
    for (int mb = 0; mb < 4; ++mb) {
        unpack_bp256_add_base_avx2(src + mb * mb_bytes, meta.bit_width, base_v, dst + mb * 256);
    }
}

void decode_delta_for_bp_block_avx2(const uint8_t* src, const BlockMeta& meta, int64_t* dst) {
    if (!(meta.flags & 1)) {
        decode_delta_for_bp_block_scalar(src, meta, dst);
        return;
    }
    const __m256i min_d_v = _mm256_set1_epi64x(meta.aux);
    // Stored delta[0] == 0 -> decoded d[0] == min_d. Initializing carry = base - min_d yields dst[0] == base.
    const uint64_t init_carry = static_cast<uint64_t>(meta.base) - static_cast<uint64_t>(meta.aux);
    __m256i carry = _mm256_set1_epi64x(static_cast<long long>(init_carry));
    const size_t mb_bytes = static_cast<size_t>(meta.bit_width) * 32;
    for (int mb = 0; mb < 4; ++mb) {
        unpack_bp256_delta_avx2(src + mb * mb_bytes, meta.bit_width, min_d_v, carry, dst + mb * 256);
    }
}

void decode_dod_for_bp_block_avx2(const uint8_t* src, const BlockMeta& meta, int64_t* dst) {
    if (!(meta.flags & 1)) {
        decode_dod_for_bp_block_scalar(src, meta, dst);
        return;
    }
    int64_t min_dd = 0;
    std::memcpy(&min_dd, src, sizeof(int64_t));
    const uint8_t* payload = src + 8;

    const __m256i min_dd_v = _mm256_set1_epi64x(min_dd);
    // Notice dod[0] == 0, dod[1] == 0 -> decoded dd[0] = dd[1] = min_dd.
    // We can cleanly unpack all 4 mini-blocks using carry_d=0, carry_v=0? Wait: easier & exact:
    // Decode mb 0 with scalar-fix for slots 0..3 or set carries for slot 0..1!
    // Check: if carry_d starts at (first_delta - 2*min_dd), then after slot 0: d0 = first_delta - min_dd,
    // after slot 1: d1 = first_delta, after slot 2: d2 = first_delta + dd2!
    // Then carry_v would need (base - d0 - d1) = base - 2*first_delta + min_dd!
    // Let's verify:
    //   slot 0: v0 = (base - 2*fd + min_dd) + (fd - min_dd) = base - fd   (overwrite with dst[0]=base!)
    //   slot 1: v1 = (base - fd) + fd = base                              (Wait: off by fd! We want v1 = base + fd!)
    // Fix: overwrite dst[0]=base and dst[1]=base+first_delta, and initialize carry_v = base - first_delta + min_dd?
    // Check:
    //   slot 0: v0 = carry_v0 + (fd - min_dd) = base - fd + min_dd + fd - min_dd = base
    //   slot 1: v1 = v0 + fd = base + fd  (EXACT!)
    //   slot 2: v2 = v1 + (fd + dd2) = base + fd + d2  (EXACT!)
    // OMG! BOTH slot 0 AND slot 1 are EXACT with ZERO overwrites!
    // Double-check algebraically:
    //   init carry_d = first_delta - 2*min_dd
    //   dd[0] = min_dd  => d[0] = carry_d + min_dd = first_delta - min_dd
    //   dd[1] = min_dd  => d[1] = d[0] + min_dd = first_delta
    //   dd[2] = true_dd2 => d[2] = d[1] + true_dd2 = first_delta + true_dd2 = true_d2!
    //   init carry_v = base - first_delta + min_dd
    //   v[0] = carry_v + d[0] = (base - fd + min_dd) + (fd - min_dd) = base = src[0]!
    //   v[1] = v[0] + d[1] = base + fd = src[1]!
    //   v[2] = v[1] + d[2] = src[1] + true_d2 = src[2]!
    //   All in uint64_t modular arithmetic -> ZERO UB!
    const uint64_t fd_u = static_cast<uint64_t>(meta.aux);
    const uint64_t mdd_u = static_cast<uint64_t>(min_dd);
    const uint64_t init_cd = fd_u - mdd_u - mdd_u;
    const uint64_t init_cv = static_cast<uint64_t>(meta.base) - fd_u + mdd_u;

    __m256i carry_d = _mm256_set1_epi64x(static_cast<long long>(init_cd));
    __m256i carry_v = _mm256_set1_epi64x(static_cast<long long>(init_cv));
    const size_t mb_bytes = static_cast<size_t>(meta.bit_width) * 32;
    for (int mb = 0; mb < 4; ++mb) {
        unpack_bp256_dod_avx2(payload + mb * mb_bytes, meta.bit_width, min_dd_v, carry_d, carry_v, dst + mb * 256);
    }
}

} // namespace mkdb
