#include "mkdb/codec.hpp"
#include <cstring>
#include <algorithm>

namespace mkdb {

namespace {

inline uint64_t mask_for_bw(uint8_t bw) {
    return (bw >= 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
}

// Pack 256 uint64 values into 4-lane SIMD-BP256 layout: bw * 4 uint64 words.
void pack_bp256(const uint64_t* vals, uint8_t bw, uint8_t* dst) {
    if (bw == 0) return;
    if (bw == 64) {
        std::memcpy(dst, vals, 256 * sizeof(uint64_t));
        return;
    }
    const size_t total_words = static_cast<size_t>(bw) * 4;
    auto* words = reinterpret_cast<uint64_t*>(dst);
    std::memset(words, 0, total_words * sizeof(uint64_t));
    const uint64_t mask = mask_for_bw(bw);

    for (uint32_t g = 0; g < 64; ++g) {
        const uint32_t bit_pos = g * bw;
        const uint32_t w = bit_pos >> 6;
        const uint32_t off = bit_pos & 63;
        const bool cross = (off + bw > 64);
        const uint32_t hi_shift = 64 - off;
        for (uint32_t l = 0; l < 4; ++l) {
            const uint64_t v = vals[g * 4 + l] & mask;
            words[w * 4 + l] |= (v << off);
            if (cross) {
                words[(w + 1) * 4 + l] |= (v >> hi_shift);
            }
        }
    }
}

// Scalar unpack 256 values from 4-lane SIMD-BP256 layout.
void unpack_bp256_scalar(const uint8_t* src, uint8_t bw, uint64_t* out) {
    if (bw == 0) {
        std::memset(out, 0, 256 * sizeof(uint64_t));
        return;
    }
    if (bw == 64) {
        std::memcpy(out, src, 256 * sizeof(uint64_t));
        return;
    }
    const auto* words = reinterpret_cast<const uint64_t*>(src);
    const uint64_t mask = mask_for_bw(bw);
    for (uint32_t g = 0; g < 64; ++g) {
        const uint32_t bit_pos = g * bw;
        const uint32_t w = bit_pos >> 6;
        const uint32_t off = bit_pos & 63;
        const bool cross = (off + bw > 64);
        const uint32_t hi_shift = 64 - off;
        for (uint32_t l = 0; l < 4; ++l) {
            uint64_t v = words[w * 4 + l] >> off;
            if (cross) {
                v |= (words[(w + 1) * 4 + l] << hi_shift);
            }
            out[g * 4 + l] = v & mask;
        }
    }
}

// Sequential bit-packer for partial tail blocks (count < kBlockSize).
void pack_tail_bits(const uint64_t* vals, uint16_t count, uint8_t bw, uint8_t* dst) {
    if (bw == 0) return;
    if (bw == 64) {
        std::memcpy(dst, vals, static_cast<size_t>(count) * sizeof(uint64_t));
        return;
    }
    const size_t nbytes = (static_cast<size_t>(count) * bw + 7) >> 3;
    std::memset(dst, 0, nbytes);
    const uint64_t mask = mask_for_bw(bw);
    uint64_t bit_pos = 0;
    for (uint16_t i = 0; i < count; ++i) {
        uint64_t v = vals[i] & mask;
        uint32_t rem = bw;
        while (rem > 0) {
            size_t byte_idx = static_cast<size_t>(bit_pos >> 3);
            uint32_t bit_off = static_cast<uint32_t>(bit_pos & 7);
            uint32_t take = std::min(rem, 8u - bit_off);
            dst[byte_idx] |= static_cast<uint8_t>((v & ((1u << take) - 1u)) << bit_off);
            v >>= take;
            bit_pos += take;
            rem -= take;
        }
    }
}

void unpack_tail_bits(const uint8_t* src, uint16_t count, uint8_t bw, uint64_t* out) {
    if (bw == 0) {
        std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint64_t));
        return;
    }
    if (bw == 64) {
        std::memcpy(out, src, static_cast<size_t>(count) * sizeof(uint64_t));
        return;
    }
    uint64_t bit_pos = 0;
    for (uint16_t i = 0; i < count; ++i) {
        uint64_t v = 0;
        uint32_t got = 0;
        uint32_t rem = bw;
        while (rem > 0) {
            size_t byte_idx = static_cast<size_t>(bit_pos >> 3);
            uint32_t bit_off = static_cast<uint32_t>(bit_pos & 7);
            uint32_t take = std::min(rem, 8u - bit_off);
            uint64_t chunk = (static_cast<uint64_t>(src[byte_idx]) >> bit_off) & ((1u << take) - 1u);
            v |= (chunk << got);
            got += take;
            bit_pos += take;
            rem -= take;
        }
        out[i] = v;
    }
}

} // namespace

// ======================== ENCODERS ========================

size_t encode_for_bp_block(const int64_t* src, uint16_t count, uint8_t* dst,
                           BlockMeta& meta, ZoneMapEntry& zone) {
    if (count == 0) return 0;
    int64_t mn = src[0], mx = src[0];
    for (uint16_t i = 1; i < count; ++i) {
        if (src[i] < mn) mn = src[i];
        if (src[i] > mx) mx = src[i];
    }
    const uint64_t range = static_cast<uint64_t>(mx) - static_cast<uint64_t>(mn);
    const uint8_t bw = bits_required_u64(range);

    uint64_t vals[kBlockSize];
    const uint64_t base_u = static_cast<uint64_t>(mn);
    for (uint16_t i = 0; i < count; ++i) {
        vals[i] = static_cast<uint64_t>(src[i]) - base_u;
    }

    if (count == kBlockSize) {
        const size_t mb_bytes = static_cast<size_t>(bw) * 32;
        for (int mb = 0; mb < 4; ++mb) {
            pack_bp256(vals + mb * 256, bw, dst + mb * mb_bytes);
        }
        meta.flags = 1;
    } else {
        pack_tail_bits(vals, count, bw, dst);
        meta.flags = 0;
    }

    const uint32_t bytes = encoded_block_bytes(Encoding::ForBp, count, bw);
    meta.byte_offset = 0; // caller fills
    meta.base = mn;
    meta.aux = mx;
    meta.bit_width = bw;
    meta.count = count;
    meta.byte_size = bytes;
    zone.min_val.i64 = mn;
    zone.max_val.i64 = mx;
    return bytes;
}

size_t encode_delta_for_bp_block(const int64_t* src, uint16_t count, uint8_t* dst,
                                 BlockMeta& meta, ZoneMapEntry& zone) {
    if (count == 0) return 0;
    int64_t mn = src[0], mx = src[0];
    int64_t deltas[kBlockSize];
    int64_t min_d = 0, max_d = 0;

    if (count > 1) {
        min_d = max_d = static_cast<int64_t>(static_cast<uint64_t>(src[1]) - static_cast<uint64_t>(src[0]));
        for (uint16_t i = 1; i < count; ++i) {
            if (src[i] < mn) mn = src[i];
            if (src[i] > mx) mx = src[i];
            int64_t d = static_cast<int64_t>(static_cast<uint64_t>(src[i]) - static_cast<uint64_t>(src[i - 1]));
            deltas[i] = d;
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
        }
    }
    // Encode deltas[0] = min_d so stored offset[0] == 0 and doesn't widen bit-width.
    deltas[0] = min_d;

    const uint64_t range = static_cast<uint64_t>(max_d) - static_cast<uint64_t>(min_d);
    const uint8_t bw = (count <= 1) ? 0 : bits_required_u64(range);

    uint64_t vals[kBlockSize];
    const uint64_t min_du = static_cast<uint64_t>(min_d);
    for (uint16_t i = 0; i < count; ++i) {
        vals[i] = static_cast<uint64_t>(deltas[i]) - min_du;
    }

    if (count == kBlockSize) {
        const size_t mb_bytes = static_cast<size_t>(bw) * 32;
        for (int mb = 0; mb < 4; ++mb) {
            pack_bp256(vals + mb * 256, bw, dst + mb * mb_bytes);
        }
        meta.flags = 1;
    } else {
        pack_tail_bits(vals, count, bw, dst);
        meta.flags = 0;
    }

    const uint32_t bytes = encoded_block_bytes(Encoding::DeltaForBp, count, bw);
    meta.byte_offset = 0;
    meta.base = src[0];
    meta.aux = min_d;
    meta.bit_width = bw;
    meta.count = count;
    meta.byte_size = bytes;
    zone.min_val.i64 = mn;
    zone.max_val.i64 = mx;
    return bytes;
}

size_t encode_dod_for_bp_block(const int64_t* src, uint16_t count, uint8_t* dst,
                               BlockMeta& meta, ZoneMapEntry& zone) {
    if (count == 0) return 0;
    int64_t mn = src[0], mx = src[0];
    int64_t first_delta = 0;
    int64_t min_dd = 0, max_dd = 0;
    int64_t dods[kBlockSize];

    if (count >= 2) {
        if (src[1] < mn) mn = src[1];
        if (src[1] > mx) mx = src[1];
        first_delta = static_cast<int64_t>(static_cast<uint64_t>(src[1]) - static_cast<uint64_t>(src[0]));
    }
    if (count >= 3) {
        int64_t prev_d = first_delta;
        for (uint16_t i = 2; i < count; ++i) {
            if (src[i] < mn) mn = src[i];
            if (src[i] > mx) mx = src[i];
            int64_t d = static_cast<int64_t>(static_cast<uint64_t>(src[i]) - static_cast<uint64_t>(src[i - 1]));
            int64_t dd = static_cast<int64_t>(static_cast<uint64_t>(d) - static_cast<uint64_t>(prev_d));
            dods[i] = dd;
            if (i == 2) { min_dd = max_dd = dd; }
            else {
                if (dd < min_dd) min_dd = dd;
                if (dd > max_dd) max_dd = dd;
            }
            prev_d = d;
        }
    }
    dods[0] = min_dd;
    if (count >= 2) dods[1] = min_dd;

    const uint64_t range = static_cast<uint64_t>(max_dd) - static_cast<uint64_t>(min_dd);
    const uint8_t bw = (count <= 2) ? 0 : bits_required_u64(range);

    std::memcpy(dst, &min_dd, sizeof(int64_t));
    uint8_t* payload = dst + 8;

    uint64_t vals[kBlockSize];
    const uint64_t min_ddu = static_cast<uint64_t>(min_dd);
    for (uint16_t i = 0; i < count; ++i) {
        vals[i] = static_cast<uint64_t>(dods[i]) - min_ddu;
    }

    if (count == kBlockSize) {
        const size_t mb_bytes = static_cast<size_t>(bw) * 32;
        for (int mb = 0; mb < 4; ++mb) {
            pack_bp256(vals + mb * 256, bw, payload + mb * mb_bytes);
        }
        meta.flags = 1;
    } else {
        pack_tail_bits(vals, count, bw, payload);
        meta.flags = 0;
    }

    const uint32_t bytes = encoded_block_bytes(Encoding::DodForBp, count, bw);
    meta.byte_offset = 0;
    meta.base = src[0];
    meta.aux = first_delta;
    meta.bit_width = bw;
    meta.count = count;
    meta.byte_size = bytes;
    zone.min_val.i64 = mn;
    zone.max_val.i64 = mx;
    return bytes;
}

// ======================== STRICT SCALAR DECODERS ========================

void decode_for_bp_block_scalar(const uint8_t* src, const BlockMeta& meta, int64_t* dst) {
    const uint64_t base_u = static_cast<uint64_t>(meta.base);
    if (meta.flags & 1) {
        uint64_t tmp[256];
        const size_t mb_bytes = static_cast<size_t>(meta.bit_width) * 32;
        for (int mb = 0; mb < 4; ++mb) {
            unpack_bp256_scalar(src + mb * mb_bytes, meta.bit_width, tmp);
            int64_t* out = dst + mb * 256;
            for (int i = 0; i < 256; ++i) {
                out[i] = static_cast<int64_t>(base_u + tmp[i]);
            }
        }
    } else {
        uint64_t tmp[kBlockSize];
        unpack_tail_bits(src, meta.count, meta.bit_width, tmp);
        for (uint16_t i = 0; i < meta.count; ++i) {
            dst[i] = static_cast<int64_t>(base_u + tmp[i]);
        }
    }
}

void decode_delta_for_bp_block_scalar(const uint8_t* src, const BlockMeta& meta, int64_t* dst) {
    const uint64_t min_du = static_cast<uint64_t>(meta.aux);
    uint64_t acc = static_cast<uint64_t>(meta.base);
    dst[0] = meta.base;
    if (meta.count <= 1) return;

    if (meta.flags & 1) {
        uint64_t tmp[256];
        const size_t mb_bytes = static_cast<size_t>(meta.bit_width) * 32;
        for (int mb = 0; mb < 4; ++mb) {
            unpack_bp256_scalar(src + mb * mb_bytes, meta.bit_width, tmp);
            int64_t* out = dst + mb * 256;
            int start = (mb == 0) ? 1 : 0;
            for (int i = start; i < 256; ++i) {
                acc += tmp[i] + min_du;
                out[i] = static_cast<int64_t>(acc);
            }
        }
    } else {
        uint64_t tmp[kBlockSize];
        unpack_tail_bits(src, meta.count, meta.bit_width, tmp);
        for (uint16_t i = 1; i < meta.count; ++i) {
            acc += tmp[i] + min_du;
            dst[i] = static_cast<int64_t>(acc);
        }
    }
}

void decode_dod_for_bp_block_scalar(const uint8_t* src, const BlockMeta& meta, int64_t* dst) {
    int64_t min_dd = 0;
    std::memcpy(&min_dd, src, sizeof(int64_t));
    const uint8_t* payload = src + 8;
    const uint64_t min_ddu = static_cast<uint64_t>(min_dd);

    dst[0] = meta.base;
    if (meta.count <= 1) return;
    uint64_t cur_d = static_cast<uint64_t>(meta.aux);
    uint64_t cur_v = static_cast<uint64_t>(meta.base) + cur_d;
    dst[1] = static_cast<int64_t>(cur_v);
    if (meta.count <= 2) return;

    if (meta.flags & 1) {
        uint64_t tmp[256];
        const size_t mb_bytes = static_cast<size_t>(meta.bit_width) * 32;
        for (int mb = 0; mb < 4; ++mb) {
            unpack_bp256_scalar(payload + mb * mb_bytes, meta.bit_width, tmp);
            int64_t* out = dst + mb * 256;
            int start = (mb == 0) ? 2 : 0;
            for (int i = start; i < 256; ++i) {
                cur_d += tmp[i] + min_ddu;
                cur_v += cur_d;
                out[i] = static_cast<int64_t>(cur_v);
            }
        }
    } else {
        uint64_t tmp[kBlockSize];
        unpack_tail_bits(payload, meta.count, meta.bit_width, tmp);
        for (uint16_t i = 2; i < meta.count; ++i) {
            cur_d += tmp[i] + min_ddu;
            cur_v += cur_d;
            dst[i] = static_cast<int64_t>(cur_v);
        }
    }
}

} // namespace mkdb
