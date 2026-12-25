#pragma once

#include "mkdb/types.hpp"
#include <cstdint>
#include <cstddef>

namespace mkdb {

// Block metadata (32 bytes, 2 entries per 64B cache line)
struct BlockMeta {
    uint64_t byte_offset; // offset from start of column payload section
    int64_t  base;        // FOR: min_val | DELTA_FOR: first_val | DOD_FOR: first_val
    int64_t  aux;         // FOR: max_val | DELTA_FOR: min_delta | DOD_FOR: first_delta
    uint8_t  bit_width;   // 0..64 bits per value (BP256 for full 1024-row blocks)
    uint8_t  flags;       // bit 0: full 1024-row BP256 block; 0 = tail block (scalar packed)
    uint16_t count;       // number of logical rows in block (1..1024)
    uint32_t byte_size;   // compressed payload size of this block in bytes
};
static_assert(sizeof(BlockMeta) == 32, "BlockMeta must be 32 bytes");

// Zone-map entry per block (16 bytes, 4 entries per 64B cache line)
struct ZoneMapEntry {
    union {
        int64_t i64;
        double  f64;
    } min_val;
    union {
        int64_t i64;
        double  f64;
    } max_val;
};
static_assert(sizeof(ZoneMapEntry) == 16, "ZoneMapEntry must be 16 bytes");

// Helper: bit width needed to represent unsigned value v (0..64)
inline uint8_t bits_required_u64(uint64_t v) {
    if (v == 0) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint8_t>(64 - __builtin_clzll(v));
#else
    uint8_t b = 0;
    while (v) { ++b; v >>= 1; }
    return b;
#endif
}

// Compute compressed payload bytes for a block of `count` elements at bit width `bw`.
// Full blocks (count == kBlockSize) use 4-lane SIMD-BP256 (4 * 256 elements = 4 * bw * 32 bytes).
// Tail blocks use byte-aligned bit-packing.
inline uint32_t encoded_block_bytes(Encoding enc, uint16_t count, uint8_t bw) {
    uint32_t header = (enc == Encoding::DodForBp) ? 8u : 0u; // stores min_dod (int64) for DoD
    if (bw == 0) return header;
    if (count == kBlockSize) {
        // 4 mini-blocks of 256 rows; each mini-block stores bw vectors of 4 x uint64_t (32 bytes)
        return header + 4u * static_cast<uint32_t>(bw) * 32u;
    }
    uint64_t total_bits = static_cast<uint64_t>(count) * static_cast<uint64_t>(bw);
    return header + static_cast<uint32_t>((total_bits + 7u) >> 3);
}

// -------- Encoders (output buffer must hold encoded_block_bytes + headroom) --------
// Encode up to kBlockSize int64 values into dst; populates meta and zone.
// Returns bytes written to dst.
size_t encode_for_bp_block(const int64_t* src, uint16_t count, uint8_t* dst,
                           BlockMeta& meta, ZoneMapEntry& zone);

size_t encode_delta_for_bp_block(const int64_t* src, uint16_t count, uint8_t* dst,
                                 BlockMeta& meta, ZoneMapEntry& zone);

size_t encode_dod_for_bp_block(const int64_t* src, uint16_t count, uint8_t* dst,
                               BlockMeta& meta, ZoneMapEntry& zone);

// -------- Strict Scalar Decoders (compiled with -fno-tree-vectorize) --------
void decode_for_bp_block_scalar(const uint8_t* src, const BlockMeta& meta, int64_t* dst);
void decode_delta_for_bp_block_scalar(const uint8_t* src, const BlockMeta& meta, int64_t* dst);
void decode_dod_for_bp_block_scalar(const uint8_t* src, const BlockMeta& meta, int64_t* dst);

// -------- AVX2 Decoders (compiled with -mavx2 -mfma -mbmi2) --------
void decode_for_bp_block_avx2(const uint8_t* src, const BlockMeta& meta, int64_t* dst);
void decode_delta_for_bp_block_avx2(const uint8_t* src, const BlockMeta& meta, int64_t* dst);
void decode_dod_for_bp_block_avx2(const uint8_t* src, const BlockMeta& meta, int64_t* dst);

// Dispatch helper
inline void decode_block_i64(Encoding enc, const uint8_t* src, const BlockMeta& meta,
                             int64_t* dst, Backend backend) {
    bool use_avx2 = (backend == Backend::Avx2 || backend == Backend::Avx512 ||
                     backend == Backend::MtAvx2 || backend == Backend::AutoVec);
    switch (enc) {
        case Encoding::ForBp:
            if (use_avx2) decode_for_bp_block_avx2(src, meta, dst);
            else          decode_for_bp_block_scalar(src, meta, dst);
            break;
        case Encoding::DeltaForBp:
            if (use_avx2) decode_delta_for_bp_block_avx2(src, meta, dst);
            else          decode_delta_for_bp_block_scalar(src, meta, dst);
            break;
        case Encoding::DodForBp:
            if (use_avx2) decode_dod_for_bp_block_avx2(src, meta, dst);
            else          decode_dod_for_bp_block_scalar(src, meta, dst);
            break;
        default:
            break;
    }
}

} // namespace mkdb
