#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <string>
#include <stdexcept>
#include <string_view>

namespace mkdb {

constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kBlockSize = 1024;           // rows per compression/zone-map block (power of 2)
constexpr uint32_t kBlockShift = 10;            // log2(1024)
constexpr uint32_t kBlockMask = kBlockSize - 1;
constexpr size_t   kCacheLine = 64;
constexpr size_t   kPageSize = 4096;

constexpr char kTableMagic[8]  = {'M','K','D','B','T','B','L','1'};
constexpr char kColumnMagic[8] = {'M','K','D','B','C','O','L','1'};
constexpr char kDictMagic[8]   = {'M','K','D','B','D','I','C','1'};

enum class DType : uint8_t {
    Int64       = 0,
    Double      = 1,
    Uint32      = 2,
    Uint16      = 3,
    Uint8       = 4,
    TimestampNs = 5, // int64 nanoseconds since epoch
    Symbol      = 6, // dictionary-encoded uint8/uint16/uint32 codes
};

enum class Encoding : uint8_t {
    Raw        = 0, // contiguous 64-byte aligned array
    ForBp      = 1, // block-wise Frame-of-Reference + bit-packing (unsigned/int64)
    DeltaForBp = 2, // block-wise Delta + Frame-of-Reference + bit-packing (int64/ts)
    DodForBp   = 3, // block-wise Delta-of-Delta + FOR + bit-packing (int64/ts)
    Dict       = 4, // dictionary codes (uint8/uint16/uint32) + dictionary file
};

enum ColumnFlags : uint32_t {
    kColFlagNone     = 0,
    kColFlagSorted   = 1u << 0, // monotonically non-decreasing
    kColFlagScaled   = 1u << 1, // stored int64 represents double / scale
    kColFlagParted   = 1u << 2, // symbol-parted table has .part index
};

enum class Backend : uint8_t {
    Scalar  = 0, // strict scalar C++ (-fno-tree-vectorize)
    AutoVec = 1, // compiler auto-vectorized C++ (-O3 -march=native)
    Avx2    = 2, // hand-written AVX2 + FMA + BMI2 intrinsics
    Avx512  = 3, // compile-guarded AVX-512F path (falls back to AVX2 if absent)
    MtAvx2  = 4, // multi-threaded AVX2 across hardware threads
};

inline const char* dtype_name(DType t) {
    switch (t) {
        case DType::Int64:       return "int64";
        case DType::Double:      return "double";
        case DType::Uint32:      return "uint32";
        case DType::Uint16:      return "uint16";
        case DType::Uint8:       return "uint8";
        case DType::TimestampNs: return "timestamp_ns";
        case DType::Symbol:      return "symbol";
    }
    return "unknown";
}

inline const char* encoding_name(Encoding e) {
    switch (e) {
        case Encoding::Raw:        return "RAW";
        case Encoding::ForBp:      return "FOR_BP";
        case Encoding::DeltaForBp: return "DELTA_FOR_BP";
        case Encoding::DodForBp:   return "DOD_FOR_BP";
        case Encoding::Dict:       return "DICT";
    }
    return "UNKNOWN";
}

inline const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Scalar:  return "scalar";
        case Backend::AutoVec: return "autovec";
        case Backend::Avx2:    return "avx2";
        case Backend::Avx512:  return "avx512";
        case Backend::MtAvx2:  return "mt_avx2";
    }
    return "unknown";
}

inline Backend parse_backend(std::string_view s) {
    if (s == "scalar") return Backend::Scalar;
    if (s == "autovec" || s == "auto") return Backend::AutoVec;
    if (s == "avx2" || s == "simd") return Backend::Avx2;
    if (s == "avx512") return Backend::Avx512;
    if (s == "mt" || s == "mt_avx2" || s == "parallel") return Backend::MtAvx2;
    throw std::invalid_argument("Unknown backend: " + std::string(s));
}

inline size_t dtype_size(DType t) {
    switch (t) {
        case DType::Int64:       return 8;
        case DType::Double:      return 8;
        case DType::Uint32:      return 4;
        case DType::Uint16:      return 2;
        case DType::Uint8:       return 1;
        case DType::TimestampNs: return 8;
        case DType::Symbol:      return 8; // logical uncompressed ticker width (char[8])
    }
    return 0;
}

inline size_t align_up(size_t n, size_t alignment) {
    return (n + alignment - 1) & ~(alignment - 1);
}

inline uint64_t num_blocks(uint64_t rows) {
    return (rows + kBlockSize - 1) >> kBlockShift;
}

// Fast FNV-1a 64-bit checksum for header/integrity checks
inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

enum class CmpOp : uint8_t {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
};

inline const char* cmp_op_name(CmpOp op) {
    switch (op) {
        case CmpOp::Eq: return "=";
        case CmpOp::Ne: return "!=";
        case CmpOp::Lt: return "<";
        case CmpOp::Le: return "<=";
        case CmpOp::Gt: return ">";
        case CmpOp::Ge: return ">=";
    }
    return "?";
}

struct AggResult {
    double   sum   = 0.0;
    double   min_v = 0.0;
    double   max_v = 0.0;
    uint64_t count = 0;
    double mean() const { return count ? (sum / static_cast<double>(count)) : 0.0; }
};

struct FullAggResult {
    double   ref     = 0.0; // shift origin for numerically stable variance
    double   sum_d   = 0.0; // sum(price - ref)
    double   sum_d2  = 0.0; // sum((price - ref)^2)
    double   sum     = 0.0; // sum(price)
    double   min_v   = 0.0;
    double   max_v   = 0.0;
    double   pv_sum  = 0.0;
    double   vol_sum = 0.0;
    uint64_t count   = 0;

    double mean() const { return count ? (ref + sum_d / static_cast<double>(count)) : 0.0; }
    double variance(int ddof = 0) const {
        if (count <= static_cast<uint64_t>(ddof)) return 0.0;
        double m_d = sum_d / static_cast<double>(count);
        double ss = sum_d2 - m_d * sum_d;
        if (ss < 0.0) ss = 0.0;
        return ss / static_cast<double>(count - static_cast<uint64_t>(ddof));
    }
    double stddev(int ddof = 0) const { return std::sqrt(variance(ddof)); }
    double vwap() const { return vol_sum > 0.0 ? (pv_sum / vol_sum) : 0.0; }
};

struct IntAggResult {
    int64_t  min_v = 0;
    int64_t  max_v = 0;
    double   sum   = 0.0; // exact up to 2^53; avoids int64 overflow on 100M * 1e6
    uint64_t count = 0;
    double mean() const { return count ? (sum / static_cast<double>(count)) : 0.0; }
};

struct VwapResult {
    double   pv_sum  = 0.0;
    double   vol_sum = 0.0;
    uint64_t count   = 0;
    double vwap() const { return vol_sum > 0.0 ? (pv_sum / vol_sum) : 0.0; }
};

struct OhlcvBar {
    int64_t  bar_ts   = 0;
    uint32_t sym_id   = 0;
    uint32_t trades   = 0;
    double   open     = 0.0;
    double   high     = 0.0;
    double   low      = 0.0;
    double   close    = 0.0;
    double   volume   = 0.0;
    double   pv_sum   = 0.0;
    double vwap() const { return volume > 0.0 ? (pv_sum / volume) : 0.0; }
};

struct AjSummary {
    uint64_t matched      = 0;
    uint64_t unmatched    = 0;
    double   mid_sum      = 0.0;
    double   spread_sum   = 0.0;
    double   eff_half_sum = 0.0; // sum(|trade_price - mid|)
    double avg_mid() const { return matched ? mid_sum / static_cast<double>(matched) : 0.0; }
    double avg_spread() const { return matched ? spread_sum / static_cast<double>(matched) : 0.0; }
    double avg_eff_half() const { return matched ? eff_half_sum / static_cast<double>(matched) : 0.0; }
};

} // namespace mkdb
