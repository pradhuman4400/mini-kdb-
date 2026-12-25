#pragma once

#include "mkdb/types.hpp"
#include "mkdb/codec.hpp"
#include "mkdb/platform.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mkdb {

// On-disk 128-byte aligned header for every <col>.col file
struct alignas(64) ColumnHeader {
    char     magic[8];          // "MKDBCOL1"
    uint32_t version;           // kFormatVersion
    uint8_t  dtype;             // DType
    uint8_t  encoding;          // Encoding
    uint8_t  code_width;        // for Symbol Dict: 1, 2, or 4 bytes; else 0
    uint8_t  reserved0;
    uint32_t flags;             // ColumnFlags
    uint32_t block_size;        // kBlockSize (1024)
    uint64_t row_count;
    uint64_t block_count;
    uint64_t data_offset;       // page/cacheline aligned offset to data/payload
    uint64_t meta_offset;       // offset to BlockMeta array (0 if RAW)
    uint64_t zone_offset;       // offset to ZoneMapEntry array (0 if absent)
    uint64_t uncompressed_bytes;// logical uncompressed size (for BW reporting)
    uint64_t compressed_bytes;  // physical payload + metadata bytes on disk
    union { int64_t i64; double f64; } global_min;
    union { int64_t i64; double f64; } global_max;
    double   scale;             // reserved for scaled decimals (1.0 default)
    uint64_t checksum;          // FNV-1a of payload or header fields
    uint8_t  pad[8];
};
static_assert(sizeof(ColumnHeader) == 128, "ColumnHeader must be 128 bytes");

// Symbol dictionary file format (<col>.dict)
struct DictionaryHeader {
    char     magic[8];          // "MKDBDIC1"
    uint32_t version;
    uint32_t sym_count;
    uint64_t offsets_offset;    // sym_count+1 uint32_t offsets into arena
    uint64_t arena_offset;      // contiguous UTF-8 bytes
    uint64_t arena_bytes;
};

// Symbol dictionary (in-memory lookup backed by mmap or builder vector)
class SymbolDictionary {
public:
    SymbolDictionary() = default;

    // Builder API
    uint32_t intern(std::string_view sym);
    void save(const std::string& path) const;

    // Reader API (mmap-backed)
    void load(const std::string& path);

    uint32_t size() const noexcept { return static_cast<uint32_t>(symbols_.size()); }
    std::string_view get(uint32_t id) const { return symbols_[id]; }
    bool find(std::string_view sym, uint32_t& out_id) const;
    int32_t find_or_neg(std::string_view sym) const;
    const std::vector<std::string>& all() const noexcept { return symbols_; }

private:
    std::vector<std::string> symbols_;
    std::unordered_map<std::string, uint32_t> lookup_;
};

// Optional kdb+-style parted attribute index (<col>.part)
// For tables sorted by (sym, time), stores contiguous [start_row, end_row) for each sym_id.
struct PartedEntry {
    uint64_t start_row;
    uint64_t end_row;
};

class PartedIndex {
public:
    bool loaded() const noexcept { return !entries_.empty(); }
    void load(const std::string& path);
    void save(const std::string& path) const;
    void set(std::vector<PartedEntry> entries) { entries_ = std::move(entries); }
    PartedEntry range(uint32_t sym_id) const {
        if (sym_id >= entries_.size()) return {0, 0};
        return entries_[sym_id];
    }
    const std::vector<PartedEntry>& entries() const noexcept { return entries_; }
private:
    std::vector<PartedEntry> entries_;
};

// Read-only memory-mapped column view
class Column {
public:
    Column() = default;

    static Column open(const std::string& name, const std::string& col_path,
                       const std::string& dict_path = "",
                       const std::string& part_path = "");

    const std::string& name() const noexcept { return name_; }
    const ColumnHeader& header() const noexcept { return *header_; }
    DType dtype() const noexcept { return static_cast<DType>(header_->dtype); }
    Encoding encoding() const noexcept { return static_cast<Encoding>(header_->encoding); }
    uint64_t row_count() const noexcept { return header_->row_count; }
    uint64_t block_count() const noexcept { return header_->block_count; }
    uint8_t code_width() const noexcept { return header_->code_width; }
    uint32_t flags() const noexcept { return header_->flags; }
    bool is_sorted() const noexcept { return (header_->flags & kColFlagSorted) != 0; }
    bool is_scaled() const noexcept { return (header_->flags & kColFlagScaled) != 0; }
    double scale() const noexcept { return header_->scale; }
    bool is_parted() const noexcept { return parted_.loaded(); }
    uint64_t file_size() const noexcept { return file_.size(); }
    uint64_t uncompressed_bytes() const noexcept { return header_->uncompressed_bytes; }
    uint64_t compressed_bytes() const noexcept { return header_->compressed_bytes; }

    // Raw zero-copy data pointers (valid when encoding == Raw or Dict codes)
    const uint8_t* raw_bytes() const noexcept { return file_.data() + header_->data_offset; }
    const double*  as_double() const noexcept { return reinterpret_cast<const double*>(raw_bytes()); }
    const int64_t* as_i64() const noexcept { return reinterpret_cast<const int64_t*>(raw_bytes()); }
    const uint32_t* as_u32() const noexcept { return reinterpret_cast<const uint32_t*>(raw_bytes()); }
    const uint16_t* as_u16() const noexcept { return reinterpret_cast<const uint16_t*>(raw_bytes()); }
    const uint8_t* as_u8() const noexcept { return raw_bytes(); }

    // Encoded block metadata & zone maps
    const BlockMeta* block_meta() const noexcept {
        if (header_->meta_offset == 0) return nullptr;
        return reinterpret_cast<const BlockMeta*>(file_.data() + header_->meta_offset);
    }
    const ZoneMapEntry* zone_maps() const noexcept {
        if (header_->zone_offset == 0) return nullptr;
        return reinterpret_cast<const ZoneMapEntry*>(file_.data() + header_->zone_offset);
    }
    const uint8_t* block_payload(uint64_t block_idx) const noexcept {
        return raw_bytes() + block_meta()[block_idx].byte_offset;
    }

    // Decode a single block into caller-supplied dst (length >= kBlockSize)
    void decode_block_i64(uint64_t block_idx, int64_t* dst, Backend backend = Backend::Avx2) const {
        if (encoding() == Encoding::Raw) {
            const int64_t* src = as_i64() + (block_idx << kBlockShift);
            uint64_t rem = row_count() - (block_idx << kBlockShift);
            uint64_t n = rem < kBlockSize ? rem : kBlockSize;
            for (uint64_t i = 0; i < n; ++i) dst[i] = src[i];
            return;
        }
        mkdb::decode_block_i64(encoding(), block_payload(block_idx), block_meta()[block_idx], dst, backend);
    }

    // Access single int64 value at row `idx` (fast for RAW, decodes block for compressed)
    int64_t get_i64_at(uint64_t idx, Backend backend = Backend::Avx2) const;
    double  get_double_at(uint64_t idx) const { return as_double()[idx]; }
    uint32_t get_sym_code_at(uint64_t idx) const {
        if (code_width() == 1) return as_u8()[idx];
        if (code_width() == 2) return as_u16()[idx];
        return as_u32()[idx];
    }

    // Binary search on sorted int64 / timestamp column: first row with col[row] >= target
    uint64_t lower_bound_i64(int64_t target, Backend backend = Backend::Avx2) const;
    // First row with col[row] > target
    uint64_t upper_bound_i64(int64_t target, Backend backend = Backend::Avx2) const;

    const SymbolDictionary& dict() const noexcept { return dict_; }
    const PartedIndex& parted() const noexcept { return parted_; }

    void prefetch() const { file_.prefetch(); }

private:
    std::string         name_;
    MappedFile          file_;
    const ColumnHeader* header_ = nullptr;
    SymbolDictionary    dict_;
    PartedIndex         parted_;
};

// Streaming writers for creating on-disk columns without holding full table in RAM
class RawColumnWriter {
public:
    RawColumnWriter(const std::string& path, DType dtype, uint64_t row_count,
                    uint32_t flags = 0, uint8_t code_width = 0);
    ~RawColumnWriter();

    void write_rows(const void* data, uint64_t count);
    void finalize();

private:
    std::string path_;
    DType       dtype_;
    uint64_t    row_count_ = 0;
    uint64_t    written_   = 0;
    uint32_t    flags_     = 0;
    uint8_t     code_width_= 0;
    size_t      elem_size_ = 0;
    uint64_t    data_offset_ = 0;
    uint64_t    zone_offset_ = 0;
    FILE*       fp_ = nullptr;
    std::vector<ZoneMapEntry> zones_;
    double      gmin_f64_ = 0.0, gmax_f64_ = 0.0;
    int64_t     gmin_i64_ = 0, gmax_i64_ = 0;
    bool        has_val_ = false;
    bool        finalized_ = false;
    // Block accumulator for zone map tracking across partial writes
    uint64_t    in_block_ = 0;
    double      bmin_f64_ = 0.0, bmax_f64_ = 0.0;
    int64_t     bmin_i64_ = 0, bmax_i64_ = 0;
};

class EncodedColumnWriter {
public:
    EncodedColumnWriter(const std::string& path, DType dtype, Encoding enc,
                        uint64_t row_count, uint32_t flags = 0, double scale = 1.0);
    ~EncodedColumnWriter();

    void write_rows(const int64_t* data, uint64_t count);
    void finalize();

private:
    void flush_block();

    std::string path_;
    DType       dtype_;
    Encoding    enc_;
    uint64_t    row_count_ = 0;
    uint64_t    written_   = 0;
    uint32_t    flags_     = 0;
    double      scale_     = 1.0;
    uint64_t    data_offset_ = 0;
    FILE*       fp_ = nullptr;
    std::vector<int64_t>      block_buf_;
    std::vector<uint8_t>      scratch_;
    std::vector<BlockMeta>    metas_;
    std::vector<ZoneMapEntry> zones_;
    uint64_t    payload_bytes_ = 0;
    int64_t     gmin_i64_ = 0, gmax_i64_ = 0;
    bool        has_val_ = false;
    bool        finalized_ = false;
};

} // namespace mkdb
