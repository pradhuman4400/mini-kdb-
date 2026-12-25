#include "mkdb/column.hpp"
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace mkdb {

// ======================== SymbolDictionary ========================

uint32_t SymbolDictionary::intern(std::string_view sym) {
    std::string key(sym);
    auto it = lookup_.find(key);
    if (it != lookup_.end()) return it->second;
    uint32_t id = static_cast<uint32_t>(symbols_.size());
    symbols_.push_back(key);
    lookup_.emplace(std::move(key), id);
    return id;
}

void SymbolDictionary::save(const std::string& path) const {
    uint32_t n = static_cast<uint32_t>(symbols_.size());
    std::vector<uint32_t> offsets(n + 1, 0);
    std::string arena;
    for (uint32_t i = 0; i < n; ++i) {
        offsets[i] = static_cast<uint32_t>(arena.size());
        arena.append(symbols_[i]);
    }
    offsets[n] = static_cast<uint32_t>(arena.size());

    DictionaryHeader hdr{};
    std::memcpy(hdr.magic, kDictMagic, 8);
    hdr.version = kFormatVersion;
    hdr.sym_count = n;
    hdr.offsets_offset = align_up(sizeof(DictionaryHeader), 8);
    hdr.arena_offset = align_up(hdr.offsets_offset + (n + 1) * sizeof(uint32_t), 8);
    hdr.arena_bytes = arena.size();

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Failed to open dict for write: " + path);
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    std::fseek(fp, static_cast<long>(hdr.offsets_offset), SEEK_SET);
    std::fwrite(offsets.data(), sizeof(uint32_t), offsets.size(), fp);
    std::fseek(fp, static_cast<long>(hdr.arena_offset), SEEK_SET);
    if (!arena.empty()) std::fwrite(arena.data(), 1, arena.size(), fp);
    std::fclose(fp);
}

void SymbolDictionary::load(const std::string& path) {
    MappedFile mf = MappedFile::open_readonly(path, false);
    if (mf.size() < sizeof(DictionaryHeader)) {
        throw std::runtime_error("Corrupt dictionary file (too small): " + path);
    }
    const auto* hdr = reinterpret_cast<const DictionaryHeader*>(mf.data());
    if (std::memcmp(hdr->magic, kDictMagic, 8) != 0) {
        throw std::runtime_error("Invalid dictionary magic: " + path);
    }
    const auto* offsets = reinterpret_cast<const uint32_t*>(mf.data() + hdr->offsets_offset);
    const char* arena = reinterpret_cast<const char*>(mf.data() + hdr->arena_offset);

    symbols_.clear();
    lookup_.clear();
    symbols_.reserve(hdr->sym_count);
    lookup_.reserve(hdr->sym_count * 2 + 1);
    for (uint32_t i = 0; i < hdr->sym_count; ++i) {
        std::string s(arena + offsets[i], offsets[i + 1] - offsets[i]);
        lookup_.emplace(s, i);
        symbols_.push_back(std::move(s));
    }
}

bool SymbolDictionary::find(std::string_view sym, uint32_t& out_id) const {
    auto it = lookup_.find(std::string(sym));
    if (it == lookup_.end()) return false;
    out_id = it->second;
    return true;
}

int32_t SymbolDictionary::find_or_neg(std::string_view sym) const {
    uint32_t id = 0;
    return find(sym, id) ? static_cast<int32_t>(id) : -1;
}

// ======================== PartedIndex ========================

void PartedIndex::save(const std::string& path) const {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Failed to open parted index for write: " + path);
    uint64_t n = entries_.size();
    std::fwrite(&n, sizeof(n), 1, fp);
    if (n > 0) std::fwrite(entries_.data(), sizeof(PartedEntry), n, fp);
    std::fclose(fp);
}

void PartedIndex::load(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Failed to open parted index for read: " + path);
    uint64_t n = 0;
    if (std::fread(&n, sizeof(n), 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("Failed to read parted index header: " + path);
    }
    entries_.resize(n);
    if (n > 0 && std::fread(entries_.data(), sizeof(PartedEntry), n, fp) != n) {
        std::fclose(fp);
        throw std::runtime_error("Failed to read parted index entries: " + path);
    }
    std::fclose(fp);
}

// ======================== Column ========================

Column Column::open(const std::string& name, const std::string& col_path,
                    const std::string& dict_path, const std::string& part_path) {
    Column col;
    col.name_ = name;
    col.file_ = MappedFile::open_readonly(col_path, true);
    if (col.file_.size() < sizeof(ColumnHeader)) {
        throw std::runtime_error("Column file too small: " + col_path);
    }
    col.header_ = reinterpret_cast<const ColumnHeader*>(col.file_.data());
    if (std::memcmp(col.header_->magic, kColumnMagic, 8) != 0) {
        throw std::runtime_error("Invalid column magic: " + col_path);
    }
    if (col.header_->version != kFormatVersion) {
        throw std::runtime_error("Unsupported column format version: " + col_path);
    }
    if (!dict_path.empty() && file_exists(dict_path)) {
        col.dict_.load(dict_path);
    }
    if (!part_path.empty() && file_exists(part_path)) {
        col.parted_.load(part_path);
    }
    return col;
}

int64_t Column::get_i64_at(uint64_t idx, Backend backend) const {
    if (encoding() == Encoding::Raw) {
        return as_i64()[idx];
    }
    uint64_t b = idx >> kBlockShift;
    uint64_t off = idx & kBlockMask;
    int64_t buf[kBlockSize];
    decode_block_i64(b, buf, backend);
    return buf[off];
}

uint64_t Column::lower_bound_i64(int64_t target, Backend backend) const {
    const uint64_t n = row_count();
    if (n == 0) return 0;
    if (encoding() == Encoding::Raw) {
        const int64_t* p = as_i64();
        return static_cast<uint64_t>(std::lower_bound(p, p + n, target) - p);
    }
    const uint64_t nb = block_count();
    const ZoneMapEntry* zones = zone_maps();
    if (target <= zones[0].min_val.i64) return 0;
    if (target > zones[nb - 1].max_val.i64) return n;

    // Binary search first block whose max_val >= target
    uint64_t lo = 0, hi = nb - 1;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (zones[mid].max_val.i64 < target) lo = mid + 1;
        else hi = mid;
    }
    int64_t buf[kBlockSize];
    decode_block_i64(lo, buf, backend);
    uint16_t cnt = block_meta()[lo].count;
    uint64_t off = static_cast<uint64_t>(std::lower_bound(buf, buf + cnt, target) - buf);
    return (lo << kBlockShift) + off;
}

uint64_t Column::upper_bound_i64(int64_t target, Backend backend) const {
    const uint64_t n = row_count();
    if (n == 0) return 0;
    if (encoding() == Encoding::Raw) {
        const int64_t* p = as_i64();
        return static_cast<uint64_t>(std::upper_bound(p, p + n, target) - p);
    }
    const uint64_t nb = block_count();
    const ZoneMapEntry* zones = zone_maps();
    if (target < zones[0].min_val.i64) return 0;
    if (target >= zones[nb - 1].max_val.i64) return n;

    uint64_t lo = 0, hi = nb - 1;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (zones[mid].max_val.i64 <= target) lo = mid + 1;
        else hi = mid;
    }
    int64_t buf[kBlockSize];
    decode_block_i64(lo, buf, backend);
    uint16_t cnt = block_meta()[lo].count;
    uint64_t off = static_cast<uint64_t>(std::upper_bound(buf, buf + cnt, target) - buf);
    return (lo << kBlockShift) + off;
}

// ======================== RawColumnWriter ========================

RawColumnWriter::RawColumnWriter(const std::string& path, DType dtype, uint64_t row_count,
                                 uint32_t flags, uint8_t code_width)
    : path_(path), dtype_(dtype), row_count_(row_count), flags_(flags), code_width_(code_width) {
    if (dtype == DType::Symbol) {
        elem_size_ = (code_width == 0) ? 1 : code_width;
        code_width_ = static_cast<uint8_t>(elem_size_);
    } else {
        elem_size_ = dtype_size(dtype);
    }
    data_offset_ = kPageSize;
    zones_.reserve(static_cast<size_t>(num_blocks(row_count)));

    fp_ = std::fopen(path.c_str(), "wb");
    if (!fp_) throw std::runtime_error("Failed to open raw column for write: " + path);
    // Reserve header + padding to page boundary
    std::vector<uint8_t> pad(data_offset_, 0);
    std::fwrite(pad.data(), 1, pad.size(), fp_);
}

RawColumnWriter::~RawColumnWriter() {
    if (!finalized_ && fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

void RawColumnWriter::write_rows(const void* data, uint64_t count) {
    if (count == 0) return;
    if (written_ + count > row_count_) {
        throw std::runtime_error("RawColumnWriter overflow on " + path_);
    }
    if (std::fwrite(data, elem_size_, count, fp_) != count) {
        throw std::runtime_error("RawColumnWriter fwrite failed on " + path_);
    }

    auto flush_zone = [&]() {
        ZoneMapEntry z{};
        if (dtype_ == DType::Double) {
            z.min_val.f64 = bmin_f64_;
            z.max_val.f64 = bmax_f64_;
        } else {
            z.min_val.i64 = bmin_i64_;
            z.max_val.i64 = bmax_i64_;
        }
        zones_.push_back(z);
        in_block_ = 0;
    };

    if (dtype_ == DType::Double) {
        const auto* p = static_cast<const double*>(data);
        for (uint64_t i = 0; i < count; ++i) {
            double v = p[i];
            if (!has_val_) { gmin_f64_ = gmax_f64_ = v; has_val_ = true; }
            else { if (v < gmin_f64_) gmin_f64_ = v; if (v > gmax_f64_) gmax_f64_ = v; }
            if (in_block_ == 0) { bmin_f64_ = bmax_f64_ = v; }
            else { if (v < bmin_f64_) bmin_f64_ = v; if (v > bmax_f64_) bmax_f64_ = v; }
            if (++in_block_ == kBlockSize) flush_zone();
        }
    } else if (dtype_ == DType::Int64 || dtype_ == DType::TimestampNs) {
        const auto* p = static_cast<const int64_t*>(data);
        for (uint64_t i = 0; i < count; ++i) {
            int64_t v = p[i];
            if (!has_val_) { gmin_i64_ = gmax_i64_ = v; has_val_ = true; }
            else { if (v < gmin_i64_) gmin_i64_ = v; if (v > gmax_i64_) gmax_i64_ = v; }
            if (in_block_ == 0) { bmin_i64_ = bmax_i64_ = v; }
            else { if (v < bmin_i64_) bmin_i64_ = v; if (v > bmax_i64_) bmax_i64_ = v; }
            if (++in_block_ == kBlockSize) flush_zone();
        }
    } else {
        auto read_u = [&](uint64_t idx) -> int64_t {
            if (elem_size_ == 1) return static_cast<int64_t>(static_cast<const uint8_t*>(data)[idx]);
            if (elem_size_ == 2) return static_cast<int64_t>(static_cast<const uint16_t*>(data)[idx]);
            return static_cast<int64_t>(static_cast<const uint32_t*>(data)[idx]);
        };
        for (uint64_t i = 0; i < count; ++i) {
            int64_t v = read_u(i);
            if (!has_val_) { gmin_i64_ = gmax_i64_ = v; has_val_ = true; }
            else { if (v < gmin_i64_) gmin_i64_ = v; if (v > gmax_i64_) gmax_i64_ = v; }
            if (in_block_ == 0) { bmin_i64_ = bmax_i64_ = v; }
            else { if (v < bmin_i64_) bmin_i64_ = v; if (v > bmax_i64_) bmax_i64_ = v; }
            if (++in_block_ == kBlockSize) flush_zone();
        }
    }
    written_ += count;
}

void RawColumnWriter::finalize() {
    if (finalized_) return;
    if (written_ != row_count_) {
        throw std::runtime_error("RawColumnWriter row count mismatch on " + path_);
    }
    if (in_block_ > 0) {
        ZoneMapEntry z{};
        if (dtype_ == DType::Double) { z.min_val.f64 = bmin_f64_; z.max_val.f64 = bmax_f64_; }
        else { z.min_val.i64 = bmin_i64_; z.max_val.i64 = bmax_i64_; }
        zones_.push_back(z);
        in_block_ = 0;
    }

    const uint64_t payload_bytes = row_count_ * elem_size_;
    const uint64_t aligned_end = align_up(data_offset_ + payload_bytes, kCacheLine);
    if (aligned_end > data_offset_ + payload_bytes) {
        std::vector<uint8_t> zeros(static_cast<size_t>(aligned_end - (data_offset_ + payload_bytes)), 0);
        std::fwrite(zeros.data(), 1, zeros.size(), fp_);
    }
    zone_offset_ = aligned_end;
    if (!zones_.empty()) {
        std::fwrite(zones_.data(), sizeof(ZoneMapEntry), zones_.size(), fp_);
    }

    ColumnHeader hdr{};
    std::memcpy(hdr.magic, kColumnMagic, 8);
    hdr.version = kFormatVersion;
    hdr.dtype = static_cast<uint8_t>(dtype_);
    hdr.encoding = static_cast<uint8_t>(dtype_ == DType::Symbol ? Encoding::Dict : Encoding::Raw);
    hdr.code_width = code_width_;
    hdr.flags = flags_;
    hdr.block_size = kBlockSize;
    hdr.row_count = row_count_;
    hdr.block_count = zones_.size();
    hdr.data_offset = data_offset_;
    hdr.meta_offset = 0;
    hdr.zone_offset = zones_.empty() ? 0 : zone_offset_;
    hdr.uncompressed_bytes = row_count_ * dtype_size(dtype_);
    hdr.compressed_bytes = payload_bytes + zones_.size() * sizeof(ZoneMapEntry);
    if (dtype_ == DType::Double) { hdr.global_min.f64 = gmin_f64_; hdr.global_max.f64 = gmax_f64_; }
    else { hdr.global_min.i64 = gmin_i64_; hdr.global_max.i64 = gmax_i64_; }
    hdr.scale = 1.0;
    hdr.checksum = fnv1a_64(&hdr, offsetof(ColumnHeader, checksum));

    std::fseek(fp_, 0, SEEK_SET);
    std::fwrite(&hdr, sizeof(hdr), 1, fp_);
    std::fclose(fp_);
    fp_ = nullptr;
    finalized_ = true;
}

// ======================== EncodedColumnWriter ========================

EncodedColumnWriter::EncodedColumnWriter(const std::string& path, DType dtype, Encoding enc,
                                         uint64_t row_count, uint32_t flags, double scale)
    : path_(path), dtype_(dtype), enc_(enc), row_count_(row_count), flags_(flags), scale_(scale) {
    data_offset_ = kPageSize;
    block_buf_.reserve(kBlockSize);
    scratch_.resize(kBlockSize * sizeof(uint64_t) + 64);
    uint64_t nb = num_blocks(row_count);
    metas_.reserve(static_cast<size_t>(nb));
    zones_.reserve(static_cast<size_t>(nb));

    fp_ = std::fopen(path.c_str(), "wb");
    if (!fp_) throw std::runtime_error("Failed to open encoded column for write: " + path);
    std::vector<uint8_t> pad(data_offset_, 0);
    std::fwrite(pad.data(), 1, pad.size(), fp_);
}

EncodedColumnWriter::~EncodedColumnWriter() {
    if (!finalized_ && fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

void EncodedColumnWriter::flush_block() {
    if (block_buf_.empty()) return;
    const uint16_t cnt = static_cast<uint16_t>(block_buf_.size());
    BlockMeta meta{};
    ZoneMapEntry zone{};
    size_t bytes = 0;

    if (enc_ == Encoding::ForBp) {
        bytes = encode_for_bp_block(block_buf_.data(), cnt, scratch_.data(), meta, zone);
    } else if (enc_ == Encoding::DeltaForBp) {
        bytes = encode_delta_for_bp_block(block_buf_.data(), cnt, scratch_.data(), meta, zone);
    } else if (enc_ == Encoding::DodForBp) {
        bytes = encode_dod_for_bp_block(block_buf_.data(), cnt, scratch_.data(), meta, zone);
    } else {
        throw std::runtime_error("Invalid encoding for EncodedColumnWriter");
    }

    // Pad payload block offset to 32 bytes for aligned AVX2 loads!
    const uint64_t aligned_off = align_up(payload_bytes_, 32);
    if (aligned_off > payload_bytes_) {
        uint8_t zeros[32] = {};
        std::fwrite(zeros, 1, static_cast<size_t>(aligned_off - payload_bytes_), fp_);
        payload_bytes_ = aligned_off;
    }

    meta.byte_offset = payload_bytes_;
    if (bytes > 0) {
        if (std::fwrite(scratch_.data(), 1, bytes, fp_) != bytes) {
            throw std::runtime_error("EncodedColumnWriter fwrite failed on " + path_);
        }
        payload_bytes_ += bytes;
    }

    if (!has_val_) {
        gmin_i64_ = zone.min_val.i64;
        gmax_i64_ = zone.max_val.i64;
        has_val_ = true;
    } else {
        if (zone.min_val.i64 < gmin_i64_) gmin_i64_ = zone.min_val.i64;
        if (zone.max_val.i64 > gmax_i64_) gmax_i64_ = zone.max_val.i64;
    }

    metas_.push_back(meta);
    zones_.push_back(zone);
    block_buf_.clear();
}

void EncodedColumnWriter::write_rows(const int64_t* data, uint64_t count) {
    if (written_ + count > row_count_) {
        throw std::runtime_error("EncodedColumnWriter overflow on " + path_);
    }
    uint64_t pos = 0;
    while (pos < count) {
        size_t need = kBlockSize - block_buf_.size();
        size_t take = static_cast<size_t>(std::min<uint64_t>(need, count - pos));
        block_buf_.insert(block_buf_.end(), data + pos, data + pos + take);
        pos += take;
        if (block_buf_.size() == kBlockSize) flush_block();
    }
    written_ += count;
}

void EncodedColumnWriter::finalize() {
    if (finalized_) return;
    if (written_ != row_count_) {
        throw std::runtime_error("EncodedColumnWriter row count mismatch on " + path_);
    }
    flush_block();

    const uint64_t meta_offset = align_up(data_offset_ + payload_bytes_, kCacheLine);
    if (meta_offset > data_offset_ + payload_bytes_) {
        std::vector<uint8_t> zeros(static_cast<size_t>(meta_offset - (data_offset_ + payload_bytes_)), 0);
        std::fwrite(zeros.data(), 1, zeros.size(), fp_);
    }
    if (!metas_.empty()) {
        std::fwrite(metas_.data(), sizeof(BlockMeta), metas_.size(), fp_);
    }
    const uint64_t zone_offset = align_up(meta_offset + metas_.size() * sizeof(BlockMeta), kCacheLine);
    const uint64_t after_meta = meta_offset + metas_.size() * sizeof(BlockMeta);
    if (zone_offset > after_meta) {
        std::vector<uint8_t> zeros(static_cast<size_t>(zone_offset - after_meta), 0);
        std::fwrite(zeros.data(), 1, zeros.size(), fp_);
    }
    if (!zones_.empty()) {
        std::fwrite(zones_.data(), sizeof(ZoneMapEntry), zones_.size(), fp_);
    }

    ColumnHeader hdr{};
    std::memcpy(hdr.magic, kColumnMagic, 8);
    hdr.version = kFormatVersion;
    hdr.dtype = static_cast<uint8_t>(dtype_);
    hdr.encoding = static_cast<uint8_t>(enc_);
    hdr.code_width = 0;
    hdr.flags = flags_;
    hdr.block_size = kBlockSize;
    hdr.row_count = row_count_;
    hdr.block_count = metas_.size();
    hdr.data_offset = data_offset_;
    hdr.meta_offset = metas_.empty() ? 0 : meta_offset;
    hdr.zone_offset = zones_.empty() ? 0 : zone_offset;
    hdr.uncompressed_bytes = row_count_ * sizeof(int64_t);
    hdr.compressed_bytes = payload_bytes_ + metas_.size() * sizeof(BlockMeta) + zones_.size() * sizeof(ZoneMapEntry);
    hdr.global_min.i64 = gmin_i64_;
    hdr.global_max.i64 = gmax_i64_;
    hdr.scale = scale_;
    hdr.checksum = fnv1a_64(&hdr, offsetof(ColumnHeader, checksum));

    std::fseek(fp_, 0, SEEK_SET);
    std::fwrite(&hdr, sizeof(hdr), 1, fp_);
    std::fclose(fp_);
    fp_ = nullptr;
    finalized_ = true;
}

} // namespace mkdb
