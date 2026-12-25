#include "mkdb/table.hpp"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mkdb {

namespace fs = std::filesystem;

void Table::write_manifest(const std::string& dir_path, uint64_t row_count,
                           uint32_t table_flags,
                           const std::vector<TableColDesc>& cols) {
    ensure_directory(dir_path);
    std::string meta_path = (fs::path(dir_path) / "table.meta").string();
    FILE* fp = std::fopen(meta_path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Failed to open table.meta for write: " + meta_path);

    TableMetaHeader hdr{};
    std::memcpy(hdr.magic, kTableMagic, 8);
    hdr.version = kFormatVersion;
    hdr.col_count = static_cast<uint32_t>(cols.size());
    hdr.row_count = row_count;
    hdr.flags = table_flags;
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    if (!cols.empty()) std::fwrite(cols.data(), sizeof(TableColDesc), cols.size(), fp);
    std::fclose(fp);
}

Table Table::open(const std::string& dir_path) {
    fs::path p(dir_path);
    std::string meta_path = (p / "table.meta").string();
    FILE* fp = std::fopen(meta_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open table manifest: " + meta_path);

    TableMetaHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("Failed to read table.meta header: " + meta_path);
    }
    if (std::memcmp(hdr.magic, kTableMagic, 8) != 0) {
        std::fclose(fp);
        throw std::runtime_error("Invalid table magic: " + meta_path);
    }
    std::vector<TableColDesc> descs(hdr.col_count);
    if (hdr.col_count > 0 && std::fread(descs.data(), sizeof(TableColDesc), hdr.col_count, fp) != hdr.col_count) {
        std::fclose(fp);
        throw std::runtime_error("Failed to read table column descriptors: " + meta_path);
    }
    std::fclose(fp);

    Table t;
    t.dir_ = dir_path;
    t.name_ = p.filename().string();
    t.row_count_ = hdr.row_count;
    t.flags_ = hdr.flags;
    t.columns_.reserve(hdr.col_count);

    for (uint32_t i = 0; i < hdr.col_count; ++i) {
        std::string cname(descs[i].name);
        std::string col_path = (p / (cname + ".col")).string();
        std::string dict_path = (p / (cname + ".dict")).string();
        std::string part_path = (p / (cname + ".part")).string();
        auto col = std::make_unique<Column>(Column::open(cname, col_path, dict_path, part_path));
        t.col_index_[cname] = t.columns_.size();
        t.columns_.push_back(std::move(col));
    }
    return t;
}

const Column& Table::column(const std::string& col_name) const {
    auto it = col_index_.find(col_name);
    if (it == col_index_.end()) {
        throw std::runtime_error("Column not found in table '" + name_ + "': " + col_name);
    }
    return *columns_[it->second];
}

uint64_t Table::total_uncompressed_bytes() const noexcept {
    uint64_t sum = 0;
    for (const auto& c : columns_) sum += c->uncompressed_bytes();
    return sum;
}

uint64_t Table::total_compressed_bytes() const noexcept {
    uint64_t sum = 0;
    for (const auto& c : columns_) sum += c->compressed_bytes();
    return sum;
}

uint64_t Table::total_file_bytes() const noexcept {
    uint64_t sum = 0;
    for (const auto& c : columns_) sum += c->file_size();
    return sum;
}

std::string Table::describe() const {
    std::ostringstream oss;
    oss << "Table '" << name_ << "' (" << row_count_ << " rows"
        << (is_parted() ? ", parted `p#`" : ", time-sorted") << ")\n";
    oss << "  " << std::left << std::setw(12) << "Column"
        << std::setw(14) << "Type"
        << std::setw(14) << "Encoding"
        << std::setw(12) << "Raw MB"
        << std::setw(12) << "Disk MB"
        << std::setw(8)  << "Ratio"
        << "Flags\n";
    oss << "  " << std::string(78, '-') << "\n";
    for (const auto& c : columns_) {
        double raw_mb = static_cast<double>(c->uncompressed_bytes()) / 1e6;
        double disk_mb = static_cast<double>(c->compressed_bytes()) / 1e6;
        double ratio = disk_mb > 0.0 ? raw_mb / disk_mb : 1.0;
        oss << "  " << std::left << std::setw(12) << c->name()
            << std::setw(14) << dtype_name(c->dtype())
            << std::setw(14) << encoding_name(c->encoding())
            << std::fixed << std::setprecision(2)
            << std::setw(12) << raw_mb
            << std::setw(12) << disk_mb
            << std::setw(8)  << ratio;
        if (c->is_sorted()) oss << "SORTED ";
        if (c->is_parted()) oss << "PARTED ";
        if (c->dtype() == DType::Symbol) {
            oss << "DICT(" << c->dict().size() << " syms, " << (int)c->code_width() << "B)";
        }
        oss << "\n";
    }
    double tot_raw = static_cast<double>(total_uncompressed_bytes()) / 1e6;
    double tot_disk = static_cast<double>(total_compressed_bytes()) / 1e6;
    oss << "  " << std::string(78, '-') << "\n";
    oss << "  TOTAL: " << std::fixed << std::setprecision(2)
        << tot_raw << " MB raw -> " << tot_disk << " MB compressed ("
        << (tot_disk > 0 ? tot_raw / tot_disk : 1.0) << "x)\n";
    return oss.str();
}

void build_parted_table(const std::string& src_dir, const std::string& dst_dir,
                        const std::string& sym_col_name, const std::string& ts_col_name) {
    Table src = Table::open(src_dir);
    const Column& sym_col = src.column(sym_col_name);
    const uint64_t n = src.row_count();
    const uint32_t num_syms = sym_col.dict().size();
    ensure_directory(dst_dir);

    // Count occurrences per symbol (O(N))
    std::vector<uint64_t> counts(num_syms, 0);
    if (sym_col.code_width() == 1) {
        const uint8_t* codes = sym_col.as_u8();
        for (uint64_t i = 0; i < n; ++i) counts[codes[i]]++;
    } else if (sym_col.code_width() == 2) {
        const uint16_t* codes = sym_col.as_u16();
        for (uint64_t i = 0; i < n; ++i) counts[codes[i]]++;
    } else {
        const uint32_t* codes = sym_col.as_u32();
        for (uint64_t i = 0; i < n; ++i) counts[codes[i]]++;
    }

    // Build parted ranges
    std::vector<PartedEntry> parts(num_syms);
    std::vector<uint64_t> write_pos(num_syms, 0);
    uint64_t off = 0;
    for (uint32_t s = 0; s < num_syms; ++s) {
        parts[s] = {off, off + counts[s]};
        write_pos[s] = off;
        off += counts[s];
    }

    // Build scatter permutation (src row -> dst row) preserving chronological order inside each symbol!
    // NOTE: Memory = 4B/row (for N <= 4B) — 400 MB for 100M rows.
    if (n > 0xFFFFFFFFULL) {
        throw std::runtime_error("build_parted_table supports up to 4B rows");
    }
    std::vector<uint64_t> cursor = write_pos;
    std::vector<uint32_t> order(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t s = sym_col.get_sym_code_at(i);
        order[cursor[s]++] = static_cast<uint32_t>(i);
    }

    std::vector<TableColDesc> descs;
    for (const auto& c : src.columns()) {
        TableColDesc d{};
        std::strncpy(d.name, c->name().c_str(), sizeof(d.name) - 1);
        d.dtype = static_cast<uint8_t>(c->dtype());
        d.encoding = static_cast<uint8_t>(c->encoding());
        d.code_width = c->code_width();
        uint32_t cflags = 0;
        if (c->name() == sym_col_name) cflags |= kColFlagParted | kColFlagSorted;
        if (c->name() == ts_col_name) cflags |= 0; // sorted within each symbol partition, not globally
        d.flags = static_cast<uint8_t>(cflags);
        descs.push_back(d);

        std::string out_col = (fs::path(dst_dir) / (c->name() + ".col")).string();
        if (c->encoding() == Encoding::Raw || c->encoding() == Encoding::Dict) {
            RawColumnWriter w(out_col, c->dtype(), n, cflags, c->code_width());
            const size_t chunk = 65536;
            if (c->dtype() == DType::Double) {
                std::vector<double> buf(chunk);
                const double* src_p = c->as_double();
                for (uint64_t i = 0; i < n; i += chunk) {
                    size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - i));
                    for (size_t j = 0; j < m; ++j) buf[j] = src_p[order[i + j]];
                    w.write_rows(buf.data(), m);
                }
            } else if (c->dtype() == DType::Int64 || c->dtype() == DType::TimestampNs) {
                std::vector<int64_t> buf(chunk);
                const int64_t* src_p = c->as_i64();
                for (uint64_t i = 0; i < n; i += chunk) {
                    size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - i));
                    for (size_t j = 0; j < m; ++j) buf[j] = src_p[order[i + j]];
                    w.write_rows(buf.data(), m);
                }
            } else {
                size_t ew = (c->dtype() == DType::Symbol) ? c->code_width() : dtype_size(c->dtype());
                std::vector<uint8_t> buf(chunk * ew);
                const uint8_t* src_p = c->raw_bytes();
                for (uint64_t i = 0; i < n; i += chunk) {
                    size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - i));
                    if (ew == 1) {
                        for (size_t j = 0; j < m; ++j) buf[j] = src_p[order[i + j]];
                    } else if (ew == 2) {
                        auto* dst16 = reinterpret_cast<uint16_t*>(buf.data());
                        auto* src16 = reinterpret_cast<const uint16_t*>(src_p);
                        for (size_t j = 0; j < m; ++j) dst16[j] = src16[order[i + j]];
                    } else {
                        auto* dst32 = reinterpret_cast<uint32_t*>(buf.data());
                        auto* src32 = reinterpret_cast<const uint32_t*>(src_p);
                        for (size_t j = 0; j < m; ++j) dst32[j] = src32[order[i + j]];
                    }
                    w.write_rows(buf.data(), m);
                }
            }
            w.finalize();
            if (c->name() == sym_col_name) {
                c->dict().save((fs::path(dst_dir) / (c->name() + ".dict")).string());
                PartedIndex pidx;
                pidx.set(parts);
                pidx.save((fs::path(dst_dir) / (c->name() + ".part")).string());
            } else if (c->dtype() == DType::Symbol) {
                c->dict().save((fs::path(dst_dir) / (c->name() + ".dict")).string());
            }
        } else {
            // Encoded int64 column (decompress blocks on demand into scatter buffer? Better: decompress all into chunked source cache if needed,
            // OR decode once into temporary buffer if small; for 100M rows int64 = 800MB — check order per row would thrash block cache!
            // Instead: decode sequentially per block and push into a temporary file? Simpler: decode into a single vector if caller calls parted builder!)
            std::vector<int64_t> all_src(static_cast<size_t>(n));
            uint64_t nb = c->block_count();
            for (uint64_t b = 0; b < nb; ++b) {
                int64_t tmp[kBlockSize];
                c->decode_block_i64(b, tmp, Backend::Avx2);
                uint16_t cnt = c->block_meta()[b].count;
                std::memcpy(all_src.data() + (b << kBlockShift), tmp, cnt * sizeof(int64_t));
            }
            EncodedColumnWriter w(out_col, c->dtype(), c->encoding(), n, cflags);
            const size_t chunk = 65536;
            std::vector<int64_t> buf(chunk);
            for (uint64_t i = 0; i < n; i += chunk) {
                size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - i));
                for (size_t j = 0; j < m; ++j) buf[j] = all_src[order[i + j]];
                w.write_rows(buf.data(), m);
            }
            w.finalize();
        }
    }

    Table::write_manifest(dst_dir, n, 1u, descs);
}

} // namespace mkdb
