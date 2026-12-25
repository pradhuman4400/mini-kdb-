#pragma once

#include "mkdb/column.hpp"
#include "mkdb/types.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mkdb {

struct TableMetaHeader {
    char     magic[8];     // "MKDBTBL1"
    uint32_t version;
    uint32_t col_count;
    uint64_t row_count;
    uint32_t flags;        // bit 0: parted by (sym, ts)
    uint32_t reserved;
};

struct TableColDesc {
    char    name[32];
    uint8_t dtype;
    uint8_t encoding;
    uint8_t code_width;
    uint8_t flags;
    uint32_t reserved;
};

class Table {
public:
    Table() = default;

    static Table open(const std::string& dir_path);
    static void write_manifest(const std::string& dir_path, uint64_t row_count,
                               uint32_t table_flags,
                               const std::vector<TableColDesc>& cols);

    const std::string& name() const noexcept { return name_; }
    const std::string& dir() const noexcept { return dir_; }
    uint64_t row_count() const noexcept { return row_count_; }
    bool is_parted() const noexcept { return (flags_ & 1u) != 0; }
    size_t col_count() const noexcept { return columns_.size(); }

    bool has_column(const std::string& col_name) const {
        return col_index_.find(col_name) != col_index_.end();
    }
    const Column& column(const std::string& col_name) const;
    const Column& column(size_t idx) const { return *columns_[idx]; }
    const std::vector<std::unique_ptr<Column>>& columns() const noexcept { return columns_; }

    uint64_t total_uncompressed_bytes() const noexcept;
    uint64_t total_compressed_bytes() const noexcept;
    uint64_t total_file_bytes() const noexcept;

    std::string describe() const;

private:
    std::string name_;
    std::string dir_;
    uint64_t    row_count_ = 0;
    uint32_t    flags_     = 0;
    std::vector<std::unique_ptr<Column>> columns_;
    std::unordered_map<std::string, size_t> col_index_;
};

// Build a kdb+-style parted table (`p#` on sym, sorted by (sym, ts)) from a time-sorted table
void build_parted_table(const std::string& src_dir, const std::string& dst_dir,
                        const std::string& sym_col = "sym",
                        const std::string& ts_col = "ts");

} // namespace mkdb
