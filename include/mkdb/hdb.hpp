#pragma once

#include "mkdb/table.hpp"
#include "mkdb/types.hpp"
#include "mkdb/kernels.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace mkdb {

// Date-partitioned Historical Database (kdb+-style HDB layout):
//   <root>/
//     2026.12.24/trades/...
//     2026.12.25/trades/...
// Supports partition pruning by date range and cross-day SIMD aggregation.
class Hdb {
public:
    Hdb() = default;

    static Hdb open(const std::string& root_dir, const std::string& table_name = "trades");

    const std::string& root() const noexcept { return root_; }
    const std::string& table_name() const noexcept { return table_name_; }
    const std::vector<std::string>& dates() const noexcept { return dates_; }
    size_t partition_count() const noexcept { return dates_.size(); }
    uint64_t total_rows() const noexcept;

    const Table& partition(size_t idx) const { return tables_[idx]; }
    const Table* find_date(const std::string& date_str) const;

    // Cross-day partition-pruned VWAP & full stats (skips out-of-range dates without touching mmap!)
    FullAggResult aggregate(const std::string& date_from = "", const std::string& date_to = "",
                            const std::string& sym_filter = "",
                            Backend backend = Backend::MtAvx2,
                            size_t* partitions_scanned = nullptr,
                            size_t* partitions_pruned = nullptr) const;

    // Cross-day OHLCV bars over matching date partitions
    std::vector<OhlcvBar> ohlcv(int64_t bar_ns, const std::string& date_from = "",
                                const std::string& date_to = "",
                                const std::string& sym_filter = "",
                                Backend backend = Backend::MtAvx2) const;

    std::string describe() const;

private:
    std::string              root_;
    std::string              table_name_;
    std::vector<std::string> dates_;
    std::vector<Table>       tables_;
};

} // namespace mkdb
