#include "mkdb/hdb.hpp"
#include "mkdb/platform.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mkdb {

namespace fs = std::filesystem;

static bool looks_like_date(const std::string& name) {
    // Match YYYY.MM.DD (or YYYY-MM-DD)
    if (name.size() != 10) return false;
    for (size_t i = 0; i < 10; ++i) {
        if (i == 4 || i == 7) {
            if (name[i] != '.' && name[i] != '-') return false;
        } else {
            if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
        }
    }
    return true;
}

Hdb Hdb::open(const std::string& root_dir, const std::string& table_name) {
    Hdb h;
    h.root_ = root_dir;
    h.table_name_ = table_name;
    if (!fs::exists(root_dir)) return h;

    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(root_dir)) {
        if (!entry.is_directory()) continue;
        std::string nm = entry.path().filename().string();
        if (!looks_like_date(nm)) continue;
        std::string meta = (entry.path() / table_name / "table.meta").string();
        if (file_exists(meta)) found.push_back(nm);
    }
    std::sort(found.begin(), found.end());
    h.dates_.reserve(found.size());
    h.tables_.reserve(found.size());
    for (const auto& d : found) {
        h.dates_.push_back(d);
        h.tables_.push_back(Table::open((fs::path(root_dir) / d / table_name).string()));
    }
    return h;
}

uint64_t Hdb::total_rows() const noexcept {
    uint64_t s = 0;
    for (const auto& t : tables_) s += t.row_count();
    return s;
}

const Table* Hdb::find_date(const std::string& date_str) const {
    auto it = std::lower_bound(dates_.begin(), dates_.end(), date_str);
    if (it == dates_.end() || *it != date_str) return nullptr;
    return &tables_[static_cast<size_t>(it - dates_.begin())];
}

FullAggResult Hdb::aggregate(const std::string& date_from, const std::string& date_to,
                             const std::string& sym_filter,
                             Backend backend,
                             size_t* partitions_scanned,
                             size_t* partitions_pruned) const {
    FullAggResult total;
    bool has_ref = false;
    size_t scanned = 0, pruned = 0;

    for (size_t i = 0; i < dates_.size(); ++i) {
        const std::string& dt = dates_[i];
        if (!date_from.empty() && dt < date_from) { ++pruned; continue; }
        if (!date_to.empty() && dt > date_to)     { ++pruned; continue; }
        ++scanned;

        const Table& tbl = tables_[i];
        size_t s = 0, e = tbl.row_count();
        if (!sym_filter.empty()) {
            const Column& sc = tbl.column("sym");
            int32_t sid = sc.dict().find_or_neg(sym_filter);
            if (sid < 0) continue; // symbol absent in this day's partition!
            if (tbl.is_parted() && sc.is_parted()) {
                PartedEntry pe = sc.parted().range(static_cast<uint32_t>(sid));
                s = static_cast<size_t>(pe.start_row);
                e = static_cast<size_t>(pe.end_row);
                if (s >= e) continue;
            } else {
                // Time-sorted partition: use zero-mask fused VWAP + stats skip
                const Column& pc = tbl.column("price");
                const Column& vc = tbl.column("volume");
                if (pc.dtype() == DType::Double && sc.code_width() == 1) {
                    VwapResult vw = k_filtered_vwap_sym_u8(pc.as_double(), sc.as_u8(), vc, 0, tbl.row_count(),
                                                           static_cast<uint8_t>(sid), backend);
                    total.pv_sum += vw.pv_sum;
                    total.vol_sum += vw.vol_sum;
                    total.count += vw.count;
                }
                continue;
            }
        }

        const Column& pc = tbl.column("price");
        const Column& vc = tbl.column("volume");
        size_t len = e - s;
        if (len == 0) continue;

        FullAggResult part;
        if (pc.is_scaled()) {
            AggResult st = (backend == Backend::MtAvx2)
                ? mt_k::scan_stats_scaled_col(pc, pc.scale(), s, len)
                : avx2_k::scan_stats_scaled_col(pc, pc.scale(), s, len);
            VwapResult vw = (backend == Backend::MtAvx2)
                ? mt_k::vwap_scaled_cols(pc, vc, pc.scale(), s, len)
                : avx2_k::vwap_scaled_cols(pc, vc, pc.scale(), s, len);
            part.ref = 0.0; part.sum = st.sum; part.sum_d = st.sum;
            part.min_v = st.min_v; part.max_v = st.max_v;
            part.pv_sum = vw.pv_sum; part.vol_sum = vw.vol_sum; part.count = vw.count;
        } else {
            part = k_full_agg_col(pc.as_double(), &vc, s, len, backend);
        }

        if (!has_ref) {
            total = part;
            has_ref = true;
        } else {
            // Parallel variance merge (Chan's algorithm) when partition refs differ!
            double n1 = static_cast<double>(total.count);
            double n2 = static_cast<double>(part.count);
            double m1 = total.mean();
            double m2 = part.mean();
            double delta = m2 - m1;
            double m_new = (n1 * m1 + n2 * m2) / (n1 + n2);
            double m2_1 = std::max(0.0, total.sum_d2 - (total.sum_d * total.sum_d) / n1);
            double m2_2 = std::max(0.0, part.sum_d2 - (part.sum_d * part.sum_d) / n2);
            double m2_new = m2_1 + m2_2 + delta * delta * (n1 * n2) / (n1 + n2);

            total.ref = m_new;
            total.sum_d = 0.0;
            total.sum_d2 = m2_new;
            total.sum += part.sum;
            total.pv_sum += part.pv_sum;
            total.vol_sum += part.vol_sum;
            total.count += part.count;
            if (part.min_v < total.min_v) total.min_v = part.min_v;
            if (part.max_v > total.max_v) total.max_v = part.max_v;
        }
    }
    if (partitions_scanned) *partitions_scanned = scanned;
    if (partitions_pruned)  *partitions_pruned = pruned;
    return total;
}

std::vector<OhlcvBar> Hdb::ohlcv(int64_t bar_ns, const std::string& date_from,
                                 const std::string& date_to,
                                 const std::string& sym_filter,
                                 Backend backend) const {
    std::vector<OhlcvBar> out;
    for (size_t i = 0; i < dates_.size(); ++i) {
        if (!date_from.empty() && dates_[i] < date_from) continue;
        if (!date_to.empty() && dates_[i] > date_to)     continue;
        const Table& tbl = tables_[i];
        int32_t sf = -1;
        size_t s = 0, e = tbl.row_count();
        if (!sym_filter.empty()) {
            const Column& sc = tbl.column("sym");
            sf = sc.dict().find_or_neg(sym_filter);
            if (sf < 0) continue;
            if (tbl.is_parted() && sc.is_parted()) {
                PartedEntry pe = sc.parted().range(static_cast<uint32_t>(sf));
                s = static_cast<size_t>(pe.start_row);
                e = static_cast<size_t>(pe.end_row);
                sf = -1; // already sliced!
            }
        }
        auto part = k_ohlcv_bars(tbl, bar_ns, false, sf, s, e, backend);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

std::string Hdb::describe() const {
    std::ostringstream oss;
    oss << "HDB '" << root_ << "' table='" << table_name_ << "' ("
        << dates_.size() << " day partition(s), " << total_rows() << " total rows)\n";
    for (size_t i = 0; i < dates_.size(); ++i) {
        oss << "  " << dates_[i] << " : " << tables_[i].row_count() << " rows, "
            << std::fixed << std::setprecision(2)
            << (tables_[i].total_compressed_bytes() / 1e6) << " MB"
            << (tables_[i].is_parted() ? " [parted `p#`]" : "") << "\n";
    }
    return oss.str();
}

} // namespace mkdb
