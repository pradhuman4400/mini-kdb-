#include "mkdb/query.hpp"
#include "mkdb/platform.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mkdb {

void Database::mount(const std::string& name, const std::string& dir_path) {
    tables_[name] = Table::open(dir_path);
}

bool Database::has(const std::string& name) const {
    return tables_.find(name) != tables_.end();
}

const Table& Database::table(const std::string& name) const {
    auto it = tables_.find(name);
    if (it == tables_.end()) throw std::runtime_error("Table not mounted: " + name);
    return it->second;
}

std::vector<std::string> Database::names() const {
    std::vector<std::string> out;
    out.reserve(tables_.size());
    for (const auto& kv : tables_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

static void push_typed_i64(QueryResult& r, const std::string& name, int64_t v) {
    TypedColumn c; c.name = name; c.kind = ResultColKind::Int64; c.i64_vals.push_back(v);
    r.typed_cols.push_back(std::move(c));
}
static void push_typed_f64(QueryResult& r, const std::string& name, double v) {
    TypedColumn c; c.name = name; c.kind = ResultColKind::Double; c.f64_vals.push_back(v);
    r.typed_cols.push_back(std::move(c));
}
static void push_typed_str(QueryResult& r, const std::string& name, const std::string& v) {
    TypedColumn c; c.name = name; c.kind = ResultColKind::String; c.str_vals.push_back(v);
    r.typed_cols.push_back(std::move(c));
}

static std::string fmt_num(double v, int prec = 4) {
    std::ostringstream oss;
    if (std::fabs(v) >= 1e12 || (std::fabs(v) > 0.0 && std::fabs(v) < 1e-4)) {
        oss << std::scientific << std::setprecision(prec) << v;
    } else {
        oss << std::fixed << std::setprecision(prec) << v;
    }
    return oss.str();
}

std::string QueryResult::format_table() const {
    if (columns.empty()) return "(empty result)\n";
    std::vector<size_t> widths(columns.size(), 0);
    for (size_t c = 0; c < columns.size(); ++c) widths[c] = columns[c].size();
    for (const auto& row : rows) {
        for (size_t c = 0; c < columns.size() && c < row.size(); ++c) {
            widths[c] = std::max(widths[c], row[c].size());
        }
    }
    std::ostringstream oss;
    for (size_t c = 0; c < columns.size(); ++c) {
        if (c > 0) oss << " | ";
        oss << std::left << std::setw(static_cast<int>(widths[c])) << columns[c];
    }
    oss << "\n";
    for (size_t c = 0; c < columns.size(); ++c) {
        if (c > 0) oss << "-+-";
        oss << std::string(widths[c], '-');
    }
    oss << "\n";
    for (const auto& row : rows) {
        for (size_t c = 0; c < columns.size(); ++c) {
            if (c > 0) oss << " | ";
            std::string val = (c < row.size()) ? row[c] : "";
            oss << std::left << std::setw(static_cast<int>(widths[c])) << val;
        }
        oss << "\n";
    }
    return oss.str();
}

std::string QueryResult::format_metrics() const {
    double ms = ns_to_ms(elapsed_ns);
    double sec = ns_to_s(elapsed_ns);
    double log_gbs = sec > 0.0 ? (static_cast<double>(logical_bytes) / sec / 1e9) : 0.0;
    double phy_gbs = sec > 0.0 ? (static_cast<double>(physical_bytes) / sec / 1e9) : 0.0;
    double qps = sec > 0.0 ? (1.0 / sec) : 0.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "[" << backend_name(backend_used) << "] "
        << ms << " ms | " << qps << " q/s | "
        << "scanned=" << rows_scanned << " matched=" << rows_matched;
    if (blocks_pruned > 0) oss << " pruned_blocks=" << blocks_pruned;
    if (logical_bytes > 0) {
        oss << " | BW: " << log_gbs << " GB/s logical, " << phy_gbs << " GB/s physical";
    }
    oss << "\n";
    return oss.str();
}

namespace {

bool eval_cmp_f64(double a, CmpOp op, double b) {
    switch (op) {
        case CmpOp::Eq: return a == b;
        case CmpOp::Ne: return a != b;
        case CmpOp::Lt: return a <  b;
        case CmpOp::Le: return a <= b;
        case CmpOp::Gt: return a >  b;
        case CmpOp::Ge: return a >= b;
    }
    return false;
}

std::vector<uint64_t> eval_single_predicate(const Table& tbl, const Predicate& pp,
                                            size_t start_row, size_t range_n, Backend b,
                                            uint64_t& log_bytes, uint64_t& phy_bytes) {
    size_t n_words = (range_n + 63) >> 6;
    std::vector<uint64_t> cur(n_words, 0);
    if (range_n == 0) return cur;
    uint64_t n = tbl.row_count();

    if (pp.col == "sym") {
        const Column& sc = tbl.column("sym");
        log_bytes += range_n * 8;
        phy_bytes += range_n * sc.code_width();
        std::vector<uint32_t> sids;
        if (pp.kind == Predicate::Kind::Cmp && pp.op == CmpOp::Eq) {
            int32_t id = sc.dict().find_or_neg(pp.str_val);
            if (id >= 0) sids.push_back(static_cast<uint32_t>(id));
        } else if (pp.kind == Predicate::Kind::InList) {
            for (const auto& s : pp.str_list) {
                int32_t id = sc.dict().find_or_neg(s);
                if (id >= 0) sids.push_back(static_cast<uint32_t>(id));
            }
        }
        for (uint32_t sid : sids) {
            std::vector<uint64_t> tmp(n_words, 0);
            if (sc.code_width() == 1) {
                k_filter_sym_u8_mask(sc.as_u8() + start_row, range_n, static_cast<uint8_t>(sid), tmp.data(), b);
            } else if (sc.code_width() == 2) {
                if (b == Backend::Scalar) scalar_k::filter_sym_u16_mask(sc.as_u16() + start_row, range_n, static_cast<uint16_t>(sid), tmp.data());
                else                      avx2_k::filter_sym_u16_mask(sc.as_u16() + start_row, range_n, static_cast<uint16_t>(sid), tmp.data());
            } else {
                const uint32_t* p = sc.as_u32() + start_row;
                for (size_t i = 0; i < range_n; ++i) if (p[i] == sid) tmp[i >> 6] |= (1ULL << (i & 63));
            }
            mask_or(cur.data(), tmp.data(), n_words);
        }
    } else if (tbl.column(pp.col).dtype() == DType::Double) {
        const Column& dc = tbl.column(pp.col);
        log_bytes += range_n * 8;
        phy_bytes += range_n * 8;
        if (pp.kind == Predicate::Kind::Between) {
            std::vector<uint64_t> m2(n_words, 0);
            k_filter_mask_f64(dc.as_double() + start_row, range_n, CmpOp::Ge, pp.num_val, cur.data(), b);
            k_filter_mask_f64(dc.as_double() + start_row, range_n, CmpOp::Le, pp.num_hi, m2.data(), b);
            mask_and(cur.data(), m2.data(), n_words);
        } else {
            k_filter_mask_f64(dc.as_double() + start_row, range_n, pp.op, pp.num_val, cur.data(), b);
        }
    } else {
        const Column& ic = tbl.column(pp.col);
        double scale = ic.is_scaled() ? ic.scale() : 1.0;
        log_bytes += range_n * 8;
        phy_bytes += (range_n * ic.compressed_bytes()) / std::max<uint64_t>(1, n);
        std::vector<int64_t> buf(kBlockSize);
        size_t pos = 0;
        while (pos < range_n) {
            size_t take = std::min<size_t>(kBlockSize, range_n - pos);
            k_decode_i64_range(ic, start_row + pos, take, buf.data(), b);
            for (size_t k = 0; k < take; ++k) {
                double v = static_cast<double>(buf[k]) * scale;
                bool ok = (pp.kind == Predicate::Kind::Between)
                        ? (v >= pp.num_val && v <= pp.num_hi)
                        : eval_cmp_f64(v, pp.op, pp.num_val);
                if (ok) cur[(pos + k) >> 6] |= (1ULL << ((pos + k) & 63));
            }
            pos += take;
        }
    }
    return cur;
}

} // namespace

QueryResult execute_query(const Database& db, const QueryPlan& plan, Backend req_backend) {
    Backend b = resolve_backend(req_backend);
    QueryResult res;
    res.backend_used = b;

    const Table& tbl = db.table(plan.table_name);
    const uint64_t n = tbl.row_count();
    std::ostringstream ptxt;
    ptxt << "Plan: backend=" << backend_name(b) << " table=" << plan.table_name
         << " (" << n << " rows, " << (tbl.is_parted() ? "parted `p#`" : "time-sorted") << ")\n";

    uint64_t t0 = now_ns();

    int32_t single_sym = -1;
    std::vector<uint32_t> multi_syms;
    bool sym_impossible = false;
    bool has_or = (plan.where_or.size() > 1);

    if (!has_or) {
        for (const auto& pred : plan.where) {
            if (pred.col == "sym" && tbl.has_column("sym")) {
                const Column& sc = tbl.column("sym");
                if (pred.kind == Predicate::Kind::Cmp && pred.op == CmpOp::Eq) {
                    int32_t id = sc.dict().find_or_neg(pred.str_val);
                    if (id < 0) sym_impossible = true;
                    else { single_sym = id; multi_syms.push_back(static_cast<uint32_t>(id)); }
                } else if (pred.kind == Predicate::Kind::InList) {
                    for (const auto& s : pred.str_list) {
                        int32_t id = sc.dict().find_or_neg(s);
                        if (id >= 0) multi_syms.push_back(static_cast<uint32_t>(id));
                    }
                    if (multi_syms.empty()) sym_impossible = true;
                    else if (multi_syms.size() == 1) single_sym = static_cast<int32_t>(multi_syms[0]);
                }
            }
        }
    }

    // ---- Case 1: ASOF JOIN (with optional tolerance_ns!) ----
    if (plan.is_aj || (!plan.items.empty() && plan.items[0].func == AggFunc::AjStats)) {
        std::string rname = plan.right_table.empty() ? "quotes" : plan.right_table;
        const Table& quotes = db.table(rname);
        ptxt << "  Operator: Parallel O(N+M) Dense-Array Asof Join aj(" << plan.table_name << ", " << rname;
        if (plan.aj_tolerance_ns >= 0) ptxt << ", tol=" << plan.aj_tolerance_ns << "ns";
        ptxt << ")\n";
        std::vector<AjRow> sample_rows;
        bool want_rows = (!plan.items.empty() && plan.items[0].func == AggFunc::AjStats);
        AjSummary aj = k_asof_join(tbl, quotes, single_sym,
                                   want_rows ? plan.limit : 0,
                                   want_rows ? &sample_rows : nullptr, b, plan.aj_tolerance_ns);
        res.rows_scanned = n + quotes.row_count();
        res.rows_matched = aj.matched;
        res.logical_bytes = tbl.column("ts").uncompressed_bytes() + tbl.column("sym").uncompressed_bytes() +
                            tbl.column("price").uncompressed_bytes() + quotes.column("ts").uncompressed_bytes() +
                            quotes.column("sym").uncompressed_bytes() + quotes.column("bid").uncompressed_bytes() +
                            quotes.column("ask").uncompressed_bytes();
        res.physical_bytes = tbl.column("ts").compressed_bytes() + tbl.column("sym").compressed_bytes() +
                             tbl.column("price").compressed_bytes() + quotes.column("ts").compressed_bytes() +
                             quotes.column("sym").compressed_bytes() + quotes.column("bid").compressed_bytes() +
                             quotes.column("ask").compressed_bytes();
        if (want_rows) {
            res.columns = {"ts", "sym", "price", "bid", "ask", "mid", "spread"};
            res.typed_cols.resize(7);
            res.typed_cols[0] = {"ts", ResultColKind::Int64, {}, {}, {}};
            res.typed_cols[1] = {"sym", ResultColKind::String, {}, {}, {}};
            res.typed_cols[2] = {"price", ResultColKind::Double, {}, {}, {}};
            res.typed_cols[3] = {"bid", ResultColKind::Double, {}, {}, {}};
            res.typed_cols[4] = {"ask", ResultColKind::Double, {}, {}, {}};
            res.typed_cols[5] = {"mid", ResultColKind::Double, {}, {}, {}};
            res.typed_cols[6] = {"spread", ResultColKind::Double, {}, {}, {}};
            const auto& dict = tbl.column("sym").dict();
            for (const auto& r : sample_rows) {
                if (!r.matched) continue;
                double mid = 0.5 * (r.bid + r.ask);
                double spr = r.ask - r.bid;
                std::string sname(dict.get(r.sym_id));
                res.typed_cols[0].i64_vals.push_back(r.ts);
                res.typed_cols[1].str_vals.push_back(sname);
                res.typed_cols[2].f64_vals.push_back(r.price);
                res.typed_cols[3].f64_vals.push_back(r.bid);
                res.typed_cols[4].f64_vals.push_back(r.ask);
                res.typed_cols[5].f64_vals.push_back(mid);
                res.typed_cols[6].f64_vals.push_back(spr);
                res.rows.push_back({
                    std::to_string(r.ts), std::move(sname),
                    fmt_num(r.price, 2), fmt_num(r.bid, 2), fmt_num(r.ask, 2),
                    fmt_num(mid, 3), fmt_num(spr, 3)
                });
            }
        } else {
            std::vector<std::string> out_row;
            for (const auto& it : plan.items) {
                res.columns.push_back(it.alias);
                switch (it.func) {
                    case AggFunc::Count:
                        push_typed_i64(res, it.alias, static_cast<int64_t>(aj.matched));
                        out_row.push_back(std::to_string(aj.matched)); break;
                    case AggFunc::AvgMid:
                        push_typed_f64(res, it.alias, aj.avg_mid());
                        out_row.push_back(fmt_num(aj.avg_mid(), 4)); break;
                    case AggFunc::AvgSpread:
                        push_typed_f64(res, it.alias, aj.avg_spread());
                        out_row.push_back(fmt_num(aj.avg_spread(), 5)); break;
                    case AggFunc::AvgEffHalf:
                        push_typed_f64(res, it.alias, aj.avg_eff_half());
                        out_row.push_back(fmt_num(aj.avg_eff_half(), 5)); break;
                    default:
                        push_typed_str(res, it.alias, "N/A");
                        out_row.push_back("N/A"); break;
                }
            }
            res.rows.push_back(std::move(out_row));
        }
        res.elapsed_ns = now_ns() - t0;
        res.plan_text = ptxt.str();
        return res;
    }

    // ---- Row Range Clipping (sorted ts binary search OR parted `p#` index!) ----
    size_t start_row = 0, end_row = n;
    if (sym_impossible) {
        start_row = end_row = 0;
    } else if (!has_or && tbl.is_parted() && single_sym >= 0 && tbl.column("sym").is_parted()) {
        PartedEntry pe = tbl.column("sym").parted().range(static_cast<uint32_t>(single_sym));
        start_row = static_cast<size_t>(pe.start_row);
        end_row = static_cast<size_t>(pe.end_row);
        res.blocks_pruned = (n - (end_row - start_row)) >> kBlockShift;
        ptxt << "  Access: Parted `p#` slice [" << start_row << ", " << end_row << ")\n";
    } else if (!has_or && tbl.has_column("ts") && tbl.column("ts").is_sorted()) {
        const Column& ts_col = tbl.column("ts");
        for (const auto& pred : plan.where) {
            if (pred.col != "ts") continue;
            if (pred.kind == Predicate::Kind::Between) {
                size_t lo = static_cast<size_t>(ts_col.lower_bound_i64(static_cast<int64_t>(pred.num_val), b));
                size_t hi = static_cast<size_t>(ts_col.upper_bound_i64(static_cast<int64_t>(pred.num_hi), b));
                start_row = std::max(start_row, lo);
                end_row = std::min(end_row, hi);
                ptxt << "  Access: Sorted ts binary search [" << start_row << ", " << end_row << ")\n";
            } else if (pred.kind == Predicate::Kind::Cmp) {
                int64_t tv = static_cast<int64_t>(pred.num_val);
                if (pred.op == CmpOp::Ge) start_row = std::max(start_row, static_cast<size_t>(ts_col.lower_bound_i64(tv, b)));
                if (pred.op == CmpOp::Gt) start_row = std::max(start_row, static_cast<size_t>(ts_col.upper_bound_i64(tv, b)));
                if (pred.op == CmpOp::Le) end_row = std::min(end_row, static_cast<size_t>(ts_col.upper_bound_i64(tv, b)));
                if (pred.op == CmpOp::Lt) end_row = std::min(end_row, static_cast<size_t>(ts_col.lower_bound_i64(tv, b)));
            }
        }
        if (start_row > end_row) start_row = end_row;
        res.blocks_pruned = (n - (end_row - start_row)) >> kBlockShift;
    }
    const size_t range_n = end_row - start_row;
    res.rows_scanned = range_n;

    // ---- Case 2: OHLCV ----
    if (!plan.items.empty() && plan.items[0].func == AggFunc::Ohlcv) {
        int64_t bar_ns = plan.items[0].param_i64;
        bool by_sym = (plan.by_col == "sym");
        ptxt << "  Operator: OHLCV(" << (bar_ns / 1000000000LL) << "s)"
             << (by_sym ? " BY sym" : "") << " [fused single-pass per bar]\n";
        auto bars = k_ohlcv_bars(tbl, bar_ns, by_sym,
                                 (tbl.is_parted() ? -1 : single_sym), start_row, end_row, b);
        res.rows_matched = bars.size();
        res.logical_bytes = range_n * (8 + 8 + 8 + (by_sym || single_sym >= 0 ? 8 : 0));
        res.physical_bytes = tbl.column("ts").compressed_bytes() + tbl.column("price").compressed_bytes() +
                             tbl.column("volume").compressed_bytes() +
                             (by_sym || single_sym >= 0 ? tbl.column("sym").compressed_bytes() : 0);
        res.columns = {"bar_ts", "sym", "open", "high", "low", "close", "volume", "vwap", "trades"};
        res.typed_cols.resize(9);
        res.typed_cols[0] = {"bar_ts", ResultColKind::Int64, {}, {}, {}};
        res.typed_cols[1] = {"sym", ResultColKind::String, {}, {}, {}};
        res.typed_cols[2] = {"open", ResultColKind::Double, {}, {}, {}};
        res.typed_cols[3] = {"high", ResultColKind::Double, {}, {}, {}};
        res.typed_cols[4] = {"low", ResultColKind::Double, {}, {}, {}};
        res.typed_cols[5] = {"close", ResultColKind::Double, {}, {}, {}};
        res.typed_cols[6] = {"volume", ResultColKind::Double, {}, {}, {}};
        res.typed_cols[7] = {"vwap", ResultColKind::Double, {}, {}, {}};
        res.typed_cols[8] = {"trades", ResultColKind::Int64, {}, {}, {}};
        const auto& dict = tbl.column("sym").dict();
        size_t show = std::min(plan.limit, bars.size());
        for (size_t i = 0; i < show; ++i) {
            const auto& br = bars[i];
            std::string sname = (by_sym || single_sym >= 0) ? std::string(dict.get(br.sym_id)) : "ALL";
            double vw = br.vwap();
            res.typed_cols[0].i64_vals.push_back(br.bar_ts);
            res.typed_cols[1].str_vals.push_back(sname);
            res.typed_cols[2].f64_vals.push_back(br.open);
            res.typed_cols[3].f64_vals.push_back(br.high);
            res.typed_cols[4].f64_vals.push_back(br.low);
            res.typed_cols[5].f64_vals.push_back(br.close);
            res.typed_cols[6].f64_vals.push_back(br.volume);
            res.typed_cols[7].f64_vals.push_back(vw);
            res.typed_cols[8].i64_vals.push_back(static_cast<int64_t>(br.trades));
            res.rows.push_back({
                std::to_string(br.bar_ts), std::move(sname),
                fmt_num(br.open, 2), fmt_num(br.high, 2), fmt_num(br.low, 2), fmt_num(br.close, 2),
                fmt_num(br.volume, 0), fmt_num(vw, 4), std::to_string(br.trades)
            });
        }
        res.elapsed_ns = now_ns() - t0;
        res.plan_text = ptxt.str();
        return res;
    }

    // ---- Fast Path A0: Zero-mask fused single-predicate COUNT (no 12.5 MB bitmask!) ----
    if (!has_or && plan.items.size() == 1 && plan.items[0].func == AggFunc::Count &&
        plan.where.size() == 1 && plan.where[0].kind == Predicate::Kind::Cmp && !sym_impossible) {
        const auto& pred = plan.where[0];
        if (pred.col == "sym" && pred.op == CmpOp::Eq && !tbl.is_parted() &&
            tbl.column("sym").code_width() == 1) {
            const Column& sc = tbl.column("sym");
            uint64_t cnt = k_filter_sym_u8_count(sc.as_u8() + start_row, range_n, static_cast<uint8_t>(single_sym), b);
            ptxt << "  Operator: Zero-Mask SIMD Symbol Count (32 syms/cycle AVX2)\n";
            res.columns = {plan.items[0].alias};
            push_typed_i64(res, plan.items[0].alias, static_cast<int64_t>(cnt));
            res.rows.push_back({std::to_string(cnt)});
            res.rows_matched = cnt;
            res.logical_bytes = range_n * 8;
            res.physical_bytes = range_n;
            res.elapsed_ns = now_ns() - t0;
            res.plan_text = ptxt.str();
            return res;
        }
        if (pred.col != "sym" && pred.col != "ts" && tbl.column(pred.col).dtype() == DType::Double) {
            const Column& dc = tbl.column(pred.col);
            uint64_t cnt = k_filter_count_f64(dc.as_double() + start_row, range_n, pred.op, pred.num_val, b);
            ptxt << "  Operator: Zero-Mask Branchless SIMD Filter Count\n";
            res.columns = {plan.items[0].alias};
            push_typed_i64(res, plan.items[0].alias, static_cast<int64_t>(cnt));
            res.rows.push_back({std::to_string(cnt)});
            res.rows_matched = cnt;
            res.logical_bytes = range_n * 8;
            res.physical_bytes = range_n * 8;
            res.elapsed_ns = now_ns() - t0;
            res.plan_text = ptxt.str();
            return res;
        }
    }

    // ---- Fast Path A: Zero-mask fused single-symbol VWAP (`WHERE sym = 'X'` on 1B dict codes) ----
    if (!has_or && plan.items.size() == 1 && plan.items[0].func == AggFunc::Vwap &&
        plan.where.size() == 1 && plan.where[0].col == "sym" && plan.where[0].kind == Predicate::Kind::Cmp &&
        plan.where[0].op == CmpOp::Eq && !sym_impossible && !tbl.is_parted() &&
        tbl.column("sym").code_width() == 1 && tbl.column("price").dtype() == DType::Double) {
        const Column& pc = tbl.column("price");
        const Column& vc = tbl.column("volume");
        const Column& sc = tbl.column("sym");
        VwapResult vw = k_filtered_vwap_sym_u8(pc.as_double(), sc.as_u8(), vc, start_row, range_n,
                                               static_cast<uint8_t>(single_sym), b);
        ptxt << "  Operator: Zero-Mask Fused sym=='" << plan.where[0].str_val << "' + VWAP\n";
        res.columns = {plan.items[0].alias};
        push_typed_f64(res, plan.items[0].alias, vw.vwap());
        res.rows.push_back({fmt_num(vw.vwap(), 4)});
        res.rows_matched = vw.count;
        res.logical_bytes = range_n * (8 + 8 + 8);
        res.physical_bytes = range_n * (8 + 1) + (range_n * vc.compressed_bytes()) / std::max<uint64_t>(1, n);
        res.elapsed_ns = now_ns() - t0;
        res.plan_text = ptxt.str();
        return res;
    }

    // ---- Build selection mask for remaining WHERE predicates (AND or DNF OR!) ----
    std::vector<const Predicate*> post_preds;
    if (!has_or) {
        for (const auto& pred : plan.where) {
            if (pred.col == "ts" && tbl.column("ts").is_sorted()) continue;
            if (pred.col == "sym" && tbl.is_parted() && single_sym >= 0) continue;
            post_preds.push_back(&pred);
        }
    }

    bool use_mask = has_or || !post_preds.empty();
    std::vector<uint64_t> mask;
    uint64_t matched = range_n;
    if (use_mask && range_n > 0) {
        size_t n_words = (range_n + 63) >> 6;
        if (has_or) {
            mask.assign(n_words, 0);
            for (const auto& conj : plan.where_or) {
                std::vector<uint64_t> gm(n_words, ~0ULL);
                for (const auto& pp : conj) {
                    auto cm = eval_single_predicate(tbl, pp, start_row, range_n, b, res.logical_bytes, res.physical_bytes);
                    mask_and(gm.data(), cm.data(), n_words);
                }
                mask_or(mask.data(), gm.data(), n_words);
            }
            ptxt << "  Filter: DNF OR (" << plan.where_or.size() << " branch(es))\n";
        } else {
            mask.assign(n_words, ~0ULL);
            for (const Predicate* pp : post_preds) {
                auto cm = eval_single_predicate(tbl, *pp, start_row, range_n, b, res.logical_bytes, res.physical_bytes);
                mask_and(mask.data(), cm.data(), n_words);
            }
        }
        matched = mask_popcount(mask.data(), range_n);
    }
    res.rows_matched = matched;

    // ---- Fast Path B: Fused Single-Pass Multi-Aggregate Planner (no mask, raw double price!) ----
    bool can_fuse = (!use_mask && range_n > 0 && tbl.has_column("price") &&
                     tbl.column("price").dtype() == DType::Double && !plan.items.empty());
    bool need_vol = false;
    for (const auto& it : plan.items) {
        bool ok_fn = (it.func == AggFunc::Count) ||
                     (it.func == AggFunc::Vwap) ||
                     ((it.func == AggFunc::Sum || it.func == AggFunc::Min || it.func == AggFunc::Max ||
                       it.func == AggFunc::Avg || it.func == AggFunc::Stddev) && it.col == "price");
        if (!ok_fn) { can_fuse = false; break; }
        if (it.func == AggFunc::Vwap) need_vol = true;
    }
    if (can_fuse && (plan.items.size() > 1 || plan.items[0].func == AggFunc::Stddev)) {
        const Column& pc = tbl.column("price");
        const Column* vc = need_vol ? &tbl.column("volume") : nullptr;
        FullAggResult fa = k_full_agg_col(pc.as_double(), vc, start_row, range_n, b);
        ptxt << "  Operator: Fused Single-Pass Multi-Aggregate (" << plan.items.size() << " exprs, 1 scan)\n";
        std::vector<std::string> row_out;
        for (const auto& it : plan.items) {
            res.columns.push_back(it.alias);
            switch (it.func) {
                case AggFunc::Count:
                    push_typed_i64(res, it.alias, static_cast<int64_t>(fa.count));
                    row_out.push_back(std::to_string(fa.count)); break;
                case AggFunc::Sum:
                    push_typed_f64(res, it.alias, fa.sum);
                    row_out.push_back(fmt_num(fa.sum, 2)); break;
                case AggFunc::Min:
                    push_typed_f64(res, it.alias, fa.min_v);
                    row_out.push_back(fmt_num(fa.min_v, 4)); break;
                case AggFunc::Max:
                    push_typed_f64(res, it.alias, fa.max_v);
                    row_out.push_back(fmt_num(fa.max_v, 4)); break;
                case AggFunc::Avg:
                    push_typed_f64(res, it.alias, fa.mean());
                    row_out.push_back(fmt_num(fa.mean(), 4)); break;
                case AggFunc::Stddev:
                    push_typed_f64(res, it.alias, fa.stddev(0));
                    row_out.push_back(fmt_num(fa.stddev(0), 4)); break;
                case AggFunc::Vwap:
                    push_typed_f64(res, it.alias, fa.vwap());
                    row_out.push_back(fmt_num(fa.vwap(), 4)); break;
                default:
                    push_typed_i64(res, it.alias, 0);
                    row_out.push_back("0"); break;
            }
        }
        res.rows.push_back(std::move(row_out));
        res.logical_bytes += range_n * (need_vol ? 16 : 8);
        res.physical_bytes += range_n * 8 + (need_vol ? (range_n * vc->compressed_bytes()) / std::max<uint64_t>(1, n) : 0);
        res.elapsed_ns = now_ns() - t0;
        res.plan_text = ptxt.str();
        return res;
    }

    // ---- General Item Execution ----
    std::vector<std::string> row_out;
    for (const auto& it : plan.items) {
        res.columns.push_back(it.alias);
        if (range_n == 0 || matched == 0) {
            push_typed_i64(res, it.alias, 0);
            row_out.push_back("0");
            continue;
        }
        if (it.func == AggFunc::Count) {
            push_typed_i64(res, it.alias, static_cast<int64_t>(matched));
            row_out.push_back(std::to_string(matched));
        } else if (it.func == AggFunc::Twap) {
            TwapResult tw = k_twap(tbl, start_row, end_row, b);
            res.logical_bytes += range_n * 16;
            res.physical_bytes += range_n * 8 + (range_n * tbl.column("ts").compressed_bytes()) / std::max<uint64_t>(1, n);
            push_typed_f64(res, it.alias, tw.twap());
            row_out.push_back(fmt_num(tw.twap(), 4));
        } else if (it.func == AggFunc::RollingVwapTime) {
            RollingDigest rd = k_rolling_vwap_time_ns(tbl, it.param_i64, start_row, end_row,
                                                      (tbl.is_parted() ? -1 : single_sym), b);
            res.logical_bytes += range_n * 24;
            res.physical_bytes += range_n * 8 +
                (range_n * (tbl.column("ts").compressed_bytes() + tbl.column("volume").compressed_bytes())) / std::max<uint64_t>(1, n);
            push_typed_f64(res, it.alias, rd.last);
            row_out.push_back("last=" + fmt_num(rd.last, 4) + " min=" + fmt_num(rd.min_v, 4) + " max=" + fmt_num(rd.max_v, 4));
        } else if (it.func == AggFunc::Vwap) {
            const Column& pc = tbl.column("price");
            const Column& vc = tbl.column("volume");
            VwapResult vw;
            if (!use_mask && pc.is_scaled()) {
                vw = (b == Backend::MtAvx2)
                    ? mt_k::vwap_scaled_cols(pc, vc, pc.scale(), start_row, range_n)
                    : avx2_k::vwap_scaled_cols(pc, vc, pc.scale(), start_row, range_n);
                res.logical_bytes += range_n * 16;
                res.physical_bytes += (range_n * (pc.compressed_bytes() + vc.compressed_bytes())) / std::max<uint64_t>(1, n);
                ptxt << "  Operator: Decimal64 Scaled VWAP (price " << encoding_name(pc.encoding())
                     << " * " << pc.scale() << ")\n";
            } else if (!use_mask) {
                vw = k_vwap_col_f64_i64(pc.as_double(), vc, start_row, range_n, b);
                res.logical_bytes += range_n * 16;
                res.physical_bytes += range_n * 8 + (range_n * vc.compressed_bytes()) / std::max<uint64_t>(1, n);
            } else {
                alignas(32) int64_t vbuf[kBlockSize];
                double pv = 0.0, vs = 0.0;
                const double* price_p = pc.as_double() + start_row;
                size_t pos = 0;
                while (pos < range_n) {
                    size_t take = std::min<size_t>(kBlockSize, range_n - pos);
                    size_t w0 = pos >> 6, w1 = (pos + take + 63) >> 6;
                    bool any = false;
                    for (size_t w = w0; w < w1; ++w) if (mask[w]) { any = true; break; }
                    if (!any) { pos += take; continue; }
                    k_decode_i64_range(vc, start_row + pos, take, vbuf, b);
                    for (size_t k = 0; k < take; ++k) {
                        size_t idx = pos + k;
                        if (mask[idx >> 6] & (1ULL << (idx & 63))) {
                            double dv = static_cast<double>(vbuf[k]);
                            pv += price_p[idx] * dv; vs += dv;
                        }
                    }
                    pos += take;
                }
                vw = {pv, vs, matched};
                res.logical_bytes += range_n * 16;
                res.physical_bytes += range_n * 8 + (range_n * vc.compressed_bytes()) / std::max<uint64_t>(1, n);
            }
            push_typed_f64(res, it.alias, vw.vwap());
            row_out.push_back(fmt_num(vw.vwap(), 4));
        } else if (it.func == AggFunc::RollingVwap) {
            const Column& pc = tbl.column("price");
            const Column& vc = tbl.column("volume");
            RollingDigest rd;
            if (!use_mask) {
                rd = k_rolling_vwap_col(pc.as_double(), vc, start_row, range_n, static_cast<size_t>(it.param_i64), nullptr, b);
            } else {
                std::vector<double> mp; std::vector<int64_t> mv;
                mp.reserve(static_cast<size_t>(matched)); mv.reserve(static_cast<size_t>(matched));
                alignas(32) int64_t vbuf[kBlockSize];
                const double* price_p = pc.as_double() + start_row;
                size_t pos = 0;
                while (pos < range_n) {
                    size_t take = std::min<size_t>(kBlockSize, range_n - pos);
                    size_t w0 = pos >> 6, w1 = (pos + take + 63) >> 6;
                    bool any = false;
                    for (size_t w = w0; w < w1; ++w) if (mask[w]) { any = true; break; }
                    if (!any) { pos += take; continue; }
                    k_decode_i64_range(vc, start_row + pos, take, vbuf, b);
                    for (size_t k = 0; k < take; ++k) {
                        size_t idx = pos + k;
                        if (mask[idx >> 6] & (1ULL << (idx & 63))) {
                            mp.push_back(price_p[idx]); mv.push_back(vbuf[k]);
                        }
                    }
                    pos += take;
                }
                if (b == Backend::Scalar) rd = scalar_k::rolling_vwap_f64_i64(mp.data(), mv.data(), mp.size(), static_cast<size_t>(it.param_i64), nullptr);
                else rd = avx2_k::rolling_vwap_f64_i64(mp.data(), mv.data(), mp.size(), static_cast<size_t>(it.param_i64), nullptr);
            }
            res.logical_bytes += range_n * 16;
            res.physical_bytes += range_n * 8 + (range_n * vc.compressed_bytes()) / std::max<uint64_t>(1, n);
            push_typed_f64(res, it.alias, rd.last);
            row_out.push_back("last=" + fmt_num(rd.last, 4) + " min=" + fmt_num(rd.min_v, 4) + " max=" + fmt_num(rd.max_v, 4));
        } else if (it.func == AggFunc::Ema) {
            const Column& pc = tbl.column(it.col);
            EmaDigest ed;
            if (!use_mask) {
                ed = k_ema_f64(pc.as_double() + start_row, range_n, it.param_f64, nullptr, b);
            } else {
                std::vector<double> mp; mp.reserve(static_cast<size_t>(matched));
                const double* p = pc.as_double() + start_row;
                std::vector<uint32_t> idxs(static_cast<size_t>(matched));
                size_t cnt = k_compress_mask_indices(mask.data(), range_n, idxs.data(), b);
                for (size_t i = 0; i < cnt; ++i) mp.push_back(p[idxs[i]]);
                ed = k_ema_f64(mp.data(), mp.size(), it.param_f64, nullptr, b);
            }
            res.logical_bytes += range_n * 8;
            res.physical_bytes += range_n * 8;
            push_typed_f64(res, it.alias, ed.last);
            row_out.push_back("last=" + fmt_num(ed.last, 4) + " min=" + fmt_num(ed.min_v, 4) + " max=" + fmt_num(ed.max_v, 4));
        } else {
            const Column& col = tbl.column(it.col);
            if (col.is_scaled()) {
                AggResult st = (b == Backend::MtAvx2)
                    ? mt_k::scan_stats_scaled_col(col, col.scale(), start_row, range_n)
                    : avx2_k::scan_stats_scaled_col(col, col.scale(), start_row, range_n);
                res.logical_bytes += range_n * 8;
                res.physical_bytes += (range_n * col.compressed_bytes()) / std::max<uint64_t>(1, n);
                if (it.func == AggFunc::Sum) { push_typed_f64(res, it.alias, st.sum); row_out.push_back(fmt_num(st.sum, 2)); }
                else if (it.func == AggFunc::Min) { push_typed_f64(res, it.alias, st.min_v); row_out.push_back(fmt_num(st.min_v, 4)); }
                else if (it.func == AggFunc::Max) { push_typed_f64(res, it.alias, st.max_v); row_out.push_back(fmt_num(st.max_v, 4)); }
                else if (it.func == AggFunc::Avg) { push_typed_f64(res, it.alias, st.mean()); row_out.push_back(fmt_num(st.mean(), 4)); }
                else { push_typed_str(res, it.alias, "N/A"); row_out.push_back("N/A"); }
            } else if (col.dtype() == DType::Double) {
                if (it.func == AggFunc::Stddev && !use_mask) {
                    FullAggResult fa = k_full_agg_col(col.as_double(), nullptr, start_row, range_n, b);
                    res.logical_bytes += range_n * 8;
                    res.physical_bytes += range_n * 8;
                    push_typed_f64(res, it.alias, fa.stddev(0));
                    row_out.push_back(fmt_num(fa.stddev(0), 4));
                } else {
                    AggResult st;
                    if (!use_mask) st = k_scan_stats_f64(col.as_double() + start_row, range_n, b);
                    else {
                        const double* p = col.as_double() + start_row;
                        double sum = 0.0, mn = 0.0, mx = 0.0;
                        bool first = true;
                        size_t n_words = (range_n + 63) >> 6;
                        for (size_t w = 0; w < n_words; ++w) {
                            uint64_t word = mask[w];
                            size_t base = w << 6;
                            while (word) {
                                uint64_t tz = static_cast<uint64_t>(__builtin_ctzll(word));
                                size_t idx = base + static_cast<size_t>(tz);
                                if (idx < range_n) {
                                    double v = p[idx];
                                    if (first) { mn = mx = v; first = false; }
                                    else { if (v < mn) mn = v; if (v > mx) mx = v; }
                                    sum += v;
                                }
                                word &= (word - 1);
                            }
                        }
                        st = {sum, mn, mx, matched};
                    }
                    res.logical_bytes += range_n * 8;
                    res.physical_bytes += range_n * 8;
                    if (it.func == AggFunc::Sum) { push_typed_f64(res, it.alias, st.sum); row_out.push_back(fmt_num(st.sum, 2)); }
                    else if (it.func == AggFunc::Min) { push_typed_f64(res, it.alias, st.min_v); row_out.push_back(fmt_num(st.min_v, 4)); }
                    else if (it.func == AggFunc::Max) { push_typed_f64(res, it.alias, st.max_v); row_out.push_back(fmt_num(st.max_v, 4)); }
                    else if (it.func == AggFunc::Avg) { push_typed_f64(res, it.alias, st.mean()); row_out.push_back(fmt_num(st.mean(), 4)); }
                }
            } else {
                IntAggResult st = k_scan_stats_i64_col(col, start_row, range_n, b);
                res.logical_bytes += range_n * 8;
                res.physical_bytes += (range_n * col.compressed_bytes()) / std::max<uint64_t>(1, n);
                if (it.func == AggFunc::Sum) { push_typed_f64(res, it.alias, st.sum); row_out.push_back(fmt_num(st.sum, 0)); }
                else if (it.func == AggFunc::Min) { push_typed_i64(res, it.alias, st.min_v); row_out.push_back(std::to_string(st.min_v)); }
                else if (it.func == AggFunc::Max) { push_typed_i64(res, it.alias, st.max_v); row_out.push_back(std::to_string(st.max_v)); }
                else if (it.func == AggFunc::Avg) { push_typed_f64(res, it.alias, st.mean()); row_out.push_back(fmt_num(st.mean(), 2)); }
            }
        }
    }
    res.rows.push_back(std::move(row_out));
    res.elapsed_ns = now_ns() - t0;
    res.plan_text = ptxt.str();
    return res;
}

QueryResult run_query(const Database& db, const std::string& sql, Backend backend) {
    QueryPlan plan = parse_query(sql);
    return execute_query(db, plan, backend);
}

} // namespace mkdb
