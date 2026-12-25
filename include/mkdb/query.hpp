#pragma once

#include "mkdb/table.hpp"
#include "mkdb/kernels.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mkdb {

// Database catalog holding zero-copy memory-mapped tables
class Database {
public:
    void mount(const std::string& name, const std::string& dir_path);
    bool has(const std::string& name) const;
    const Table& table(const std::string& name) const;
    std::vector<std::string> names() const;
private:
    std::unordered_map<std::string, Table> tables_;
};

// Parsed query AST supporting a kdb+/q-inspired time-series SQL DSL:
// Examples:
//   SELECT count(), min(price), max(price), avg(price), vwap() FROM trades WHERE sym = 'AAPL'
//   SELECT sum(price * volume) / sum(volume) AS vwap FROM trades WHERE price > 200.0 AND ts BETWEEN t0 AND t1
//   SELECT ohlcv(1m) FROM trades WHERE sym = 'AAPL'
//   SELECT ohlcv(5s) BY sym FROM trades LIMIT 20
//   SELECT rolling_vwap(100) FROM trades WHERE sym = 'AAPL'
//   SELECT ema(0.05) FROM trades WHERE sym = 'AAPL'
//   SELECT aj(trades, quotes) FROM trades WHERE sym = 'AAPL' LIMIT 10
//   SELECT count(), avg_spread(), avg_eff_half() FROM aj(trades, quotes) WHERE sym = 'AAPL'
enum class AggFunc : uint8_t {
    Count,
    Sum,
    Min,
    Max,
    Avg,
    Stddev,
    Vwap,
    Twap,
    Ohlcv,
    RollingVwap,
    RollingVwapTime,
    Ema,
    AjStats,
    AvgMid,
    AvgSpread,
    AvgEffHalf,
};

struct SelectItem {
    AggFunc     func = AggFunc::Count;
    std::string col;        // e.g. "price", "volume", "ts"
    std::string alias;
    double      param_f64 = 0.0; // ema alpha
    int64_t     param_i64 = 0;   // bar_ns or rolling window
};

struct Predicate {
    enum class Kind : uint8_t { Cmp, Between, InList };
    Kind                     kind = Kind::Cmp;
    std::string              col;
    CmpOp                    op   = CmpOp::Eq;
    bool                     is_str = false;
    std::string              str_val;
    double                   num_val = 0.0;
    double                   num_hi  = 0.0;
    std::vector<std::string> str_list;
};

struct QueryPlan {
    bool                     is_aj = false;
    int64_t                  aj_tolerance_ns = -1; // -1 = unlimited
    std::string              table_name;
    std::string              right_table;   // for aj(left, right[, tol])
    std::vector<SelectItem>  items;
    std::vector<Predicate>   where;
    std::vector<std::vector<Predicate>> where_or; // optional OR groups when > 1 disjunct
    std::string              by_col;        // e.g. "sym" for OHLCV BY sym
    size_t                   limit = 20;
    bool                     explain = false;
};

enum class ResultColKind : uint8_t {
    String = 0,
    Int64  = 1,
    Double = 2,
};

struct TypedColumn {
    std::string              name;
    ResultColKind            kind = ResultColKind::String;
    std::vector<std::string> str_vals;
    std::vector<int64_t>     i64_vals;
    std::vector<double>      f64_vals;
};

struct QueryResult {
    std::vector<std::string>              columns;
    std::vector<std::vector<std::string>> rows;
    std::vector<TypedColumn>              typed_cols; // full IEEE-754 / int64 precision for MKIP v2 binary IPC
    std::string                           plan_text;
    uint64_t                              rows_scanned = 0;
    uint64_t                              rows_matched = 0;
    uint64_t                              blocks_pruned = 0;
    uint64_t                              elapsed_ns = 0;
    uint64_t                              logical_bytes = 0;
    uint64_t                              physical_bytes = 0;
    Backend                               backend_used = Backend::Avx2;

    std::string format_table() const;
    std::string format_metrics() const;
};

QueryPlan parse_query(const std::string& sql);
QueryResult execute_query(const Database& db, const QueryPlan& plan, Backend backend);
QueryResult run_query(const Database& db, const std::string& sql, Backend backend);

// Parse duration string like "100ms", "1s", "5s", "1m", "5m", "1h" into nanoseconds
int64_t parse_duration_ns(const std::string& s);

} // namespace mkdb
