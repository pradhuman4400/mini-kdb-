#pragma once

#include "mkdb/types.hpp"
#include "mkdb/column.hpp"
#include "mkdb/table.hpp"
#include <cstdint>
#include <cstddef>
#include <vector>

namespace mkdb {

struct RollingDigest {
    uint64_t count = 0;
    double   sum   = 0.0;
    double   min_v = 0.0;
    double   max_v = 0.0;
    double   last  = 0.0;
};

struct EmaDigest {
    uint64_t count = 0;
    double   sum   = 0.0;
    double   min_v = 0.0;
    double   max_v = 0.0;
    double   last  = 0.0;
};

struct EmaAffineSummary {
    double mul = 1.0; // b^n
    double add = 0.0; // affine contribution of x[0..n-1]
};

struct TwapResult {
    double   weighted_sum = 0.0;
    double   total_dt     = 0.0;
    uint64_t count        = 0;
    double twap() const { return total_dt > 0.0 ? (weighted_sum / total_dt) : 0.0; }
};

struct AjRow {
    int64_t  ts     = 0;
    uint32_t sym_id = 0;
    double   price  = 0.0;
    double   bid    = 0.0;
    double   ask    = 0.0;
    uint8_t  matched = 0;
};

// Resolve requested backend against actual CPU capabilities
Backend resolve_backend(Backend requested);

// ======================== Backend Kernel Namespaces ========================
namespace scalar_k {
    AggResult   scan_stats_f64(const double* data, size_t n);
    double      scan_sum_f64(const double* data, size_t n);
    uint64_t    filter_count_f64(const double* data, size_t n, CmpOp op, double val);
    uint64_t    filter_mask_f64(const double* data, size_t n, CmpOp op, double val, uint64_t* mask_out);
    uint64_t    filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target);
    uint64_t    filter_sym_u8_mask(const uint8_t* codes, size_t n, uint8_t target, uint64_t* mask_out);
    uint64_t    filter_sym_u16_count(const uint16_t* codes, size_t n, uint16_t target);
    uint64_t    filter_sym_u16_mask(const uint16_t* codes, size_t n, uint16_t target, uint64_t* mask_out);
    size_t      compress_mask_indices(const uint64_t* mask, size_t n, uint32_t* out_idx);
    VwapResult  vwap_f64_i64(const double* price, const int64_t* vol, size_t n);
    VwapResult  vwap_f64_i64_masked(const double* price, const int64_t* vol, const uint64_t* mask, size_t n);
    VwapResult  vwap_f64_f64(const double* price, const double* vol, size_t n);
    VwapResult  vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n);
    IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n);
    uint64_t    filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between);
    RollingDigest rolling_vwap_f64_i64(const double* price, const int64_t* vol, size_t n, size_t window, double* out_opt);
    RollingDigest rolling_vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, size_t window, double* out_opt);
    EmaDigest   ema_f64(const double* price, size_t n, double alpha, double* out_opt);
    void        ema_batch4_f64(const double* const x[4], size_t n, double alpha, double* out[4]);
    void        batch_aj_accum(const double* price, const double* bid, const double* ask, const uint8_t* ok, size_t n, AjSummary& acc);
    FullAggResult full_agg_f64_i64(const double* price, const int64_t* vol, size_t n, double ref, bool with_vol);
    VwapResult  filtered_vwap_sym_u8_col(const double* price, const uint8_t* sym_u8, const Column& vol_col, size_t start, size_t n, uint8_t target);
}

namespace autovec_k {
    AggResult   scan_stats_f64(const double* data, size_t n);
    double      scan_sum_f64(const double* data, size_t n);
    uint64_t    filter_count_f64(const double* data, size_t n, CmpOp op, double val);
    uint64_t    filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target);
    VwapResult  vwap_f64_i64(const double* price, const int64_t* vol, size_t n);
    VwapResult  vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n);
    EmaDigest   ema_f64(const double* price, size_t n, double alpha, double* out_opt);
}

namespace avx2_k {
    AggResult   scan_stats_f64(const double* data, size_t n);
    double      scan_sum_f64(const double* data, size_t n);
    uint64_t    filter_count_f64(const double* data, size_t n, CmpOp op, double val);
    uint64_t    filter_mask_f64(const double* data, size_t n, CmpOp op, double val, uint64_t* mask_out);
    uint64_t    filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target);
    uint64_t    filter_sym_u8_mask(const uint8_t* codes, size_t n, uint8_t target, uint64_t* mask_out);
    uint64_t    filter_sym_u16_count(const uint16_t* codes, size_t n, uint16_t target);
    uint64_t    filter_sym_u16_mask(const uint16_t* codes, size_t n, uint16_t target, uint64_t* mask_out);
    size_t      compress_mask_indices(const uint64_t* mask, size_t n, uint32_t* out_idx);
    VwapResult  vwap_f64_i64(const double* price, const int64_t* vol, size_t n);
    VwapResult  vwap_f64_i64_masked(const double* price, const int64_t* vol, const uint64_t* mask, size_t n);
    VwapResult  vwap_f64_f64(const double* price, const double* vol, size_t n);
    VwapResult  vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n);
    IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n);
    uint64_t    filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between);
    RollingDigest rolling_vwap_f64_i64(const double* price, const int64_t* vol, size_t n, size_t window, double* out_opt);
    RollingDigest rolling_vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, size_t window, double* out_opt);
    EmaDigest   ema_f64(const double* price, size_t n, double alpha, double* out_opt);
    EmaDigest   ema_f64_seeded(const double* price, size_t n, double alpha, double y_init, double* out_opt);
    EmaAffineSummary ema_affine_summary(const double* price, size_t n, double alpha);
    void        ema_batch4_f64(const double* const x[4], size_t n, double alpha, double* out[4]);
    void        batch_aj_accum(const double* price, const double* bid, const double* ask, const uint8_t* ok, size_t n, AjSummary& acc);
    FullAggResult full_agg_f64_i64(const double* price, const int64_t* vol, size_t n, double ref, bool with_vol);
    FullAggResult full_agg_col_f64_i64(const double* price, const Column* vol_col, size_t start, size_t n, double ref);
    VwapResult  filtered_vwap_sym_u8_col(const double* price, const uint8_t* sym_u8, const Column& vol_col, size_t start, size_t n, uint8_t target);
    RollingDigest rolling_vwap_seeded(const double* price, const Column& vol_col, size_t warm_start, size_t calc_start, size_t calc_n, size_t window, double* out_opt);
    VwapResult  vwap_scaled_cols(const Column& price_col, const Column& vol_col, double scale, size_t start, size_t n);
    AggResult   scan_stats_scaled_col(const Column& price_col, double scale, size_t start, size_t n);
}

namespace avx512_k {
    bool        compiled_in();
    AggResult   scan_stats_f64(const double* data, size_t n);
    uint64_t    filter_count_f64(const double* data, size_t n, CmpOp op, double val);
    VwapResult  vwap_f64_i64(const double* price, const int64_t* vol, size_t n);
}

namespace mt_k {
    int         default_threads();
    AggResult   scan_stats_f64(const double* data, size_t n, int threads = 0);
    uint64_t    filter_count_f64(const double* data, size_t n, CmpOp op, double val, int threads = 0);
    uint64_t    filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target, int threads = 0);
    VwapResult  vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, int threads = 0);
    FullAggResult full_agg_col_f64_i64(const double* price, const Column* vol_col, size_t start, size_t n, double ref, int threads = 0);
    VwapResult  filtered_vwap_sym_u8_col(const double* price, const uint8_t* sym_u8, const Column& vol_col, size_t start, size_t n, uint8_t target, int threads = 0);
    RollingDigest rolling_vwap_col(const double* price, const Column& vol_col, size_t start, size_t n, size_t window, double* out_opt, int threads = 0);
    EmaDigest   ema_f64(const double* price, size_t n, double alpha, double* out_opt, int threads = 0);
    IntAggResult scan_stats_i64_col(const Column& col, size_t start, size_t n, int threads = 0);
    uint64_t    filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between, int threads = 0);
    VwapResult  vwap_scaled_cols(const Column& price_col, const Column& vol_col, double scale, size_t start, size_t n, int threads = 0);
    AggResult   scan_stats_scaled_col(const Column& price_col, double scale, size_t start, size_t n, int threads = 0);
}

// ======================== Unified Dispatch API ========================
AggResult    k_scan_stats_f64(const double* data, size_t n, Backend b);
double       k_scan_sum_f64(const double* data, size_t n, Backend b);
uint64_t     k_filter_count_f64(const double* data, size_t n, CmpOp op, double val, Backend b);
uint64_t     k_filter_mask_f64(const double* data, size_t n, CmpOp op, double val, uint64_t* mask_out, Backend b);
uint64_t     k_filter_sym_u8_count(const uint8_t* codes, size_t n, uint8_t target, Backend b);
uint64_t     k_filter_sym_u8_mask(const uint8_t* codes, size_t n, uint8_t target, uint64_t* mask_out, Backend b);
uint64_t     k_filter_sym_u16_count(const uint16_t* codes, size_t n, uint16_t target, Backend b);
size_t       k_compress_mask_indices(const uint64_t* mask, size_t n, uint32_t* out_idx, Backend b);
VwapResult   k_vwap_f64_i64(const double* price, const int64_t* vol, size_t n, Backend b);
VwapResult   k_vwap_f64_i64_masked(const double* price, const int64_t* vol, const uint64_t* mask, size_t n, Backend b);
VwapResult   k_vwap_col_f64_i64(const double* price, const Column& vol_col, size_t start, size_t n, Backend b);
IntAggResult k_scan_stats_i64_col(const Column& col, size_t start, size_t n, Backend b);
uint64_t     k_filter_i64_col_count(const Column& col, CmpOp op, int64_t val, int64_t hi_val, bool is_between, Backend b);
RollingDigest k_rolling_vwap_col(const double* price, const Column& vol_col, size_t start, size_t n, size_t window, double* out_opt, Backend b);
RollingDigest k_rolling_vwap_time_ns(const Table& trades, int64_t window_ns, size_t start_row, size_t end_row, int32_t sym_filter, Backend b);
TwapResult   k_twap(const Table& trades, size_t start_row, size_t end_row, Backend b);
FullAggResult k_full_agg_col(const double* price, const Column* vol_col, size_t start, size_t n, Backend b);
VwapResult   k_filtered_vwap_sym_u8(const double* price, const uint8_t* sym_u8, const Column& vol_col, size_t start, size_t n, uint8_t target, Backend b);
EmaDigest    k_ema_f64(const double* price, size_t n, double alpha, double* out_opt, Backend b);

// High-level time-series operators on Tables
std::vector<OhlcvBar> k_ohlcv_bars(const Table& trades, int64_t bar_ns,
                                   bool by_sym, int32_t sym_filter,
                                   size_t start_row, size_t end_row, Backend b);

AjSummary k_asof_join(const Table& trades, const Table& quotes,
                      int32_t trade_sym_filter,
                      size_t max_rows_out, std::vector<AjRow>* rows_out,
                      Backend b, int64_t tolerance_ns = -1);

// Helper: bitwise mask ops
void mask_and(uint64_t* dst, const uint64_t* src, size_t n_words);
void mask_or(uint64_t* dst, const uint64_t* src, size_t n_words);
uint64_t mask_popcount(const uint64_t* mask, size_t n_rows);

// Decode full int64 range from a Column into out (length n) using chosen backend
void k_decode_i64_range(const Column& col, size_t start, size_t n, int64_t* out, Backend b);

} // namespace mkdb
