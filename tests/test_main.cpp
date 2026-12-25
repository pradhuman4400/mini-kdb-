#include "mkdb/codec.hpp"
#include "mkdb/column.hpp"
#include "mkdb/cpu_features.hpp"
#include "mkdb/generator.hpp"
#include "mkdb/kernels.hpp"
#include "mkdb/platform.hpp"
#include "mkdb/query.hpp"
#include "mkdb/table.hpp"
#include "mkdb/wal.hpp"
#include "mkdb/hdb.hpp"
#include "mkdb/lockfree_ingest.hpp"
#include "mkdb/feed_bridge.hpp"
#include "mkdb/server.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        ++g_failed; \
        return; \
    } \
} while (0)

#define CHECK_NEAR(a, b, rel_tol, msg) do { \
    double _a = (a), _b = (b); \
    double _diff = std::fabs(_a - _b); \
    double _scale = std::max(1.0, std::max(std::fabs(_a), std::fabs(_b))); \
    if (!std::isfinite(_a) || !std::isfinite(_b) || _diff > (rel_tol) * _scale) { \
        std::cerr << "[FAIL] " << msg << ": got=" << _a << " expected=" << _b \
                  << " diff=" << _diff << " (line " << __LINE__ << ")\n"; \
        ++g_failed; \
        return; \
    } \
} while (0)

static void run_test(const char* name, void (*fn)()) {
    int before_fail = g_failed;
    try {
        fn();
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << name << " threw exception: " << e.what() << "\n";
        ++g_failed;
    }
    if (g_failed == before_fail) {
        std::cout << "[PASS] " << name << "\n" << std::flush;
        ++g_passed;
    } else {
        std::cerr << std::flush;
    }
}

static void test_codec_all_bit_widths() {
    std::mt19937_64 rng(42);
    std::vector<uint8_t> buf(mkdb::kBlockSize * 8 + 64);
    std::vector<int64_t> src(mkdb::kBlockSize);
    std::vector<int64_t> out_s(mkdb::kBlockSize), out_a(mkdb::kBlockSize);

    // Exhaustively test FOR_BP for bit widths 0..64!
    for (int bw = 0; bw <= 64; ++bw) {
        uint64_t max_off = (bw == 0) ? 0 : ((bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL));
        int64_t base = (bw == 64) ? std::numeric_limits<int64_t>::min() : -100000;
        for (size_t i = 0; i < mkdb::kBlockSize; ++i) {
            uint64_t off = (bw == 0) ? 0 : (rng() & max_off);
            if (i == 0) off = 0;
            if (i == 1) off = max_off;
            src[i] = static_cast<int64_t>(static_cast<uint64_t>(base) + off);
        }
        mkdb::BlockMeta meta{};
        mkdb::ZoneMapEntry zone{};
        mkdb::encode_for_bp_block(src.data(), mkdb::kBlockSize, buf.data(), meta, zone);
        CHECK(meta.bit_width == bw, "FOR_BP expected exact bit_width=" + std::to_string(bw));
        mkdb::decode_for_bp_block_scalar(buf.data(), meta, out_s.data());
        mkdb::decode_for_bp_block_avx2(buf.data(), meta, out_a.data());
        for (size_t i = 0; i < mkdb::kBlockSize; ++i) {
            CHECK(out_s[i] == src[i], "FOR_BP scalar mismatch at bw=" + std::to_string(bw));
            CHECK(out_a[i] == src[i], "FOR_BP avx2 mismatch at bw=" + std::to_string(bw));
        }
    }

    // Test DELTA_FOR_BP across bit widths 0..63 (including epoch-ns monotonic timestamps & negative deltas)
    for (int bw : {0, 1, 2, 3, 7, 8, 9, 11, 13, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 55, 63}) {
        uint64_t mask = (bw == 0) ? 0 : ((1ULL << bw) - 1ULL);
        int64_t cur = 1798191000000000000LL;
        int64_t min_d = (bw % 2 == 0) ? 100 : -50;
        src[0] = cur;
        for (size_t i = 1; i < mkdb::kBlockSize; ++i) {
            uint64_t off = (bw == 0) ? 0 : (rng() & mask);
            if (i == 1) off = 0;
            if (i == 2) off = mask;
            // Clamp huge bw so we test pure modular arithmetic without UB
            int64_t d = static_cast<int64_t>(static_cast<uint64_t>(min_d) + off);
            cur = static_cast<int64_t>(static_cast<uint64_t>(cur) + static_cast<uint64_t>(d));
            src[i] = cur;
        }
        mkdb::BlockMeta meta{};
        mkdb::ZoneMapEntry zone{};
        mkdb::encode_delta_for_bp_block(src.data(), mkdb::kBlockSize, buf.data(), meta, zone);
        mkdb::decode_delta_for_bp_block_scalar(buf.data(), meta, out_s.data());
        mkdb::decode_delta_for_bp_block_avx2(buf.data(), meta, out_a.data());
        for (size_t i = 0; i < mkdb::kBlockSize; ++i) {
            CHECK(out_s[i] == src[i], "DELTA_FOR_BP scalar mismatch bw=" + std::to_string(bw));
            CHECK(out_a[i] == src[i], "DELTA_FOR_BP avx2 mismatch bw=" + std::to_string(bw));
        }
    }

    // Test DOD_FOR_BP across bit widths 0..40 and partial tails
    for (int bw : {0, 1, 3, 7, 8, 12, 16, 20, 32, 40}) {
        uint64_t mask = (bw == 0) ? 0 : ((1ULL << bw) - 1ULL);
        int64_t v = 1798191000000000000LL;
        int64_t d = 250;
        src[0] = v;
        v += d;
        src[1] = v;
        for (size_t i = 2; i < mkdb::kBlockSize; ++i) {
            int64_t dd = (bw == 0) ? 0 : static_cast<int64_t>((rng() & mask) - (mask >> 1));
            d = static_cast<int64_t>(static_cast<uint64_t>(d) + static_cast<uint64_t>(dd));
            v = static_cast<int64_t>(static_cast<uint64_t>(v) + static_cast<uint64_t>(d));
            src[i] = v;
        }
        mkdb::BlockMeta meta{};
        mkdb::ZoneMapEntry zone{};
        mkdb::encode_dod_for_bp_block(src.data(), mkdb::kBlockSize, buf.data(), meta, zone);
        mkdb::decode_dod_for_bp_block_scalar(buf.data(), meta, out_s.data());
        mkdb::decode_dod_for_bp_block_avx2(buf.data(), meta, out_a.data());
        for (size_t i = 0; i < mkdb::kBlockSize; ++i) {
            CHECK(out_s[i] == src[i], "DOD_FOR_BP scalar mismatch bw=" + std::to_string(bw));
            CHECK(out_a[i] == src[i], "DOD_FOR_BP avx2 mismatch bw=" + std::to_string(bw));
        }
    }

    // Test partial tail block counts
    for (uint16_t cnt : {1, 2, 3, 4, 5, 7, 17, 63, 64, 255, 256, 257, 1023}) {
        for (uint16_t i = 0; i < cnt; ++i) src[i] = 1000000LL + i * 37 + (rng() % 500);
        mkdb::BlockMeta m1{}, m2{}, m3{};
        mkdb::ZoneMapEntry z{};
        mkdb::encode_for_bp_block(src.data(), cnt, buf.data(), m1, z);
        mkdb::decode_for_bp_block_avx2(buf.data(), m1, out_a.data());
        for (uint16_t i = 0; i < cnt; ++i) CHECK(out_a[i] == src[i], "FOR tail mismatch");

        mkdb::encode_delta_for_bp_block(src.data(), cnt, buf.data(), m2, z);
        mkdb::decode_delta_for_bp_block_avx2(buf.data(), m2, out_a.data());
        for (uint16_t i = 0; i < cnt; ++i) CHECK(out_a[i] == src[i], "DELTA tail mismatch");

        mkdb::encode_dod_for_bp_block(src.data(), cnt, buf.data(), m3, z);
        mkdb::decode_dod_for_bp_block_avx2(buf.data(), m3, out_a.data());
        for (uint16_t i = 0; i < cnt; ++i) CHECK(out_a[i] == src[i], "DOD tail mismatch");
    }
}

static void test_scan_and_filter_kernels() {
    std::mt19937_64 rng(123);
    const size_t n = 100173; // deliberately unaligned / non-multiple of 64/1024!
    std::vector<double> price(n);
    std::vector<int64_t> vol(n);
    std::vector<uint8_t> sym8(n);
    std::vector<uint16_t> sym16(n);
    for (size_t i = 0; i < n; ++i) {
        price[i] = 50.0 + static_cast<double>(rng() % 50000) * 0.01;
        vol[i] = 1 + static_cast<int64_t>(rng() % 20000);
        sym8[i] = static_cast<uint8_t>(rng() % 100);
        sym16[i] = static_cast<uint16_t>(rng() % 1200);
    }

    auto s_st = mkdb::scalar_k::scan_stats_f64(price.data(), n);
    auto av_st = mkdb::autovec_k::scan_stats_f64(price.data(), n);
    auto x_st = mkdb::avx2_k::scan_stats_f64(price.data(), n);
    auto m_st = mkdb::mt_k::scan_stats_f64(price.data(), n, 4);
    CHECK(s_st.count == n && x_st.count == n && m_st.count == n, "scan count mismatch");
    CHECK_NEAR(av_st.sum, s_st.sum, 1e-11, "autovec sum");
    CHECK_NEAR(x_st.sum, s_st.sum, 1e-11, "avx2 sum");
    CHECK_NEAR(m_st.sum, s_st.sum, 1e-11, "mt sum");
    CHECK(x_st.min_v == s_st.min_v && x_st.max_v == s_st.max_v, "avx2 min/max");
    CHECK(m_st.min_v == s_st.min_v && m_st.max_v == s_st.max_v, "mt min/max");

    double thr = 275.55;
    size_t n_words = (n + 63) >> 6;
    std::vector<uint64_t> mask_s(n_words), mask_x(n_words);
    for (mkdb::CmpOp op : {mkdb::CmpOp::Eq, mkdb::CmpOp::Ne, mkdb::CmpOp::Lt,
                           mkdb::CmpOp::Le, mkdb::CmpOp::Gt, mkdb::CmpOp::Ge}) {
        uint64_t cs = mkdb::scalar_k::filter_count_f64(price.data(), n, op, thr);
        uint64_t ca = mkdb::autovec_k::filter_count_f64(price.data(), n, op, thr);
        uint64_t cx = mkdb::avx2_k::filter_count_f64(price.data(), n, op, thr);
        uint64_t cm = mkdb::mt_k::filter_count_f64(price.data(), n, op, thr, 4);
        CHECK(cs == ca && cs == cx && cs == cm, std::string("filter_count mismatch op=") + mkdb::cmp_op_name(op));
        uint64_t ms = mkdb::scalar_k::filter_mask_f64(price.data(), n, op, thr, mask_s.data());
        uint64_t mx = mkdb::avx2_k::filter_mask_f64(price.data(), n, op, thr, mask_x.data());
        CHECK(ms == cs && mx == cs, "filter_mask count mismatch");
        CHECK(mask_s == mask_x, "filter_mask bits mismatch");
    }

    // Sym u8 + u16 masks + compress_mask_indices
    uint64_t sc8 = mkdb::scalar_k::filter_sym_u8_count(sym8.data(), n, 7);
    uint64_t xc8 = mkdb::avx2_k::filter_sym_u8_count(sym8.data(), n, 7);
    uint64_t mc8 = mkdb::mt_k::filter_sym_u8_count(sym8.data(), n, 7, 4);
    CHECK(sc8 == xc8 && sc8 == mc8, "sym_u8 count mismatch");
    mkdb::scalar_k::filter_sym_u8_mask(sym8.data(), n, 7, mask_s.data());
    mkdb::avx2_k::filter_sym_u8_mask(sym8.data(), n, 7, mask_x.data());
    CHECK(mask_s == mask_x, "sym_u8 mask mismatch");

    std::vector<uint32_t> idx_s(n), idx_x(n);
    size_t cs_i = mkdb::scalar_k::compress_mask_indices(mask_s.data(), n, idx_s.data());
    size_t cx_i = mkdb::avx2_k::compress_mask_indices(mask_x.data(), n, idx_x.data());
    CHECK(cs_i == sc8 && cx_i == sc8, "compress_mask count mismatch");
    CHECK(std::equal(idx_s.begin(), idx_s.begin() + cs_i, idx_x.begin()), "compress_mask indices mismatch");

    uint64_t sc16 = mkdb::scalar_k::filter_sym_u16_count(sym16.data(), n, 513);
    uint64_t xc16 = mkdb::avx2_k::filter_sym_u16_count(sym16.data(), n, 513);
    CHECK(sc16 == xc16, "sym_u16 count mismatch");
    mkdb::scalar_k::filter_sym_u16_mask(sym16.data(), n, 513, mask_s.data());
    mkdb::avx2_k::filter_sym_u16_mask(sym16.data(), n, 513, mask_x.data());
    CHECK(mask_s == mask_x, "sym_u16 mask mismatch");

    // VWAP
    auto vs = mkdb::scalar_k::vwap_f64_i64(price.data(), vol.data(), n);
    auto va = mkdb::autovec_k::vwap_f64_i64(price.data(), vol.data(), n);
    auto vx = mkdb::avx2_k::vwap_f64_i64(price.data(), vol.data(), n);
    CHECK_NEAR(va.vwap(), vs.vwap(), 1e-12, "autovec vwap");
    CHECK_NEAR(vx.vwap(), vs.vwap(), 1e-12, "avx2 vwap");

    mkdb::scalar_k::filter_sym_u8_mask(sym8.data(), n, 7, mask_s.data());
    auto vms = mkdb::scalar_k::vwap_f64_i64_masked(price.data(), vol.data(), mask_s.data(), n);
    auto vmx = mkdb::avx2_k::vwap_f64_i64_masked(price.data(), vol.data(), mask_s.data(), n);
    CHECK(vms.count == sc8 && vmx.count == sc8, "masked vwap count");
    CHECK_NEAR(vmx.vwap(), vms.vwap(), 1e-12, "masked vwap value");
}

static void test_rolling_vwap_and_ema() {
    std::mt19937_64 rng(999);
    const size_t n = 12345; // crosses drift-reset boundary (4096) multiple times!
    const size_t W = 73;
    std::vector<double> price(n);
    std::vector<int64_t> vol(n);
    for (size_t i = 0; i < n; ++i) {
        price[i] = 100.0 + std::sin(i * 0.03) * 20.0 + static_cast<double>(rng() % 200) * 0.01;
        vol[i] = 10 + static_cast<int64_t>(rng() % 5000);
    }

    // Naive O(N*W) reference check
    std::vector<double> out_s(n), out_x(n);
    mkdb::scalar_k::rolling_vwap_f64_i64(price.data(), vol.data(), n, W, out_s.data());
    mkdb::avx2_k::rolling_vwap_f64_i64(price.data(), vol.data(), n, W, out_x.data());
    for (size_t i = 0; i < n; ++i) {
        size_t s = (i + 1 >= W) ? (i + 1 - W) : 0;
        double pv = 0.0, vs = 0.0;
        for (size_t j = s; j <= i; ++j) {
            pv += price[j] * static_cast<double>(vol[j]);
            vs += static_cast<double>(vol[j]);
        }
        double ref = pv / vs;
        CHECK_NEAR(out_s[i], ref, 1e-10, "scalar rolling_vwap vs naive");
        CHECK_NEAR(out_x[i], ref, 1e-10, "avx2 rolling_vwap vs naive");
    }

    // EMA single-series affine prefix scan vs scalar
    std::vector<double> ema_s(n), ema_a(n), ema_x(n);
    auto ds = mkdb::scalar_k::ema_f64(price.data(), n, 0.05, ema_s.data());
    auto da = mkdb::autovec_k::ema_f64(price.data(), n, 0.05, ema_a.data());
    auto dx = mkdb::avx2_k::ema_f64(price.data(), n, 0.05, ema_x.data());
    for (size_t i = 0; i < n; ++i) {
        CHECK_NEAR(ema_a[i], ema_s[i], 1e-12, "autovec ema");
        CHECK_NEAR(ema_x[i], ema_s[i], 1e-11, "avx2 affine-scan ema");
    }
    CHECK_NEAR(dx.last, ds.last, 1e-11, "ema last");
    CHECK_NEAR(dx.sum, ds.sum, 1e-10, "ema sum");
    CHECK_NEAR(da.min_v, ds.min_v, 1e-11, "ema min");

    // Batched 4-series EMA
    const double* xp[4] = {price.data(), price.data() + 100, price.data() + 200, price.data() + 300};
    std::vector<double> bo_s[4], bo_x[4];
    double* os[4]; double* ox[4];
    for (int k = 0; k < 4; ++k) {
        bo_s[k].resize(1000); bo_x[k].resize(1000);
        os[k] = bo_s[k].data(); ox[k] = bo_x[k].data();
    }
    mkdb::scalar_k::ema_batch4_f64(xp, 1000, 0.1, os);
    mkdb::avx2_k::ema_batch4_f64(xp, 1000, 0.1, ox);
    for (int k = 0; k < 4; ++k) {
        for (size_t i = 0; i < 1000; ++i) {
            CHECK_NEAR(ox[k][i], os[k][i], 1e-12, "ema_batch4 mismatch");
        }
    }
}

static void test_end_to_end_tables_aj_ohlcv_parted_and_dsl() {
    std::string dir = "build/test_data";
    if (fs::exists(dir)) fs::remove_all(dir);
    {
    mkdb::GenConfig cfg;
    cfg.data_dir = dir;
    cfg.trade_rows = 50000;
    cfg.quote_rows = 15000;
    cfg.num_syms = 12;
    cfg.seed = 777;
    cfg.build_parted = true;
    mkdb::generate_market_data(cfg, false);

    mkdb::Database db;
    db.mount("trades", dir + "/trades");
    db.mount("quotes", dir + "/quotes");
    db.mount("trades_parted", dir + "/trades_parted");

    const mkdb::Table& trades = db.table("trades");
    const mkdb::Table& quotes = db.table("quotes");
    CHECK(db.table("trades_parted").is_parted(), "trades_parted must have parted flag");

    // Binary search on compressed DELTA_FOR_BP ts column
    const auto& ts_col = trades.column("ts");
    int64_t mid_ts = ts_col.get_i64_at(25000, mkdb::Backend::Avx2);
    uint64_t lb = ts_col.lower_bound_i64(mid_ts, mkdb::Backend::Avx2);
    uint64_t ub = ts_col.upper_bound_i64(mid_ts, mkdb::Backend::Avx2);
    CHECK(lb <= 25000 && ub > 25000, "binary search on DELTA_FOR_BP failed");
    CHECK(ts_col.get_i64_at(lb) == mid_ts, "lower_bound value mismatch");
    if (lb > 0) CHECK(ts_col.get_i64_at(lb - 1) < mid_ts, "lower_bound predecessor mismatch");

    // Epoch-ns int64 stats check (must NOT overflow cvti64_to_pd_fast bias!)
    auto ts_s = mkdb::k_scan_stats_i64_col(ts_col, 0, trades.row_count(), mkdb::Backend::Scalar);
    auto ts_x = mkdb::k_scan_stats_i64_col(ts_col, 0, trades.row_count(), mkdb::Backend::Avx2);
    auto ts_m = mkdb::k_scan_stats_i64_col(ts_col, 0, trades.row_count(), mkdb::Backend::MtAvx2);
    CHECK(ts_s.min_v == ts_x.min_v && ts_s.max_v == ts_x.max_v, "ts min/max mismatch");
    CHECK(ts_s.min_v == ts_m.min_v && ts_s.max_v == ts_m.max_v, "ts mt min/max mismatch");
    CHECK_NEAR(ts_x.sum, ts_s.sum, 1e-12, "ts epoch sum mismatch");

    // Zone-map filter count on ts
    int64_t t_lo = ts_col.get_i64_at(10000);
    int64_t t_hi = ts_col.get_i64_at(35000);
    uint64_t fc_s = mkdb::k_filter_i64_col_count(ts_col, mkdb::CmpOp::Ge, t_lo, t_hi, true, mkdb::Backend::Scalar);
    uint64_t fc_x = mkdb::k_filter_i64_col_count(ts_col, mkdb::CmpOp::Ge, t_lo, t_hi, true, mkdb::Backend::Avx2);
    uint64_t fc_m = mkdb::k_filter_i64_col_count(ts_col, mkdb::CmpOp::Ge, t_lo, t_hi, true, mkdb::Backend::MtAvx2);
    CHECK(fc_s == 25001 && fc_x == 25001 && fc_m == 25001, "ts BETWEEN count mismatch");

    // OHLCV parity (Scalar vs AVX2)
    auto bars_s = mkdb::k_ohlcv_bars(trades, 60000000000LL, false, -1, 0, trades.row_count(), mkdb::Backend::Scalar);
    auto bars_x = mkdb::k_ohlcv_bars(trades, 60000000000LL, false, -1, 0, trades.row_count(), mkdb::Backend::Avx2);
    CHECK(bars_s.size() == bars_x.size() && !bars_s.empty(), "ohlcv bar count mismatch");
    uint64_t bar_trades_sum = 0;
    for (size_t i = 0; i < bars_s.size(); ++i) {
        CHECK(bars_s[i].bar_ts == bars_x[i].bar_ts && bars_s[i].trades == bars_x[i].trades, "ohlcv bar meta");
        CHECK(bars_s[i].open == bars_x[i].open && bars_s[i].close == bars_x[i].close, "ohlcv open/close");
        CHECK(bars_s[i].high == bars_x[i].high && bars_s[i].low == bars_x[i].low, "ohlcv high/low");
        CHECK_NEAR(bars_x[i].vwap(), bars_s[i].vwap(), 1e-12, "ohlcv vwap");
        bar_trades_sum += bars_s[i].trades;
    }
    CHECK(bar_trades_sum == trades.row_count(), "ohlcv total trades mismatch");

    // ASOF Join parity (Scalar vs AVX2 vs brute-force)
    std::vector<mkdb::AjRow> aj_rows_s, aj_rows_x;
    auto aj_s = mkdb::k_asof_join(trades, quotes, -1, 500, &aj_rows_s, mkdb::Backend::Scalar);
    auto aj_x = mkdb::k_asof_join(trades, quotes, -1, 500, &aj_rows_x, mkdb::Backend::Avx2);
    CHECK(aj_s.matched == aj_x.matched && aj_s.unmatched == aj_x.unmatched, "aj matched count mismatch");
    CHECK(aj_s.matched + aj_s.unmatched == trades.row_count(), "aj total rows");
    CHECK_NEAR(aj_x.avg_mid(), aj_s.avg_mid(), 1e-12, "aj avg_mid");
    CHECK_NEAR(aj_x.avg_spread(), aj_s.avg_spread(), 1e-12, "aj avg_spread");
    CHECK_NEAR(aj_x.avg_eff_half(), aj_s.avg_eff_half(), 1e-12, "aj avg_eff_half");
    CHECK(aj_rows_s.size() == aj_rows_x.size(), "aj sample rows size");
    for (size_t i = 0; i < aj_rows_s.size(); ++i) {
        CHECK(aj_rows_s[i].ts == aj_rows_x[i].ts && aj_rows_s[i].bid == aj_rows_x[i].bid, "aj sample row mismatch");
    }

    // Query DSL + parted `p#` parity
    auto r1 = mkdb::run_query(db, "SELECT count(), sum(price * volume) / sum(volume) AS vwap FROM trades WHERE sym = 'AAPL'", mkdb::Backend::Avx2);
    auto r2 = mkdb::run_query(db, "SELECT count(), vwap() FROM trades_parted WHERE sym = 'AAPL'", mkdb::Backend::Avx2);
    CHECK(r1.rows_matched == r2.rows_matched && r1.rows_matched > 0, "parted vs time-sorted count");
    CHECK(r1.rows[0][1] == r2.rows[0][1], "parted vs time-sorted vwap mismatch: " + r1.rows[0][1] + " vs " + r2.rows[0][1]);

    // Check other DSL forms parse and run cleanly
    auto r3 = mkdb::run_query(db, "SELECT ohlcv(1m) FROM trades WHERE sym = 'MSFT' LIMIT 5", mkdb::Backend::Avx2);
    CHECK(!r3.rows.empty(), "ohlcv DSL empty");
    auto r4 = mkdb::run_query(db, "SELECT ohlcv(5m) BY sym FROM trades LIMIT 10", mkdb::Backend::Avx2);
    CHECK(!r4.rows.empty(), "ohlcv BY sym DSL empty");
    auto r5 = mkdb::run_query(db, "SELECT rolling_vwap(50) FROM trades WHERE sym = 'AAPL'", mkdb::Backend::Avx2);
    CHECK(!r5.rows.empty(), "rolling_vwap DSL empty");
    auto r6 = mkdb::run_query(db, "SELECT ema(0.05) FROM trades WHERE sym = 'AAPL'", mkdb::Backend::Avx2);
    CHECK(!r6.rows.empty(), "ema DSL empty");
    auto r7 = mkdb::run_query(db, "SELECT count(), avg_spread(), avg_eff_half() FROM aj(trades, quotes) WHERE sym = 'AAPL'", mkdb::Backend::Avx2);
    CHECK(!r7.rows.empty(), "aj DSL empty");

    // Verify independent quote dictionary remapping in AJ!
    std::string q2_dir = dir + "/quotes_rev";
    fs::create_directories(q2_dir);
    {
        std::vector<int64_t> qts = {100, 150, 200};
        std::vector<uint8_t> qsym = {0, 1, 0}; // 0=MSFT, 1=AAPL (REVERSED vs trades!)
        std::vector<double> qbid = {400.0, 150.0, 401.0};
        std::vector<double> qask = {400.1, 150.2, 401.1};
        mkdb::SymbolDictionary qdict;
        qdict.intern("MSFT"); qdict.intern("AAPL");
        qdict.save(q2_dir + "/sym.dict");
        mkdb::RawColumnWriter cw_ts(q2_dir + "/ts.col", mkdb::DType::TimestampNs, 3, mkdb::kColFlagSorted);
        cw_ts.write_rows(qts.data(), 3); cw_ts.finalize();
        mkdb::RawColumnWriter cw_s(q2_dir + "/sym.col", mkdb::DType::Symbol, 3, 0, 1);
        cw_s.write_rows(qsym.data(), 3); cw_s.finalize();
        mkdb::RawColumnWriter cw_b(q2_dir + "/bid.col", mkdb::DType::Double, 3);
        cw_b.write_rows(qbid.data(), 3); cw_b.finalize();
        mkdb::RawColumnWriter cw_a(q2_dir + "/ask.col", mkdb::DType::Double, 3);
        cw_a.write_rows(qask.data(), 3); cw_a.finalize();
        std::vector<mkdb::TableColDesc> desc(4);
        std::memset(desc.data(), 0, sizeof(mkdb::TableColDesc) * 4);
        std::strcpy(desc[0].name, "ts"); desc[0].dtype = (uint8_t)mkdb::DType::TimestampNs; desc[0].flags = mkdb::kColFlagSorted;
        std::strcpy(desc[1].name, "sym"); desc[1].dtype = (uint8_t)mkdb::DType::Symbol; desc[1].encoding = (uint8_t)mkdb::Encoding::Dict; desc[1].code_width = 1;
        std::strcpy(desc[2].name, "bid"); desc[2].dtype = (uint8_t)mkdb::DType::Double;
        std::strcpy(desc[3].name, "ask"); desc[3].dtype = (uint8_t)mkdb::DType::Double;
        mkdb::Table::write_manifest(q2_dir, 3, 0, desc);

        std::string t2_dir = dir + "/trades_fwd";
        fs::create_directories(t2_dir);
        std::vector<int64_t> tts = {90, 120, 150, 210};
        std::vector<uint8_t> tsym = {0, 1, 0, 1}; // 0=AAPL, 1=MSFT
        std::vector<double> tp = {149.9, 400.05, 150.1, 401.05};
        mkdb::SymbolDictionary tdict;
        tdict.intern("AAPL"); tdict.intern("MSFT");
        tdict.save(t2_dir + "/sym.dict");
        mkdb::RawColumnWriter tw_ts(t2_dir + "/ts.col", mkdb::DType::TimestampNs, 4, mkdb::kColFlagSorted);
        tw_ts.write_rows(tts.data(), 4); tw_ts.finalize();
        mkdb::RawColumnWriter tw_s(t2_dir + "/sym.col", mkdb::DType::Symbol, 4, 0, 1);
        tw_s.write_rows(tsym.data(), 4); tw_s.finalize();
        mkdb::RawColumnWriter tw_p(t2_dir + "/price.col", mkdb::DType::Double, 4);
        tw_p.write_rows(tp.data(), 4); tw_p.finalize();
        std::vector<mkdb::TableColDesc> tdesc(3);
        std::memset(tdesc.data(), 0, sizeof(mkdb::TableColDesc) * 3);
        std::strcpy(tdesc[0].name, "ts"); tdesc[0].dtype = (uint8_t)mkdb::DType::TimestampNs; tdesc[0].flags = mkdb::kColFlagSorted;
        std::strcpy(tdesc[1].name, "sym"); tdesc[1].dtype = (uint8_t)mkdb::DType::Symbol; tdesc[1].encoding = (uint8_t)mkdb::Encoding::Dict; tdesc[1].code_width = 1;
        std::strcpy(tdesc[2].name, "price"); tdesc[2].dtype = (uint8_t)mkdb::DType::Double;
        mkdb::Table::write_manifest(t2_dir, 4, 0, tdesc);

        mkdb::Table t2 = mkdb::Table::open(t2_dir);
        mkdb::Table q2 = mkdb::Table::open(q2_dir);
        std::vector<mkdb::AjRow> out;
        auto s = mkdb::k_asof_join(t2, q2, -1, 10, &out, mkdb::Backend::Avx2);
        CHECK(s.matched == 3 && s.unmatched == 1, "rev-dict aj matched count");
        CHECK(out[0].matched == 0, "trade@90 before any quote");
        CHECK(out[1].matched == 1 && out[1].bid == 400.0, "trade@120 MSFT -> quote@100 MSFT");
        CHECK(out[2].matched == 1 && out[2].bid == 150.0, "trade@150 AAPL -> exact quote@150 AAPL");
        CHECK(out[3].matched == 1 && out[3].bid == 401.0, "trade@210 MSFT -> quote@200 MSFT");
    }
    } // close scope so Windows MapViewOfFile handles unmap before remove_all

    fs::remove_all(dir);
}

static void test_parallel_quant_features_and_dec64() {
    std::string dir = "build/test_v2";
    if (fs::exists(dir)) fs::remove_all(dir);
    {
        mkdb::GenConfig cfg;
        cfg.data_dir = dir;
        cfg.trade_rows = 300000; // > 2*131072 so ALL MT parallel paths engage!
        cfg.quote_rows = 60000;
        cfg.num_syms = 16;
        cfg.seed = 314159;
        cfg.build_parted = true;
        cfg.scaled_price = true;
        mkdb::generate_market_data(cfg, false);

        mkdb::Database db;
        db.mount("trades", dir + "/trades");
        db.mount("quotes", dir + "/quotes");
        db.mount("trades_parted", dir + "/trades_parted");
        db.mount("trades_dec", dir + "/trades_dec");

        const mkdb::Table& trades = db.table("trades");
        const mkdb::Table& quotes = db.table("quotes");
        const mkdb::Table& tdec   = db.table("trades_dec");
        const size_t n = trades.row_count();
        const double* price = trades.column("price").as_double();
        const auto& vol_col = trades.column("volume");
        const auto& sym_col = trades.column("sym");

        // 1. Fused multi-agg (count/min/max/avg/stddev/vwap) parity Scalar vs AVX2 vs MT-AVX2
        auto fs = mkdb::k_full_agg_col(price, &vol_col, 0, n, mkdb::Backend::Scalar);
        auto fx = mkdb::k_full_agg_col(price, &vol_col, 0, n, mkdb::Backend::Avx2);
        auto fm = mkdb::k_full_agg_col(price, &vol_col, 0, n, mkdb::Backend::MtAvx2);
        CHECK_NEAR(fx.mean(), fs.mean(), 1e-11, "full_agg avx2 mean");
        CHECK_NEAR(fm.mean(), fs.mean(), 1e-11, "full_agg mt mean");
        CHECK_NEAR(fx.stddev(0), fs.stddev(0), 1e-10, "full_agg avx2 stddev");
        CHECK_NEAR(fm.stddev(0), fs.stddev(0), 1e-10, "full_agg mt stddev");
        CHECK_NEAR(fm.vwap(), fs.vwap(), 1e-12, "full_agg mt vwap");
        CHECK(fm.min_v == fs.min_v && fm.max_v == fs.max_v, "full_agg min/max");

        // 2. Zero-mask fused sym=='AAPL' VWAP parity
        auto fvs = mkdb::k_filtered_vwap_sym_u8(price, sym_col.as_u8(), vol_col, 0, n, 0, mkdb::Backend::Scalar);
        auto fvx = mkdb::k_filtered_vwap_sym_u8(price, sym_col.as_u8(), vol_col, 0, n, 0, mkdb::Backend::Avx2);
        auto fvm = mkdb::k_filtered_vwap_sym_u8(price, sym_col.as_u8(), vol_col, 0, n, 0, mkdb::Backend::MtAvx2);
        CHECK(fvs.count == fvx.count && fvs.count == fvm.count && fvs.count > 0, "filtered_vwap count");
        CHECK_NEAR(fvx.vwap(), fvs.vwap(), 1e-12, "filtered_vwap avx2");
        CHECK_NEAR(fvm.vwap(), fvs.vwap(), 1e-12, "filtered_vwap mt");

        // 3. Parallel rolling VWAP (W=100) exact parity vs scalar
        auto rvs = mkdb::k_rolling_vwap_col(price, vol_col, 0, n, 100, nullptr, mkdb::Backend::Scalar);
        auto rvx = mkdb::k_rolling_vwap_col(price, vol_col, 0, n, 100, nullptr, mkdb::Backend::Avx2);
        auto rvm = mkdb::k_rolling_vwap_col(price, vol_col, 0, n, 100, nullptr, mkdb::Backend::MtAvx2);
        CHECK(rvm.count == n, "mt rolling_vwap count");
        CHECK_NEAR(rvm.last, rvs.last, 1e-10, "mt rolling_vwap last");
        CHECK_NEAR(rvm.sum, rvs.sum, 1e-9, "mt rolling_vwap sum");
        CHECK_NEAR(rvm.min_v, rvx.min_v, 1e-10, "mt rolling_vwap min");
        CHECK_NEAR(rvm.max_v, rvx.max_v, 1e-10, "mt rolling_vwap max");

        // 4. Parallel EMA: BOTH 1-pass overlap (alpha=0.05) AND exact 2-pass affine (alpha=0.0001)!
        auto es1 = mkdb::k_ema_f64(price, n, 0.05, nullptr, mkdb::Backend::Scalar);
        auto em1 = mkdb::k_ema_f64(price, n, 0.05, nullptr, mkdb::Backend::MtAvx2);
        CHECK_NEAR(em1.last, es1.last, 1e-11, "mt ema 0.05 last");
        CHECK_NEAR(em1.sum, es1.sum, 1e-9, "mt ema 0.05 sum");

        auto es2 = mkdb::k_ema_f64(price, n, 0.0001, nullptr, mkdb::Backend::Scalar);
        auto em2 = mkdb::k_ema_f64(price, n, 0.0001, nullptr, mkdb::Backend::MtAvx2);
        CHECK_NEAR(em2.last, es2.last, 1e-10, "mt ema 0.0001 (2-pass affine) last");
        CHECK_NEAR(em2.sum, es2.sum, 1e-8, "mt ema 0.0001 (2-pass affine) sum");

        // 5. Parallel OHLCV (10s bars) exact parity vs scalar
        auto bs = mkdb::k_ohlcv_bars(trades, 10000000000LL, false, -1, 0, n, mkdb::Backend::Scalar);
        auto bm = mkdb::k_ohlcv_bars(trades, 10000000000LL, false, -1, 0, n, mkdb::Backend::MtAvx2);
        CHECK(bs.size() == bm.size() && !bs.empty(), "mt ohlcv bar count");
        for (size_t i = 0; i < bs.size(); ++i) {
            CHECK(bs[i].bar_ts == bm[i].bar_ts && bs[i].trades == bm[i].trades, "mt ohlcv meta");
            CHECK(bs[i].open == bm[i].open && bs[i].close == bm[i].close, "mt ohlcv open/close");
            CHECK(bs[i].high == bm[i].high && bs[i].low == bm[i].low, "mt ohlcv high/low");
            CHECK_NEAR(bm[i].vwap(), bs[i].vwap(), 1e-11, "mt ohlcv vwap");
        }

        // 6. Parallel AJ (unlimited AND with tolerance_ns!) exact parity vs scalar
        auto ajs = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, mkdb::Backend::Scalar, -1);
        auto ajm = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, mkdb::Backend::MtAvx2, -1);
        CHECK(ajs.matched == ajm.matched && ajs.unmatched == ajm.unmatched, "mt aj counts");
        CHECK_NEAR(ajm.avg_mid(), ajs.avg_mid(), 1e-12, "mt aj avg_mid");
        CHECK_NEAR(ajm.avg_spread(), ajs.avg_spread(), 1e-12, "mt aj avg_spread");

        int64_t tol_ns = 500000000LL; // 500ms tolerance
        auto ajts = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, mkdb::Backend::Scalar, tol_ns);
        auto ajtm = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, mkdb::Backend::MtAvx2, tol_ns);
        CHECK(ajts.matched == ajtm.matched && ajts.unmatched == ajtm.unmatched, "mt aj tol counts");
        CHECK(ajts.matched <= ajs.matched, "tolerance cannot increase matches");
        CHECK_NEAR(ajtm.avg_spread(), ajts.avg_spread(), 1e-12, "mt aj tol avg_spread");

        // 7. TWAP parity AVX2 vs MT-AVX2
        auto twx = mkdb::k_twap(trades, 0, n, mkdb::Backend::Avx2);
        auto twm = mkdb::k_twap(trades, 0, n, mkdb::Backend::MtAvx2);
        CHECK_NEAR(twm.twap(), twx.twap(), 1e-12, "mt twap parity");

        // 8. Decimal64 price_cents parity vs raw double!
        auto dec_vw = mkdb::mt_k::vwap_scaled_cols(tdec.column("price"), tdec.column("volume"), tdec.column("price").scale(), 0, n);
        CHECK_NEAR(dec_vw.vwap(), fs.vwap(), 1e-12, "dec64 vwap parity");
        CHECK(tdec.column("price").compressed_bytes() * 2 < trades.column("price").compressed_bytes(),
              "dec64 price should compress >2x vs raw double");

        // 9. Query DSL v2: fused multi-agg, stddev, twap, rolling_vwap(5s), aj tolerance, OR predicate, dec64
        auto q_fuse = mkdb::run_query(db, "SELECT count(), min(price), max(price), avg(price), stddev(price), vwap() FROM trades", mkdb::Backend::MtAvx2);
        CHECK(q_fuse.plan_text.find("Fused Single-Pass Multi-Aggregate") != std::string::npos, "fused planner triggered");
        auto q_tw = mkdb::run_query(db, "SELECT twap() FROM trades", mkdb::Backend::MtAvx2);
        CHECK(!q_tw.rows.empty(), "twap query");
        auto q_rt = mkdb::run_query(db, "SELECT rolling_vwap(5s) FROM trades WHERE sym = 'AAPL'", mkdb::Backend::Avx2);
        CHECK(!q_rt.rows.empty(), "time-based rolling_vwap query");
        auto q_ajt = mkdb::run_query(db, "SELECT count(), avg_spread() FROM aj(trades, quotes, 500ms)", mkdb::Backend::MtAvx2);
        CHECK(q_ajt.rows_matched == ajts.matched, "DSL aj tolerance count");
        auto q_or = mkdb::run_query(db, "SELECT count() FROM trades WHERE sym = 'AAPL' OR sym = 'MSFT'", mkdb::Backend::Avx2);
        auto q_in = mkdb::run_query(db, "SELECT count() FROM trades WHERE sym IN ('AAPL', 'MSFT')", mkdb::Backend::Avx2);
        CHECK(q_or.rows_matched == q_in.rows_matched && q_or.rows_matched > 0, "OR predicate matches IN list");
        auto q_dec = mkdb::run_query(db, "SELECT vwap() FROM trades_dec", mkdb::Backend::MtAvx2);
        CHECK(q_dec.rows[0][0] == q_fuse.rows[0][5], "DSL trades_dec vwap parity");
    }
    fs::remove_all(dir);
}

static void test_wal_recovery_and_hdb_partition_pruning() {
    std::string dir = "build/test_hdb";
    if (fs::exists(dir)) fs::remove_all(dir);
    fs::create_directories(dir);
    std::string wal_path = dir + "/trades.wal";
    std::string hdb_root = dir + "/hdb";
    {
        // 1. Insert Day 1 ticks via WAL-backed RDB
        mkdb::RdbTable rdb(wal_path, false);
        int64_t t0 = 1798100000000000000LL;
        for (int i = 0; i < 200; ++i) {
            const char* sym = (i % 3 == 0) ? "AAPL" : ((i % 3 == 1) ? "MSFT" : "NVDA");
            rdb.insert(t0 + i * 1000000LL, sym, 100.0 + i * 0.25, 100 + (i % 5) * 10, i & 1);
        }
        rdb.sync();
        CHECK(rdb.row_count() == 200, "rdb row count before simulated crash");

        // 2. Simulate a torn/corrupted tail record appended to the WAL
        {
            FILE* fp = std::fopen(wal_path.c_str(), "ab");
            uint8_t garbage[19] = {0x4D, 0x57, 0x4C, 0x52, 0xFF, 0x00, 0x00, 0x00, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
            std::fwrite(garbage, 1, sizeof(garbage), fp);
            std::fclose(fp);
        }

        // 3. Reopen with recovery -> must recover all 200 valid ticks and ignore corrupt tail!
        mkdb::RdbTable recovered(wal_path, true);
        CHECK(recovered.recovery_stats().records_recovered == 200, "WAL recovered exact 200 rows");
        CHECK(recovered.recovery_stats().truncated_tail == true, "WAL detected corrupted tail");
        double rdb_vwap = recovered.vwap().vwap();
        double rdb_aapl_vwap = recovered.vwap("AAPL").vwap();

        // Flush Day 1 (2026.12.24) as parted `p#`
        recovered.flush_to_hdb(hdb_root, "2026.12.24", "trades", true, false, true);
        CHECK(recovered.row_count() == 0, "RDB cleared after flush");

        // 4. Insert Day 2 (2026.12.25) and flush as parted + Decimal64!
        int64_t t1 = t0 + 86400000000000LL;
        for (int i = 0; i < 300; ++i) {
            const char* sym = (i % 2 == 0) ? "AAPL" : "GOOGL";
            recovered.insert(t1 + i * 1000000LL, sym, 200.0 + i * 0.1, 200, i & 1);
        }
        double day2_vwap = recovered.vwap().vwap();
        recovered.flush_to_hdb(hdb_root, "2026.12.25", "trades", true, true, true);

        // 5. Open multi-day HDB & verify partition pruning + cross-day agg + OHLCV!
        mkdb::Hdb hdb = mkdb::Hdb::open(hdb_root, "trades");
        CHECK(hdb.partition_count() == 2, "HDB discovered 2 date partitions");
        CHECK(hdb.total_rows() == 500, "HDB total rows = 500");

        size_t sc = 0, pr = 0;
        auto d1 = hdb.aggregate("2026.12.24", "2026.12.24", "", mkdb::Backend::MtAvx2, &sc, &pr);
        CHECK(sc == 1 && pr == 1, "HDB pruned Day 2");
        CHECK_NEAR(d1.vwap(), rdb_vwap, 1e-12, "HDB Day 1 vwap matches RDB");

        auto d1_aapl = hdb.aggregate("2026.12.24", "2026.12.24", "AAPL", mkdb::Backend::MtAvx2);
        CHECK_NEAR(d1_aapl.vwap(), rdb_aapl_vwap, 1e-12, "HDB Day 1 parted AAPL vwap");

        auto d2 = hdb.aggregate("2026.12.25", "2026.12.25", "", mkdb::Backend::MtAvx2, &sc, &pr);
        CHECK(sc == 1 && pr == 1, "HDB pruned Day 1");
        CHECK_NEAR(d2.vwap(), day2_vwap, 1e-12, "HDB Day 2 Decimal64 vwap matches RDB");

        auto both = hdb.aggregate("", "", "", mkdb::Backend::MtAvx2, &sc, &pr);
        CHECK(sc == 2 && pr == 0 && both.count == 500, "HDB cross-day agg count=500");
        double expected_both_vwap = (d1.pv_sum + d2.pv_sum) / (d1.vol_sum + d2.vol_sum);
        CHECK_NEAR(both.vwap(), expected_both_vwap, 1e-12, "HDB cross-day vwap");

        auto bars = hdb.ohlcv(1000000000LL, "2026.12.24", "2026.12.25", "AAPL", mkdb::Backend::Avx2);
        CHECK(!bars.empty(), "HDB cross-day OHLCV bars non-empty");
    }
    fs::remove_all(dir);
}

static void test_lockfree_ingest_and_ipc_server() {
    std::string dir = "build/test_v4_ingest";
    if (fs::exists(dir)) fs::remove_all(dir);
    fs::create_directories(dir);
    std::string wal_path = dir + "/ingest.wal";
    std::string hdb_root = dir + "/hdb";
    {
        mkdb::LockFreeIngest ingest(wal_path, false);

        constexpr int kProducers = 4;
        constexpr int kPerProd = 5000;
        constexpr uint64_t kTotal = kProducers * kPerProd;
        const int64_t t0 = 1798191000000000000LL;
        static const char* kSyms[4] = {"AAPL", "MSFT", "NVDA", "GOOGL"};

        std::atomic<bool> readers_stop{false};
        std::atomic<bool> reader_bad{false};
        std::atomic<uint64_t> reader_polls{0};

        std::vector<std::thread> readers;
        for (int r = 0; r < 2; ++r) {
            readers.emplace_back([&]() {
                uint64_t prev_rows = 0;
                while (!readers_stop.load(std::memory_order_acquire)) {
                    auto snap = ingest.snapshot();
                    if (!snap || snap->row_count < prev_rows ||
                        !std::isfinite(snap->vwap()) || !std::isfinite(snap->mean()) ||
                        (snap->row_count > 0 && snap->min_price > snap->max_price)) {
                        reader_bad.store(true, std::memory_order_relaxed);
                        return;
                    }
                    prev_rows = snap->row_count;
                    reader_polls.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::yield();
                }
            });
        }

        double expected_price_sum = 0.0;
        double expected_pv_sum = 0.0;
        double expected_vol_sum = 0.0;
        double expected_min = std::numeric_limits<double>::infinity();
        double expected_max = -std::numeric_limits<double>::infinity();
        for (int p = 0; p < kProducers; ++p) {
            for (int i = 0; i < kPerProd; ++i) {
                double px = 100.0 + p * 10.0 + (i % 250) * 0.25;
                int64_t vol = 100 + ((p * 31 + i) % 500);
                expected_price_sum += px;
                expected_pv_sum += px * static_cast<double>(vol);
                expected_vol_sum += static_cast<double>(vol);
                expected_min = std::min(expected_min, px);
                expected_max = std::max(expected_max, px);
            }
        }
        double expected_vwap = expected_pv_sum / expected_vol_sum;

        std::vector<std::thread> producers;
        for (int p = 0; p < kProducers; ++p) {
            producers.emplace_back([&, p]() {
                for (int i = 0; i < kPerProd; ++i) {
                    int64_t ts = t0 + (static_cast<int64_t>(i) * kProducers + p) * 1000LL;
                    double px = 100.0 + p * 10.0 + (i % 250) * 0.25;
                    int64_t vol = 100 + ((p * 31 + i) % 500);
                    ingest.submit_spin(ts, kSyms[(p + i) & 3], px, vol, static_cast<uint8_t>((p + i) & 1));
                }
            });
        }
        for (auto& th : producers) th.join();
        ingest.drain();
        readers_stop.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();

        CHECK(!reader_bad.load(std::memory_order_relaxed), "concurrent snapshot reader saw invalid state");
        CHECK(reader_polls.load(std::memory_order_relaxed) > 0, "snapshot readers ran");
        CHECK(ingest.submitted_count() == kTotal, "ingest submitted_count mismatch");
        CHECK(ingest.committed_count() == kTotal, "ingest committed_count mismatch");

        auto snap = ingest.snapshot();
        CHECK(snap && snap->row_count == kTotal, "final snapshot row_count mismatch");
        CHECK_NEAR(snap->min_price, expected_min, 1e-12, "ingest min_price");
        CHECK_NEAR(snap->max_price, expected_max, 1e-12, "ingest max_price");
        CHECK_NEAR(snap->price_sum, expected_price_sum, 1e-10, "ingest price_sum");
        CHECK_NEAR(snap->vwap(), expected_vwap, 1e-12, "ingest vwap");

        // Flush to date-partitioned HDB and verify parity + WAL reset
        ingest.flush_to_hdb(hdb_root, "2026.12.25", "trades", true, false);
        CHECK(ingest.committed_count() == 0, "committed_count reset after flush");
        CHECK(ingest.snapshot()->row_count == 0, "snapshot reset after flush");

        mkdb::Hdb hdb = mkdb::Hdb::open(hdb_root, "trades");
        CHECK(hdb.total_rows() == kTotal, "flushed HDB total_rows mismatch");
        auto hagg = hdb.aggregate("2026.12.25", "2026.12.25", "", mkdb::Backend::MtAvx2);
        CHECK(hagg.count == kTotal, "flushed HDB agg count mismatch");
        CHECK_NEAR(hagg.vwap(), expected_vwap, 1e-12, "flushed HDB vwap matches ingest");

        // Push 50 post-flush ticks, stop cleanly, and verify WAL recovery
        for (int i = 0; i < 50; ++i) {
            ingest.submit_spin(t0 + 1000000000LL + i * 1000LL, "AAPL", 155.0, 10, 0);
        }
        ingest.drain();
        ingest.stop();

        mkdb::RdbTable reopened(wal_path, true);
        CHECK(reopened.recovery_stats().records_recovered == 50, "post-flush WAL recovered 50 ticks");

        // TCP binary IPC server roundtrip (ephemeral port)
        mkdb::Database db;
        db.mount("trades", hdb_root + "/2026.12.25/trades");
        mkdb::IpcServer srv(db, "127.0.0.1", 0);
        srv.start_listen();
        uint16_t port = srv.bound_port();
        CHECK(port > 0, "IPC server bound ephemeral port");
        struct SrvGuard {
            mkdb::IpcServer& srv;
            std::thread th;
            ~SrvGuard() {
                srv.stop();
                if (th.joinable()) th.join();
            }
        } guard{srv, std::thread([&]() { srv.serve(); })};

        uint32_t st = 99;
        std::string r_ok = mkdb::ipc_query_once(
            "127.0.0.1", port, "SELECT count(), vwap() FROM trades", mkdb::Backend::MtAvx2, &st);
        uint32_t st_err = 99;
        std::string r_err = mkdb::ipc_query_once(
            "127.0.0.1", port, "SELECT bogus() FROM nonexistent", mkdb::Backend::Avx2, &st_err);
        uint32_t st_ok2 = 99;
        std::string r_ok2 = mkdb::ipc_query_once(
            "127.0.0.1", port, "SELECT min(price), max(price) FROM trades", mkdb::Backend::Avx2, &st_ok2);

        srv.stop();
        guard.th.join();

        CHECK(st == 0 && r_ok.find("\"rows_matched\":20000") != std::string::npos, "IPC valid query 1 failed: " + r_ok);
        CHECK(st_err == 1 && r_err.find("\"error\"") != std::string::npos, "IPC error query failed: " + r_err);
        CHECK(st_ok2 == 0 && r_ok2.find("\"rows_matched\":20000") != std::string::npos, "IPC valid query 2 failed: " + r_ok2);
        CHECK(srv.queries_served() == 2, "IPC queries_served expected 2");
    }
    fs::remove_all(dir);
}

static void test_real_feed_edge_cases() {
    std::string dir = "build/test_v4_edge";
    if (fs::exists(dir)) fs::remove_all(dir);
    fs::create_directories(dir);
    {
        const int64_t t0 = 1798191000000000000LL;
        const int64_t s1 = 1000000000LL;

        // Build trades with:
        // - timestamp ties (3 AAPL trades at exact t0)
        // - trading halt (1-hour gap before burst 2)
        // - single-tick symbol ("SOLO")
        // - symbol absent from quotes ("GHOST")
        // - trade exactly 1ns after a quote (tests tolerance_ns = 0)
        std::string tdir = dir + "/trades";
        std::string qdir = dir + "/quotes";
        fs::create_directories(tdir);
        fs::create_directories(qdir);

        mkdb::SymbolDictionary tdict, qdict;
        uint8_t tc_aapl = static_cast<uint8_t>(tdict.intern("AAPL"));
        uint8_t tc_solo = static_cast<uint8_t>(tdict.intern("SOLO"));
        uint8_t tc_ghost = static_cast<uint8_t>(tdict.intern("GHOST"));
        tdict.save(tdir + "/sym.dict");

        uint8_t qc_aapl = static_cast<uint8_t>(qdict.intern("AAPL"));
        uint8_t qc_solo = static_cast<uint8_t>(qdict.intern("SOLO"));
        qdict.save(qdir + "/sym.dict"); // GHOST intentionally omitted

        std::vector<int64_t> tts = {
            t0, t0, t0,                 // 3 timestamp-tied AAPL trades
            t0 + 1,                     // 1ns after AAPL quote@t0 (fails tol=0)
            t0 + 500,                   // GHOST trade (absent from quotes)
            t0 + 3600 * s1,             // after 1-hour trading halt: AAPL
            t0 + 3600 * s1 + 1000       // single-tick SOLO trade
        };
        std::vector<uint8_t> tsym = {tc_aapl, tc_aapl, tc_aapl, tc_aapl, tc_ghost, tc_aapl, tc_solo};
        std::vector<double> tp    = {100.0,   102.0,   101.0,   101.5,   50.0,     110.0,   250.0};
        std::vector<int64_t> tvol = {10,      20,      30,      40,      100,      50,      7};

        std::vector<int64_t> qts = {t0, t0, t0 + 3600 * s1, t0 + 3600 * s1 + 1000};
        std::vector<uint8_t> qsym = {qc_aapl, qc_aapl, qc_aapl, qc_solo};
        std::vector<double> qbid = {99.9, 100.1, 109.8, 249.5};
        std::vector<double> qask = {100.1, 100.3, 110.2, 250.5};

        auto write_trades = [&]() {
            mkdb::EncodedColumnWriter w_ts(tdir + "/ts.col", mkdb::DType::TimestampNs, mkdb::Encoding::DeltaForBp, tts.size(), mkdb::kColFlagSorted);
            w_ts.write_rows(tts.data(), tts.size()); w_ts.finalize();
            mkdb::RawColumnWriter w_s(tdir + "/sym.col", mkdb::DType::Symbol, tts.size(), 0, 1);
            w_s.write_rows(tsym.data(), tsym.size()); w_s.finalize();
            mkdb::RawColumnWriter w_p(tdir + "/price.col", mkdb::DType::Double, tts.size());
            w_p.write_rows(tp.data(), tp.size()); w_p.finalize();
            mkdb::EncodedColumnWriter w_v(tdir + "/volume.col", mkdb::DType::Int64, mkdb::Encoding::ForBp, tvol.size());
            w_v.write_rows(tvol.data(), tvol.size()); w_v.finalize();
            std::vector<mkdb::TableColDesc> desc(4);
            std::memset(desc.data(), 0, sizeof(mkdb::TableColDesc) * 4);
            std::strcpy(desc[0].name, "ts"); desc[0].dtype = (uint8_t)mkdb::DType::TimestampNs; desc[0].encoding = (uint8_t)mkdb::Encoding::DeltaForBp; desc[0].flags = mkdb::kColFlagSorted;
            std::strcpy(desc[1].name, "sym"); desc[1].dtype = (uint8_t)mkdb::DType::Symbol; desc[1].encoding = (uint8_t)mkdb::Encoding::Dict; desc[1].code_width = 1;
            std::strcpy(desc[2].name, "price"); desc[2].dtype = (uint8_t)mkdb::DType::Double;
            std::strcpy(desc[3].name, "volume"); desc[3].dtype = (uint8_t)mkdb::DType::Int64; desc[3].encoding = (uint8_t)mkdb::Encoding::ForBp;
            mkdb::Table::write_manifest(tdir, tts.size(), 0, desc);
        };
        auto write_quotes = [&]() {
            mkdb::EncodedColumnWriter w_ts(qdir + "/ts.col", mkdb::DType::TimestampNs, mkdb::Encoding::DeltaForBp, qts.size(), mkdb::kColFlagSorted);
            w_ts.write_rows(qts.data(), qts.size()); w_ts.finalize();
            mkdb::RawColumnWriter w_s(qdir + "/sym.col", mkdb::DType::Symbol, qts.size(), 0, 1);
            w_s.write_rows(qsym.data(), qsym.size()); w_s.finalize();
            mkdb::RawColumnWriter w_b(qdir + "/bid.col", mkdb::DType::Double, qts.size());
            w_b.write_rows(qbid.data(), qbid.size()); w_b.finalize();
            mkdb::RawColumnWriter w_a(qdir + "/ask.col", mkdb::DType::Double, qts.size());
            w_a.write_rows(qask.data(), qask.size()); w_a.finalize();
            std::vector<mkdb::TableColDesc> desc(4);
            std::memset(desc.data(), 0, sizeof(mkdb::TableColDesc) * 4);
            std::strcpy(desc[0].name, "ts"); desc[0].dtype = (uint8_t)mkdb::DType::TimestampNs; desc[0].encoding = (uint8_t)mkdb::Encoding::DeltaForBp; desc[0].flags = mkdb::kColFlagSorted;
            std::strcpy(desc[1].name, "sym"); desc[1].dtype = (uint8_t)mkdb::DType::Symbol; desc[1].encoding = (uint8_t)mkdb::Encoding::Dict; desc[1].code_width = 1;
            std::strcpy(desc[2].name, "bid"); desc[2].dtype = (uint8_t)mkdb::DType::Double;
            std::strcpy(desc[3].name, "ask"); desc[3].dtype = (uint8_t)mkdb::DType::Double;
            mkdb::Table::write_manifest(qdir, qts.size(), 0, desc);
        };
        write_trades();
        write_quotes();

        mkdb::Table trades = mkdb::Table::open(tdir);
        mkdb::Table quotes = mkdb::Table::open(qdir);

        // 1. Trading halt: 60s OHLCV bars skip the empty 1-hour halt window (exactly 2 bars)
        auto bars = mkdb::k_ohlcv_bars(trades, 60 * s1, false, -1, 0, trades.row_count(), mkdb::Backend::Avx2);
        CHECK(bars.size() == 2, "OHLCV halt should produce exactly 2 non-empty bars");
        CHECK(bars[0].trades == 5 && bars[1].trades == 2, "OHLCV bar trade counts across halt");
        CHECK(bars[0].open == 100.0 && bars[0].low == 50.0 && bars[0].high == 102.0, "OHLCV bar 0 stats");
        CHECK(bars[1].open == 110.0 && bars[1].close == 250.0, "OHLCV bar 1 stats");

        // 2. Single-tick symbol ("SOLO")
        auto solo_bars = mkdb::k_ohlcv_bars(trades, 60 * s1, false, tc_solo, 0, trades.row_count(), mkdb::Backend::Avx2);
        CHECK(solo_bars.size() == 1 && solo_bars[0].trades == 1 && solo_bars[0].open == 250.0 && solo_bars[0].close == 250.0,
              "single-tick symbol OHLCV");

        // 3. ASOF join unlimited: timestamp ties pick latest quote at t0 (bid=100.1); GHOST unmatched
        std::vector<mkdb::AjRow> aj_s_rows, aj_x_rows;
        auto aj_s = mkdb::k_asof_join(trades, quotes, -1, 20, &aj_s_rows, mkdb::Backend::Scalar, -1);
        auto aj_x = mkdb::k_asof_join(trades, quotes, -1, 20, &aj_x_rows, mkdb::Backend::Avx2, -1);
        CHECK(aj_s.matched == 6 && aj_s.unmatched == 1, "aj unlimited matched=6, GHOST unmatched=1");
        CHECK(aj_x.matched == aj_s.matched && aj_x.unmatched == aj_s.unmatched, "aj scalar vs avx2 parity");
        CHECK(aj_x_rows[0].bid == 100.1 && aj_x_rows[1].bid == 100.1 && aj_x_rows[2].bid == 100.1,
              "timestamp ties select last quote at equal ts");
        CHECK(aj_x_rows[3].matched == 1 && aj_x_rows[3].bid == 100.1, "trade +1ns matches quote@t0");
        CHECK(aj_x_rows[4].matched == 0, "GHOST absent from quotes is unmatched");
        CHECK(aj_x_rows[5].matched == 1 && aj_x_rows[5].bid == 109.8, "post-halt AAPL matched");
        CHECK(aj_x_rows[6].matched == 1 && aj_x_rows[6].bid == 249.5, "SOLO matched");

        // 4. Exact-timestamp tolerance_ns = 0: trade@t0+1ns and GHOST both unmatched
        std::vector<mkdb::AjRow> tol_rows;
        auto aj_tol = mkdb::k_asof_join(trades, quotes, -1, 20, &tol_rows, mkdb::Backend::Avx2, 0);
        CHECK(aj_tol.matched == 5 && aj_tol.unmatched == 2, "aj tolerance_ns=0 excludes +1ns trade");
        CHECK(tol_rows[3].matched == 0, "trade@t0+1ns rejected under tol=0");

        // 5. Out-of-order timestamps (negative deltas) round-trip cleanly in DELTA_FOR_BP
        std::vector<int64_t> ooo_ts = {t0 + 500, t0 + 100, t0 + 900, t0 + 900, t0 - 200, t0 + 1234};
        std::string ooo_file = dir + "/ooo_ts.col";
        {
            mkdb::EncodedColumnWriter w(ooo_file, mkdb::DType::TimestampNs, mkdb::Encoding::DeltaForBp, ooo_ts.size(), 0);
            w.write_rows(ooo_ts.data(), ooo_ts.size());
            w.finalize();
            mkdb::Column ooo_col = mkdb::Column::open("ooo_ts", ooo_file);
            std::vector<int64_t> dec(ooo_ts.size());
            mkdb::k_decode_i64_range(ooo_col, 0, ooo_ts.size(), dec.data(), mkdb::Backend::Avx2);
            CHECK(dec == ooo_ts, "out-of-order negative-delta DELTA_FOR_BP round-trip");
            auto st = mkdb::k_scan_stats_i64_col(ooo_col, 0, ooo_ts.size(), mkdb::Backend::Avx2);
            CHECK(st.min_v == t0 - 200 && st.max_v == t0 + 1234, "out-of-order min/max scan");
        }
    }
    fs::remove_all(dir);
}

static void be16_put(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
}
static void be32_put(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>((x >> s) & 0xFFu));
}
static void be48_put(std::vector<uint8_t>& v, uint64_t x) {
    for (int s = 40; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>((x >> s) & 0xFFu));
}
static void be64_put(std::vector<uint8_t>& v, uint64_t x) {
    for (int s = 56; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>((x >> s) & 0xFFu));
}
static std::vector<uint8_t> mold_wrap(const char* sess10, uint64_t first_seq,
                                      const std::vector<std::vector<uint8_t>>& msgs,
                                      uint16_t special_count = 0) {
    std::vector<uint8_t> p;
    for (int i = 0; i < 10; ++i) p.push_back(static_cast<uint8_t>(sess10[i]));
    be64_put(p, first_seq);
    be16_put(p, msgs.empty() ? special_count : static_cast<uint16_t>(msgs.size()));
    for (const auto& m : msgs) {
        be16_put(p, static_cast<uint16_t>(m.size()));
        p.insert(p.end(), m.begin(), m.end());
    }
    return p;
}
static void put_stock8(std::vector<uint8_t>& v, const char* s) {
    size_t n = std::strlen(s);
    for (size_t i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>(i < n ? s[i] : ' '));
}

static void test_multiclient_ipc_v2_and_udp_feed_pipeline() {
    std::string dir = "build/test_v5";
    if (fs::exists(dir)) fs::remove_all(dir);
    fs::create_directories(dir);
    {
        // ---- 1. Multi-client concurrent IpcServer + MKIP v2 lossless IEEE-754 binary ----
        mkdb::GenConfig cfg;
        cfg.data_dir = dir + "/data";
        cfg.trade_rows = 10000;
        cfg.quote_rows = 1000;
        cfg.num_syms = 5;
        cfg.seed = 555;
        mkdb::generate_market_data(cfg, false);

        mkdb::Database db;
        db.mount("trades", cfg.data_dir + "/trades");
        auto ref = mkdb::k_full_agg_col(db.table("trades").column("price").as_double(),
                                        &db.table("trades").column("volume"),
                                        0, db.table("trades").row_count(), mkdb::Backend::MtAvx2);

        mkdb::IpcServer srv(db, "127.0.0.1", 0, 8);
        srv.start_listen();
        uint16_t port = srv.bound_port();
        struct SrvGuard {
            mkdb::IpcServer& srv;
            std::thread th;
            ~SrvGuard() { srv.stop(); if (th.joinable()) th.join(); }
        } srv_guard{srv, std::thread([&]() { srv.serve(); })};

        std::atomic<bool> cli_fail{false};
        std::vector<std::thread> clients;
        for (int c = 0; c < 4; ++c) {
            clients.emplace_back([&, c]() {
                try {
                    for (int i = 0; i < 8; ++i) {
                        uint32_t st = 99;
                        if (((c + i) & 1) == 0) {
                            std::string raw = mkdb::ipc_query_once(
                                "127.0.0.1", port,
                                "SELECT count(), vwap(), stddev(price) FROM trades",
                                mkdb::Backend::MtAvx2, &st, mkdb::kIpcVersionBin);
                            if (st != 0 || raw.size() < sizeof(mkdb::IpcBinResultHeader)) {
                                cli_fail.store(true); return;
                            }
                            mkdb::IpcBinResultHeader hdr{};
                            std::memcpy(&hdr, raw.data(), sizeof(hdr));
                            if (hdr.n_cols != 3 || hdr.n_rows != 1) { cli_fail.store(true); return; }
                            size_t off = sizeof(hdr);
                            int64_t got_cnt = 0; double got_vwap = 0.0, got_std = 0.0;
                            for (uint32_t col = 0; col < hdr.n_cols; ++col) {
                                uint16_t nlen = 0; uint8_t kind = 0;
                                std::memcpy(&nlen, raw.data() + off, 2);
                                kind = static_cast<uint8_t>(raw[off + 2]);
                                off += 4 + nlen;
                                if (col == 0) {
                                    if (kind != 1) { cli_fail.store(true); return; }
                                    std::memcpy(&got_cnt, raw.data() + off, 8);
                                } else if (col == 1) {
                                    if (kind != 2) { cli_fail.store(true); return; }
                                    std::memcpy(&got_vwap, raw.data() + off, 8);
                                } else {
                                    if (kind != 2) { cli_fail.store(true); return; }
                                    std::memcpy(&got_std, raw.data() + off, 8);
                                }
                                off += 8;
                            }
                            if (got_cnt != static_cast<int64_t>(ref.count) ||
                                std::fabs(got_vwap - ref.vwap()) > 1e-13 * std::max(1.0, ref.vwap()) ||
                                std::fabs(got_std - ref.stddev(0)) > 1e-13 * std::max(1.0, ref.stddev(0))) {
                                cli_fail.store(true); return;
                            }
                        } else {
                            std::string js = mkdb::ipc_query_once(
                                "127.0.0.1", port,
                                "SELECT count(), vwap() FROM trades",
                                mkdb::Backend::Avx2, &st, mkdb::kIpcVersionJson);
                            if (st != 0 || js.find("\"rows_matched\":10000") == std::string::npos) {
                                cli_fail.store(true); return;
                            }
                        }
                    }
                } catch (...) {
                    cli_fail.store(true);
                }
            });
        }
        for (auto& th : clients) th.join();
        srv.stop();
        srv_guard.th.join();

        CHECK(!cli_fail.load(), "concurrent multi-client IPC v1/v2 query failed");
        CHECK(srv.queries_served() == 32, "multi-client IPC expected 32 queries served");
        CHECK(srv.total_clients_served() == 32, "multi-client IPC expected 32 connections served");

        // ---- 2. UDP MoldUDP64 / ITCH 5.0 -> FeedIngestBridge -> LockFreeIngest -> WAL -> HDB ----
        std::vector<std::vector<uint8_t>> m1, m2;
        auto itch_hdr = [](std::vector<uint8_t>& m, char t, uint16_t loc, uint64_t ts) {
            m.push_back(static_cast<uint8_t>(t)); be16_put(m, loc); be16_put(m, 1); be48_put(m, ts);
        };
        // 'R' Stock Directory for locate 1 = AAPL
        { std::vector<uint8_t> m; itch_hdr(m, 'R', 1, 100); put_stock8(m, "AAPL"); m.resize(39, ' '); m1.push_back(m); }
        // 'A' Add Order ref=10 AAPL Buy 100 @ 150.2500
        { std::vector<uint8_t> m; itch_hdr(m, 'A', 1, 200); be64_put(m, 10); m.push_back('B'); be32_put(m, 100); put_stock8(m, "AAPL"); be32_put(m, 1502500); m1.push_back(m); }
        // 'F' Add Order w/ MPID ref=20 MSFT Sell 200 @ 400.5000
        { std::vector<uint8_t> m; itch_hdr(m, 'F', 2, 300); be64_put(m, 20); m.push_back('S'); be32_put(m, 200); put_stock8(m, "MSFT"); be32_put(m, 4005000); m.push_back('N'); m.push_back('S'); m.push_back('D'); m.push_back('Q'); m1.push_back(m); }
        // 'U' Replace ref=20 -> ref=21 MSFT 150 @ 401.0000
        { std::vector<uint8_t> m; itch_hdr(m, 'U', 2, 400); be64_put(m, 20); be64_put(m, 21); be32_put(m, 150); be32_put(m, 4010000); m1.push_back(m); }
        // 'E' Executed ref=10 shares=40 (resolves AAPL @ 150.2500 -> trade #1!)
        { std::vector<uint8_t> m; itch_hdr(m, 'E', 1, 500); be64_put(m, 10); be32_put(m, 40); be64_put(m, 9001); m2.push_back(m); }
        // 'C' Executed w/ Price ref=21 shares=50 printable='Y' @ 401.2500 (trade #2!)
        { std::vector<uint8_t> m; itch_hdr(m, 'C', 2, 600); be64_put(m, 21); be32_put(m, 50); be64_put(m, 9002); m.push_back('Y'); be32_put(m, 4012500); m2.push_back(m); }
        // 'C' non-printable ('N') should NOT emit trade
        { std::vector<uint8_t> m; itch_hdr(m, 'C', 2, 650); be64_put(m, 21); be32_put(m, 20); be64_put(m, 9003); m.push_back('N'); be32_put(m, 4012500); m2.push_back(m); }
        // 'X' Cancel ref=10 10 shares, 'D' Delete ref=21
        { std::vector<uint8_t> m; itch_hdr(m, 'X', 1, 700); be64_put(m, 10); be32_put(m, 10); m2.push_back(m); }
        { std::vector<uint8_t> m; itch_hdr(m, 'D', 2, 750); be64_put(m, 21); m2.push_back(m); }
        // 'P' Non-Cross Trade NVDA Buy 100 @ 120.7500 (trade #3!)
        { std::vector<uint8_t> m; itch_hdr(m, 'P', 3, 800); be64_put(m, 0); m.push_back('B'); be32_put(m, 100); put_stock8(m, "NVDA"); be32_put(m, 1207500); be64_put(m, 9004); m2.push_back(m); }

        auto pkt1 = mold_wrap("ITCH50TEST", 1, m1);
        auto pkt2 = mold_wrap("ITCH50TEST", 5, m2);
        auto hb   = mold_wrap("ITCH50TEST", 11, {}, 0x0000u);
        auto eos  = mold_wrap("ITCH50TEST", 11, {}, 0xFFFFu);

        double expected_pv = 40.0 * 150.25 + 50.0 * 401.25 + 100.0 * 120.75;
        double expected_vol = 40.0 + 50.0 + 100.0;
        double expected_vwap = expected_pv / expected_vol;

        // Live UDP receive path
        std::string udp_wal = dir + "/udp.wal";
        std::string udp_hdb = dir + "/udp_hdb";
        {
            mkdb::LockFreeIngest ingest(udp_wal, false);
            mkdb::FeedIngestBridge bridge(ingest, mkdb::FeedWireMode::Itch50);
            mkdb::UdpFeedReceiver rx(bridge, "127.0.0.1", 0);
            rx.start();
            uint16_t uport = rx.bound_port();
            struct UdpGuard {
                mkdb::UdpFeedReceiver& rx;
                std::thread th;
                ~UdpGuard() { rx.stop(); if (th.joinable()) th.join(); }
            } ug{rx, std::thread([&]() { rx.run(true); })};

            mkdb::udp_send_datagram("127.0.0.1", uport, pkt1.data(), pkt1.size());
            mkdb::udp_send_datagram("127.0.0.1", uport, pkt1.data(), pkt1.size()); // dup!
            mkdb::udp_send_datagram("127.0.0.1", uport, pkt2.data(), pkt2.size());
            mkdb::udp_send_datagram("127.0.0.1", uport, hb.data(), hb.size());
            mkdb::udp_send_datagram("127.0.0.1", uport, eos.data(), eos.size());
            ug.th.join();
            ingest.drain();

            CHECK(bridge.stats().malformed_packets == 0, "UDP ITCH 5.0 malformed != 0");
            CHECK(bridge.stats().dups_skipped == 4, "UDP ITCH 5.0 dup packet skip count");
            CHECK(bridge.stats().heartbeats == 1 && bridge.stats().eos_seen, "UDP heartbeat/EOS");
            CHECK(bridge.stats().trades_ingested == 3, "UDP ITCH 5.0 expected 3 ingested trades");
            CHECK_NEAR(ingest.snapshot()->vwap(), expected_vwap, 1e-12, "UDP ITCH 5.0 live vwap");

            ingest.flush_to_hdb(udp_hdb, "2026.12.25", "trades", true, false);
            mkdb::Hdb hdb = mkdb::Hdb::open(udp_hdb, "trades");
            CHECK(hdb.total_rows() == 3, "UDP->HDB row count=3");
            auto hagg = hdb.aggregate("2026.12.25", "2026.12.25", "", mkdb::Backend::Avx2);
            CHECK_NEAR(hagg.vwap(), expected_vwap, 1e-12, "UDP->HDB vwap parity");
            ingest.stop();
        }

        // Write 802.1Q VLAN-tagged libpcap file and verify replay_pcap() parity!
        std::string pcap_path = dir + "/capture_vlan.pcap";
        {
            std::ofstream pf(pcap_path, std::ios::binary);
            auto write_le32 = [&](uint32_t x) { pf.write(reinterpret_cast<const char*>(&x), 4); };
            auto write_le16 = [&](uint16_t x) { pf.write(reinterpret_cast<const char*>(&x), 2); };
            write_le32(0xA1B2C3D4u); write_le16(2); write_le16(4);
            write_le32(0); write_le32(0); write_le32(65535); write_le32(1); // Ethernet
            for (const auto* pkt : {&pkt1, &pkt2, &eos}) {
                std::vector<uint8_t> f(12, 0);
                // 802.1Q VLAN tag (0x8100, VID=7) wrapping IPv4 (0x0800)
                be16_put(f, 0x8100u); be16_put(f, 7u); be16_put(f, 0x0800u);
                size_t ip_off = f.size();
                f.resize(ip_off + 20, 0);
                f[ip_off + 0] = 0x45u;
                uint16_t ip_tot = static_cast<uint16_t>(20 + 8 + pkt->size());
                f[ip_off + 2] = static_cast<uint8_t>(ip_tot >> 8);
                f[ip_off + 3] = static_cast<uint8_t>(ip_tot & 0xFFu);
                f[ip_off + 9] = 17u; // UDP
                be16_put(f, 31001); be16_put(f, 31001);
                be16_put(f, static_cast<uint16_t>(8 + pkt->size())); be16_put(f, 0);
                f.insert(f.end(), pkt->begin(), pkt->end());
                write_le32(1700000000u); write_le32(0);
                write_le32(static_cast<uint32_t>(f.size()));
                write_le32(static_cast<uint32_t>(f.size()));
                pf.write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(f.size()));
            }
        }
        {
            mkdb::LockFreeIngest pcap_ingest(dir + "/pcap.wal", false);
            mkdb::FeedIngestBridge pcap_bridge(pcap_ingest, mkdb::FeedWireMode::Itch50);
            auto st = pcap_bridge.replay_pcap(pcap_path);
            pcap_ingest.drain();
            CHECK(st.malformed_packets == 0 && st.trades_ingested == 3, "VLAN PCAP replay trades=3");
            CHECK_NEAR(pcap_ingest.snapshot()->vwap(), expected_vwap, 1e-12, "VLAN PCAP vwap parity");
            pcap_ingest.stop();
        }
    }
    fs::remove_all(dir);
}

static int dump_parity_fixture(const std::string& out_dir) {
    fs::create_directories(out_dir);
    mkdb::GenConfig cfg;
    cfg.data_dir = out_dir;
    cfg.trade_rows = 20000;
    cfg.quote_rows = 5000;
    cfg.num_syms = 5;
    cfg.seed = 2026;
    mkdb::generate_market_data(cfg, false);

    mkdb::Table trades = mkdb::Table::open(out_dir + "/trades");
    mkdb::Table quotes = mkdb::Table::open(out_dir + "/quotes");
    size_t nt = trades.row_count(), nq = quotes.row_count();

    std::vector<int64_t> tts(nt), tvol(nt), qts(nq);
    mkdb::k_decode_i64_range(trades.column("ts"), 0, nt, tts.data(), mkdb::Backend::Avx2);
    mkdb::k_decode_i64_range(trades.column("volume"), 0, nt, tvol.data(), mkdb::Backend::Avx2);
    mkdb::k_decode_i64_range(quotes.column("ts"), 0, nq, qts.data(), mkdb::Backend::Avx2);

    const double* tp = trades.column("price").as_double();
    const auto& tsdict = trades.column("sym").dict();
    const auto& qsdict = quotes.column("sym").dict();

    {
        std::ofstream f(out_dir + "/trades.csv");
        f << "ts,sym,price,volume\n";
        f.precision(17);
        for (size_t i = 0; i < nt; ++i) {
            f << tts[i] << "," << tsdict.get(trades.column("sym").get_sym_code_at(i))
              << "," << tp[i] << "," << tvol[i] << "\n";
        }
    }
    {
        std::ofstream f(out_dir + "/quotes.csv");
        f << "ts,sym,bid,ask\n";
        f.precision(17);
        const double* qb = quotes.column("bid").as_double();
        const double* qa = quotes.column("ask").as_double();
        for (size_t i = 0; i < nq; ++i) {
            f << qts[i] << "," << qsdict.get(quotes.column("sym").get_sym_code_at(i))
              << "," << qb[i] << "," << qa[i] << "\n";
        }
    }
    // Emit C++ reference outputs
    auto vw = mkdb::k_vwap_col_f64_i64(tp, trades.column("volume"), 0, nt, mkdb::Backend::Avx2);
    auto rvw = mkdb::k_rolling_vwap_col(tp, trades.column("volume"), 0, nt, 50, nullptr, mkdb::Backend::Avx2);
    auto ema = mkdb::k_ema_f64(tp, nt, 0.05, nullptr, mkdb::Backend::Avx2);
    auto bars = mkdb::k_ohlcv_bars(trades, 1000000000000LL, false, -1, 0, nt, mkdb::Backend::Avx2); // 1000s bars
    auto aj = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, mkdb::Backend::Avx2);
    auto aj_tol = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, mkdb::Backend::Avx2, 10000000000LL); // 10s tolerance
    auto fa = mkdb::k_full_agg_col(tp, &trades.column("volume"), 0, nt, mkdb::Backend::Avx2);
    auto rvw_time = mkdb::k_rolling_vwap_time_ns(trades, 50000000000LL, 0, nt, -1, mkdb::Backend::Avx2); // 50s window
    {
        std::ofstream f(out_dir + "/cpp_expected.json");
        f.precision(17);
        f << "{\n"
          << "  \"vwap\": " << vw.vwap() << ",\n"
          << "  \"stddev\": " << fa.stddev(0) << ",\n"
          << "  \"rolling_vwap_50_sum\": " << rvw.sum << ",\n"
          << "  \"rolling_vwap_50_last\": " << rvw.last << ",\n"
          << "  \"rolling_vwap_50s_sum\": " << rvw_time.sum << ",\n"
          << "  \"rolling_vwap_50s_last\": " << rvw_time.last << ",\n"
          << "  \"ema_005_sum\": " << ema.sum << ",\n"
          << "  \"ema_005_last\": " << ema.last << ",\n"
          << "  \"ohlcv_bars\": " << bars.size() << ",\n"
          << "  \"ohlcv_bar0_open\": " << bars[0].open << ",\n"
          << "  \"ohlcv_bar0_high\": " << bars[0].high << ",\n"
          << "  \"ohlcv_bar0_low\": " << bars[0].low << ",\n"
          << "  \"ohlcv_bar0_close\": " << bars[0].close << ",\n"
          << "  \"ohlcv_bar0_vol\": " << bars[0].volume << ",\n"
          << "  \"aj_matched\": " << aj.matched << ",\n"
          << "  \"aj_unmatched\": " << aj.unmatched << ",\n"
          << "  \"aj_avg_mid\": " << aj.avg_mid() << ",\n"
          << "  \"aj_avg_spread\": " << aj.avg_spread() << ",\n"
          << "  \"aj_avg_eff_half\": " << aj.avg_eff_half() << ",\n"
          << "  \"aj_tol_matched\": " << aj_tol.matched << "\n"
          << "}\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--dump-fixture") {
        return dump_parity_fixture(argv[2]);
    }
    std::cout << "CPU: " << mkdb::format_cpu_features(mkdb::detect_cpu_features()) << "\n";
    run_test("codec_all_bit_widths_and_tails", test_codec_all_bit_widths);
    run_test("scan_filter_mask_vwap_kernels", test_scan_and_filter_kernels);
    run_test("rolling_vwap_and_ema_affine_scan", test_rolling_vwap_and_ema);
    run_test("end_to_end_tables_aj_ohlcv_parted_dsl", test_end_to_end_tables_aj_ohlcv_parted_and_dsl);
    run_test("parallel_quant_features_and_dec64", test_parallel_quant_features_and_dec64);
    run_test("wal_recovery_and_hdb_partition_pruning", test_wal_recovery_and_hdb_partition_pruning);
    run_test("lockfree_ingest_and_ipc_server", test_lockfree_ingest_and_ipc_server);
    run_test("real_feed_edge_cases", test_real_feed_edge_cases);
    run_test("multiclient_ipc_v2_and_udp_feed_pipeline", test_multiclient_ipc_v2_and_udp_feed_pipeline);
    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
