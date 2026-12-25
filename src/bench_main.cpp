#include "mkdb/codec.hpp"
#include "mkdb/cpu_features.hpp"
#include "mkdb/kernels.hpp"
#include "mkdb/platform.hpp"
#include "mkdb/table.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct BenchEntry {
    std::string query;
    std::string backend;
    double      median_ms;
    double      qps;
    double      logical_gbs;
    double      physical_gbs;
    uint64_t    logical_bytes;
    uint64_t    physical_bytes;
    std::string check;
};

struct CodecEntry {
    std::string dataset;
    std::string encoding;
    double      raw_mb;
    double      comp_mb;
    double      ratio;
    double      avg_bits;
    double      scalar_decode_gbs;
    double      avx2_decode_gbs;
};

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n == 0) return 0.0;
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static double time_median_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        uint64_t t0 = mkdb::now_ns();
        fn();
        times.push_back(mkdb::ns_to_ms(mkdb::now_ns() - t0));
    }
    return median_of(std::move(times));
}

static CodecEntry bench_codec(const std::string& label, mkdb::Encoding enc, const std::vector<int64_t>& data) {
    const size_t n = data.size();
    const size_t nb = mkdb::num_blocks(n);
    std::vector<mkdb::BlockMeta> metas(nb);
    std::vector<mkdb::ZoneMapEntry> zones(nb);
    std::vector<uint8_t> packed;
    packed.reserve(n * 3);
    std::vector<uint8_t> scratch(mkdb::kBlockSize * 8 + 64);

    uint64_t off = 0;
    for (size_t b = 0; b < nb; ++b) {
        size_t s = b * mkdb::kBlockSize;
        uint16_t cnt = static_cast<uint16_t>(std::min<size_t>(mkdb::kBlockSize, n - s));
        size_t bytes = 0;
        if (enc == mkdb::Encoding::ForBp) {
            bytes = mkdb::encode_for_bp_block(data.data() + s, cnt, scratch.data(), metas[b], zones[b]);
        } else if (enc == mkdb::Encoding::DeltaForBp) {
            bytes = mkdb::encode_delta_for_bp_block(data.data() + s, cnt, scratch.data(), metas[b], zones[b]);
        } else if (enc == mkdb::Encoding::DodForBp) {
            bytes = mkdb::encode_dod_for_bp_block(data.data() + s, cnt, scratch.data(), metas[b], zones[b]);
        }
        size_t aligned = mkdb::align_up(off, 32);
        packed.resize(aligned, 0);
        metas[b].byte_offset = aligned;
        packed.insert(packed.end(), scratch.data(), scratch.data() + bytes);
        off = aligned + bytes;
    }

    uint64_t raw_bytes = n * sizeof(int64_t);
    uint64_t comp_bytes = packed.size() + metas.size() * sizeof(mkdb::BlockMeta) + zones.size() * sizeof(mkdb::ZoneMapEntry);

    alignas(32) int64_t out[mkdb::kBlockSize];
    volatile int64_t sink = 0;
    double sc_ms = time_median_ms(1, 5, [&]() {
        int64_t acc = 0;
        for (size_t b = 0; b < nb; ++b) {
            mkdb::decode_block_i64(enc, packed.data() + metas[b].byte_offset, metas[b], out, mkdb::Backend::Scalar);
            acc ^= out[0];
        }
        sink = acc;
    });
    double av_ms = time_median_ms(1, 5, [&]() {
        int64_t acc = 0;
        for (size_t b = 0; b < nb; ++b) {
            mkdb::decode_block_i64(enc, packed.data() + metas[b].byte_offset, metas[b], out, mkdb::Backend::Avx2);
            acc ^= out[0];
        }
        sink = acc;
    });
    (void)sink;

    CodecEntry e;
    e.dataset = label;
    e.encoding = mkdb::encoding_name(enc);
    e.raw_mb = raw_bytes / 1e6;
    e.comp_mb = comp_bytes / 1e6;
    e.ratio = static_cast<double>(raw_bytes) / static_cast<double>(comp_bytes);
    e.avg_bits = (static_cast<double>(comp_bytes) * 8.0) / static_cast<double>(n);
    e.scalar_decode_gbs = (raw_bytes / (sc_ms * 1e-3)) / 1e9;
    e.avx2_decode_gbs = (raw_bytes / (av_ms * 1e-3)) / 1e9;
    return e;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else out.push_back(c);
    }
    return out;
}

int main(int argc, char** argv) {
    std::string data_dir = "data";
    std::string out_json = "bench/cpp_results.json";
    int iters = 5;
    int warmup = 1;
    bool skip_rolling = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--skip-rolling") skip_rolling = true;
    }

    const auto& cpu = mkdb::detect_cpu_features();
    std::cout << "=== mkdb Bare-Metal Benchmark Suite ===\n";
    std::cout << "CPU: " << mkdb::format_cpu_features(cpu) << "\n";
    std::cout << "AVX-512 compiled in: " << (mkdb::avx512_k::compiled_in() ? "yes" : "no (AVX2+FMA host)") << "\n\n";

    // 1. STREAM-like read bandwidth ceiling (128 MB RAM buffer)
    const size_t bw_n = 16 * 1024 * 1024; // 16M doubles = 128 MB
    auto bw_buf = mkdb::make_aligned<double>(bw_n, 64);
    for (size_t i = 0; i < bw_n; ++i) bw_buf[i] = static_cast<double>(i & 1023) * 0.25;
    volatile double bw_sink = 0.0;
    double ram_avx2_ms = time_median_ms(5, 7, [&]() { bw_sink = mkdb::avx2_k::scan_sum_f64(bw_buf.get(), bw_n); });
    double ram_mt_ms   = time_median_ms(5, 7, [&]() { bw_sink = mkdb::mt_k::scan_stats_f64(bw_buf.get(), bw_n).sum; });
    double ram_1t_gbs  = (bw_n * 8.0 / (ram_avx2_ms * 1e-3)) / 1e9;
    double ram_mt_gbs  = (bw_n * 8.0 / (ram_mt_ms * 1e-3)) / 1e9;
    (void)bw_sink;
    bw_buf.reset();

    std::cout << std::fixed << std::setprecision(2)
              << "Peak DRAM read ceiling (128 MB sum): 1T AVX2 = " << ram_1t_gbs
              << " GB/s | MT AVX2 (" << mkdb::mt_k::default_threads() << "T) = " << ram_mt_gbs << " GB/s\n\n";

    // 2. Mount tables
    mkdb::Table trades = mkdb::Table::open((fs::path(data_dir) / "trades").string());
    bool has_quotes = mkdb::file_exists((fs::path(data_dir) / "quotes" / "table.meta").string());
    mkdb::Table quotes;
    if (has_quotes) quotes = mkdb::Table::open((fs::path(data_dir) / "quotes").string());

    std::cout << trades.describe() << "\n";
    if (has_quotes) std::cout << quotes.describe() << "\n";

    const uint64_t n = trades.row_count();
    const auto& ts_col = trades.column("ts");
    const auto& sym_col = trades.column("sym");
    const auto& price_col = trades.column("price");
    const auto& vol_col = trades.column("volume");
    const double* price = price_col.as_double();

    // 3. Codec benchmark on first 4M rows of real ts, volume, and cent-scaled price
    size_t sample_n = static_cast<size_t>(std::min<uint64_t>(4000000ULL, n));
    std::vector<int64_t> ts_sample(sample_n), vol_sample(sample_n), price_cents_sample(sample_n);
    mkdb::k_decode_i64_range(ts_col, 0, sample_n, ts_sample.data(), mkdb::Backend::Avx2);
    mkdb::k_decode_i64_range(vol_col, 0, sample_n, vol_sample.data(), mkdb::Backend::Avx2);
    for (size_t i = 0; i < sample_n; ++i) price_cents_sample[i] = static_cast<int64_t>(std::llround(price[i] * 100.0));

    std::vector<CodecEntry> codecs;
    codecs.push_back(bench_codec("timestamps_ns", mkdb::Encoding::ForBp, ts_sample));
    codecs.push_back(bench_codec("timestamps_ns", mkdb::Encoding::DeltaForBp, ts_sample));
    codecs.push_back(bench_codec("timestamps_ns", mkdb::Encoding::DodForBp, ts_sample));
    codecs.push_back(bench_codec("volumes_i64", mkdb::Encoding::ForBp, vol_sample));
    codecs.push_back(bench_codec("volumes_i64", mkdb::Encoding::DeltaForBp, vol_sample));
    codecs.push_back(bench_codec("price_cents_i64", mkdb::Encoding::DeltaForBp, price_cents_sample));
    codecs.push_back(bench_codec("price_cents_i64", mkdb::Encoding::ForBp, price_cents_sample));

    std::cout << "--- Codec Benchmark (" << sample_n << " rows, L1-resident block decode) ---\n";
    std::cout << std::left << std::setw(18) << "Column" << std::setw(14) << "Encoding"
              << std::setw(10) << "Bits/row" << std::setw(9) << "Ratio"
              << std::setw(14) << "Scalar GB/s" << "AVX2 GB/s\n";
    for (const auto& c : codecs) {
        std::cout << std::left << std::setw(18) << c.dataset << std::setw(14) << c.encoding
                  << std::fixed << std::setprecision(2)
                  << std::setw(10) << c.avg_bits << std::setw(9) << c.ratio
                  << std::setw(14) << c.scalar_decode_gbs << c.avx2_decode_gbs << "\n";
    }
    std::cout << "\n";

    ts_sample.clear(); ts_sample.shrink_to_fit();
    vol_sample.clear(); vol_sample.shrink_to_fit();
    price_cents_sample.clear(); price_cents_sample.shrink_to_fit();

    // Warm up OS mmap page cache sequentially (single fast pass)
    std::cout << "Warming mmap page cache for benchmark tables...\n" << std::flush;
    price_col.prefetch();
    sym_col.prefetch();
    vol_col.prefetch();
    ts_col.prefetch();
    volatile double warm = mkdb::mt_k::scan_stats_f64(price, n).sum;
    volatile uint64_t warm2 = mkdb::mt_k::filter_sym_u8_count(sym_col.as_u8(), n, 0);
    (void)warm; (void)warm2;

    std::vector<BenchEntry> results;
    auto record = [&](const std::string& qname, const std::string& backend,
                      uint64_t log_b, uint64_t phy_b, double ms, const std::string& chk) {
        double sec = ms * 1e-3;
        BenchEntry e{qname, backend, ms, sec > 0 ? 1.0 / sec : 0.0,
                     sec > 0 ? (log_b / sec) / 1e9 : 0.0,
                     sec > 0 ? (phy_b / sec) / 1e9 : 0.0,
                     log_b, phy_b, chk};
        results.push_back(e);
        std::cout << std::left << std::setw(24) << qname << std::setw(10) << backend
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(9) << ms << " ms"
                  << std::setw(8) << e.qps << " q/s"
                  << std::setw(8) << e.logical_gbs << " GB/s(L)"
                  << std::setw(8) << e.physical_gbs << " GB/s(P)  " << chk << "\n" << std::flush;
    };

    const double price_thr = 0.5 * (price_col.header().global_min.f64 + price_col.header().global_max.f64);
    const uint8_t target_sym = 0; // AAPL (highest volume Zipf ticker!)
    const int64_t t_min = ts_col.header().global_min.i64;
    const int64_t t_max = ts_col.header().global_max.i64;
    const int64_t t_lo = t_min + (t_max - t_min) / 4;
    const int64_t t_hi = t_lo + (t_max - t_min) / 2;

    const uint64_t b_price = n * 8;
    const uint64_t b_sym_log = n * 8;
    const uint64_t b_sym_phy = n * sym_col.code_width();
    const uint64_t b_ts_log = n * 8;
    const uint64_t b_ts_phy = ts_col.compressed_bytes();
    const uint64_t b_vol_log = n * 8;
    const uint64_t b_vol_phy = vol_col.compressed_bytes();

    std::cout << "\n--- Query Benchmarks (" << n << " trade rows"
              << (has_quotes ? (", " + std::to_string(quotes.row_count()) + " quote rows") : "") << ") ---\n";

    // Q1: Price stats (sum, min, max, mean)
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::AutoVec, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        mkdb::AggResult r;
        double ms = time_median_ms(warmup, iters, [&]() { r = mkdb::k_scan_stats_f64(price, n, bk); });
        std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "mean=" << r.mean();
        record("q1_price_stats", mkdb::backend_name(bk), b_price, b_price, ms, chk.str());
    }

    // Q2: Price predicate filter count
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::AutoVec, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        uint64_t c = 0;
        double ms = time_median_ms(warmup, iters, [&]() { c = mkdb::k_filter_count_f64(price, n, mkdb::CmpOp::Gt, price_thr, bk); });
        record("q2_filter_price_gt", mkdb::backend_name(bk), b_price, b_price, ms, "cnt=" + std::to_string(c));
    }

    // Q3: Dictionary symbol filter count (uint8 -> 32 symbols/AVX2 op!)
    if (sym_col.code_width() == 1) {
        for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::AutoVec, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
            uint64_t c = 0;
            double ms = time_median_ms(warmup, iters, [&]() { c = mkdb::k_filter_sym_u8_count(sym_col.as_u8(), n, target_sym, bk); });
            record("q3_filter_sym_dict", mkdb::backend_name(bk), b_sym_log, b_sym_phy, ms, "cnt=" + std::to_string(c));
        }
    }

    // Q4: Timestamp DELTA_FOR_BP full decode + min/max/sum
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        mkdb::IntAggResult r;
        double ms = time_median_ms(warmup, iters, [&]() { r = mkdb::k_scan_stats_i64_col(ts_col, 0, n, bk); });
        record("q4_ts_delta_scan", mkdb::backend_name(bk), b_ts_log, b_ts_phy, ms, "cnt=" + std::to_string(r.count));
    }

    // Q5: Timestamp BETWEEN filter count (zone-map block skip + SIMD compare)
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        uint64_t c = 0;
        double ms = time_median_ms(warmup, iters, [&]() { c = mkdb::k_filter_i64_col_count(ts_col, mkdb::CmpOp::Ge, t_lo, t_hi, true, bk); });
        record("q5_ts_between_zm", mkdb::backend_name(bk), b_ts_log, b_ts_phy, ms, "cnt=" + std::to_string(c));
    }

    // Q6: Global VWAP (price RAW double + volume FOR_BP)
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::AutoVec, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        mkdb::VwapResult r;
        double ms = time_median_ms(warmup, iters, [&]() { r = mkdb::k_vwap_col_f64_i64(price, vol_col, 0, n, bk); });
        std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "vwap=" << r.vwap();
        record("q6_global_vwap", mkdb::backend_name(bk), b_price + b_vol_log, b_price + b_vol_phy, ms, chk.str());
    }

    // Q7: Filtered VWAP (sym = 'AAPL', zero-mask fused scan + lazy block decode!)
    if (sym_col.code_width() == 1) {
        for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
            mkdb::VwapResult r;
            double ms = time_median_ms(warmup, std::min(iters, 3), [&]() {
                r = mkdb::k_filtered_vwap_sym_u8(price, sym_col.as_u8(), vol_col, 0, n, target_sym, bk);
            });
            std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "vwap=" << r.vwap() << " cnt=" << r.count;
            record("q7_filtered_vwap_sym", mkdb::backend_name(bk), b_price + b_vol_log + b_sym_log, b_price + b_vol_phy + b_sym_phy, ms, chk.str());
        }
    }

    // Q8: Rolling VWAP (window=100)
    if (!skip_rolling) {
        for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
            mkdb::RollingDigest rd;
            double ms = time_median_ms(1, std::min(iters, 3), [&]() {
                rd = mkdb::k_rolling_vwap_col(price, vol_col, 0, n, 100, nullptr, bk);
            });
            std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "last=" << rd.last;
            record("q8_rolling_vwap_100", mkdb::backend_name(bk), b_price + b_vol_log, b_price + b_vol_phy, ms, chk.str());
        }
    }

    // Q9: EMA (alpha = 0.05) - affine prefix-scan AVX2 vs scalar/autovec/MT-AVX2
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::AutoVec, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        mkdb::EmaDigest ed;
        double ms = time_median_ms(warmup, iters, [&]() { ed = mkdb::k_ema_f64(price, n, 0.05, nullptr, bk); });
        std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "last=" << ed.last;
        record("q9_ema_005", mkdb::backend_name(bk), b_price, b_price, ms, chk.str());
    }

    // Q10: OHLCV 1s bars across 100M ticks (fused single-pass per bar + parallel bar-aligned MT!)
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        size_t nbars = 0;
        double ms = time_median_ms(warmup, std::min(iters, 3), [&]() {
            auto bars = mkdb::k_ohlcv_bars(trades, 1000000000LL, false, -1, 0, n, bk);
            nbars = bars.size();
        });
        record("q10_ohlcv_1s", mkdb::backend_name(bk), b_ts_log + b_price + b_vol_log, b_ts_phy + b_price + b_vol_phy, ms, "bars=" + std::to_string(nbars));
    }

    // Q11: Asof join (trades x quotes) - parallel time-partitioned O(N+M) dense-array merge!
    if (has_quotes) {
        uint64_t qn = quotes.row_count();
        uint64_t aj_log = b_ts_log + b_sym_log + b_price + qn * (8 + 8 + 8 + 8);
        uint64_t aj_phy = b_ts_phy + b_sym_phy + b_price +
                          quotes.column("ts").compressed_bytes() + quotes.column("sym").compressed_bytes() +
                          quotes.column("bid").compressed_bytes() + quotes.column("ask").compressed_bytes();
        for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
            mkdb::AjSummary aj;
            double ms = time_median_ms(warmup, std::min(iters, 3), [&]() {
                aj = mkdb::k_asof_join(trades, quotes, -1, 0, nullptr, bk);
            });
            std::ostringstream chk; chk << std::fixed << std::setprecision(5) << "matched=" << aj.matched << " spr=" << aj.avg_spread();
            record("q11_asof_join", mkdb::backend_name(bk), aj_log, aj_phy, ms, chk.str());
        }
    }

    // Q12: Fused single-pass multi-aggregate (count, min, max, avg, stddev, vwap)
    for (mkdb::Backend bk : {mkdb::Backend::Scalar, mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        mkdb::FullAggResult fa;
        double ms = time_median_ms(warmup, std::min(iters, 3), [&]() {
            fa = mkdb::k_full_agg_col(price, &vol_col, 0, n, bk);
        });
        std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "std=" << fa.stddev(0) << " vwap=" << fa.vwap();
        record("q12_fused_multi_agg", mkdb::backend_name(bk), b_price + b_vol_log, b_price + b_vol_phy, ms, chk.str());
    }

    // Q13: TWAP (time-weighted average price)
    for (mkdb::Backend bk : {mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
        mkdb::TwapResult tw;
        double ms = time_median_ms(warmup, std::min(iters, 3), [&]() {
            tw = mkdb::k_twap(trades, 0, n, bk);
        });
        std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "twap=" << tw.twap();
        record("q13_twap", mkdb::backend_name(bk), b_price + b_ts_log, b_price + b_ts_phy, ms, chk.str());
    }

    // Q14: Parted (`p#`) single-ticker AAPL VWAP vs time-sorted q7!
    std::string parted_dir = (fs::path(data_dir) / "trades_parted").string();
    if (mkdb::file_exists((fs::path(parted_dir) / "table.meta").string())) {
        mkdb::Table parted = mkdb::Table::open(parted_dir);
        const auto& psym = parted.column("sym");
        mkdb::PartedEntry pe = psym.parted().range(target_sym);
        size_t p_len = static_cast<size_t>(pe.end_row - pe.start_row);
        const double* p_price = parted.column("price").as_double();
        const auto& p_vol = parted.column("volume");
        uint64_t p_phy = p_len * 8 + (p_len * p_vol.compressed_bytes()) / n;
        mkdb::VwapResult r;
        double ms = time_median_ms(warmup, iters, [&]() {
            r = mkdb::k_vwap_col_f64_i64(p_price, p_vol, static_cast<size_t>(pe.start_row), p_len, mkdb::Backend::MtAvx2);
        });
        std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "vwap=" << r.vwap() << " cnt=" << r.count << " (p# slice)";
        record("q14_parted_aapl_vwap", "mt_avx2", b_price + b_vol_log + b_sym_log, p_phy, ms, chk.str());
    }

    // Q15: Decimal64 (price_cents FOR_BP) compression + VWAP!
    std::string dec_dir = (fs::path(data_dir) / "trades_dec").string();
    if (mkdb::file_exists((fs::path(dec_dir) / "table.meta").string())) {
        mkdb::Table tdec = mkdb::Table::open(dec_dir);
        const auto& dp = tdec.column("price");
        const auto& dv = tdec.column("volume");
        std::cout << "\n" << tdec.describe() << "\n";
        for (mkdb::Backend bk : {mkdb::Backend::Avx2, mkdb::Backend::MtAvx2}) {
            mkdb::VwapResult r;
            double ms = time_median_ms(warmup, std::min(iters, 3), [&]() {
                r = (bk == mkdb::Backend::MtAvx2)
                  ? mkdb::mt_k::vwap_scaled_cols(dp, dv, dp.scale(), 0, n)
                  : mkdb::avx2_k::vwap_scaled_cols(dp, dv, dp.scale(), 0, n);
            });
            std::ostringstream chk; chk << std::fixed << std::setprecision(4) << "vwap=" << r.vwap() << " (dec64)";
            record("q15_dec64_vwap", mkdb::backend_name(bk), b_price + b_vol_log, dp.compressed_bytes() + dv.compressed_bytes(), ms, chk.str());
        }
    }

    // Write JSON report
    mkdb::ensure_directory(fs::path(out_json).parent_path().string());
    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"cpu\": \"" << json_escape(cpu.brand) << "\",\n";
    jf << "  \"logical_cores\": " << cpu.logical_cores << ",\n";
    jf << "  \"avx512_compiled\": " << (mkdb::avx512_k::compiled_in() ? "true" : "false") << ",\n";
    jf << "  \"trade_rows\": " << n << ",\n";
    jf << "  \"quote_rows\": " << (has_quotes ? quotes.row_count() : 0) << ",\n";
    jf << "  \"ram_peak_1t_gbs\": " << ram_1t_gbs << ",\n";
    jf << "  \"ram_peak_mt_gbs\": " << ram_mt_gbs << ",\n";
    jf << "  \"codecs\": [\n";
    for (size_t i = 0; i < codecs.size(); ++i) {
        const auto& c = codecs[i];
        jf << "    {\"dataset\":\"" << c.dataset << "\",\"encoding\":\"" << c.encoding
           << "\",\"raw_mb\":" << c.raw_mb << ",\"comp_mb\":" << c.comp_mb
           << ",\"ratio\":" << c.ratio << ",\"avg_bits\":" << c.avg_bits
           << ",\"scalar_gbs\":" << c.scalar_decode_gbs << ",\"avx2_gbs\":" << c.avx2_decode_gbs << "}"
           << (i + 1 < codecs.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"query\":\"" << r.query << "\",\"backend\":\"" << r.backend
           << "\",\"median_ms\":" << r.median_ms << ",\"qps\":" << r.qps
           << ",\"logical_gbs\":" << r.logical_gbs << ",\"physical_gbs\":" << r.physical_gbs
           << ",\"logical_bytes\":" << r.logical_bytes << ",\"physical_bytes\":" << r.physical_bytes
           << ",\"check\":\"" << json_escape(r.check) << "\"}"
           << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "\nSaved C++ benchmark results to " << out_json << "\n";
    return 0;
}
