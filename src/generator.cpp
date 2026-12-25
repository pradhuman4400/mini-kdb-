#include "mkdb/generator.hpp"
#include "mkdb/table.hpp"
#include "mkdb/column.hpp"
#include "mkdb/platform.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <vector>

namespace mkdb {

namespace {

// Fast deterministic xoshiro256** PRNG
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        uint64_t result = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return result;
    }
    inline double next_f64() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline uint32_t next_range(uint32_t bound) {
        return static_cast<uint32_t>((static_cast<unsigned __int128>(next_u64()) * bound) >> 64);
    }
};

const char* kSeedTickers[] = {
    "AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","BRKB","AVGO","JPM",
    "V","LLY","UNH","XOM","MA","COST","HD","PG","JNJ","WMT",
    "NFLX","ABBV","BAC","KO","MRK","ORCL","CRM","CVX","AMD","PEP",
    "TMO","ADBE","ACN","LIN","MCD","CSCO","ABT","WFC","INTC","QCOM",
    "IBM","TXN","DIS","PM","GE","CAT","AMAT","ISRG","INTU","VZ",
    "AMGN","NOW","PFE","GS","BKNG","SPGI","UBER","RTX","T","MS",
    "LOW","BLK","HON","AXP","SYK","UNP","SCHW","NEE","C","LMT",
    "DE","VRTX","ETN","GILD","BA","TJX","BSX","BMY","MMC","MDT",
    "PANW","CB","FI","ADI","SBUX","KLAC","MU","PLTR","COIN","SNOW",
    "CRWD","ARM","SMCI","SPY","QQQ","IWM","GLD","TLT","XLF","XLE"
};

SymbolDictionary make_sym_dict(uint32_t num_syms) {
    SymbolDictionary dict;
    uint32_t kSeedCount = static_cast<uint32_t>(sizeof(kSeedTickers) / sizeof(kSeedTickers[0]));
    for (uint32_t i = 0; i < num_syms; ++i) {
        if (i < kSeedCount) dict.intern(kSeedTickers[i]);
        else {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "SYM%04u", i);
            dict.intern(buf);
        }
    }
    return dict;
}

// Zipf CDF for realistic skew across tickers (AAPL/MSFT/NVDA heaviest)
std::vector<double> make_zipf_cdf(uint32_t n) {
    std::vector<double> cdf(n);
    double total = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        total += 1.0 / std::pow(static_cast<double>(i + 2), 0.75);
        cdf[i] = total;
    }
    for (uint32_t i = 0; i < n; ++i) cdf[i] /= total;
    return cdf;
}

inline uint32_t sample_sym(const std::vector<double>& cdf, double u) {
    return static_cast<uint32_t>(
        std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
}

void write_table_trades(const std::string& dir, const GenConfig& cfg,
                        const SymbolDictionary& dict,
                        const std::vector<double>& init_price,
                        const std::vector<double>& cdf,
                        bool verbose) {
    namespace fs = std::filesystem;
    ensure_directory(dir);

    const uint64_t n = cfg.trade_rows;
    const uint8_t cw = (cfg.num_syms <= 256) ? 1 : ((cfg.num_syms <= 65536) ? 2 : 4);
    const Encoding ts_enc = cfg.uncompressed ? Encoding::Raw : cfg.ts_encoding;
    const Encoding vol_enc = cfg.uncompressed ? Encoding::Raw : cfg.vol_encoding;

    RawColumnWriter sym_w((fs::path(dir) / "sym.col").string(), DType::Symbol, n, 0, cw);
    RawColumnWriter price_w((fs::path(dir) / "price.col").string(), DType::Double, n, 0, 0);
    RawColumnWriter side_w((fs::path(dir) / "side.col").string(), DType::Uint8, n, 0, 0);

    std::unique_ptr<RawColumnWriter> ts_raw_w, vol_raw_w;
    std::unique_ptr<EncodedColumnWriter> ts_enc_w, vol_enc_w;
    if (ts_enc == Encoding::Raw) {
        ts_raw_w = std::make_unique<RawColumnWriter>((fs::path(dir) / "ts.col").string(), DType::TimestampNs, n, kColFlagSorted);
    } else {
        ts_enc_w = std::make_unique<EncodedColumnWriter>((fs::path(dir) / "ts.col").string(), DType::TimestampNs, ts_enc, n, kColFlagSorted);
    }
    if (vol_enc == Encoding::Raw) {
        vol_raw_w = std::make_unique<RawColumnWriter>((fs::path(dir) / "volume.col").string(), DType::Int64, n, 0);
    } else {
        vol_enc_w = std::make_unique<EncodedColumnWriter>((fs::path(dir) / "volume.col").string(), DType::Int64, vol_enc, n, 0);
    }

    dict.save((fs::path(dir) / "sym.dict").string());

    // 2026-12-25 09:30:00 UTC-ish base (6.5 hour US equities session = 23,400 seconds)
    const int64_t base_ts = 1798191000000000000LL;
    const double session_ns = 23400.0 * 1e9;
    const double avg_dt = std::max(1.0, session_ns / static_cast<double>(std::max<uint64_t>(1, n)));
    const uint32_t max_dt = std::max<uint32_t>(2, static_cast<uint32_t>(avg_dt * 2.0));

    Rng rng(cfg.seed);
    std::vector<double> cur_price = init_price;

    const size_t chunk = 262144;
    std::vector<int64_t> ts_buf(chunk);
    std::vector<uint8_t> sym8(cw == 1 ? chunk : 0);
    std::vector<uint16_t> sym16(cw == 2 ? chunk : 0);
    std::vector<uint32_t> sym32(cw == 4 ? chunk : 0);
    std::vector<double> price_buf(chunk);
    std::vector<int64_t> vol_buf(chunk);
    std::vector<uint8_t> side_buf(chunk);

    int64_t ts = base_ts;
    uint64_t t0 = now_ns();
    uint64_t done = 0;
    while (done < n) {
        size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - done));
        for (size_t i = 0; i < m; ++i) {
            ts += 1 + static_cast<int64_t>(rng.next_range(max_dt));
            uint32_t s = sample_sym(cdf, rng.next_f64());
            if (s >= cfg.num_syms) s = cfg.num_syms - 1;
            // Small bounded tick random walk around base price (kept positive)
            double step = (static_cast<double>(rng.next_range(201)) - 100.0) * 0.0005;
            double p = cur_price[s] + step;
            double p0 = init_price[s];
            if (p < p0 * 0.85 || p > p0 * 1.15) p = p0 + (p - p0) * 0.5;
            // Round to 0.01 cent grid for realistic prints
            p = std::round(p * 100.0) * 0.01;
            cur_price[s] = p;

            // Realistic share sizes: mix of odd lots, round lots (100s), and block trades
            uint64_t r = rng.next_u64();
            int64_t vol;
            uint32_t bucket = static_cast<uint32_t>(r & 15);
            if (bucket < 8)      vol = static_cast<int64_t>(1 + ((r >> 4) % 99));
            else if (bucket < 14) vol = static_cast<int64_t>(100 * (1 + ((r >> 4) % 25)));
            else                  vol = static_cast<int64_t>(100 * (25 + ((r >> 4) % 400)));

            ts_buf[i] = ts;
            if (cw == 1) sym8[i] = static_cast<uint8_t>(s);
            else if (cw == 2) sym16[i] = static_cast<uint16_t>(s);
            else sym32[i] = s;
            price_buf[i] = p;
            vol_buf[i] = vol;
            side_buf[i] = static_cast<uint8_t>((r >> 24) & 1);
        }

        if (ts_raw_w) ts_raw_w->write_rows(ts_buf.data(), m);
        else          ts_enc_w->write_rows(ts_buf.data(), m);
        if (cw == 1) sym_w.write_rows(sym8.data(), m);
        else if (cw == 2) sym_w.write_rows(sym16.data(), m);
        else sym_w.write_rows(sym32.data(), m);
        price_w.write_rows(price_buf.data(), m);
        if (vol_raw_w) vol_raw_w->write_rows(vol_buf.data(), m);
        else           vol_enc_w->write_rows(vol_buf.data(), m);
        side_w.write_rows(side_buf.data(), m);

        done += m;
        if (verbose && n >= 10000000 && (done % 25000000 == 0 || done == n)) {
            double sec = ns_to_s(now_ns() - t0);
            std::cout << "  trades: " << (done / 1000000) << "M / " << (n / 1000000)
                      << "M (" << std::fixed << std::setprecision(1) << sec << "s)\n" << std::flush;
        }
    }

    if (ts_raw_w) ts_raw_w->finalize(); else ts_enc_w->finalize();
    sym_w.finalize();
    price_w.finalize();
    if (vol_raw_w) vol_raw_w->finalize(); else vol_enc_w->finalize();
    side_w.finalize();

    std::vector<TableColDesc> cols(5);
    auto set_desc = [](TableColDesc& d, const char* nm, DType dt, Encoding enc, uint8_t cwidth, uint8_t fl) {
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, nm, sizeof(d.name) - 1);
        d.dtype = static_cast<uint8_t>(dt);
        d.encoding = static_cast<uint8_t>(enc);
        d.code_width = cwidth;
        d.flags = fl;
    };
    set_desc(cols[0], "ts",     DType::TimestampNs, ts_enc,         0,  kColFlagSorted);
    set_desc(cols[1], "sym",    DType::Symbol,      Encoding::Dict, cw, 0);
    set_desc(cols[2], "price",  DType::Double,      Encoding::Raw,  0,  0);
    set_desc(cols[3], "volume", DType::Int64,       vol_enc,        0,  0);
    set_desc(cols[4], "side",   DType::Uint8,       Encoding::Raw,  0,  0);
    Table::write_manifest(dir, n, 0, cols);
}

void write_table_quotes(const std::string& dir, const GenConfig& cfg,
                        const SymbolDictionary& dict,
                        const std::vector<double>& init_price,
                        const std::vector<double>& cdf,
                        bool verbose) {
    namespace fs = std::filesystem;
    ensure_directory(dir);

    const uint64_t n = cfg.quote_rows;
    const uint8_t cw = (cfg.num_syms <= 256) ? 1 : ((cfg.num_syms <= 65536) ? 2 : 4);
    const Encoding ts_enc = cfg.uncompressed ? Encoding::Raw : cfg.ts_encoding;
    const Encoding sz_enc = cfg.uncompressed ? Encoding::Raw : cfg.vol_encoding;

    RawColumnWriter sym_w((fs::path(dir) / "sym.col").string(), DType::Symbol, n, 0, cw);
    RawColumnWriter bid_w((fs::path(dir) / "bid.col").string(), DType::Double, n, 0, 0);
    RawColumnWriter ask_w((fs::path(dir) / "ask.col").string(), DType::Double, n, 0, 0);

    std::unique_ptr<RawColumnWriter> ts_raw_w, bsz_raw_w, asz_raw_w;
    std::unique_ptr<EncodedColumnWriter> ts_enc_w, bsz_enc_w, asz_enc_w;
    if (ts_enc == Encoding::Raw) {
        ts_raw_w = std::make_unique<RawColumnWriter>((fs::path(dir) / "ts.col").string(), DType::TimestampNs, n, kColFlagSorted);
    } else {
        ts_enc_w = std::make_unique<EncodedColumnWriter>((fs::path(dir) / "ts.col").string(), DType::TimestampNs, ts_enc, n, kColFlagSorted);
    }
    if (sz_enc == Encoding::Raw) {
        bsz_raw_w = std::make_unique<RawColumnWriter>((fs::path(dir) / "bid_sz.col").string(), DType::Int64, n, 0);
        asz_raw_w = std::make_unique<RawColumnWriter>((fs::path(dir) / "ask_sz.col").string(), DType::Int64, n, 0);
    } else {
        bsz_enc_w = std::make_unique<EncodedColumnWriter>((fs::path(dir) / "bid_sz.col").string(), DType::Int64, sz_enc, n, 0);
        asz_enc_w = std::make_unique<EncodedColumnWriter>((fs::path(dir) / "ask_sz.col").string(), DType::Int64, sz_enc, n, 0);
    }
    dict.save((fs::path(dir) / "sym.dict").string());

    // Start quotes slightly before trades so almost all trades match an active quote
    const int64_t base_ts = 1798191000000000000LL - 1000000000LL;
    const double session_ns = 23400.0 * 1e9;
    const double avg_dt = std::max(1.0, session_ns / static_cast<double>(std::max<uint64_t>(1, n)));
    const uint32_t max_dt = std::max<uint32_t>(2, static_cast<uint32_t>(avg_dt * 2.0));

    Rng rng(cfg.seed ^ 0xA5A5A5A5ULL);
    std::vector<double> cur_mid = init_price;

    const size_t chunk = 262144;
    std::vector<int64_t> ts_buf(chunk);
    std::vector<uint8_t> sym8(cw == 1 ? chunk : 0);
    std::vector<uint16_t> sym16(cw == 2 ? chunk : 0);
    std::vector<uint32_t> sym32(cw == 4 ? chunk : 0);
    std::vector<double> bid_buf(chunk), ask_buf(chunk);
    std::vector<int64_t> bsz_buf(chunk), asz_buf(chunk);

    int64_t ts = base_ts;
    uint64_t t0 = now_ns();
    uint64_t done = 0;
    while (done < n) {
        size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - done));
        for (size_t i = 0; i < m; ++i) {
            ts += 1 + static_cast<int64_t>(rng.next_range(max_dt));
            uint32_t s = sample_sym(cdf, rng.next_f64());
            if (s >= cfg.num_syms) s = cfg.num_syms - 1;
            double step = (static_cast<double>(rng.next_range(201)) - 100.0) * 0.0005;
            double mid = cur_mid[s] + step;
            double p0 = init_price[s];
            if (mid < p0 * 0.85 || mid > p0 * 1.15) mid = p0 + (mid - p0) * 0.5;
            cur_mid[s] = mid;
            double half_spread = 0.01 * (1 + rng.next_range(5));
            double bid = std::round((mid - half_spread) * 100.0) * 0.01;
            double ask = std::round((mid + half_spread) * 100.0) * 0.01;
            if (ask <= bid) ask = bid + 0.01;

            ts_buf[i] = ts;
            if (cw == 1) sym8[i] = static_cast<uint8_t>(s);
            else if (cw == 2) sym16[i] = static_cast<uint16_t>(s);
            else sym32[i] = s;
            bid_buf[i] = bid;
            ask_buf[i] = ask;
            bsz_buf[i] = 100 * (1 + static_cast<int64_t>(rng.next_range(50)));
            asz_buf[i] = 100 * (1 + static_cast<int64_t>(rng.next_range(50)));
        }

        if (ts_raw_w) ts_raw_w->write_rows(ts_buf.data(), m);
        else          ts_enc_w->write_rows(ts_buf.data(), m);
        if (cw == 1) sym_w.write_rows(sym8.data(), m);
        else if (cw == 2) sym_w.write_rows(sym16.data(), m);
        else sym_w.write_rows(sym32.data(), m);
        bid_w.write_rows(bid_buf.data(), m);
        ask_w.write_rows(ask_buf.data(), m);
        if (bsz_raw_w) { bsz_raw_w->write_rows(bsz_buf.data(), m); asz_raw_w->write_rows(asz_buf.data(), m); }
        else           { bsz_enc_w->write_rows(bsz_buf.data(), m); asz_enc_w->write_rows(asz_buf.data(), m); }

        done += m;
        if (verbose && n >= 10000000 && (done % 10000000 == 0 || done == n)) {
            double sec = ns_to_s(now_ns() - t0);
            std::cout << "  quotes: " << (done / 1000000) << "M / " << (n / 1000000)
                      << "M (" << std::fixed << std::setprecision(1) << sec << "s)\n" << std::flush;
        }
    }

    if (ts_raw_w) ts_raw_w->finalize(); else ts_enc_w->finalize();
    sym_w.finalize();
    bid_w.finalize();
    ask_w.finalize();
    if (bsz_raw_w) { bsz_raw_w->finalize(); asz_raw_w->finalize(); }
    else           { bsz_enc_w->finalize(); asz_enc_w->finalize(); }

    std::vector<TableColDesc> cols(6);
    auto set_desc = [](TableColDesc& d, const char* nm, DType dt, Encoding enc, uint8_t cwidth, uint8_t fl) {
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, nm, sizeof(d.name) - 1);
        d.dtype = static_cast<uint8_t>(dt);
        d.encoding = static_cast<uint8_t>(enc);
        d.code_width = cwidth;
        d.flags = fl;
    };
    set_desc(cols[0], "ts",     DType::TimestampNs, ts_enc,         0,  kColFlagSorted);
    set_desc(cols[1], "sym",    DType::Symbol,      Encoding::Dict, cw, 0);
    set_desc(cols[2], "bid",    DType::Double,      Encoding::Raw,  0,  0);
    set_desc(cols[3], "ask",    DType::Double,      Encoding::Raw,  0,  0);
    set_desc(cols[4], "bid_sz", DType::Int64,       sz_enc,         0,  0);
    set_desc(cols[5], "ask_sz", DType::Int64,       sz_enc,         0,  0);
    Table::write_manifest(dir, n, 0, cols);
}

} // namespace

void generate_market_data(const GenConfig& cfg, bool verbose) {
    namespace fs = std::filesystem;
    ensure_directory(cfg.data_dir);
    SymbolDictionary dict = make_sym_dict(cfg.num_syms);
    std::vector<double> cdf = make_zipf_cdf(cfg.num_syms);

    Rng prng(cfg.seed ^ 0x12345678ULL);
    std::vector<double> init_price(cfg.num_syms);
    for (uint32_t i = 0; i < cfg.num_syms; ++i) {
        init_price[i] = 40.0 + std::round(prng.next_f64() * 860.0 * 100.0) * 0.01;
    }

    std::string trades_dir = (fs::path(cfg.data_dir) / "trades").string();
    std::string quotes_dir = (fs::path(cfg.data_dir) / "quotes").string();

    if (verbose) {
        std::cout << "Generating " << cfg.trade_rows << " trades + " << cfg.quote_rows
                  << " quotes (" << cfg.num_syms << " symbols, ts="
                  << (cfg.uncompressed ? "RAW" : encoding_name(cfg.ts_encoding))
                  << ", vol=" << (cfg.uncompressed ? "RAW" : encoding_name(cfg.vol_encoding))
                  << ")...\n" << std::flush;
    }
    write_table_trades(trades_dir, cfg, dict, init_price, cdf, verbose);
    if (cfg.quote_rows > 0) {
        write_table_quotes(quotes_dir, cfg, dict, init_price, cdf, verbose);
    }
    if (cfg.build_parted) {
        std::string parted_dir = (fs::path(cfg.data_dir) / "trades_parted").string();
        if (verbose) std::cout << "Building parted table (`p#` by sym) at " << parted_dir << "...\n";
        build_parted_table(trades_dir, parted_dir);
    }
    if (cfg.scaled_price) {
        // Write Decimal64 (price_cents FOR_BP, scale=0.01) copy of trades for compression/VWAP comparison
        std::string dec_dir = (fs::path(cfg.data_dir) / "trades_dec").string();
        ensure_directory(dec_dir);
        if (verbose) std::cout << "Building Decimal64 (FOR_BP cents) table at " << dec_dir << "...\n" << std::flush;
        Table src = Table::open(trades_dir);
        uint64_t n = src.row_count();
        for (const char* cp : {"ts.col", "sym.col", "sym.dict", "volume.col", "side.col"}) {
            fs::copy_file(fs::path(trades_dir) / cp, fs::path(dec_dir) / cp, fs::copy_options::overwrite_existing);
        }
        EncodedColumnWriter pw((fs::path(dec_dir) / "price.col").string(), DType::Int64, Encoding::ForBp, n, kColFlagScaled, 0.01);
        const double* src_p = src.column("price").as_double();
        const size_t chunk = 262144;
        std::vector<int64_t> buf(chunk);
        for (uint64_t i = 0; i < n; i += chunk) {
            size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - i));
            for (size_t j = 0; j < m; ++j) buf[j] = static_cast<int64_t>(std::llround(src_p[i + j] * 100.0));
            pw.write_rows(buf.data(), m);
        }
        pw.finalize();

        const auto& sym_c = src.column("sym");
        std::vector<TableColDesc> cols(5);
        auto set_desc = [](TableColDesc& d, const char* nm, DType dt, Encoding enc, uint8_t cwidth, uint8_t fl) {
            std::memset(&d, 0, sizeof(d));
            std::strncpy(d.name, nm, sizeof(d.name) - 1);
            d.dtype = static_cast<uint8_t>(dt);
            d.encoding = static_cast<uint8_t>(enc);
            d.code_width = cwidth;
            d.flags = fl;
        };
        set_desc(cols[0], "ts",     DType::TimestampNs, src.column("ts").encoding(),     0,  kColFlagSorted);
        set_desc(cols[1], "sym",    DType::Symbol,      Encoding::Dict, sym_c.code_width(), 0);
        set_desc(cols[2], "price",  DType::Int64,       Encoding::ForBp,                 0,  kColFlagScaled);
        set_desc(cols[3], "volume", DType::Int64,       src.column("volume").encoding(), 0,  0);
        set_desc(cols[4], "side",   DType::Uint8,       Encoding::Raw,                   0,  0);
        Table::write_manifest(dec_dir, n, 0, cols);
    }
}

} // namespace mkdb
