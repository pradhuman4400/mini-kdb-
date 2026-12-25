#include "mkdb/cpu_features.hpp"
#include "mkdb/generator.hpp"
#include "mkdb/query.hpp"
#include "mkdb/platform.hpp"
#include "mkdb/hdb.hpp"
#include "mkdb/wal.hpp"
#include "mkdb/lockfree_ingest.hpp"
#include "mkdb/feed_bridge.hpp"
#include "mkdb/server.hpp"
#include <filesystem>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void print_usage() {
    std::cout
        << "mkdb - Mini-kdb+ Columnar Time-Series Engine (SIMD AVX2 / mmap)\n\n"
        << "Usage:\n"
        << "  mkdb --generate [--data DIR] [--rows N] [--quotes M] [--syms S] [--parted]\n"
        << "  mkdb --info     [--data DIR]\n"
        << "  mkdb --exec SQL [--data DIR] [--backend scalar|autovec|avx2|avx512|mt]\n"
        << "  mkdb --serve    [--data DIR] [--host 127.0.0.1] [--port 5000] [--max-clients 16]\n"
        << "  mkdb --replay-pcap FILE --wal WAL [--hdb DIR --date YYYY.MM.DD] [--wire itch50|simple]\n"
        << "  mkdb --hdb DIR  [--from YYYY.MM.DD] [--to YYYY.MM.DD] [--sym SYM]\n"
        << "  mkdb            [--data DIR] [--backend avx2]   (interactive REPL)\n\n"
        << "REPL commands:\n"
        << "  \\schema, \\info, \\cpu, \\mode <backend>, \\explain <sql>, \\help, \\quit\n"
        << "Example queries:\n"
        << "  SELECT count(), min(price), max(price), avg(price), vwap() FROM trades\n"
        << "  SELECT vwap() FROM trades WHERE sym = 'AAPL'\n"
        << "  SELECT ohlcv(1m) FROM trades WHERE sym = 'AAPL' LIMIT 10\n"
        << "  SELECT rolling_vwap(100) FROM trades WHERE sym = 'AAPL'\n"
        << "  SELECT ema(0.05) FROM trades WHERE sym = 'AAPL'\n"
        << "  SELECT count(), avg_spread(), avg_eff_half() FROM aj(trades, quotes)\n";
}

static void mount_all(mkdb::Database& db, const std::string& data_dir) {
    for (const char* name : {"trades", "quotes", "trades_parted", "trades_dec"}) {
        std::string p = (fs::path(data_dir) / name).string();
        if (mkdb::file_exists((fs::path(p) / "table.meta").string())) {
            db.mount(name, p);
        }
    }
}

int main(int argc, char** argv) {
    std::string data_dir = "data";
    std::string hdb_dir;
    std::string date_from, date_to, sym_opt;
    std::string exec_sql;
    bool do_gen = false;
    bool do_info = false;
    bool do_serve = false;
    uint16_t serve_port = 5000;
    size_t max_clients = 16;
    std::string serve_host = "127.0.0.1";
    std::string replay_pcap_path;
    std::string wal_path = "feed.wal";
    std::string flush_date = "2026.12.25";
    std::string wire_mode_str = "itch50";
    bool build_parted = false;
    bool scaled_price = false;
    bool build_extras = false;
    uint64_t rows = 100000000ULL;
    uint64_t quotes = 20000000ULL;
    uint32_t syms = 100;
    mkdb::Backend backend = mkdb::Backend::Avx2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--generate") do_gen = true;
        else if (a == "--info") do_info = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port" && i + 1 < argc) serve_port = static_cast<uint16_t>(std::stoul(argv[++i]));
        else if (a == "--max-clients" && i + 1 < argc) max_clients = std::stoull(argv[++i]);
        else if (a == "--host" && i + 1 < argc) serve_host = argv[++i];
        else if (a == "--replay-pcap" && i + 1 < argc) replay_pcap_path = argv[++i];
        else if (a == "--wal" && i + 1 < argc) wal_path = argv[++i];
        else if (a == "--date" && i + 1 < argc) flush_date = argv[++i];
        else if (a == "--wire" && i + 1 < argc) wire_mode_str = argv[++i];
        else if (a == "--parted") build_parted = true;
        else if (a == "--scaled-price") scaled_price = true;
        else if (a == "--build-extras") build_extras = true;
        else if (a == "--hdb" && i + 1 < argc) hdb_dir = argv[++i];
        else if (a == "--from" && i + 1 < argc) date_from = argv[++i];
        else if (a == "--to" && i + 1 < argc) date_to = argv[++i];
        else if (a == "--sym" && i + 1 < argc) sym_opt = argv[++i];
        else if (a == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::stoull(argv[++i]);
        else if (a == "--quotes" && i + 1 < argc) quotes = std::stoull(argv[++i]);
        else if (a == "--syms" && i + 1 < argc) syms = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--exec" && i + 1 < argc) exec_sql = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend = mkdb::parse_backend(argv[++i]);
        else { std::cerr << "Unknown arg: " << a << "\n"; print_usage(); return 1; }
    }

    const auto& cpu = mkdb::detect_cpu_features();
    try {
        if (!replay_pcap_path.empty()) {
            mkdb::FeedWireMode mode = (wire_mode_str == "simple")
                ? mkdb::FeedWireMode::SimpleItch : mkdb::FeedWireMode::Itch50;
            mkdb::LockFreeIngest ingest(wal_path, false);
            mkdb::FeedIngestBridge bridge(ingest, mode);
            uint64_t t0 = mkdb::now_ns();
            auto st = bridge.replay_pcap(replay_pcap_path);
            ingest.drain();
            auto snap = ingest.snapshot();
            double ms = mkdb::ns_to_ms(mkdb::now_ns() - t0);
            std::cout << "Replayed " << replay_pcap_path << " in " << ms << " ms ("
                      << wire_mode_str << " -> MPMC ring -> WAL)\n"
                      << "  packets=" << st.packets_rx << " msgs=" << st.msgs_decoded
                      << " skipped=" << st.msgs_skipped << " malformed=" << st.malformed_packets
                      << " dups=" << st.dups_skipped << " gaps=" << st.gaps_detected << "\n"
                      << "  A/F=" << st.add_msgs << " E=" << st.exec_e_msgs << " C=" << st.exec_c_msgs
                      << " P=" << st.trade_p_msgs << " X=" << st.cancel_x_msgs
                      << " D=" << st.delete_d_msgs << " U=" << st.replace_u_msgs << "\n"
                      << "  trades_ingested=" << st.trades_ingested
                      << " unmatched_execs=" << st.unmatched_execs
                      << " live_vwap=" << snap->vwap() << "\n";
            if (!hdb_dir.empty()) {
                ingest.flush_to_hdb(hdb_dir, flush_date, "trades", build_parted, scaled_price);
                std::cout << "  flushed to HDB: " << hdb_dir << "/" << flush_date << "/trades\n";
            }
            ingest.stop();
            return 0;
        }

        if (!hdb_dir.empty()) {
            mkdb::Hdb hdb = mkdb::Hdb::open(hdb_dir, "trades");
            std::cout << hdb.describe() << "\n";
            size_t sc = 0, pr = 0;
            uint64_t t0 = mkdb::now_ns();
            auto agg = hdb.aggregate(date_from, date_to, sym_opt, backend, &sc, &pr);
            double ms = mkdb::ns_to_ms(mkdb::now_ns() - t0);
            std::cout << "Query [" << mkdb::backend_name(backend) << "] " << ms << " ms | "
                      << "partitions scanned=" << sc << " pruned=" << pr
                      << " | rows=" << agg.count << " vwap=" << agg.vwap()
                      << " min=" << agg.min_v << " max=" << agg.max_v
                      << " mean=" << agg.mean() << " std=" << agg.stddev(0) << "\n";
            return 0;
        }

        if (build_extras) {
            std::string trades_dir = (fs::path(data_dir) / "trades").string();
            if (build_parted) {
                std::string parted_dir = (fs::path(data_dir) / "trades_parted").string();
                std::cout << "Building parted table (`p#` by sym) at " << parted_dir << "...\n" << std::flush;
                mkdb::build_parted_table(trades_dir, parted_dir);
            }
            if (scaled_price) {
                std::string dec_dir = (fs::path(data_dir) / "trades_dec").string();
                mkdb::ensure_directory(dec_dir);
                std::cout << "Building Decimal64 (FOR_BP cents) table at " << dec_dir << "...\n" << std::flush;
                mkdb::Table src = mkdb::Table::open(trades_dir);
                uint64_t n = src.row_count();
                for (const char* cp : {"ts.col", "sym.col", "sym.dict", "volume.col", "side.col"}) {
                    fs::copy_file(fs::path(trades_dir) / cp, fs::path(dec_dir) / cp, fs::copy_options::overwrite_existing);
                }
                mkdb::EncodedColumnWriter pw((fs::path(dec_dir) / "price.col").string(),
                                             mkdb::DType::Int64, mkdb::Encoding::ForBp, n, mkdb::kColFlagScaled, 0.01);
                const double* src_p = src.column("price").as_double();
                const size_t chunk = 262144;
                std::vector<int64_t> buf(chunk);
                for (uint64_t i = 0; i < n; i += chunk) {
                    size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, n - i));
                    for (size_t j = 0; j < m; ++j) buf[j] = static_cast<int64_t>(std::llround(src_p[i + j] * 100.0));
                    pw.write_rows(buf.data(), m);
                }
                pw.finalize();
                std::vector<mkdb::TableColDesc> cols(5);
                auto set_d = [](mkdb::TableColDesc& d, const char* nm, mkdb::DType dt, mkdb::Encoding enc, uint8_t cw, uint8_t fl) {
                    std::memset(&d, 0, sizeof(d));
                    std::strncpy(d.name, nm, sizeof(d.name) - 1);
                    d.dtype = static_cast<uint8_t>(dt);
                    d.encoding = static_cast<uint8_t>(enc);
                    d.code_width = cw;
                    d.flags = fl;
                };
                set_d(cols[0], "ts",     mkdb::DType::TimestampNs, src.column("ts").encoding(),     0, mkdb::kColFlagSorted);
                set_d(cols[1], "sym",    mkdb::DType::Symbol,      mkdb::Encoding::Dict, src.column("sym").code_width(), 0);
                set_d(cols[2], "price",  mkdb::DType::Int64,       mkdb::Encoding::ForBp,           0, mkdb::kColFlagScaled);
                set_d(cols[3], "volume", mkdb::DType::Int64,       src.column("volume").encoding(), 0, 0);
                set_d(cols[4], "side",   mkdb::DType::Uint8,       mkdb::Encoding::Raw,             0, 0);
                mkdb::Table::write_manifest(dec_dir, n, 0, cols);
            }
            mkdb::Database db;
            mount_all(db, data_dir);
            for (const auto& nm : db.names()) std::cout << "\n" << db.table(nm).describe();
            return 0;
        }

        if (do_gen) {
            mkdb::GenConfig cfg;
            cfg.data_dir = data_dir;
            cfg.trade_rows = rows;
            cfg.quote_rows = quotes;
            cfg.num_syms = syms;
            cfg.build_parted = build_parted;
            cfg.scaled_price = scaled_price;
            mkdb::generate_market_data(cfg, true);
            mkdb::Database db;
            mount_all(db, data_dir);
            for (const auto& nm : db.names()) std::cout << "\n" << db.table(nm).describe();
            return 0;
        }

        mkdb::Database db;
        mount_all(db, data_dir);
        if (db.names().empty()) {
            std::cerr << "No tables found in '" << data_dir << "'. Run: mkdb --generate --data " << data_dir << "\n";
            return 1;
        }

        if (do_info) {
            std::cout << "CPU: " << mkdb::format_cpu_features(cpu) << "\n\n";
            for (const auto& nm : db.names()) std::cout << db.table(nm).describe() << "\n";
            return 0;
        }

        if (do_serve) {
            mkdb::IpcServer srv(db, serve_host, serve_port, max_clients);
            srv.start_listen();
            std::cout << "mkdb IPC server listening on " << serve_host << ":" << srv.bound_port()
                      << " (MKIP v1 JSON / v2 binary, max_clients=" << max_clients << ", tables:";
            for (const auto& nm : db.names()) std::cout << " " << nm;
            std::cout << ")\n" << std::flush;
            srv.serve();
            return 0;
        }

        if (!exec_sql.empty()) {
            auto r = mkdb::run_query(db, exec_sql, backend);
            std::cout << r.format_table() << r.format_metrics();
            return 0;
        }

        // Interactive REPL
        std::cout << "mkdb v1.0 | CPU: " << mkdb::format_cpu_features(cpu) << "\n";
        std::cout << "Mounted tables:";
        for (const auto& nm : db.names()) std::cout << " " << nm << "(" << db.table(nm).row_count() << ")";
        std::cout << "\nType \\help for commands, \\quit to exit.\n\n";

        std::string line;
        while (true) {
            std::cout << "mkdb[" << mkdb::backend_name(backend) << "]> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            size_t first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            line = line.substr(first);
            if (line == "\\quit" || line == "\\q" || line == "exit") break;
            if (line == "\\help") { print_usage(); continue; }
            if (line == "\\cpu") { std::cout << mkdb::format_cpu_features(cpu) << "\n"; continue; }
            if (line == "\\schema" || line == "\\info") {
                for (const auto& nm : db.names()) std::cout << db.table(nm).describe() << "\n";
                continue;
            }
            if (line.rfind("\\mode ", 0) == 0) {
                backend = mkdb::parse_backend(line.substr(6));
                std::cout << "Switched backend to " << mkdb::backend_name(mkdb::resolve_backend(backend)) << "\n";
                continue;
            }
            if (line.rfind("\\explain ", 0) == 0) {
                auto r = mkdb::run_query(db, line.substr(9), backend);
                std::cout << r.plan_text << r.format_table() << r.format_metrics();
                continue;
            }
            try {
                auto r = mkdb::run_query(db, line, backend);
                std::cout << r.format_table() << r.format_metrics();
            } catch (const std::exception& e) {
                std::cerr << "Error: " << e.what() << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
