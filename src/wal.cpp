#include "mkdb/wal.hpp"
#include "mkdb/table.hpp"
#include "mkdb/platform.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>

#ifdef _WIN32
  #include <io.h>
#else
  #include <unistd.h>
#endif

namespace mkdb {

namespace fs = std::filesystem;

static void os_fsync(FILE* fp) {
    if (!fp) return;
    std::fflush(fp);
#ifdef _WIN32
    _commit(_fileno(fp));
#else
    ::fsync(fileno(fp));
#endif
}

WalWriter::WalWriter(const std::string& path, bool append) : path_(path) {
    auto parent = fs::path(path).parent_path();
    if (!parent.empty()) ensure_directory(parent.string());

    bool exists = file_exists(path) && get_file_size(path) >= sizeof(WalFileHeader);
    if (append && exists) {
        fp_ = std::fopen(path.c_str(), "ab");
        if (!fp_) throw std::runtime_error("Failed to open WAL for append: " + path);
    } else {
        fp_ = std::fopen(path.c_str(), "wb");
        if (!fp_) throw std::runtime_error("Failed to create WAL: " + path);
        WalFileHeader hdr{};
        std::memcpy(hdr.magic, kWalMagic, 8);
        hdr.version = kFormatVersion;
        std::fwrite(&hdr, sizeof(hdr), 1, fp_);
        os_fsync(fp_);
    }
}

WalWriter::~WalWriter() {
    close();
}

void WalWriter::append(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side) {
    if (!fp_) throw std::runtime_error("WAL is closed: " + path_);
    if (sym.size() > 65535) throw std::invalid_argument("Symbol too long for WAL");

    uint16_t sym_len = static_cast<uint16_t>(sym.size());
    uint32_t payload_len = static_cast<uint32_t>(8 + 8 + 8 + 1 + 2 + sym_len);
    std::vector<uint8_t> payload(payload_len);
    size_t off = 0;
    std::memcpy(payload.data() + off, &ts_ns, 8);   off += 8;
    std::memcpy(payload.data() + off, &price, 8);   off += 8;
    std::memcpy(payload.data() + off, &volume, 8);  off += 8;
    payload[off++] = side;
    std::memcpy(payload.data() + off, &sym_len, 2); off += 2;
    if (sym_len > 0) std::memcpy(payload.data() + off, sym.data(), sym_len);

    WalRecordHeader rh{};
    rh.magic = kWalRecMagic;
    rh.payload_len = payload_len;
    rh.checksum = fnv1a_64(payload.data(), payload.size());

    if (std::fwrite(&rh, sizeof(rh), 1, fp_) != 1 ||
        std::fwrite(payload.data(), 1, payload.size(), fp_) != payload.size()) {
        throw std::runtime_error("Failed writing WAL record: " + path_);
    }
    ++records_written_;
}

void WalWriter::sync() {
    os_fsync(fp_);
}

void WalWriter::reset() {
    close();
    fp_ = std::fopen(path_.c_str(), "wb");
    if (!fp_) throw std::runtime_error("Failed to reset WAL: " + path_);
    WalFileHeader hdr{};
    std::memcpy(hdr.magic, kWalMagic, 8);
    hdr.version = kFormatVersion;
    std::fwrite(&hdr, sizeof(hdr), 1, fp_);
    os_fsync(fp_);
    records_written_ = 0;
}

void WalWriter::close() {
    if (fp_) {
        std::fflush(fp_);
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

WalReplayStats replay_wal(const std::string& path, std::vector<TickRecord>& out) {
    WalReplayStats stats;
    if (!file_exists(path)) return stats;
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Failed to open WAL for replay: " + path);

    WalFileHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || std::memcmp(hdr.magic, kWalMagic, 8) != 0) {
        std::fclose(fp);
        stats.truncated_tail = true;
        return stats;
    }
    stats.bytes_valid += sizeof(hdr);

    std::vector<uint8_t> payload;
    while (true) {
        WalRecordHeader rh{};
        size_t got = std::fread(&rh, 1, sizeof(rh), fp);
        if (got == 0) break; // clean EOF
        if (got != sizeof(rh) || rh.magic != kWalRecMagic || rh.payload_len < 27 || rh.payload_len > 65536 + 27) {
            stats.truncated_tail = true;
            break;
        }
        payload.resize(rh.payload_len);
        if (std::fread(payload.data(), 1, rh.payload_len, fp) != rh.payload_len) {
            stats.truncated_tail = true;
            break;
        }
        if (fnv1a_64(payload.data(), payload.size()) != rh.checksum) {
            stats.truncated_tail = true;
            break;
        }
        TickRecord rec;
        size_t off = 0;
        uint16_t sym_len = 0;
        std::memcpy(&rec.ts_ns, payload.data() + off, 8);  off += 8;
        std::memcpy(&rec.price, payload.data() + off, 8);  off += 8;
        std::memcpy(&rec.volume, payload.data() + off, 8); off += 8;
        rec.side = payload[off++];
        std::memcpy(&sym_len, payload.data() + off, 2);    off += 2;
        if (off + sym_len != payload.size()) {
            stats.truncated_tail = true;
            break;
        }
        rec.sym.assign(reinterpret_cast<const char*>(payload.data() + off), sym_len);
        out.push_back(std::move(rec));
        stats.records_recovered++;
        stats.bytes_valid += sizeof(rh) + rh.payload_len;
    }
    std::fclose(fp);
    return stats;
}

// ======================== RdbTable ========================

RdbTable::RdbTable(const std::string& wal_path, bool recover)
    : wal_(wal_path, recover) {
    if (recover && file_exists(wal_path)) {
        std::vector<TickRecord> recs;
        recovery_stats_ = replay_wal(wal_path, recs);
        ts_.reserve(recs.size());
        sym_ids_.reserve(recs.size());
        price_.reserve(recs.size());
        vol_.reserve(recs.size());
        side_.reserve(recs.size());
        for (const auto& r : recs) {
            uint32_t sid = dict_.intern(r.sym);
            ts_.push_back(r.ts_ns);
            sym_ids_.push_back(sid);
            price_.push_back(r.price);
            vol_.push_back(r.volume);
            side_.push_back(r.side);
        }
    }
}

void RdbTable::insert(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side) {
    wal_.append(ts_ns, sym, price, volume, side);
    uint32_t sid = dict_.intern(sym);
    ts_.push_back(ts_ns);
    sym_ids_.push_back(sid);
    price_.push_back(price);
    vol_.push_back(volume);
    side_.push_back(side);
}

void RdbTable::sync() {
    wal_.sync();
}

VwapResult RdbTable::vwap(std::string_view sym_filter) const {
    int32_t target = -1;
    if (!sym_filter.empty()) {
        target = dict_.find_or_neg(sym_filter);
        if (target < 0) return {};
    }
    double pv = 0.0, vs = 0.0;
    uint64_t cnt = 0;
    for (size_t i = 0; i < ts_.size(); ++i) {
        if (target >= 0 && static_cast<int32_t>(sym_ids_[i]) != target) continue;
        double dv = static_cast<double>(vol_[i]);
        pv += price_[i] * dv;
        vs += dv;
        ++cnt;
    }
    return {pv, vs, cnt};
}

AggResult RdbTable::price_stats(std::string_view sym_filter) const {
    int32_t target = -1;
    if (!sym_filter.empty()) {
        target = dict_.find_or_neg(sym_filter);
        if (target < 0) return {};
    }
    AggResult r;
    for (size_t i = 0; i < ts_.size(); ++i) {
        if (target >= 0 && static_cast<int32_t>(sym_ids_[i]) != target) continue;
        double p = price_[i];
        if (r.count == 0) { r.min_v = r.max_v = p; }
        else { if (p < r.min_v) r.min_v = p; if (p > r.max_v) r.max_v = p; }
        r.sum += p;
        ++r.count;
    }
    return r;
}

void RdbTable::flush_to_hdb(const std::string& hdb_root, const std::string& date_str,
                            const std::string& table_name,
                            bool build_parted, bool decimal64_price,
                            bool clear_after_flush) {
    if (ts_.empty()) return;
    std::string out_dir = (fs::path(hdb_root) / date_str / table_name).string();
    ensure_directory(out_dir);

    const uint64_t n = ts_.size();
    const uint32_t num_syms = dict_.size();
    const uint8_t cw = (num_syms <= 256) ? 1 : ((num_syms <= 65536) ? 2 : 4);

    // Order rows: either (sym, ts) when parted (`p#`), or strictly by ts
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    if (build_parted) {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (sym_ids_[a] != sym_ids_[b]) return sym_ids_[a] < sym_ids_[b];
            return ts_[a] < ts_[b];
        });
    } else {
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return ts_[a] < ts_[b];
        });
    }

    std::vector<int64_t> ts_s(n), vol_s(n);
    std::vector<uint8_t> side_s(n);
    std::vector<uint8_t> sym8(cw == 1 ? n : 0);
    std::vector<uint16_t> sym16(cw == 2 ? n : 0);
    std::vector<uint32_t> sym32(cw == 4 ? n : 0);
    std::vector<double> p_f64(decimal64_price ? 0 : n);
    std::vector<int64_t> p_i64(decimal64_price ? n : 0);

    for (uint64_t i = 0; i < n; ++i) {
        size_t idx = order[i];
        ts_s[i] = ts_[idx];
        vol_s[i] = vol_[idx];
        side_s[i] = side_[idx];
        if (cw == 1) sym8[i] = static_cast<uint8_t>(sym_ids_[idx]);
        else if (cw == 2) sym16[i] = static_cast<uint16_t>(sym_ids_[idx]);
        else sym32[i] = sym_ids_[idx];
        if (decimal64_price) p_i64[i] = static_cast<int64_t>(std::llround(price_[idx] * 100.0));
        else                 p_f64[i] = price_[idx];
    }

    // Write compressed columns
    uint32_t ts_flags = build_parted ? 0u : kColFlagSorted;
    EncodedColumnWriter ts_w((fs::path(out_dir) / "ts.col").string(), DType::TimestampNs, Encoding::DeltaForBp, n, ts_flags);
    ts_w.write_rows(ts_s.data(), n);
    ts_w.finalize();

    uint32_t sym_flags = build_parted ? (kColFlagParted | kColFlagSorted) : 0u;
    RawColumnWriter sym_w((fs::path(out_dir) / "sym.col").string(), DType::Symbol, n, sym_flags, cw);
    if (cw == 1) sym_w.write_rows(sym8.data(), n);
    else if (cw == 2) sym_w.write_rows(sym16.data(), n);
    else sym_w.write_rows(sym32.data(), n);
    sym_w.finalize();
    dict_.save((fs::path(out_dir) / "sym.dict").string());

    if (build_parted) {
        std::vector<PartedEntry> parts(num_syms, {0, 0});
        std::vector<uint8_t> seen(num_syms, 0);
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t s = sym_ids_[order[i]];
            if (!seen[s]) { seen[s] = 1; parts[s].start_row = i; }
            parts[s].end_row = i + 1;
        }
        PartedIndex pidx;
        pidx.set(parts);
        pidx.save((fs::path(out_dir) / "sym.part").string());
    }

    if (decimal64_price) {
        EncodedColumnWriter pw((fs::path(out_dir) / "price.col").string(), DType::Int64, Encoding::ForBp, n, kColFlagScaled, 0.01);
        pw.write_rows(p_i64.data(), n);
        pw.finalize();
    } else {
        RawColumnWriter pw((fs::path(out_dir) / "price.col").string(), DType::Double, n, 0, 0);
        pw.write_rows(p_f64.data(), n);
        pw.finalize();
    }

    EncodedColumnWriter vw((fs::path(out_dir) / "volume.col").string(), DType::Int64, Encoding::ForBp, n, 0);
    vw.write_rows(vol_s.data(), n);
    vw.finalize();

    RawColumnWriter sw((fs::path(out_dir) / "side.col").string(), DType::Uint8, n, 0, 0);
    sw.write_rows(side_s.data(), n);
    sw.finalize();

    std::vector<TableColDesc> descs(5);
    auto set_d = [](TableColDesc& d, const char* nm, DType dt, Encoding enc, uint8_t cwidth, uint8_t fl) {
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, nm, sizeof(d.name) - 1);
        d.dtype = static_cast<uint8_t>(dt);
        d.encoding = static_cast<uint8_t>(enc);
        d.code_width = cwidth;
        d.flags = fl;
    };
    set_d(descs[0], "ts",     DType::TimestampNs, Encoding::DeltaForBp, 0, static_cast<uint8_t>(ts_flags));
    set_d(descs[1], "sym",    DType::Symbol,      Encoding::Dict,       cw, static_cast<uint8_t>(sym_flags));
    set_d(descs[2], "price",  decimal64_price ? DType::Int64 : DType::Double,
                              decimal64_price ? Encoding::ForBp : Encoding::Raw,
                              0, static_cast<uint8_t>(decimal64_price ? static_cast<uint32_t>(kColFlagScaled) : 0u));
    set_d(descs[3], "volume", DType::Int64,       Encoding::ForBp,      0, 0);
    set_d(descs[4], "side",   DType::Uint8,       Encoding::Raw,        0, 0);
    Table::write_manifest(out_dir, n, build_parted ? 1u : 0u, descs);

    if (clear_after_flush) {
        wal_.reset();
        ts_.clear();
        sym_ids_.clear();
        price_.clear();
        vol_.clear();
        side_.clear();
        dict_ = SymbolDictionary{};
    }
}

} // namespace mkdb
