#pragma once

#include "mkdb/types.hpp"
#include "mkdb/column.hpp"
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace mkdb {

constexpr char kWalMagic[8] = {'M','K','D','B','W','A','L','1'};

struct TickRecord {
    int64_t     ts_ns  = 0;
    std::string sym;
    double      price  = 0.0;
    int64_t     volume = 0;
    uint8_t     side   = 0;
};

// On-disk WAL header (16 bytes) followed by self-framing checksummed records:
//   [uint32_t magic='MWLR'][uint32_t payload_len][uint64_t fnv1a_checksum][payload...]
struct WalFileHeader {
    char     magic[8]; // "MKDBWAL1"
    uint32_t version;
    uint32_t reserved;
};

struct WalRecordHeader {
    uint32_t magic;       // 0x524C574D ('MWLR')
    uint32_t payload_len; // bytes following this header
    uint64_t checksum;    // FNV-1a 64-bit of payload bytes
};
constexpr uint32_t kWalRecMagic = 0x524C574DU;

struct WalReplayStats {
    uint64_t records_recovered = 0;
    uint64_t bytes_valid       = 0;
    bool     truncated_tail    = false; // true if a partial/corrupt tail record was safely ignored
};

class WalWriter {
public:
    explicit WalWriter(const std::string& path, bool append = true);
    ~WalWriter();

    WalWriter(const WalWriter&) = delete;
    WalWriter& operator=(const WalWriter&) = delete;

    void append(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side);
    void append(const TickRecord& rec) { append(rec.ts_ns, rec.sym, rec.price, rec.volume, rec.side); }
    void sync();     // flush stdio + OS fsync / FlushFileBuffers
    void reset();    // truncate WAL after successful HDB checkpoint
    void close();

    uint64_t records_written() const noexcept { return records_written_; }
    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    FILE*       fp_ = nullptr;
    uint64_t    records_written_ = 0;
};

// Replay committed records from a WAL file, safely stopping at any torn/corrupted tail.
WalReplayStats replay_wal(const std::string& path, std::vector<TickRecord>& out);

// Real-time in-memory RDB table backed by an append-only WAL.
// Supports live inserts, crash recovery via WAL replay, live VWAP queries,
// and atomic flush into a date-partitioned HDB directory (<hdb>/<YYYY.MM.DD>/<table>/).
class RdbTable {
public:
    explicit RdbTable(const std::string& wal_path, bool recover = true);

    void insert(int64_t ts_ns, std::string_view sym, double price, int64_t volume, uint8_t side = 0);
    void sync();
    size_t row_count() const noexcept { return ts_.size(); }
    bool empty() const noexcept { return ts_.empty(); }

    VwapResult vwap(std::string_view sym_filter = "") const;
    AggResult  price_stats(std::string_view sym_filter = "") const;

    // Sort by ts (or (sym, ts) if build_parted=true), compress (DELTA_FOR_BP ts, DICT sym,
    // FOR_BP vol, optional Decimal64 price), write to <hdb_root>/<date>/<table_name>/, and checkpoint WAL.
    void flush_to_hdb(const std::string& hdb_root, const std::string& date_str,
                      const std::string& table_name = "trades",
                      bool build_parted = true, bool decimal64_price = false,
                      bool clear_after_flush = true);

    const WalReplayStats& recovery_stats() const noexcept { return recovery_stats_; }

private:
    WalWriter               wal_;
    WalReplayStats          recovery_stats_;
    SymbolDictionary        dict_;
    std::vector<int64_t>    ts_;
    std::vector<uint32_t>   sym_ids_;
    std::vector<double>     price_;
    std::vector<int64_t>    vol_;
    std::vector<uint8_t>    side_;
};

} // namespace mkdb
