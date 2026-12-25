#define MKDB_BUILDING_DLL
#include "mkdb/c_api.h"
#include "mkdb/table.hpp"
#include "mkdb/kernels.hpp"
#include "mkdb/query.hpp"
#include "mkdb/wal.hpp"
#include "mkdb/hdb.hpp"
#include "mkdb/thread_pool.hpp"
#include <cstring>
#include <memory>
#include <sstream>
#include <string>

struct mkdb_table_t { mkdb::Table tbl; };
struct mkdb_db_t    { mkdb::Database db; };
struct mkdb_rdb_t   {
    std::unique_ptr<mkdb::RdbTable> rdb;
};
struct mkdb_hdb_t   { mkdb::Hdb hdb; };

namespace {

thread_local std::string g_last_err;

void set_err(const std::string& msg) { g_last_err = msg; }
mkdb::Backend to_bk(int b) {
    if (b < 0 || b > 4) return mkdb::Backend::Avx2;
    return static_cast<mkdb::Backend>(b);
}

struct ArrowArrayPrivate {
    const void* buffers[2]; // [validity=nullptr, data]
};

void release_arrow_schema(struct ArrowSchema* s) {
    if (!s || !s->release) return;
    s->release = nullptr;
}

void release_arrow_array(struct ArrowArray* a) {
    if (!a || !a->release) return;
    delete static_cast<ArrowArrayPrivate*>(a->private_data);
    a->private_data = nullptr;
    a->buffers = nullptr;
    a->release = nullptr;
}

} // namespace

extern "C" {

void mkdb_shutdown(void) { mkdb::ThreadPool::instance().shutdown(); }

const char* mkdb_last_error(void) { return g_last_err.c_str(); }

mkdb_table_t* mkdb_table_open(const char* dir_path) {
    try {
        auto* p = new mkdb_table_t{mkdb::Table::open(dir_path)};
        return p;
    } catch (const std::exception& e) { set_err(e.what()); return nullptr; }
}

void mkdb_table_close(mkdb_table_t* tbl) { delete tbl; }

uint64_t mkdb_table_row_count(const mkdb_table_t* tbl) { return tbl ? tbl->tbl.row_count() : 0; }
int      mkdb_table_is_parted(const mkdb_table_t* tbl) { return (tbl && tbl->tbl.is_parted()) ? 1 : 0; }
uint64_t mkdb_table_raw_bytes(const mkdb_table_t* tbl) { return tbl ? tbl->tbl.total_uncompressed_bytes() : 0; }
uint64_t mkdb_table_disk_bytes(const mkdb_table_t* tbl) { return tbl ? tbl->tbl.total_compressed_bytes() : 0; }

const double* mkdb_col_double_ptr(const mkdb_table_t* tbl, const char* col, uint64_t* out_len) {
    try {
        if (!tbl || !col) return nullptr;
        const auto& c = tbl->tbl.column(col);
        if (c.dtype() != mkdb::DType::Double || c.encoding() != mkdb::Encoding::Raw) {
            set_err("Column is not RAW double");
            return nullptr;
        }
        if (out_len) *out_len = c.row_count();
        return c.as_double();
    } catch (const std::exception& e) { set_err(e.what()); return nullptr; }
}

const uint8_t* mkdb_col_u8_ptr(const mkdb_table_t* tbl, const char* col, uint64_t* out_len) {
    try {
        if (!tbl || !col) return nullptr;
        const auto& c = tbl->tbl.column(col);
        if (!((c.dtype() == mkdb::DType::Uint8 && c.encoding() == mkdb::Encoding::Raw) ||
              (c.dtype() == mkdb::DType::Symbol && c.code_width() == 1))) {
            set_err("Column is not 1-byte raw/dict uint8");
            return nullptr;
        }
        if (out_len) *out_len = c.row_count();
        return c.as_u8();
    } catch (const std::exception& e) { set_err(e.what()); return nullptr; }
}

int mkdb_col_decode_i64(const mkdb_table_t* tbl, const char* col,
                        uint64_t start, uint64_t count, int64_t* out_buf, int backend) {
    try {
        if (!tbl || !col || !out_buf) return -1;
        const auto& c = tbl->tbl.column(col);
        if (start + count > c.row_count()) { set_err("Range out of bounds"); return -1; }
        mkdb::k_decode_i64_range(c, static_cast<size_t>(start), static_cast<size_t>(count), out_buf, to_bk(backend));
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

int mkdb_col_export_arrow(const mkdb_table_t* tbl, const char* col,
                          struct ArrowSchema* out_schema, struct ArrowArray* out_array) {
    try {
        if (!tbl || !col || !out_schema || !out_array) return -1;
        const auto& c = tbl->tbl.column(col);
        const char* fmt = nullptr;
        const void* data_ptr = nullptr;
        if (c.dtype() == mkdb::DType::Double && c.encoding() == mkdb::Encoding::Raw) {
            fmt = "g"; // float64
            data_ptr = c.as_double();
        } else if ((c.dtype() == mkdb::DType::Uint8 && c.encoding() == mkdb::Encoding::Raw) ||
                   (c.dtype() == mkdb::DType::Symbol && c.code_width() == 1)) {
            fmt = "C"; // uint8
            data_ptr = c.as_u8();
        } else if ((c.dtype() == mkdb::DType::Int64 || c.dtype() == mkdb::DType::TimestampNs) &&
                   c.encoding() == mkdb::Encoding::Raw) {
            fmt = "l"; // int64
            data_ptr = c.as_i64();
        } else {
            set_err("Arrow zero-copy export currently supports RAW double/int64/uint8/1B-dict columns");
            return -1;
        }

        std::memset(out_schema, 0, sizeof(*out_schema));
        out_schema->format = fmt;
        out_schema->name = c.name().c_str();
        out_schema->flags = 0;
        out_schema->release = release_arrow_schema;

        auto* priv = new ArrowArrayPrivate();
        priv->buffers[0] = nullptr;
        priv->buffers[1] = data_ptr;

        std::memset(out_array, 0, sizeof(*out_array));
        out_array->length = static_cast<int64_t>(c.row_count());
        out_array->null_count = 0;
        out_array->offset = 0;
        out_array->n_buffers = 2;
        out_array->buffers = priv->buffers;
        out_array->release = release_arrow_array;
        out_array->private_data = priv;
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

int mkdb_table_full_agg(const mkdb_table_t* tbl, int with_vol, int backend, mkdb_agg_c* out) {
    try {
        if (!tbl || !out) return -1;
        const auto& pc = tbl->tbl.column("price");
        const auto& vc = tbl->tbl.column("volume");
        mkdb::FullAggResult r;
        if (pc.is_scaled()) {
            mkdb::AggResult st = (to_bk(backend) == mkdb::Backend::MtAvx2)
                ? mkdb::mt_k::scan_stats_scaled_col(pc, pc.scale(), 0, tbl->tbl.row_count())
                : mkdb::avx2_k::scan_stats_scaled_col(pc, pc.scale(), 0, tbl->tbl.row_count());
            mkdb::VwapResult vw = (to_bk(backend) == mkdb::Backend::MtAvx2)
                ? mkdb::mt_k::vwap_scaled_cols(pc, vc, pc.scale(), 0, tbl->tbl.row_count())
                : mkdb::avx2_k::vwap_scaled_cols(pc, vc, pc.scale(), 0, tbl->tbl.row_count());
            out->sum = st.sum; out->min_v = st.min_v; out->max_v = st.max_v; out->mean = st.mean();
            out->stddev = 0.0; out->vwap = vw.vwap(); out->vol_sum = vw.vol_sum; out->count = vw.count;
            return 0;
        }
        r = mkdb::k_full_agg_col(pc.as_double(), with_vol ? &vc : nullptr, 0, tbl->tbl.row_count(), to_bk(backend));
        out->sum = r.sum; out->min_v = r.min_v; out->max_v = r.max_v; out->mean = r.mean();
        out->stddev = r.stddev(0); out->vwap = r.vwap(); out->vol_sum = r.vol_sum; out->count = r.count;
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

int mkdb_table_vwap(const mkdb_table_t* tbl, const char* sym_filter, int backend, mkdb_agg_c* out) {
    try {
        if (!tbl || !out) return -1;
        std::memset(out, 0, sizeof(*out));
        const auto& pc = tbl->tbl.column("price");
        const auto& vc = tbl->tbl.column("volume");
        mkdb::VwapResult vw;
        if (!sym_filter || sym_filter[0] == '\0') {
            if (pc.is_scaled()) {
                vw = (to_bk(backend) == mkdb::Backend::MtAvx2)
                    ? mkdb::mt_k::vwap_scaled_cols(pc, vc, pc.scale(), 0, tbl->tbl.row_count())
                    : mkdb::avx2_k::vwap_scaled_cols(pc, vc, pc.scale(), 0, tbl->tbl.row_count());
            } else {
                vw = mkdb::k_vwap_col_f64_i64(pc.as_double(), vc, 0, tbl->tbl.row_count(), to_bk(backend));
            }
        } else {
            const auto& sc = tbl->tbl.column("sym");
            int32_t sid = sc.dict().find_or_neg(sym_filter);
            if (sid < 0) return 0;
            if (tbl->tbl.is_parted() && sc.is_parted()) {
                auto pe = sc.parted().range(static_cast<uint32_t>(sid));
                size_t len = static_cast<size_t>(pe.end_row - pe.start_row);
                if (pc.is_scaled()) {
                    vw = mkdb::avx2_k::vwap_scaled_cols(pc, vc, pc.scale(), static_cast<size_t>(pe.start_row), len);
                } else {
                    vw = mkdb::k_vwap_col_f64_i64(pc.as_double(), vc, static_cast<size_t>(pe.start_row), len, to_bk(backend));
                }
            } else {
                vw = mkdb::k_filtered_vwap_sym_u8(pc.as_double(), sc.as_u8(), vc, 0, tbl->tbl.row_count(),
                                                  static_cast<uint8_t>(sid), to_bk(backend));
            }
        }
        out->vwap = vw.vwap();
        out->vol_sum = vw.vol_sum;
        out->count = vw.count;
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

int mkdb_table_ema(const mkdb_table_t* tbl, double alpha, int backend, double* out_buf) {
    try {
        if (!tbl || !out_buf) return -1;
        const auto& pc = tbl->tbl.column("price");
        mkdb::k_ema_f64(pc.as_double(), tbl->tbl.row_count(), alpha, out_buf, to_bk(backend));
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

int mkdb_table_asof_join(const mkdb_table_t* trades, const mkdb_table_t* quotes,
                         const char* sym_filter, int64_t tolerance_ns, int backend, mkdb_aj_c* out) {
    try {
        if (!trades || !quotes || !out) return -1;
        int32_t sf = -1;
        if (sym_filter && sym_filter[0] != '\0') {
            sf = trades->tbl.column("sym").dict().find_or_neg(sym_filter);
            if (sf < 0) { std::memset(out, 0, sizeof(*out)); return 0; }
        }
        auto s = mkdb::k_asof_join(trades->tbl, quotes->tbl, sf, 0, nullptr, to_bk(backend), tolerance_ns);
        out->matched = s.matched;
        out->unmatched = s.unmatched;
        out->avg_mid = s.avg_mid();
        out->avg_spread = s.avg_spread();
        out->avg_eff_half = s.avg_eff_half();
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

mkdb_db_t* mkdb_db_open(void) { return new mkdb_db_t(); }
void       mkdb_db_close(mkdb_db_t* db) { delete db; }

int mkdb_db_mount(mkdb_db_t* db, const char* name, const char* dir_path) {
    try {
        if (!db || !name || !dir_path) return -1;
        db->db.mount(name, dir_path);
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

int mkdb_table_query_json(mkdb_db_t* db, const char* sql, int backend, char* out_buf, size_t out_cap) {
    try {
        if (!db || !sql || !out_buf || out_cap == 0) return -1;
        auto r = mkdb::run_query(db->db, sql, to_bk(backend));
        std::ostringstream oss;
        oss << "{\"elapsed_ms\":" << mkdb::ns_to_ms(r.elapsed_ns)
            << ",\"rows_scanned\":" << r.rows_scanned
            << ",\"rows_matched\":" << r.rows_matched
            << ",\"columns\":[";
        for (size_t i = 0; i < r.columns.size(); ++i) {
            if (i) oss << ",";
            oss << "\"" << r.columns[i] << "\"";
        }
        oss << "],\"rows\":[";
        for (size_t ri = 0; ri < r.rows.size(); ++ri) {
            if (ri) oss << ",";
            oss << "[";
            for (size_t ci = 0; ci < r.rows[ri].size(); ++ci) {
                if (ci) oss << ",";
                oss << "\"" << r.rows[ri][ci] << "\"";
            }
            oss << "]";
        }
        oss << "]}";
        std::string s = oss.str();
        if (s.size() + 1 > out_cap) { set_err("Output buffer too small"); return -2; }
        std::memcpy(out_buf, s.c_str(), s.size() + 1);
        return static_cast<int>(s.size());
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

// ---------------- RDB + WAL ----------------

mkdb_rdb_t* mkdb_rdb_open(const char* wal_path, int recover) {
    try {
        auto* p = new mkdb_rdb_t();
        p->rdb = std::make_unique<mkdb::RdbTable>(wal_path, recover != 0);
        return p;
    } catch (const std::exception& e) { set_err(e.what()); return nullptr; }
}
void mkdb_rdb_close(mkdb_rdb_t* rdb) { delete rdb; }

int mkdb_rdb_insert(mkdb_rdb_t* rdb, int64_t ts_ns, const char* sym, double price, int64_t volume, uint8_t side) {
    try {
        if (!rdb || !sym) return -1;
        rdb->rdb->insert(ts_ns, sym, price, volume, side);
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}
int mkdb_rdb_sync(mkdb_rdb_t* rdb) {
    try { if (!rdb) return -1; rdb->rdb->sync(); return 0; }
    catch (const std::exception& e) { set_err(e.what()); return -1; }
}
uint64_t mkdb_rdb_row_count(const mkdb_rdb_t* rdb) { return rdb ? rdb->rdb->row_count() : 0; }
uint64_t mkdb_rdb_recovered_count(const mkdb_rdb_t* rdb) { return rdb ? rdb->rdb->recovery_stats().records_recovered : 0; }

int mkdb_rdb_flush_to_hdb(mkdb_rdb_t* rdb, const char* hdb_root, const char* date_str,
                          const char* table_name, int build_parted, int dec64_price) {
    try {
        if (!rdb || !hdb_root || !date_str || !table_name) return -1;
        rdb->rdb->flush_to_hdb(hdb_root, date_str, table_name, build_parted != 0, dec64_price != 0, true);
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

// ---------------- HDB ----------------

mkdb_hdb_t* mkdb_hdb_open(const char* root_dir, const char* table_name) {
    try {
        return new mkdb_hdb_t{mkdb::Hdb::open(root_dir, table_name ? table_name : "trades")};
    } catch (const std::exception& e) { set_err(e.what()); return nullptr; }
}
void     mkdb_hdb_close(mkdb_hdb_t* hdb) { delete hdb; }
uint64_t mkdb_hdb_partition_count(const mkdb_hdb_t* hdb) { return hdb ? hdb->hdb.partition_count() : 0; }
uint64_t mkdb_hdb_total_rows(const mkdb_hdb_t* hdb) { return hdb ? hdb->hdb.total_rows() : 0; }

int mkdb_hdb_aggregate(const mkdb_hdb_t* hdb, const char* date_from, const char* date_to,
                       const char* sym_filter, int backend, mkdb_agg_c* out,
                       uint64_t* out_scanned, uint64_t* out_pruned) {
    try {
        if (!hdb || !out) return -1;
        size_t sc = 0, pr = 0;
        auto r = hdb->hdb.aggregate(date_from ? date_from : "", date_to ? date_to : "",
                                    sym_filter ? sym_filter : "", to_bk(backend), &sc, &pr);
        out->sum = r.sum; out->min_v = r.min_v; out->max_v = r.max_v; out->mean = r.mean();
        out->stddev = r.stddev(0); out->vwap = r.vwap(); out->vol_sum = r.vol_sum; out->count = r.count;
        if (out_scanned) *out_scanned = sc;
        if (out_pruned)  *out_pruned = pr;
        return 0;
    } catch (const std::exception& e) { set_err(e.what()); return -1; }
}

} // extern "C"
