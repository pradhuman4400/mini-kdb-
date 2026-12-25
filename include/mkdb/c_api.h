#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
  #ifdef MKDB_BUILDING_DLL
    #define MKDB_API __declspec(dllexport)
  #else
    #define MKDB_API __declspec(dllimport)
  #endif
#else
  #define MKDB_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Backend IDs matching mkdb::Backend
#define MKDB_BACKEND_SCALAR  0
#define MKDB_BACKEND_AUTOVEC 1
#define MKDB_BACKEND_AVX2    2
#define MKDB_BACKEND_AVX512  3
#define MKDB_BACKEND_MT_AVX2 4

typedef struct mkdb_table_t mkdb_table_t;
typedef struct mkdb_db_t    mkdb_db_t;
typedef struct mkdb_rdb_t   mkdb_rdb_t;
typedef struct mkdb_hdb_t   mkdb_hdb_t;

typedef struct mkdb_agg_c {
    double   sum;
    double   min_v;
    double   max_v;
    double   mean;
    double   stddev;
    double   vwap;
    double   vol_sum;
    uint64_t count;
} mkdb_agg_c;

typedef struct mkdb_aj_c {
    uint64_t matched;
    uint64_t unmatched;
    double   avg_mid;
    double   avg_spread;
    double   avg_eff_half;
} mkdb_aj_c;

// Official Apache Arrow C Data Interface structs (zero compile-time dependency on libarrow).
// Spec: https://arrow.apache.org/docs/format/CDataInterface.html
struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

// Explicit thread-pool shutdown (call before process exit on Windows DLLs to avoid loader-lock deadlock).
MKDB_API void mkdb_shutdown(void);

// ---------------- Table & Zero-Copy Column API ----------------
MKDB_API const char*   mkdb_last_error(void);

MKDB_API mkdb_table_t* mkdb_table_open(const char* dir_path);
MKDB_API void          mkdb_table_close(mkdb_table_t* tbl);
MKDB_API uint64_t      mkdb_table_row_count(const mkdb_table_t* tbl);
MKDB_API int           mkdb_table_is_parted(const mkdb_table_t* tbl);
MKDB_API uint64_t      mkdb_table_raw_bytes(const mkdb_table_t* tbl);
MKDB_API uint64_t      mkdb_table_disk_bytes(const mkdb_table_t* tbl);

// Zero-copy mmap pointer directly into the column backing store (NULL if encoded/wrong type).
MKDB_API const double*  mkdb_col_double_ptr(const mkdb_table_t* tbl, const char* col, uint64_t* out_len);
MKDB_API const uint8_t* mkdb_col_u8_ptr(const mkdb_table_t* tbl, const char* col, uint64_t* out_len);
MKDB_API int            mkdb_col_decode_i64(const mkdb_table_t* tbl, const char* col,
                                            uint64_t start, uint64_t count, int64_t* out_buf, int backend);

// Export zero-copy RAW double or uint8 column via the Arrow C Data Interface.
// Caller must invoke schema->release(schema) and array->release(array) when done.
// Keep `tbl` alive while the exported ArrowArray is in use!
MKDB_API int mkdb_col_export_arrow(const mkdb_table_t* tbl, const char* col,
                                   struct ArrowSchema* out_schema, struct ArrowArray* out_array);

// ---------------- Vectorized Analytics API ----------------
MKDB_API int mkdb_table_full_agg(const mkdb_table_t* tbl, int with_vol, int backend, mkdb_agg_c* out);
MKDB_API int mkdb_table_vwap(const mkdb_table_t* tbl, const char* sym_filter, int backend, mkdb_agg_c* out);
MKDB_API int mkdb_table_ema(const mkdb_table_t* tbl, double alpha, int backend, double* out_buf);
MKDB_API int mkdb_table_asof_join(const mkdb_table_t* trades, const mkdb_table_t* quotes,
                                  const char* sym_filter, int64_t tolerance_ns, int backend, mkdb_aj_c* out);
MKDB_API int mkdb_table_query_json(mkdb_db_t* db, const char* sql, int backend, char* out_buf, size_t out_cap);

MKDB_API mkdb_db_t* mkdb_db_open(void);
MKDB_API void       mkdb_db_close(mkdb_db_t* db);
MKDB_API int        mkdb_db_mount(mkdb_db_t* db, const char* name, const char* dir_path);

// ---------------- RDB + Append-Only WAL API ----------------
MKDB_API mkdb_rdb_t* mkdb_rdb_open(const char* wal_path, int recover);
MKDB_API void        mkdb_rdb_close(mkdb_rdb_t* rdb);
MKDB_API int         mkdb_rdb_insert(mkdb_rdb_t* rdb, int64_t ts_ns, const char* sym,
                                     double price, int64_t volume, uint8_t side);
MKDB_API int         mkdb_rdb_sync(mkdb_rdb_t* rdb);
MKDB_API uint64_t    mkdb_rdb_row_count(const mkdb_rdb_t* rdb);
MKDB_API uint64_t    mkdb_rdb_recovered_count(const mkdb_rdb_t* rdb);
MKDB_API int         mkdb_rdb_flush_to_hdb(mkdb_rdb_t* rdb, const char* hdb_root, const char* date_str,
                                           const char* table_name, int build_parted, int dec64_price);

// ---------------- Date-Partitioned HDB API ----------------
MKDB_API mkdb_hdb_t* mkdb_hdb_open(const char* root_dir, const char* table_name);
MKDB_API void        mkdb_hdb_close(mkdb_hdb_t* hdb);
MKDB_API uint64_t    mkdb_hdb_partition_count(const mkdb_hdb_t* hdb);
MKDB_API uint64_t    mkdb_hdb_total_rows(const mkdb_hdb_t* hdb);
MKDB_API int         mkdb_hdb_aggregate(const mkdb_hdb_t* hdb, const char* date_from, const char* date_to,
                                        const char* sym_filter, int backend, mkdb_agg_c* out,
                                        uint64_t* out_scanned, uint64_t* out_pruned);

#ifdef __cplusplus
}
#endif
