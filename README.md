# mkdb — Mini-kdb+ Columnar Time-Series Engine with AVX2 SIMD Vectorization

[![CI](https://github.com/pradhuman4400/mini-kdb-/actions/workflows/ci.yml/badge.svg)](https://github.com/pradhuman4400/mini-kdb-/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A zero-dependency C++17 columnar tick database modeled after kdb+ and ClickHouse. Combines zero-copy memory-mapped storage (`MapViewOfFile` / `mmap`), SIMD-BP256 delta/FOR bit-packing, dictionary-encoded symbols, Decimal64 scaled prices, `` `p# `` parted slicing, a persistent worker thread pool, **hand-crafted AVX2 + FMA + BMI2 intrinsics**, **WAL-backed RDB ingest with crash recovery**, **date-partitioned HDB (`YYYY.MM.DD/trades`)**, and **zero-copy Python + Apache Arrow C Data Interface bindings**.

## Highlights

- **Zero-Copy Columnar Storage + Compression**:
  - Page-aligned (`4096B`), cache-line-aligned (`64B`) column files (`128B` header, `32B` `BlockMeta`, `16B` per-block `ZoneMapEntry`, `1024` rows/block).
  - `DELTA_FOR_BP` (branchless AVX2 unpack + 6-op horizontal `int64` prefix sum), `FOR_BP`, `DOD_FOR_BP`, `DICT` (`uint8`/`uint16`/`uint32`), optional **Decimal64** (`price_cents FOR_BP` **3.68×**; whole 100M-row table **3.81×**, `3,300 MB → 867 MB`), and `` `p# `` parted attribute slicing (`AAPL` VWAP in **2.18 ms**).
- **Multi-Backend SIMD & Persistent Thread Pool**:
  - `scalar` (`-fno-tree-vectorize`, CI-verified **0** `ymm`/`vfmadd`/`vpcmpeqb` instructions), `autovec`, `avx2` (hand-crafted AVX2/FMA/BMI2), `avx512` (compile-guarded, CI-verified with `-mavx512f -mavx512dq -mavx512bw -mavx512vl`), and `mt_avx2` via a persistent `ThreadPool` (with explicit `mkdb_shutdown()` avoiding Windows DLL loader-lock deadlocks).
  - Zero-mask fast paths for `count`, `price > thr`, `sym = 'X'`, fused single-pass multi-aggregate (`count` + `min` + `max` + `avg` + shifted `stddev` + `vwap`), L1-resident block-prefix rolling VWAP, exact 2-pass affine parallel EMA, bar-aligned OHLCV, `twap()`, time-based `rolling_vwap(5s)`, and time-partitioned parallel `asof_join` with optional `tolerance_ns`.
- **WAL Ingest & Date-Partitioned HDB**:
  - `RdbTable` backed by a checksummed (`FNV-1a`), self-framing append-only binary WAL (`os_fsync` / `_commit`). Replay stops cleanly at any torn/corrupted tail record and checkpoints on `flush_to_hdb(root, "YYYY.MM.DD", ...)`.
  - `Hdb` scans `YYYY.MM.DD/trades` partitions with date-range partition pruning, Chan's parallel variance merge across days, and `` `p# `` per-symbol slicing.
- **Lock-Free Multi-Producer Ingestion (`LockFreeIngest`)**:
  - Integrates a C++17 port of the bounded Vyukov MPMC ring buffer from [Lock-free-ring-buffer](https://github.com/pradhuman4400/Lock-free-ring-buffer) (`include/mkdb/mpmc_ring_buffer.hpp`): strict `acquire`/`release`/`relaxed` memory ordering (zero `seq_cst`) and 64-byte cache-line-isolated cells to eliminate false sharing.
  - Dedicated committer thread drains batches into `RdbTable`/WAL and publishes immutable `std::shared_ptr<const LiveSnapshot>` updates via atomic load/store, so concurrent readers inspect live VWAP/min/max/count with zero writer stalls.
- **UDP / ITCH 5.0 / PCAP Feed-Handler Bridge (`FeedIngestBridge`)**:
  - Self-contained C++17 wire-compatible bridge for [udp-binary-feed-handler](https://github.com/pradhuman4400/udp-binary-feed-handler) (`a3331f0`): MoldUDP64 20B framing (heartbeats, EOS, dedup, gap detection), both **official NASDAQ TotalView-ITCH 5.0** (48-bit BE timestamps, all 23 message types, `'F'` w/ MPID, `'C'` w/ Price, `'D'` Delete) and simplified ITCH wire (`'S'/'A'/'X'/'U'/'E'/'P'`), plus zero-dependency libpcap parsing (LE/BE, Ethernet II + up to two 802.1Q/QinQ VLAN tags + IPv4 + UDP).
  - Active-order tracker resolves `'E'` Order Executed messages (which carry no symbol/price on the wire) before pushing into `LockFreeIngest` (`MPMC ring → WAL → SIMD HDB`). Verified byte-for-byte against `udp-binary-feed-handler`'s `sample.pcap` (**2,001** frames, **20,003** msgs: `A/F=8470 E=1399 C=1186 P=964 X=2743 D=2827 U=2411`, `malformed=0`, `unmatched_execs=0`, **3,549** trades ingested in **10.81 ms**, `vwap=184.024`, queried from parted HDB in **0.039 ms**).
- **Multi-Client TCP Binary IPC Server & Python `Client` (`MKIP` v1 & v2)**:
  - Zero-dependency cross-platform WinSock2/POSIX TCP server (`mkdb --serve --host 127.0.0.1 --port 5000 --max-clients 16`) serving concurrent keep-alive connections (per-client worker thread, `shutdown()`-based race-free stop, `TCP_NODELAY`).
  - Supports **both** `MKIP` v1 JSON (`client.query()`) and **`MKIP` v2 lossless binary columnar wire framing** (`client.query_binary()` — raw little-endian IEEE-754 `float64` / `int64` arrays decoded via `np.frombuffer` with zero decimal rounding).
- **Zero-Copy C ABI, Python & Arrow C Data Interface**:
  - `mkdb_c.dll` / `libmkdb_c.so` exposes zero-copy read-only NumPy views (`tbl.column_numpy("price")`), official Apache Arrow C Data Interface structs (`ArrowSchema` + `ArrowArray`, zero compile-time dependency on `libarrow`), vectorized analytics, SQL/DSL JSON queries, `Rdb`, and `Hdb`.
- **Feed Edge-Case Tests, Linux CI & Sanitizers**:
  - `mkdb_tests` covers **9 suites** including real-world feed quirks (timestamp ties, trading halts skipping empty OHLCV bars, single-tick symbols, symbols absent from quotes, `tolerance_ns = 0`, negative-delta out-of-order `DELTA_FOR_BP`), concurrent multi-client `MKIP` v1/v2 IPC, and end-to-end live UDP & 802.1Q VLAN PCAP → `LockFreeIngest` → HDB.
  - GitHub Actions runs **GCC + Clang** builds, **ASan + UBSan** leak/UB checks, **TSan** race detection (covering `LockFreeIngest`, `ThreadPool`, multi-client `IpcServer`, and `UdpFeedReceiver`), **AVX-512 compile check**, **scalar TU disassembly guard**, C++ unit/integration tests, Pandas parity, and Python bindings + multi-client IPC `Client` tests on every push.

## Peer Engine Benchmark (100M Rows)

![Peer Comparison](bench/peer_comparison.png)

> All engines measured back-to-back in the same process (`python bench/bench_peers.py`) on identical 100M-row zero-copy mmap arrays (`i5-13420H`, 12 logical threads, 2.1 GHz base/turbo). **Fairness note**: `mkdb` is a specialized, schema-known tick engine with pre-sorted monotonic timestamps and dictionary-encoded `uint8` symbols; DuckDB and Polars are full general-purpose relational/dataframe engines supporting arbitrary schemas, strings, nulls, and complex SQL.

| Query (100M Trades) | Pandas 2.2 | NumPy 2.5 | DuckDB 2.0 | Polars 2.2 | `mkdb` MT-AVX2 | Speedup vs Polars / DuckDB / Pandas |
|---|---:|---:|---:|---:|---:|---|
| `q1_price_stats_std` (5 agg) | 2,445.15 ms | 827.67 ms | 176.72 ms | 115.22 ms | **22.41 ms** | **5.1× / 7.9× / 109×** |
| `q2_filter_price_gt` | 117.56 ms | 71.53 ms | 69.02 ms | 49.24 ms | **23.23 ms** | **2.1× / 3.0× / 5.1×** |
| `q3_filter_sym_dict` (`uint8`) | 72.38 ms | 35.47 ms | 24.40 ms | 6.22 ms | **3.31 ms** | **1.9× / 7.4× / 21.9×** |
| `q6_global_vwap` | 463.12 ms‡ | 289.24 ms‡ | 74.83 ms‡ | 228.89 ms‡ | **30.84 ms** | **7.4× / 2.4× / 15.0×** |
| `q7_sym_vwap_aapl` (time-sort) | — | — | 74.39 ms‡ | 100.65 ms‡ | **27.42 ms** | **3.7× / 2.7× / —** |
| `q7_sym_vwap_parted` (`` `p# ``) | — | — | 74.39 ms‡ | 100.65 ms‡ | **2.18 ms** | **46.2× / 34.1× / —** |
| `q10_ohlcv_1s` (23,400 bars) | — | — | 459.54 ms‡ | 491.61 ms‡ | **41.69 ms** | **11.8× / 11.0× / —** |
| `q11_asof_join` (100M × 20M) | 6,888.85 ms† | — | 5,595.33 ms† | 811.21 ms† | **114.16 ms** | **7.1× / 49.0× / 60.3×** |

Notes: `‡` scaled from 10M rows decoded directly from `mkdb`; `†` scaled from `2M × 400k` rows to avoid laptop swap. Full internal backend breakdown (Scalar vs AutoVec vs AVX2 vs MT-AVX2, codecs, rolling VWAP, EMA, TWAP, Decimal64) is in [bench/REPORT.md](bench/REPORT.md), [bench/full_results.json](bench/full_results.json), and [bench/benchmark_chart.png](bench/benchmark_chart.png).

## Quickstart

### Build & Test

```powershell
# Windows (MSYS2 GCC 14+) — builds mkdb.exe, mkdb_bench.exe, mkdb_tests.exe, mkdb_c.dll
powershell -ExecutionPolicy Bypass -File build.ps1
.\bin\mkdb_tests.exe
python tests\test_pandas_parity.py
python tests\test_python_bindings.py
```

```bash
# Linux (GCC or Clang)
make -j$(nproc) all lib avx512-check
make test
python3 tests/test_pandas_parity.py
python3 tests/test_python_bindings.py

# ASan + UBSan leak & UB check
make asan && ASAN_OPTIONS=detect_leaks=1 ./bin/mkdb_tests_asan

# ThreadSanitizer check (lock-free ingest, ThreadPool, IPC server)
make tsan && TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1 ./bin/mkdb_tests_tsan
```

### Generate 100M Rows & Run Queries

```powershell
# Generate 100M trades + 20M quotes (+ parted `p#` and Decimal64 tables)
.\bin\mkdb.exe --generate --data data --rows 100000000 --quotes 20000000 --syms 100 --parted --scaled-price

# CLI / REPL queries
.\bin\mkdb.exe --data data --backend mt --exec "SELECT count(), min(price), max(price), avg(price), stddev(price), vwap() FROM trades"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT vwap() FROM trades_parted WHERE sym = 'AAPL'"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT count(), avg_spread() FROM aj(trades, quotes, 5ms)"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT ohlcv(1m) FROM trades WHERE sym = 'AAPL' LIMIT 10"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT rolling_vwap(5s) FROM trades WHERE sym = 'AAPL'"
.\bin\mkdb.exe --hdb my_hdb --from 2026.12.24 --to 2026.12.25 --sym AAPL --backend mt

# Start multi-client TCP binary IPC server (MKIP v1 JSON / v2 lossless binary)
.\bin\mkdb.exe --serve --data data --host 127.0.0.1 --port 5000 --max-clients 16

# Replay real NASDAQ ITCH 5.0 / MoldUDP64 PCAP capture -> MPMC ring -> WAL -> parted HDB
.\bin\mkdb.exe --replay-pcap path\to\sample.pcap --wal feed.wal --hdb feed_hdb --date 2026.12.25 --parted

# Benchmarks
python bench\run_benchmarks.py --iters 5 --py-iters 3   # Scalar/AutoVec/AVX2/MT + codecs + NumPy/Pandas
python bench\bench_peers.py                             # mkdb vs DuckDB vs Polars vs NumPy vs Pandas
```

### Python Zero-Copy Bindings, Arrow Export, WAL & HDB

```python
import sys, ctypes
sys.path.insert(0, "python")
import mkdb

# 1. Live WAL-backed ingest -> crash-safe recovery -> flush to date-partitioned HDB
rdb = mkdb.Rdb("live.wal", recover=True)
rdb.insert(1798191000_000_000_000, "AAPL", 225.50, 100, side=1)
rdb.sync()
rdb.flush_to_hdb("hdb", "2026.12.25", table_name="trades", parted=True, dec64=False)

# 2. Cross-day partition-pruned HDB query
hdb = mkdb.Hdb("hdb", "trades")
print(hdb.aggregate(date_from="2026.12.24", date_to="2026.12.25", sym="AAPL", backend="mt"))

# 3. Zero-copy mmap -> NumPy & Arrow C Data Interface
with mkdb.Table.open("data/trades") as tbl:
    price = tbl.column_numpy("price")           # read-only zero-copy ndarray over mmap
    schema, arr = tbl.export_arrow_c("price")   # zero-copy ArrowArray (buffers[1] == price.ctypes.data)
    arr.release(ctypes.byref(arr))
    schema.release(ctypes.byref(schema))
    print(tbl.full_agg(with_vol=True, backend="mt"))
    print(tbl.vwap("AAPL", backend="mt"))

# 4. Persistent keep-alive TCP binary IPC query (MKIP v1 JSON + v2 lossless binary)
with mkdb.Client("127.0.0.1", 5000) as client:
    print(client.query("SELECT count(), vwap() FROM trades", backend="mt"))          # v1 JSON
    print(client.query_binary("SELECT count(), vwap() FROM trades", backend="mt"))   # v2 raw float64/int64 NumPy arrays
```

## Scope & Current Limitations

- **Specialized tick engine, not a general-purpose SQL engine**: supports domain-specific tick analytics (`aj`, `ohlcv`, `rolling_vwap`, `ema`, `twap`, `vwap`, fused aggregates, simple `WHERE` predicates with `AND`/`OR`/`IN`/`BETWEEN`). General relational joins, arbitrary SQL expressions, nulls, and variable-length strings are intentionally out of scope.
- **Feed-handler transport scope**: `FeedIngestBridge` + `UdpFeedReceiver` provides wire-level MoldUDP64/ITCH 5.0/PCAP compatibility (dedup, gap detection, heartbeats, EOS), while full A/B multicast arbitration and TCP SoupBinTCP gap-fill recovery remain in [udp-binary-feed-handler](https://github.com/pradhuman4400/udp-binary-feed-handler).
- **Single-node engine**: no replication, auth/TLS, or unified query spanning unflushed live RDB rows and historical HDB partitions in a single SQL statement.

## License

MIT — see [LICENSE](LICENSE).
