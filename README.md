# mkdb — Mini-kdb+ Columnar Time-Series Engine with AVX2 SIMD Vectorization

A bare-metal, zero-dependency C++17 columnar tick database modeled after kdb+ and ClickHouse. It uses zero-copy memory-mapped files (`MapViewOfFile` on Windows, `mmap` on POSIX), SIMD-BP256 delta/FOR bit-packing, dictionary-encoded symbols, Decimal64 scaled-price storage, zone-map pruning, parted (`` `p# ``) symbol slicing, a persistent worker thread pool, and hand-crafted AVX2 + FMA + BMI2 intrinsics (with a compile-guarded AVX-512F target).

## Highlights

- **Zero-Copy Memory-Mapped Columnar Store**: Page-aligned (`4096B`), cache-line-aligned (`64B`) column files (`128B` header, `32B` `BlockMeta`, `16B` per-block `ZoneMapEntry` for `1024`-row blocks).
- **SIMD-BP256 Delta, FOR, Dictionary & Decimal64 Compression**:
  - `DELTA_FOR_BP`: Block-wise sequential delta + Frame-of-Reference + 4-lane striped BP256 bit-packing (`0..64` exact bits, decoded via branchless AVX2 shifts + 6-instruction horizontal `int64` prefix sum).
  - `FOR_BP`: Block-wise Frame-of-Reference + BP256 bit-packing (trade volumes, sizes, and Decimal64 `price_cents`).
  - `DOD_FOR_BP`: Delta-of-Delta + FOR + BP256.
  - `DICT`: Dictionary-encoded ticker symbols (`uint8` ≤256, `uint16` ≤65,536, `uint32` otherwise).
  - **Decimal64 (`trades_dec`)**: Scaled `int64` cents (`scale=0.01`, `FOR_BP`) shrinking `price.col` from **800 MB → 217 MB (3.68×)** and the whole 100M-row table from **3,300 MB → 867 MB (3.81×)**.
  - **Parted attribute (`` `p# ``, `trades_parted`)**: Sorted by `(sym, ts)` with O(1) per-symbol slice lookup (`AAPL` VWAP runs in **2.69 ms** over 100M logical rows!).
- **Multi-Backend SIMD & Persistent Thread Pool**:
  - `scalar`: Strict scalar C++ (`-O3 -fno-tree-vectorize -fno-tree-slp-vectorize`, **0** `ymm`/`vfmadd`/`vpcmpeqb` instructions verified via `objdump`).
  - `autovec`: Idiomatic C++ compiled with `-O3 -march=native`.
  - `avx2`: Hand-crafted AVX2 + FMA + BMI2 intrinsics — 32-symbol/cycle `vpcmpeqb`, branchless 64-bit SIMD lane-accumulator predicate counting (beating GCC auto-vec), 4× unrolled FMA VWAP, zero-mask fused `sym=='X'` + lazy block decode, L1-resident block-prefix rolling VWAP with 4-wide `_mm256_div_pd`, 4-wide affine prefix-scan EMA, and batched `aj` analytics.
  - `avx512`: Compile-guarded `#if defined(__AVX512F__) && defined(__AVX512DQ__)` target for Xeon/Zen4 hosts (falls back cleanly to AVX2 on Alder Lake).
  - `mt_avx2`: **Persistent `ThreadPool`** (zero per-query `std::thread` spawn overhead) parallelizing **scans, filters, fused multi-agg (`stddev` + `vwap`), `rolling_vwap`, `ema` (1-pass overlap for large `alpha` + exact 2-pass affine scan for tiny `alpha`), bar-aligned `ohlcv`, `twap`, and time-partitioned `asof_join` with exact backward symbol warm-up**.
- **Domain-Specific Time-Series Query Evaluator (CLI & REPL)**:
  - **Fused single-pass multi-aggregate planner**: `SELECT count(), min(price), max(price), avg(price), stddev(price), vwap() FROM trades` executes in **1** MT-AVX2 pass (`41.3 ms`).
  - Supports SQL-like and q-style shorthand: `vwap()`, `twap()`, `stddev()`, `rolling_vwap(100)`, **time-based** `rolling_vwap(5s)`, `ema(0.05)`, `ohlcv(1m) BY sym`, `aj(trades, quotes[, tolerance])` (e.g. `aj(trades, quotes, 500ms)`), `IN (...)`, `BETWEEN`, `AND` / `OR` predicates, `\explain`, `\mode`, `\schema`.

## Build, Test & Run

```powershell
# 1. Build mkdb.exe, mkdb_bench.exe, mkdb_tests.exe
powershell -ExecutionPolicy Bypass -File build.ps1

# 2. Run C++ unit tests (5 suites) + Pandas/NumPy differential parity suite
.\bin\mkdb_tests.exe
python tests\test_pandas_parity.py

# 3. Generate 100M trades + 20M quotes (+ optional --parted and --scaled-price)
.\bin\mkdb.exe --generate --data data --rows 100000000 --quotes 20000000 --syms 100 --parted --scaled-price

# Or add trades_parted + trades_dec to an existing data/trades directory:
.\bin\mkdb.exe --build-extras --data data --parted --scaled-price

# 4. Run queries or launch interactive REPL
.\bin\mkdb.exe --data data --backend mt --exec "SELECT count(), min(price), max(price), avg(price), stddev(price), vwap() FROM trades"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT vwap() FROM trades_parted WHERE sym = 'AAPL'"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT vwap() FROM trades_dec"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT twap() FROM trades"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT rolling_vwap(5s) FROM trades WHERE sym = 'AAPL'"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT ohlcv(1m) FROM trades WHERE sym = 'AAPL' LIMIT 10"
.\bin\mkdb.exe --data data --backend mt --exec "SELECT count(), avg_spread() FROM aj(trades, quotes, 5ms)"
.\bin\mkdb.exe --data data --backend mt   # interactive REPL (\schema, \mode, \explain, \cpu, \quit)

# 5. Reproduce full 100M-row benchmarks + chart
python bench\run_benchmarks.py --iters 5 --py-iters 3
```

## Storage & Compression (100M Trades + 20M Quotes)

| Table | Rows | Raw MB | Disk MB | Ratio | Layout / Notable Columns |
|---|---:|---:|---:|---:|---|
| `trades` | 100M | 3,300.00 | **1,451.56** | **2.27×** | `ts` `DELTA_FOR_BP` 3.30× (19.0b), `sym` `DICT` 7.88× (1B), `price` `RAW double`, `volume` `FOR_BP` 3.91× (16b) |
| `trades_dec` | 100M | 3,300.00 | **867.19** | **3.81×** | Same as `trades`, plus Decimal64 `price_cents FOR_BP` **3.68×** (800 MB → 217.19 MB) |
| `trades_parted` | 100M | 3,300.00 | **1,556.59** | **2.12×** | Sorted by `(sym, ts)` with `` `p# `` per-symbol range index |
| `quotes` | 20M | 960.00 | **463.75** | **2.07×** | `ts` 2.86×, `sym` 7.88×, `bid`/`ask` `RAW double`, `bid_sz`/`ask_sz` 4.79× |

## 100M-Row Benchmark Results (v2)

![Benchmark Chart](bench/benchmark_chart.png)

> **CPU / Clock note**: Measured on **13th Gen Intel Core i5-13420H** (12 logical threads, Alder Lake: AVX2/FMA/BMI1/BMI2; no AVX-512). During the v2 run the laptop stayed near its ~1.45 GHz power-save clock (`1T DRAM ceiling = 9.86 GB/s`, `MT = 24.81 GB/s`, vs `20.65 / 31.41 GB/s` during v1 boost). All backends below were measured back-to-back at the same clock so all comparisons are apples-to-apples.

| Query (100M Trades) | Pandas (ms) | NumPy (ms) | Scalar C++ (ms) | AutoVec C++ (ms) | AVX2 1T (ms) | MT-AVX2 (ms) | Best vs Scalar / Pandas | Best Logical (Physical) BW |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `q1_price_stats` | 771.58 | 213.53 | 300.83 | 312.51 | 96.37 | **32.90** | **9.14× / 23.5×** | 24.32 (24.32) GB/s |
| `q2_filter_price_gt` | 211.03 | 112.31 | 180.38 | 91.97 | **88.08** | **33.14** | **5.44× / 6.4×** | 24.14 (24.14) GB/s |
| `q3_filter_sym_dict` (`uint8`) | 152.19 | 61.85 | 116.25 | 48.87 | 11.98 | **4.48** | **25.9× / 34.0×** | 178.51 (22.31) GB/s |
| `q4_ts_delta_scan` (`DELTA_FOR_BP`) | — | — | 144.17 | — | 55.04 | **14.18** | **10.2× / —** | 56.43 (17.08) GB/s |
| `q5_ts_between_zm` (zone-map) | — | — | 0.08 | — | **0.07** | 0.18 | **13,624 q/s** | 10,899 (3,300) GB/s* |
| `q6_global_vwap` | 658.36† | 527.19† | 140.28 | 173.13 | 136.62 | **31.34** | **4.48× / 21.0×** | 51.05 (32.05) GB/s |
| `q7_filtered_vwap_sym` (`AAPL`, time-sort) | — | — | 215.63 | — | 162.86 | **51.53** | **4.18× / —** | 46.58 (21.44) GB/s |
| `q14_parted_aapl_vwap` (`AAPL`, `` `p# ``) | — | — | — | — | — | **2.69** | **80.2× vs q7 scalar** | 893.39 (26.93) GB/s* |
| `q15_dec64_vwap` (`trades_dec`, 3.81×) | — | — | — | — | 168.10 | **52.42** | **19.1 q/s** | 30.52 (8.05) GB/s |
| `q8_rolling_vwap_100` | 7,855.56‡ | 3,529.43‡ | 529.96 | — | 337.13 | **73.17** | **7.24× / 107.4×** | 21.87 (13.73) GB/s |
| `q9_ema_005` (affine parallel) | 1,724.81‡ | — | 366.47 | 415.17 | 128.52 | **30.85** | **11.9× / 55.9×** | 25.93 (25.93) GB/s |
| `q10_ohlcv_1s` (23,400 bars) | 4,547.03‡ | — | 582.80 | — | 220.99 | **51.12** | **11.4× / 88.9×** | 46.94 (24.39) GB/s |
| `q11_asof_join` (100M × 20M) | 13,207.44‡ | — | 1,613.41 | — | 1,192.21 | **223.84** | **7.21× / 59.0×** | 13.58 (6.88) GB/s |
| `q12_fused_multi_agg` (6 agg + `stddev`) | — | — | 388.48 | — | 170.16 | **41.31** | **9.40× / —** | 38.73 (24.32) GB/s |
| `q13_twap` | — | — | — | — | 346.42 | **79.72** | **12.5 q/s** | 20.07 (13.07) GB/s |

Notes: `*` logical throughput reflects pruned blocks (`q5` zone-map skip, `q14` `` `p# `` range slice); `†` 100M rows in 10M-row chunks; `‡` measured on 5M rows (`2M × 400k` for `merge_asof`) and linearly scaled to 100M.

### Key v1 → v2 Improvements

- **`q2_filter_price_gt` 1T AVX2**: Fixed `movemask`+`popcnt` stall with branchless 64-bit SIMD lane accumulators → now beats GCC AutoVec (`88.08 ms` vs `91.97 ms`).
- **`q5_ts_between_zm` MT-AVX2**: Persistent `ThreadPool` cut thread-spawn latency **4.2×** (`0.76 ms` → `0.18 ms`).
- **`q7` → `q14` (`` `p# `` parted)**: Zero-mask fused scan (`51.53 ms`) and `` `p# `` partition slicing (**`2.69 ms`** — **19.2×** faster than time-sorted MT).
- **Parallelized `q8` / `q9` / `q10` / `q11`**: Rolling VWAP `398 → 73 ms` (**5.4×**), EMA `169 → 31 ms` (**5.5×**), OHLCV `215 → 51 ms` (**4.2×**), Asof Join `1,118 → 224 ms` (**5.0×**).
- **Fused multi-aggregate planner**: CLI `count + min + max + avg + stddev + vwap` dropped from 4 passes (`559 ms` v1) to 1 pass (`41.3 ms` warm MT-AVX2).

## Correctness Verification

- `bin/mkdb_tests.exe`: **5/5 passed** — BP256 roundtrips (`bw = 0..64` + tails), scalar/autovec/AVX2/MT parity, rolling VWAP vs naive O(N·W), parallel EMA (both 1-pass overlap `alpha=0.05` and exact 2-pass affine `alpha=0.0001`), parallel OHLCV, parallel `aj` (with and without `tolerance_ns`, identity and reversed symbol dicts), `stddev`, `twap`, time-based `rolling_vwap(5s)`, `OR` predicates, fused multi-agg planner, parted (`` `p# ``) parity, and Decimal64 parity.
- `tests/test_pandas_parity.py`: **PASS** against real `pandas.merge_asof` (unlimited & `tolerance=10s`), `Series.std(ddof=0)`, `Series.ewm`, `rolling(50)`, **time-based `rolling("50s", closed="both")`**, and `groupby` OHLCV.
- Raw benchmark data & tables live in [bench/full_results.json](bench/full_results.json) and [bench/REPORT.md](bench/REPORT.md).
