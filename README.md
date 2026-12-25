# mkdb — Mini-kdb+ Columnar Time-Series Engine with AVX2 SIMD Vectorization

A bare-metal, zero-dependency C++17 columnar tick database modeled after kdb+ and ClickHouse. It uses zero-copy memory-mapped files (`MapViewOfFile` on Windows, `mmap` on POSIX), SIMD-BP256 delta/FOR bit-packing, dictionary-encoded symbols, zone-map pruning, parted (`` `p# ``) symbol slicing, and hand-crafted AVX2 + FMA + BMI2 intrinsics (with a compile-guarded AVX-512F target).

## Highlights

- **Zero-Copy Memory-Mapped Columnar Store**: Each column is stored as a page-aligned (`4096B`), cache-line-aligned (`64B`) file with a `128B` header, optional `32B` `BlockMeta` table, and compact `16B` per-block `ZoneMapEntry` array (`1024` rows/block).
- **SIMD-BP256 Delta & FOR Compression**:
  - `DELTA_FOR_BP`: Block-wise sequential delta + Frame-of-Reference + 4-lane striped BP256 bit-packing (exact bit width `0..64`, decoded via branchless AVX2 shifts + 6-instruction horizontal `int64` prefix sum).
  - `FOR_BP`: Block-wise Frame-of-Reference + BP256 bit-packing (ideal for trade volumes/sizes).
  - `DOD_FOR_BP`: Delta-of-Delta + FOR + BP256 (for near-regular timestamps).
  - `DICT`: Dictionary-encoded ticker symbols (`uint8` for ≤256 symbols, `uint16` for ≤65,536, `uint32` otherwise).
  - Optional kdb+-style **parted attribute (`` `p# ``)** builder sorting by `(sym, ts)` with O(1) per-symbol range lookup.
- **Honest Multi-Backend Vectorization** (dispatched via runtime CPUID detection):
  - `scalar`: Strict scalar C++ baseline compiled with `-O3 -fno-tree-vectorize -fno-tree-slp-vectorize` (verified **0** `ymm`/`vfmadd`/`vpcmpeqb` instructions via `objdump`).
  - `autovec`: Plain C++ loops compiled with `-O3 -march=native` (**67** vector instructions).
  - `avx2`: Hand-crafted AVX2 + FMA + BMI2 intrinsics (**1,012** vector instructions), including 32-symbol/cycle `vpcmpeqb`, 4x unrolled FMA VWAP, branchless `movemask` + `_tzcnt_u64`/`_blsr_u64` bitmask compaction, L1-resident block-prefix rolling VWAP with 4-wide `_mm256_div_pd`, and single-series **4-wide affine prefix-scan EMA**.
  - `avx512`: Compile-guarded `#if defined(__AVX512F__) && defined(__AVX512DQ__)` target for Xeon/Zen4 hosts (falls back cleanly to AVX2 on Alder Lake).
  - `mt_avx2`: Multi-threaded AVX2 across hardware threads.
- **Domain-Specific Time-Series Query Evaluator (CLI & REPL)**: Supports SQL-like and q-style shorthand for filtered aggregations, fused `VWAP`, `rolling_vwap(W)`, `ema(alpha)`, division-free `ohlcv(bar)` (tape-wide or `BY sym`), and linear O(N+M) dense-array `asof join` (`aj(trades, quotes)`) with independent dictionary remapping.

## Project Layout

```text
├── build.ps1 / Makefile          # Native GCC 14 build scripts (separate scalar/autovec/avx2 flags)
├── include/mkdb/                 # Public C++17 headers (types, platform, cpu_features, codec, column, table, kernels, query, generator)
├── src/                          # Modular engine implementation (strictly separated scalar, autovec, avx2, avx512, mt TUs)
├── tests/
│   ├── test_main.cpp             # C++ unit & property tests (all bit widths 0..64, tails, kernels, DSL, aj, ohlcv, parted)
│   └── test_pandas_parity.py     # Differential parity suite against real Pandas/NumPy
├── bench/
│   ├── run_benchmarks.py         # Runs mkdb_bench + NumPy + Pandas, outputs JSON, REPORT.md, PNG
│   ├── full_results.json         # Raw measured timings and metadata
│   ├── REPORT.md                 # Auto-generated markdown tables
│   └── benchmark_chart.png       # Multi-panel comparison chart
└── data/                         # Generated 100M trades + 20M quotes columnar tables (~1.92 GB compressed)
```

## Build, Test & Run

```powershell
# 1. Build mkdb.exe, mkdb_bench.exe, mkdb_tests.exe
powershell -ExecutionPolicy Bypass -File build.ps1

# 2. Run C++ unit tests + Pandas/NumPy parity suite
.\bin\mkdb_tests.exe
python tests\test_pandas_parity.py

# 3. Generate 100M trades + 20M quotes (streams in ~9.4s, <30 MB RAM)
.\bin\mkdb.exe --generate --data data --rows 100000000 --quotes 20000000 --syms 100

# 4. Run queries or launch interactive REPL
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT count(), min(price), max(price), avg(price), vwap() FROM trades"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT ohlcv(1m) FROM trades WHERE sym = 'AAPL' LIMIT 10"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT ohlcv(5s) BY sym FROM trades LIMIT 10"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT rolling_vwap(100) FROM trades WHERE sym = 'AAPL'"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT ema(0.05) FROM trades WHERE sym = 'AAPL'"
.\bin\mkdb.exe --data data --backend avx2 --exec "SELECT count(), avg_spread(), avg_eff_half() FROM aj(trades, quotes)"
.\bin\mkdb.exe --data data --backend avx2   # interactive REPL (\schema, \mode, \explain, \cpu, \quit)

# 5. Reproduce full 100M-row benchmarks + chart
python bench\run_benchmarks.py --iters 5 --py-iters 3
```

## Storage & Compression (100M Trades + 20M Quotes)

- **CPU**: 13th Gen Intel(R) Core(TM) i5-13420H (12 threads, Alder Lake: AVX2, FMA, BMI1, BMI2; no AVX-512)
- **Peak DRAM read ceiling** (128 MB buffer sum): `20.65 GB/s` (1T AVX2), `31.41 GB/s` (MT AVX2 12T)

| Table | Column | Type | Encoding | Raw MB | Disk MB | Ratio | Notes |
|---|---|---|---|---:|---:|---:|---|
| `trades` (100M) | `ts` | `timestamp_ns` | `DELTA_FOR_BP` | 800.00 | 242.19 | **3.30×** | 19.0 bits/row (near Shannon limit for 234 µs avg dt) |
| `trades` (100M) | `sym` | `symbol` | `DICT` | 800.00 | 101.56 | **7.88×** | 100 tickers, 1B codes |
| `trades` (100M) | `price` | `double` | `RAW` | 800.00 | 801.56 | 1.00× | Native IEEE-754 SIMD scans |
| `trades` (100M) | `volume` | `int64` | `FOR_BP` | 800.00 | 204.69 | **3.91×** | 16.0 bits/row |
| `trades` (100M) | `side` | `uint8` | `RAW` | 100.00 | 101.56 | 0.98× | 1B/row + zone map |
| **`trades` total** | — | — | — | **3,300.00** | **1,451.56** | **2.27×** | Page-aligned mmap |
| **`quotes` total** (20M) | — | — | — | **960.00** | **463.75** | **2.07×** | `ts` 2.86×, `sym` 7.88×, sizes 4.79× |

### BP256 Codec Decode Throughput (4M Rows, L1-Resident Block Decode)

| Column | Encoding | Bits/row | Ratio | Scalar GB/s | AVX2 GB/s | Speedup |
|---|---|---:|---:|---:|---:|---:|
| `timestamps_ns` | `FOR_BP` | 28.37 | 2.26× | 10.68 | **24.34** | 2.28× |
| `timestamps_ns` | `DELTA_FOR_BP` | 19.38 | 3.30× | 10.25 | **19.56** | 1.91× |
| `timestamps_ns` | `DOD_FOR_BP` | 20.63 | 3.10× | 10.11 | **14.90** | 1.47× |
| `volumes_i64` | `FOR_BP` | 16.38 | 3.91× | 11.00 | **21.94** | 1.99× |
| `volumes_i64` | `DELTA_FOR_BP` | 17.38 | 3.68× | 10.33 | **20.69** | 2.00× |
| `price_cents_i64` | `DELTA_FOR_BP` | 18.38 | 3.48× | 10.96 | **18.95** | 1.73× |
| `price_cents_i64` | `FOR_BP` | 17.38 | 3.68× | 10.90 | **36.48** | **3.35×** |

## 100M-Row Benchmark Results

![Benchmark Chart](bench/benchmark_chart.png)

| Query | Pandas (ms) | NumPy (ms) | Scalar C++ (ms) | AutoVec C++ (ms) | AVX2 1T (ms) | MT-AVX2 (ms) | Best Speedup vs Scalar / Pandas | Best Logical (Physical) BW |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `q1_price_stats` (sum/min/max) | 812.11 | 298.39 | 101.81 | 102.87 | **49.78** | **25.01** | **4.07× / 32.5×** | 31.99 (31.99) GB/s |
| `q2_filter_price_gt` | 156.63 | 95.45 | 72.28 | 47.01 | **71.00** | **22.83** | **3.17× / 6.9×** | 35.05 (35.05) GB/s |
| `q3_filter_sym_dict` (`uint8`) | 117.86 | 43.03 | 60.39 | 22.16 | **8.57** | **3.32** | **18.2× / 35.5×** | 240.78 (30.10) GB/s |
| `q4_ts_delta_scan` (`DELTA_FOR_BP`) | — | — | 266.44 | — | **108.61** | **13.97** | **19.1× / —** | 57.25 (17.33) GB/s |
| `q5_ts_between_zm` (zone-map skip) | — | — | 0.08 | — | **0.08** | 0.76 | 12,469 q/s | 9,975 (3,020) GB/s* |
| `q6_global_vwap` | 669.98† | 433.75† | 249.94 | 173.45 | **131.18** | **28.05** | **8.91× / 23.9×** | 57.05 (35.82) GB/s |
| `q7_filtered_vwap_sym` (`AAPL`) | — | — | 494.91 | — | **144.49** | — | **3.43× / —** | 16.61 (7.65) GB/s |
| `q8_rolling_vwap_100` | 6,875.16‡ | 2,986.66‡ | 484.32 | — | **398.29** | — | **1.22× / 17.3×** | 4.02 (2.52) GB/s |
| `q9_ema_005` (affine prefix-scan) | 1,469.63‡ | — | 272.93 | 384.83 | **168.99** | — | **1.62× / 8.7×** | 4.73 (4.73) GB/s |
| `q10_ohlcv_1s` (23,400 bars) | 4,103.92‡ | — | 479.30 | — | **214.69** | — | **2.23× / 19.1×** | 11.18 (5.81) GB/s |
| `q11_asof_join` (100M × 20M) | 12,410.69‡ | — | 1,550.82 | — | **1,117.81** | — | **1.39× / 11.1×** | 2.72 (1.38) GB/s |

Notes:
- `*` `q5_ts_between_zm` skips interior/exterior 1,024-row blocks via `ZoneMapEntry` without decompressing payload bytes, so effective logical throughput reflects pruned data.
- `†` Measured on 100M rows in 10M-row RAM-safe chunks for NumPy/Pandas (raw `price` memmap + reused volume chunk).
- `‡` Host had ~2.9 GB free RAM at Python run time; Pandas/NumPy `rolling`, `ewm`, `groupby` were measured on 5M rows and linearly scaled to 100M; `merge_asof` was measured on 2M × 400k and scaled to 100M × 20M. Full raw details live in `bench/full_results.json` and `bench/REPORT.md`.

## Correctness Verification

- `bin/mkdb_tests.exe`: **4/4 passed** — roundtrip bit-exactness across all bit widths `0..64` and partial tails (`FOR_BP`, `DELTA_FOR_BP`, `DOD_FOR_BP`), `Scalar`/`AutoVec`/`AVX2`/`MT-AVX2` parity, rolling VWAP vs naive O(N·W) reference (`< 1e-10`), affine-scan EMA vs scalar (`< 1e-11`), OHLCV & `aj` (including reversed independent symbol dictionaries), DSL execution, and parted (`` `p# ``) table parity.
- `tests/test_pandas_parity.py`: **PASS** — differential match against `pandas.merge_asof(..., by='sym', on='ts', direction='backward')`, `Series.ewm(alpha=0.05, adjust=False).mean()`, `rolling(50)`, and `groupby` OHLCV.
- `objdump` verification: `kernels_scalar.o` = **0** `ymm`/`vfmadd`/`vpcmpeqb` instructions; `kernels_autovec.o` = **67**; `kernels_avx2.o` = **1,012**.
