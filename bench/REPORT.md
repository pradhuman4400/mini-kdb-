# mkdb Benchmark Report

- **CPU**: 13th Gen Intel(R) Core(TM) i5-13420H (12 logical threads)
- **Dataset**: 100,000,000 trades + 20,000,000 quotes
- **Peak DRAM read ceiling (128 MB sum)**: 20.65 GB/s (1T AVX2), 31.41 GB/s (MT AVX2)
- **AVX-512 compiled in**: False (host is Alder Lake AVX2+FMA+BMI2)

## Codec Compression & Decode Throughput

| Column | Encoding | Raw MB | Comp MB | Ratio | Bits/row | Scalar GB/s | AVX2 GB/s | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| timestamps_ns | FOR_BP | 32.00 | 14.19 | 2.26x | 28.37 | 10.68 | 24.34 | 2.28x |
| timestamps_ns | DELTA_FOR_BP | 32.00 | 9.69 | 3.30x | 19.38 | 10.25 | 19.56 | 1.91x |
| timestamps_ns | DOD_FOR_BP | 32.00 | 10.31 | 3.10x | 20.63 | 10.11 | 14.90 | 1.47x |
| volumes_i64 | FOR_BP | 32.00 | 8.19 | 3.91x | 16.38 | 11.00 | 21.94 | 1.99x |
| volumes_i64 | DELTA_FOR_BP | 32.00 | 8.69 | 3.68x | 17.38 | 10.33 | 20.69 | 2.00x |
| price_cents_i64 | DELTA_FOR_BP | 32.00 | 9.19 | 3.48x | 18.38 | 10.96 | 18.95 | 1.73x |
| price_cents_i64 | FOR_BP | 32.00 | 8.69 | 3.68x | 17.38 | 10.90 | 36.48 | 3.35x |

## Query Performance (100M Rows)

| Query | Backend | Median (ms) | Queries/sec | Logical GB/s | Physical GB/s | Notes |
|---|---|---:|---:|---:|---:|---|
| q1_price_stats | scalar | 101.81 | 9.82 | 7.86 | 7.86 | mean=525.2119 |
| q1_price_stats | autovec | 102.87 | 9.72 | 7.78 | 7.78 | mean=525.2119 |
| q1_price_stats | avx2 | 49.78 | 20.09 | 16.07 | 16.07 | mean=525.2119 |
| q1_price_stats | mt_avx2 | 25.01 | 39.99 | 31.99 | 31.99 | mean=525.2119 |
| q2_filter_price_gt | scalar | 72.28 | 13.84 | 11.07 | 11.07 | cnt=50274793 |
| q2_filter_price_gt | autovec | 47.01 | 21.27 | 17.02 | 17.02 | cnt=50274793 |
| q2_filter_price_gt | avx2 | 71.00 | 14.08 | 11.27 | 11.27 | cnt=50274793 |
| q2_filter_price_gt | mt_avx2 | 22.83 | 43.81 | 35.05 | 35.05 | cnt=50274793 |
| q3_filter_sym_dict | scalar | 60.39 | 16.56 | 13.25 | 1.66 | cnt=7201632 |
| q3_filter_sym_dict | autovec | 22.16 | 45.12 | 36.09 | 4.51 | cnt=7201632 |
| q3_filter_sym_dict | avx2 | 8.57 | 116.64 | 93.32 | 11.66 | cnt=7201632 |
| q3_filter_sym_dict | mt_avx2 | 3.32 | 300.98 | 240.78 | 30.10 | cnt=7201632 |
| q4_ts_delta_scan | scalar | 266.44 | 3.75 | 3.00 | 0.91 | cnt=100000000 |
| q4_ts_delta_scan | avx2 | 108.61 | 9.21 | 7.37 | 2.23 | cnt=100000000 |
| q4_ts_delta_scan | mt_avx2 | 13.97 | 71.57 | 57.25 | 17.33 | cnt=100000000 |
| q5_ts_between_zm | scalar | 0.08 | 12376.20 | 9900.99 | 2997.37 | cnt=49998511 |
| q5_ts_between_zm | avx2 | 0.08 | 12468.80 | 9975.06 | 3019.79 | cnt=49998511 |
| q5_ts_between_zm | mt_avx2 | 0.76 | 1321.18 | 1056.94 | 319.97 | cnt=49998511 |
| q6_global_vwap | scalar | 249.94 | 4.00 | 6.40 | 4.02 | vwap=525.2989 |
| q6_global_vwap | autovec | 173.45 | 5.77 | 9.22 | 5.79 | vwap=525.2989 |
| q6_global_vwap | avx2 | 131.18 | 7.62 | 12.20 | 7.66 | vwap=525.2989 |
| q6_global_vwap | mt_avx2 | 28.05 | 35.65 | 57.05 | 35.82 | vwap=525.2989 |
| q7_filtered_vwap_sym | scalar | 494.90 | 2.02 | 4.85 | 2.23 | vwap=395.5632 cnt=7201632 |
| q7_filtered_vwap_sym | avx2 | 144.49 | 6.92 | 16.61 | 7.65 | vwap=395.5632 cnt=7201632 |
| q8_rolling_vwap_100 | scalar | 484.32 | 2.06 | 3.30 | 2.07 | last=546.7303 |
| q8_rolling_vwap_100 | avx2 | 398.29 | 2.51 | 4.02 | 2.52 | last=546.7303 |
| q9_ema_005 | scalar | 272.93 | 3.66 | 2.93 | 2.93 | last=468.7912 |
| q9_ema_005 | autovec | 384.83 | 2.60 | 2.08 | 2.08 | last=468.7912 |
| q9_ema_005 | avx2 | 168.99 | 5.92 | 4.73 | 4.73 | last=468.7912 |
| q10_ohlcv_1s | scalar | 479.30 | 2.09 | 5.01 | 2.60 | bars=23400 |
| q10_ohlcv_1s | avx2 | 214.69 | 4.66 | 11.18 | 5.81 | bars=23400 |
| q11_asof_join | scalar | 1550.82 | 0.64 | 1.96 | 0.99 | matched=99999985 spr=0.05998 |
| q11_asof_join | avx2 | 1117.81 | 0.89 | 2.72 | 1.38 | matched=99999985 spr=0.05998 |
| q1_price_stats | numpy | 298.39 | 3.35 | 2.68 | 2.68 | mean=525.2119 (full_100M) |
| q1_price_stats | pandas | 812.11 | 1.23 | 0.99 | 0.99 | full_100M |
| q2_filter_price_gt | numpy | 95.45 | 10.48 | 8.38 | 8.38 | cnt=50274793 (full_100M) |
| q2_filter_price_gt | pandas | 156.63 | 6.38 | 5.11 | 5.11 | full_100M |
| q3_filter_sym_dict | numpy | 43.03 | 23.24 | 18.59 | 2.32 | cnt=7201632 (full_100M) |
| q3_filter_sym_dict | pandas | 117.86 | 8.48 | 6.79 | 0.85 | full_100M |
| q6_global_vwap | numpy | 433.75 | 2.31 | 3.69 | 3.69 | 100M_chunked_uncomp |
| q6_global_vwap | pandas | 669.98 | 1.49 | 2.39 | 2.39 | 100M_chunked_uncomp |
| q8_rolling_vwap_100 | pandas | 6875.16 | 0.15 | 0.23 | 0.23 | scaled_from_5M (343.8ms) |
| q8_rolling_vwap_100 | numpy | 2986.66 | 0.33 | 0.54 | 0.54 | scaled_from_5M (cumsum, 149.3ms) |
| q9_ema_005 | pandas | 1469.63 | 0.68 | 0.54 | 0.54 | scaled_from_5M (73.5ms) |
| q10_ohlcv_1s | pandas | 4103.92 | 0.24 | 0.58 | 0.58 | scaled_from_5M (205.2ms) |
| q11_asof_join | pandas | 12410.69 | 0.08 | 0.24 | 0.24 | scaled_from_2Mx400k (248.2ms) |
