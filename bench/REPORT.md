# mkdb Benchmark Report

- **CPU**: 13th Gen Intel(R) Core(TM) i5-13420H (12 logical threads)
- **Dataset**: 100,000,000 trades + 20,000,000 quotes
- **Peak DRAM read ceiling (128 MB sum)**: 9.86 GB/s (1T AVX2), 24.81 GB/s (MT AVX2)
- **AVX-512 compiled in**: False (host is Alder Lake AVX2+FMA+BMI2)

## Codec Compression & Decode Throughput

| Column | Encoding | Raw MB | Comp MB | Ratio | Bits/row | Scalar GB/s | AVX2 GB/s | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| timestamps_ns | FOR_BP | 32.00 | 14.19 | 2.26x | 28.37 | 2.26 | 8.82 | 3.90x |
| timestamps_ns | DELTA_FOR_BP | 32.00 | 9.69 | 3.30x | 19.38 | 2.61 | 5.47 | 2.10x |
| timestamps_ns | DOD_FOR_BP | 32.00 | 10.31 | 3.10x | 20.63 | 2.91 | 3.36 | 1.16x |
| volumes_i64 | FOR_BP | 32.00 | 8.19 | 3.91x | 16.38 | 2.93 | 6.62 | 2.26x |
| volumes_i64 | DELTA_FOR_BP | 32.00 | 8.69 | 3.68x | 17.38 | 2.36 | 5.74 | 2.43x |
| price_cents_i64 | DELTA_FOR_BP | 32.00 | 9.19 | 3.48x | 18.38 | 2.59 | 5.30 | 2.05x |
| price_cents_i64 | FOR_BP | 32.00 | 8.69 | 3.68x | 17.38 | 2.47 | 9.62 | 3.89x |

## Query Performance (100M Rows)

| Query | Backend | Median (ms) | Queries/sec | Logical GB/s | Physical GB/s | Notes |
|---|---|---:|---:|---:|---:|---|
| q1_price_stats | scalar | 300.83 | 3.32 | 2.66 | 2.66 | mean=525.2119 |
| q1_price_stats | autovec | 312.51 | 3.20 | 2.56 | 2.56 | mean=525.2119 |
| q1_price_stats | avx2 | 96.37 | 10.38 | 8.30 | 8.30 | mean=525.2119 |
| q1_price_stats | mt_avx2 | 32.90 | 30.40 | 24.32 | 24.32 | mean=525.2119 |
| q2_filter_price_gt | scalar | 180.38 | 5.54 | 4.44 | 4.44 | cnt=50274793 |
| q2_filter_price_gt | autovec | 91.97 | 10.87 | 8.70 | 8.70 | cnt=50274793 |
| q2_filter_price_gt | avx2 | 88.08 | 11.35 | 9.08 | 9.08 | cnt=50274793 |
| q2_filter_price_gt | mt_avx2 | 33.14 | 30.18 | 24.14 | 24.14 | cnt=50274793 |
| q3_filter_sym_dict | scalar | 116.25 | 8.60 | 6.88 | 0.86 | cnt=7201632 |
| q3_filter_sym_dict | autovec | 48.87 | 20.46 | 16.37 | 2.05 | cnt=7201632 |
| q3_filter_sym_dict | avx2 | 11.98 | 83.48 | 66.78 | 8.35 | cnt=7201632 |
| q3_filter_sym_dict | mt_avx2 | 4.48 | 223.13 | 178.51 | 22.31 | cnt=7201632 |
| q4_ts_delta_scan | scalar | 144.17 | 6.94 | 5.55 | 1.68 | cnt=100000000 |
| q4_ts_delta_scan | avx2 | 55.04 | 18.17 | 14.54 | 4.40 | cnt=100000000 |
| q4_ts_delta_scan | mt_avx2 | 14.18 | 70.54 | 56.43 | 17.08 | cnt=100000000 |
| q5_ts_between_zm | scalar | 0.08 | 13089.00 | 10471.20 | 3169.99 | cnt=49998511 |
| q5_ts_between_zm | avx2 | 0.07 | 13624.00 | 10899.20 | 3299.56 | cnt=49998511 |
| q5_ts_between_zm | mt_avx2 | 0.18 | 5425.94 | 4340.75 | 1314.09 | cnt=49998511 |
| q6_global_vwap | scalar | 140.28 | 7.13 | 11.41 | 7.16 | vwap=525.2989 |
| q6_global_vwap | autovec | 173.13 | 5.78 | 9.24 | 5.80 | vwap=525.2989 |
| q6_global_vwap | avx2 | 136.62 | 7.32 | 11.71 | 7.35 | vwap=525.2989 |
| q6_global_vwap | mt_avx2 | 31.34 | 31.90 | 51.05 | 32.05 | vwap=525.2989 |
| q7_filtered_vwap_sym | scalar | 215.63 | 4.64 | 11.13 | 5.12 | vwap=395.5632 cnt=7201632 |
| q7_filtered_vwap_sym | avx2 | 162.86 | 6.14 | 14.74 | 6.78 | vwap=395.5632 cnt=7201632 |
| q7_filtered_vwap_sym | mt_avx2 | 51.53 | 19.41 | 46.58 | 21.44 | vwap=395.5632 cnt=7201632 |
| q8_rolling_vwap_100 | scalar | 529.96 | 1.89 | 3.02 | 1.90 | last=546.7303 |
| q8_rolling_vwap_100 | avx2 | 337.13 | 2.97 | 4.75 | 2.98 | last=546.7303 |
| q8_rolling_vwap_100 | mt_avx2 | 73.17 | 13.67 | 21.87 | 13.73 | last=546.7303 |
| q9_ema_005 | scalar | 366.47 | 2.73 | 2.18 | 2.18 | last=468.7912 |
| q9_ema_005 | autovec | 415.17 | 2.41 | 1.93 | 1.93 | last=468.7912 |
| q9_ema_005 | avx2 | 128.52 | 7.78 | 6.22 | 6.22 | last=468.7912 |
| q9_ema_005 | mt_avx2 | 30.85 | 32.41 | 25.93 | 25.93 | last=468.7912 |
| q10_ohlcv_1s | scalar | 582.80 | 1.72 | 4.12 | 2.14 | bars=23400 |
| q10_ohlcv_1s | avx2 | 220.99 | 4.53 | 10.86 | 5.64 | bars=23400 |
| q10_ohlcv_1s | mt_avx2 | 51.12 | 19.56 | 46.94 | 24.39 | bars=23400 |
| q11_asof_join | scalar | 1613.41 | 0.62 | 1.88 | 0.95 | matched=99999985 spr=0.05998 |
| q11_asof_join | avx2 | 1192.21 | 0.84 | 2.55 | 1.29 | matched=99999985 spr=0.05998 |
| q11_asof_join | mt_avx2 | 223.84 | 4.47 | 13.58 | 6.88 | matched=99999985 spr=0.05998 |
| q12_fused_multi_agg | scalar | 388.48 | 2.57 | 4.12 | 2.59 | std=260.9421 vwap=525.2989 |
| q12_fused_multi_agg | avx2 | 170.16 | 5.88 | 9.40 | 5.90 | std=260.9421 vwap=525.2989 |
| q12_fused_multi_agg | mt_avx2 | 41.31 | 24.21 | 38.73 | 24.32 | std=260.9421 vwap=525.2989 |
| q13_twap | avx2 | 346.42 | 2.89 | 4.62 | 3.01 | twap=525.2243 |
| q13_twap | mt_avx2 | 79.72 | 12.54 | 20.07 | 13.07 | twap=525.2243 |
| q14_parted_aapl_vwap | mt_avx2 | 2.69 | 372.25 | 893.39 | 26.93 | vwap=395.5632 cnt=7201632 (p# slice) |
| q15_dec64_vwap | avx2 | 168.10 | 5.95 | 9.52 | 2.51 | vwap=525.2989 (dec64) |
| q15_dec64_vwap | mt_avx2 | 52.42 | 19.08 | 30.52 | 8.05 | vwap=525.2989 (dec64) |
| q1_price_stats | numpy | 213.53 | 4.68 | 3.75 | 3.75 | mean=525.2119 (full_100M) |
| q1_price_stats | pandas | 771.58 | 1.30 | 1.04 | 1.04 | full_100M |
| q2_filter_price_gt | numpy | 112.31 | 8.90 | 7.12 | 7.12 | cnt=50274793 (full_100M) |
| q2_filter_price_gt | pandas | 211.03 | 4.74 | 3.79 | 3.79 | full_100M |
| q3_filter_sym_dict | numpy | 61.85 | 16.17 | 12.93 | 1.62 | cnt=7201632 (full_100M) |
| q3_filter_sym_dict | pandas | 152.19 | 6.57 | 5.26 | 0.66 | full_100M |
| q6_global_vwap | numpy | 527.19 | 1.90 | 3.03 | 3.03 | 100M_chunked_uncomp |
| q6_global_vwap | pandas | 658.36 | 1.52 | 2.43 | 2.43 | 100M_chunked_uncomp |
| q8_rolling_vwap_100 | pandas | 7855.56 | 0.13 | 0.20 | 0.20 | scaled_from_5M (392.8ms) |
| q8_rolling_vwap_100 | numpy | 3529.43 | 0.28 | 0.45 | 0.45 | scaled_from_5M (cumsum, 176.5ms) |
| q9_ema_005 | pandas | 1724.81 | 0.58 | 0.46 | 0.46 | scaled_from_5M (86.2ms) |
| q10_ohlcv_1s | pandas | 4547.03 | 0.22 | 0.53 | 0.53 | scaled_from_5M (227.4ms) |
| q11_asof_join | pandas | 13207.44 | 0.08 | 0.23 | 0.23 | scaled_from_2Mx400k (264.1ms) |
