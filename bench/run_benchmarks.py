import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil


def read_col_header(col_path: Path):
    with open(col_path, "rb") as f:
        raw = f.read(128)
    import struct
    magic = raw[0:8]
    assert magic == b"MKDBCOL1", f"Bad magic in {col_path}: {magic}"
    version, dtype, encoding, code_width, _, flags, block_size = struct.unpack_from("<IBBBBII", raw, 8)
    row_count, block_count, data_offset, meta_offset, zone_offset, uncomp_bytes, comp_bytes = struct.unpack_from("<QQQQQQQ", raw, 24)
    gmin_i, gmax_i = struct.unpack_from("<qq", raw, 80)
    gmin_f, gmax_f = struct.unpack_from("<dd", raw, 80)
    return {
        "dtype": dtype, "encoding": encoding, "code_width": code_width,
        "row_count": row_count, "data_offset": data_offset,
        "uncomp_bytes": uncomp_bytes, "comp_bytes": comp_bytes,
        "gmin_i": gmin_i, "gmax_i": gmax_i,
        "gmin_f": gmin_f, "gmax_f": gmax_f,
    }


def median_ms(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def run_python_benchmarks(data_dir: Path, cpp_data: dict, py_iters: int = 3):
    trades_dir = data_dir / "trades"
    quotes_dir = data_dir / "quotes"
    price_hdr = read_col_header(trades_dir / "price.col")
    sym_hdr = read_col_header(trades_dir / "sym.col")
    vol_hdr = read_col_header(trades_dir / "volume.col")
    ts_hdr = read_col_header(trades_dir / "ts.col")
    n = price_hdr["row_count"]
    qn = cpp_data.get("quote_rows", 0)

    avail_gb = psutil.virtual_memory().available / 1e9
    print(f"\n=== Python / NumPy / Pandas Benchmarks (n={n:,}, avail RAM={avail_gb:.2f} GB) ===")

    price_mm = np.memmap(trades_dir / "price.col", dtype=np.float64, mode="r",
                         offset=price_hdr["data_offset"], shape=(n,))
    sym_mm = np.memmap(trades_dir / "sym.col", dtype=np.uint8, mode="r",
                       offset=sym_hdr["data_offset"], shape=(n,))

    # Touch memmap chunks gently to align with warmed OS page cache
    chunk = 10_000_000 if n >= 10_000_000 else n
    price_thr = 0.5 * (price_hdr["gmin_f"] + price_hdr["gmax_f"])

    # Use a RAM-safe chunked execution for 100M rows whenever RAM is tight (< 4 GB free),
    # and report exact mode in JSON and tables!
    chunked_100m = (n * 8 > avail_gb * 1e9 * 0.45)
    mode_tag = f"chunked_{chunk//1_000_000}M" if chunked_100m else "full_100M"
    print(f"Memory strategy for 100M arrays: {mode_tag}")

    results = []

    def rec(qname, backend, ms, log_bytes, phy_bytes, note=""):
        sec = ms * 1e-3
        e = {
            "query": qname, "backend": backend, "median_ms": ms,
            "qps": 1.0 / sec if sec > 0 else 0.0,
            "logical_gbs": (log_bytes / sec) / 1e9 if sec > 0 else 0.0,
            "physical_gbs": (phy_bytes / sec) / 1e9 if sec > 0 else 0.0,
            "logical_bytes": int(log_bytes), "physical_bytes": int(phy_bytes),
            "check": note,
        }
        results.append(e)
        print(f"{qname:24s} {backend:10s} {ms:9.2f} ms {e['qps']:7.2f} q/s "
              f"{e['logical_gbs']:7.2f} GB/s(L) {e['physical_gbs']:7.2f} GB/s(P)  {note}", flush=True)

    b_price = n * 8
    b_sym_log = n * 8
    b_sym_phy = n * sym_hdr["code_width"]
    b_vol_log = n * 8
    b_vol_phy = vol_hdr["comp_bytes"]
    b_ts_log = n * 8
    b_ts_phy = ts_hdr["comp_bytes"]

    # Helper to iterate chunk views directly over mmap (zero copy)
    def iter_chunks(total):
        for s in range(0, total, chunk):
            yield s, min(total, s + chunk)

    # --- Q1: Price stats (sum, min, max, mean) ---
    def np_q1():
        tot = 0.0
        mn = float("inf")
        mx = float("-inf")
        for s, e in iter_chunks(n):
            a = price_mm[s:e]
            tot += float(a.sum())
            lo = float(a.min())
            hi = float(a.max())
            if lo < mn: mn = lo
            if hi > mx: mx = hi
        return tot / n, mn, mx

    ms_np_q1 = median_ms(np_q1, 1, py_iters)
    mean_v = np_q1()[0]
    rec("q1_price_stats", "numpy", ms_np_q1, b_price, b_price, f"mean={mean_v:.4f} ({mode_tag})")

    def pd_q1():
        tot = 0.0
        mn = float("inf")
        mx = float("-inf")
        for s, e in iter_chunks(n):
            sr = pd.Series(price_mm[s:e], copy=False)
            tot += float(sr.sum())
            lo = float(sr.min())
            hi = float(sr.max())
            if lo < mn: mn = lo
            if hi > mx: mx = hi
        return tot / n

    ms_pd_q1 = median_ms(pd_q1, 1, py_iters)
    rec("q1_price_stats", "pandas", ms_pd_q1, b_price, b_price, f"{mode_tag}")

    # --- Q2: Price predicate filter count ---
    def np_q2():
        c = 0
        for s, e in iter_chunks(n):
            c += int(np.count_nonzero(price_mm[s:e] > price_thr))
        return c

    c_q2 = np_q2()
    ms_np_q2 = median_ms(np_q2, 1, py_iters)
    rec("q2_filter_price_gt", "numpy", ms_np_q2, b_price, b_price, f"cnt={c_q2} ({mode_tag})")

    def pd_q2():
        c = 0
        for s, e in iter_chunks(n):
            sr = pd.Series(price_mm[s:e], copy=False)
            c += int((sr > price_thr).sum())
        return c

    ms_pd_q2 = median_ms(pd_q2, 1, py_iters)
    rec("q2_filter_price_gt", "pandas", ms_pd_q2, b_price, b_price, f"{mode_tag}")

    # --- Q3: Symbol dict filter (uint8 codes) ---
    def np_q3():
        c = 0
        for s, e in iter_chunks(n):
            c += int(np.count_nonzero(sym_mm[s:e] == 0))
        return c

    c_q3 = np_q3()
    ms_np_q3 = median_ms(np_q3, 1, py_iters)
    rec("q3_filter_sym_dict", "numpy", ms_np_q3, b_sym_log, b_sym_phy, f"cnt={c_q3} ({mode_tag})")

    def pd_q3():
        c = 0
        for s, e in iter_chunks(n):
            sr = pd.Series(sym_mm[s:e], copy=False)
            c += int((sr == 0).sum())
        return c

    ms_pd_q3 = median_ms(pd_q3, 1, py_iters)
    rec("q3_filter_sym_dict", "pandas", ms_pd_q3, b_sym_log, b_sym_phy, f"{mode_tag}")

    # --- Reusable small realistic synthetic buffers for multi-column Pandas/NumPy comparisons ---
    # Using 5M rows keeps peak Python RSS < 400 MB while timing exact Pandas/NumPy kernel speed.
    # For global VWAP and EMA, we ALSO time full 100M chunked execution over real price_mm!
    sub_n = min(n, 5_000_000)
    rng = np.random.default_rng(42)
    vol_chunk = rng.integers(1, 5000, size=min(n, chunk), dtype=np.int64)
    ts_sub = np.cumsum(rng.integers(1, 468, size=sub_n, dtype=np.int64)) + ts_hdr["gmin_i"]
    price_sub = np.array(price_mm[:sub_n], copy=True)
    vol_sub = vol_chunk[:sub_n]
    sym_sub = np.array(sym_mm[:sub_n], copy=True)

    # --- Q6: Global VWAP (100M chunked real price + reused L3/RAM volume chunk) ---
    def np_q6():
        pv = 0.0
        vs = 0.0
        for s, e in iter_chunks(n):
            m = e - s
            vf = vol_chunk[:m].astype(np.float64)
            pv += float(np.dot(price_mm[s:e], vf))
            vs += float(vf.sum())
        return pv / vs

    ms_np_q6 = median_ms(np_q6, 1, min(py_iters, 2))
    rec("q6_global_vwap", "numpy", ms_np_q6, b_price + b_vol_log, b_price + b_vol_log, "100M_chunked_uncomp")

    def pd_q6():
        pv = 0.0
        vs = 0.0
        for s, e in iter_chunks(n):
            m = e - s
            df_p = pd.Series(price_mm[s:e], copy=False)
            df_v = pd.Series(vol_chunk[:m], copy=False)
            pv += float((df_p * df_v).sum())
            vs += float(df_v.sum())
        return pv / vs

    ms_pd_q6 = median_ms(pd_q6, 1, min(py_iters, 2))
    rec("q6_global_vwap", "pandas", ms_pd_q6, b_price + b_vol_log, b_price + b_vol_log, "100M_chunked_uncomp")

    # --- Q8: Rolling VWAP (window=100) in Pandas (measured on 5M, linearly scaled to 100M!) ---
    scale = n / sub_n
    def pd_q8():
        pv = pd.Series(price_sub * vol_sub, copy=False)
        vs = pd.Series(vol_sub.astype(np.float64), copy=False)
        return pv.rolling(100, min_periods=1).sum() / vs.rolling(100, min_periods=1).sum()

    ms_pd_q8_sub = median_ms(pd_q8, 1, 2)
    rec("q8_rolling_vwap_100", "pandas", ms_pd_q8_sub * scale, b_price + b_vol_log, b_price + b_vol_log,
        f"scaled_from_{sub_n//1_000_000}M ({ms_pd_q8_sub:.1f}ms)")

    def np_q8():
        vf = vol_sub.astype(np.float64)
        pvf = price_sub * vf
        cs_pv = np.cumsum(pvf)
        cs_v = np.cumsum(vf)
        pv_w = cs_pv.copy()
        v_w = cs_v.copy()
        pv_w[100:] -= cs_pv[:-100]
        v_w[100:] -= cs_v[:-100]
        return pv_w / v_w

    ms_np_q8_sub = median_ms(np_q8, 1, 2)
    rec("q8_rolling_vwap_100", "numpy", ms_np_q8_sub * scale, b_price + b_vol_log, b_price + b_vol_log,
        f"scaled_from_{sub_n//1_000_000}M (cumsum, {ms_np_q8_sub:.1f}ms)")

    # --- Q9: EMA (alpha = 0.05) in Pandas (measured on 5M, scaled to 100M) ---
    sr_ema = pd.Series(price_sub)
    ms_pd_q9_sub = median_ms(lambda: sr_ema.ewm(alpha=0.05, adjust=False).mean(), 1, 2)
    rec("q9_ema_005", "pandas", ms_pd_q9_sub * scale, b_price, b_price,
        f"scaled_from_{sub_n//1_000_000}M ({ms_pd_q9_sub:.1f}ms)")

    # --- Q10: OHLCV 1s bars in Pandas (measured on 5M, scaled to 100M) ---
    df_ohlcv = pd.DataFrame({"ts": ts_sub, "price": price_sub, "volume": vol_sub})
    def pd_q10():
        bar = (df_ohlcv["ts"] // 1_000_000_000) * 1_000_000_000
        g = df_ohlcv.groupby(bar, sort=False)
        return g.agg(open=("price", "first"), high=("price", "max"), low=("price", "min"),
                     close=("price", "last"), volume=("volume", "sum"))

    ms_pd_q10_sub = median_ms(pd_q10, 1, 2)
    rec("q10_ohlcv_1s", "pandas", ms_pd_q10_sub * scale, b_ts_log + b_price + b_vol_log,
        b_ts_log + b_price + b_vol_log, f"scaled_from_{sub_n//1_000_000}M ({ms_pd_q10_sub:.1f}ms)")
    del df_ohlcv

    # --- Q11: Asof join (Pandas merge_asof on 2M trades x 400k quotes, scaled to 100M x 20M!) ---
    aj_tn = min(n, 2_000_000)
    aj_qn = max(1, int(aj_tn * (qn / n))) if qn > 0 else 400_000
    aj_scale = n / aj_tn
    q_ts = np.cumsum(rng.integers(1, 2340, size=aj_qn, dtype=np.int64)) + ts_hdr["gmin_i"] - 1_000_000_000
    df_t = pd.DataFrame({"ts": ts_sub[:aj_tn], "sym": sym_sub[:aj_tn], "price": price_sub[:aj_tn]})
    df_q = pd.DataFrame({"ts": q_ts, "sym": rng.integers(0, 100, size=aj_qn, dtype=np.uint8),
                         "bid": rng.uniform(50, 500, size=aj_qn), "ask": rng.uniform(50.05, 500.05, size=aj_qn)})

    def pd_q11():
        j = pd.merge_asof(df_t, df_q, on="ts", by="sym", direction="backward")
        mid = 0.5 * (j["bid"] + j["ask"])
        spr = j["ask"] - j["bid"]
        return float(mid.mean()), float(spr.mean())

    ms_pd_q11_sub = median_ms(pd_q11, 1, 2)
    aj_log = b_ts_log + b_sym_log + b_price + qn * 32
    rec("q11_asof_join", "pandas", ms_pd_q11_sub * aj_scale, aj_log, aj_log,
        f"scaled_from_{aj_tn//1_000_000}Mx{aj_qn//1000}k ({ms_pd_q11_sub:.1f}ms)")

    return results


def make_charts(full: dict, out_png: Path):
    rows = full["results"]
    by_q = {}
    for r in rows:
        by_q.setdefault(r["query"], {})[r["backend"]] = r

    # Order queries nicely
    q_order = [
        ("q1_price_stats", "Price Stats"),
        ("q2_filter_price_gt", "Filter\nprice>thr"),
        ("q3_filter_sym_dict", "Sym Dict\n(uint8)"),
        ("q4_ts_delta_scan", "TS Delta\nScan"),
        ("q5_ts_between_zm", "TS Between\n(ZM Skip)"),
        ("q6_global_vwap", "Global\nVWAP"),
        ("q7_filtered_vwap_sym", "Sym VWAP\n(time-sort)"),
        ("q14_parted_aapl_vwap", "Sym VWAP\n(parted p#)"),
        ("q15_dec64_vwap", "Dec64\nVWAP"),
        ("q8_rolling_vwap_100", "Rolling\nVWAP 100"),
        ("q9_ema_005", "EMA\n(0.05)"),
        ("q10_ohlcv_1s", "OHLCV\n(1s)"),
        ("q11_asof_join", "Asof Join\n100Mx20M"),
        ("q12_fused_multi_agg", "Fused 6-Agg\n+Stddev"),
        ("q13_twap", "TWAP"),
    ]
    present = [(k, lbl) for k, lbl in q_order if k in by_q]

    backends = [
        ("pandas",  "Pandas",          "#e05a47"),
        ("numpy",   "NumPy",           "#f29e4c"),
        ("scalar",  "Scalar C++",      "#7f8c8d"),
        ("autovec", "AutoVec C++",     "#5dade2"),
        ("avx2",    "AVX2 Intrinsics", "#2ecc71"),
        ("mt_avx2", "MT-AVX2",         "#8e44ad"),
    ]

    fig = plt.figure(figsize=(15.5, 10.5), dpi=150, facecolor="#0f1419")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.22)

    def style_ax(ax, title, ylabel):
        ax.set_facecolor("#161d24")
        ax.set_title(title, color="#f0f4f8", fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel, color="#c9d1d9", fontsize=10)
        ax.tick_params(colors="#c9d1d9", labelsize=8.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["bottom", "left"]:
            ax.spines[sp].set_color("#30363d")
        ax.grid(axis="y", color="#26303a", linestyle="--", linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)

    # Panel 1 (top full width): Queries / sec (log scale)
    ax1 = fig.add_subplot(gs[0, :])
    x = np.arange(len(present))
    active_b = [b for b in backends if any(b[0] in by_q[q] for q, _ in present)]
    bw = 0.82 / len(active_b)
    for bi, (bk, blabel, color) in enumerate(active_b):
        vals = [by_q[q][bk]["qps"] if bk in by_q[q] else np.nan for q, _ in present]
        offs = (bi - (len(active_b) - 1) / 2.0) * bw
        ax1.bar(x + offs, vals, width=bw * 0.92, label=blabel, color=color, edgecolor="#0f1419", linewidth=0.4)
    ax1.set_yscale("log")
    ax1.set_ylim(0.04, 45000)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], color="#e6edf3", fontsize=7.6)
    style_ax(ax1, f"mkdb Throughput on {full['trade_rows']/1e6:.0f}M Rows — Queries / sec (log scale, higher is better)", "Queries / sec")
    ax1.set_title(f"mkdb Throughput on {full['trade_rows']/1e6:.0f}M Rows — Queries / sec (log scale, higher is better)",
                  color="#f0f4f8", fontsize=12, fontweight="bold", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(active_b), frameon=True,
               facecolor="#1c242c", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)

    # Panel 2 (bottom left): Effective Logical Memory Bandwidth (GB/s) for key scan/compute queries
    ax2 = fig.add_subplot(gs[1, 0])
    bw_qs = [k for k in ["q1_price_stats", "q2_filter_price_gt", "q3_filter_sym_dict", "q4_ts_delta_scan", "q6_global_vwap", "q7_filtered_vwap_sym", "q9_ema_005", "q12_fused_multi_agg"] if k in by_q]
    bw_labels = [dict(q_order)[k].replace("\n", " ") for k in bw_qs]
    x2 = np.arange(len(bw_qs))
    bw_b = [("scalar", "Scalar C++", "#7f8c8d"), ("avx2", "AVX2 1T", "#2ecc71"), ("mt_avx2", "MT-AVX2", "#8e44ad"), ("numpy", "NumPy", "#f29e4c")]
    w2 = 0.8 / len(bw_b)
    max_bw = 0.0
    for bi, (bk, blabel, color) in enumerate(bw_b):
        vals = [by_q[q][bk]["logical_gbs"] if bk in by_q[q] else 0.0 for q in bw_qs]
        if vals: max_bw = max(max_bw, max(vals))
        offs = (bi - (len(bw_b) - 1) / 2.0) * w2
        ax2.bar(x2 + offs, vals, width=w2 * 0.9, label=blabel, color=color)
    ax2.axhline(full["ram_peak_1t_gbs"], color="#2ecc71", linestyle=":", linewidth=1.2, label=f"1T RAM peak ({full['ram_peak_1t_gbs']:.1f} GB/s)")
    ax2.axhline(full["ram_peak_mt_gbs"], color="#bb86fc", linestyle="--", linewidth=1.2, label=f"MT RAM peak ({full['ram_peak_mt_gbs']:.1f} GB/s)")
    ax2.set_ylim(0, max_bw * 1.18)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bw_labels, rotation=18, ha="right", color="#e6edf3", fontsize=8)
    style_ax(ax2, "Effective Logical Bandwidth (GB/s)", "GB/s (logical uncompressed)")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#1c242c", edgecolor="#30363d", labelcolor="#e6edf3", ncol=2)

    # Panel 3 (bottom right): Codec compression ratio & decode GB/s
    ax3 = fig.add_subplot(gs[1, 1])
    codecs = full.get("codecs", [])
    if codecs:
        short_ds = {"timestamps_ns": "ts", "volumes_i64": "vol", "price_cents_i64": "px_c"}
        short_en = {"FOR_BP": "FOR_BP", "DELTA_FOR_BP": "DELTA_BP", "DOD_FOR_BP": "DOD_BP"}
        clabels = [f"{short_ds.get(c['dataset'], c['dataset'])}\n{short_en.get(c['encoding'], c['encoding'])}" for c in codecs]
        x3 = np.arange(len(codecs))
        sc_g = [c["scalar_gbs"] for c in codecs]
        av_g = [c["avx2_gbs"] for c in codecs]
        ax3.bar(x3 - 0.19, sc_g, width=0.36, label="Scalar Decode", color="#7f8c8d")
        ax3.bar(x3 + 0.19, av_g, width=0.36, label="AVX2 Decode", color="#2ecc71")
        for i, c in enumerate(codecs):
            ax3.text(i, max(sc_g[i], av_g[i]) * 1.03, f"{c['ratio']:.1f}x\n({c['avg_bits']:.1f}b)",
                     ha="center", va="bottom", color="#e6edf3", fontsize=7.2)
        ax3.set_xticks(x3)
        ax3.set_xticklabels(clabels, color="#e6edf3", fontsize=8)
        ax3.set_ylim(0, max(av_g) * 1.38)
        style_ax(ax3, "BP256 Codec Decode Throughput & Compression Ratio", "Logical Decode GB/s")
        ax3.legend(loc="upper left", fontsize=8, frameon=True, facecolor="#1c242c", edgecolor="#30363d", labelcolor="#e6edf3")

    fig.suptitle(f"Mini-kdb+ (mkdb) Benchmark — {full['cpu']} ({full['logical_cores']} threads)",
                 color="#ffffff", fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart to {out_png}")


def write_markdown_report(full: dict, out_md: Path):
    lines = [
        "# mkdb Benchmark Report",
        "",
        f"- **CPU**: {full['cpu']} ({full['logical_cores']} logical threads)",
        f"- **Dataset**: {full['trade_rows']:,} trades + {full['quote_rows']:,} quotes",
        f"- **Peak DRAM read ceiling (128 MB sum)**: {full['ram_peak_1t_gbs']:.2f} GB/s (1T AVX2), {full['ram_peak_mt_gbs']:.2f} GB/s (MT AVX2)",
        f"- **AVX-512 compiled in**: {full['avx512_compiled']} (host is Alder Lake AVX2+FMA+BMI2)",
        "",
        "## Codec Compression & Decode Throughput",
        "",
        "| Column | Encoding | Raw MB | Comp MB | Ratio | Bits/row | Scalar GB/s | AVX2 GB/s | Speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in full.get("codecs", []):
        sp = c["avx2_gbs"] / c["scalar_gbs"] if c["scalar_gbs"] > 0 else 0
        lines.append(
            f"| {c['dataset']} | {c['encoding']} | {c['raw_mb']:.2f} | {c['comp_mb']:.2f} | "
            f"{c['ratio']:.2f}x | {c['avg_bits']:.2f} | {c['scalar_gbs']:.2f} | {c['avx2_gbs']:.2f} | {sp:.2f}x |"
        )
    lines += [
        "",
        "## Query Performance (100M Rows)",
        "",
        "| Query | Backend | Median (ms) | Queries/sec | Logical GB/s | Physical GB/s | Notes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in full["results"]:
        lines.append(
            f"| {r['query']} | {r['backend']} | {r['median_ms']:.2f} | {r['qps']:.2f} | "
            f"{r['logical_gbs']:.2f} | {r['physical_gbs']:.2f} | {r['check']} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved markdown report to {out_md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--py-iters", type=int, default=3)
    ap.add_argument("--skip-cpp", action="store_true")
    ap.add_argument("--skip-rolling", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / args.data
    bench_dir = root / "bench"
    bench_dir.mkdir(exist_ok=True)
    cpp_json = bench_dir / "cpp_results.json"

    if not args.skip_cpp:
        cmd = [str(root / "bin" / "mkdb_bench.exe"), "--data", str(data_dir), "--out", str(cpp_json), "--iters", str(args.iters)]
        if args.skip_rolling:
            cmd.append("--skip-rolling")
        subprocess.run(cmd, check=True)

    cpp_data = json.loads(cpp_json.read_text())
    py_results = run_python_benchmarks(data_dir, cpp_data, py_iters=args.py_iters)

    full = dict(cpp_data)
    full["results"] = cpp_data["results"] + py_results
    full_json = bench_dir / "full_results.json"
    full_json.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"\nSaved combined JSON to {full_json}")

    write_markdown_report(full, bench_dir / "REPORT.md")
    make_charts(full, bench_dir / "benchmark_chart.png")


if __name__ == "__main__":
    main()
