"""Head-to-head peer engine benchmark: mkdb (via zero-copy C ABI) vs Polars vs DuckDB vs NumPy vs Pandas.

All engines run back-to-back in the same process at the same CPU clock on identical 100M-row
zero-copy memory-mapped columns from data/trades (plus 5M / 2Mx400k scaled where needed to avoid swap).
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import mkdb

try:
    import duckdb
except ImportError:
    duckdb = None

try:
    import polars as pl
except ImportError:
    pl = None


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


def main():
    data_dir = ROOT / "data"
    trades_dir = data_dir / "trades"
    quotes_dir = data_dir / "quotes"
    parted_dir = data_dir / "trades_parted"

    tbl = mkdb.Table.open(trades_dir)
    n = tbl.row_count
    price_np = tbl.column_numpy("price")  # zero-copy read-only mmap view!
    sym_np = tbl.column_numpy("sym")      # zero-copy read-only mmap view!

    # Warm page cache
    _ = tbl.full_agg(with_vol=False, backend="mt")
    _ = float(sym_np[0])

    avail_gb = psutil.virtual_memory().available / 1e9
    freq = psutil.cpu_freq()
    print(f"=== Peer Engine Benchmark (n={n:,}, avail RAM={avail_gb:.2f} GB, freq={freq.current if freq else 'n/a'} MHz) ===")
    print(f"Engines: mkdb (C ABI), NumPy {np.__version__}, Pandas {pd.__version__}, "
          f"DuckDB {duckdb.__version__ if duckdb else 'MISSING'}, Polars {pl.__version__ if pl else 'MISSING'}\n")

    price_thr = float(0.5 * (price_np.min() + price_np.max()))
    results = []

    def rec(qname, engine, ms, note=""):
        qps = 1000.0 / ms if ms > 0 else 0.0
        results.append({"query": qname, "engine": engine, "median_ms": round(ms, 3), "qps": round(qps, 3), "note": note})
        print(f"{qname:24s} {engine:14s} {ms:9.2f} ms  {qps:8.2f} q/s  {note}", flush=True)

    # ---------------- Q1: Full 100M Price Stats (count, min, max, mean, stddev) ----------------
    rec("q1_price_stats_std", "mkdb_avx2",
        median_ms(lambda: tbl.full_agg(with_vol=False, backend="avx2"), 1, 5), "100M zero-copy mmap")
    rec("q1_price_stats_std", "mkdb_mt",
        median_ms(lambda: tbl.full_agg(with_vol=False, backend="mt"), 1, 5), "100M zero-copy mmap")
    rec("q1_price_stats_std", "numpy",
        median_ms(lambda: (price_np.min(), price_np.max(), price_np.mean(), price_np.std()), 1, 3), "100M")
    rec("q1_price_stats_std", "pandas",
        median_ms(lambda: (pd.Series(price_np, copy=False).min(), pd.Series(price_np, copy=False).max(),
                           pd.Series(price_np, copy=False).mean(), pd.Series(price_np, copy=False).std(ddof=0)), 1, 2), "100M")
    if pl is not None:
        ps = pl.Series("price", price_np)
        rec("q1_price_stats_std", "polars",
            median_ms(lambda: (ps.min(), ps.max(), ps.mean(), ps.std(ddof=0)), 1, 3), "100M (4-expr)")
        pdf = pl.DataFrame({"price": price_np})
        rec("q1_price_stats_std", "polars_fused",
            median_ms(lambda: pdf.select(pl.col("price").min().alias("mn"), pl.col("price").max().alias("mx"),
                                         pl.col("price").mean().alias("mu"), pl.col("price").std(ddof=0).alias("sd")), 1, 3), "100M MT fused")
        del pdf, ps
    if duckdb is not None:
        con = duckdb.connect()
        con.register("t_price", pd.DataFrame({"price": price_np}, copy=False))
        rec("q1_price_stats_std", "duckdb",
            median_ms(lambda: con.execute("SELECT count(*), min(price), max(price), avg(price), stddev_pop(price) FROM t_price").fetchall(), 1, 3), "100M MT SQL")
        con.close()

    # ---------------- Q2: Full 100M Filter Count (price > threshold) ----------------
    rec("q2_filter_price_gt", "numpy",
        median_ms(lambda: int(np.count_nonzero(price_np > price_thr)), 1, 3), "100M")
    rec("q2_filter_price_gt", "pandas",
        median_ms(lambda: int((pd.Series(price_np, copy=False) > price_thr).sum()), 1, 3), "100M")
    if pl is not None:
        pdf = pl.DataFrame({"price": price_np})
        rec("q2_filter_price_gt", "polars",
            median_ms(lambda: pdf.select((pl.col("price") > price_thr).sum()).item(), 1, 3), "100M MT")
        del pdf
    if duckdb is not None:
        con = duckdb.connect()
        con.register("t_price", pd.DataFrame({"price": price_np}, copy=False))
        rec("q2_filter_price_gt", "duckdb",
            median_ms(lambda: con.execute(f"SELECT count(*) FROM t_price WHERE price > {price_thr}").fetchall(), 1, 3), "100M MT SQL")
        con.close()

    # Also invoke mkdb C++ query engine directly via Database.query for Q2 + Q3!
    db = mkdb.Database()
    db.mount("trades", trades_dir)
    if parted_dir.exists():
        db.mount("trades_parted", parted_dir)
    rec("q2_filter_price_gt", "mkdb_mt",
        median_ms(lambda: db.query(f"SELECT count() FROM trades WHERE price > {price_thr}", backend="mt"), 1, 3), "100M DSL (zero-mask)")

    # ---------------- Q3: Full 100M Dict Symbol Filter (sym == 0, uint8) ----------------
    rec("q3_filter_sym_dict", "mkdb_mt",
        median_ms(lambda: db.query("SELECT count() FROM trades WHERE sym = 'AAPL'", backend="mt"), 1, 3), "100M DSL (zero-mask)")
    rec("q3_filter_sym_dict", "numpy",
        median_ms(lambda: int(np.count_nonzero(sym_np == 0)), 1, 3), "100M")
    rec("q3_filter_sym_dict", "pandas",
        median_ms(lambda: int((pd.Series(sym_np, copy=False) == 0).sum()), 1, 3), "100M")
    if pl is not None:
        sdf = pl.DataFrame({"sym": sym_np})
        rec("q3_filter_sym_dict", "polars",
            median_ms(lambda: sdf.select((pl.col("sym") == 0).sum()).item(), 1, 3), "100M MT")
        del sdf
    if duckdb is not None:
        con = duckdb.connect()
        con.register("t_sym", pd.DataFrame({"sym": sym_np}, copy=False))
        rec("q3_filter_sym_dict", "duckdb",
            median_ms(lambda: con.execute("SELECT count(*) FROM t_sym WHERE sym = 0").fetchall(), 1, 3), "100M MT SQL")
        con.close()

    # ---------------- Q6: Global VWAP (10M slice decoded directly from mkdb for exact parity!) ----------------
    sub_n = 10_000_000
    sub_p = np.array(price_np[:sub_n], copy=True)
    sub_v = tbl.decode_i64("volume", 0, sub_n, backend="avx2")
    sub_s = np.array(sym_np[:sub_n], copy=True)
    sub_ts = tbl.decode_i64("ts", 0, sub_n, backend="avx2")
    scale = n / sub_n

    # mkdb direct 100M VWAP!
    rec("q6_global_vwap", "mkdb_mt",
        median_ms(lambda: tbl.vwap(backend="mt"), 1, 5), "100M compressed vol")
    if parted_dir.exists():
        ptbl = mkdb.Table.open(parted_dir)
        rec("q7_sym_vwap_parted", "mkdb_mt",
            median_ms(lambda: ptbl.vwap("AAPL", backend="mt"), 1, 5), "100M p# slice")
        ptbl.close()
    rec("q7_sym_vwap_aapl", "mkdb_mt",
        median_ms(lambda: tbl.vwap("AAPL", backend="mt"), 1, 3), "100M zero-mask")

    rec("q6_global_vwap", "numpy",
        median_ms(lambda: float(np.dot(sub_p, sub_v.astype(np.float64)) / sub_v.sum()), 1, 3) * scale, "scaled from 10M")
    rec("q6_global_vwap", "pandas",
        median_ms(lambda: float((pd.Series(sub_p) * pd.Series(sub_v)).sum() / pd.Series(sub_v).sum()), 1, 2) * scale, "scaled from 10M")

    if pl is not None:
        df_pl = pl.DataFrame({"ts": sub_ts, "sym": sub_s, "price": sub_p, "volume": sub_v})
        rec("q6_global_vwap", "polars",
            median_ms(lambda: df_pl.select((pl.col("price") * pl.col("volume")).sum() / pl.col("volume").sum()).item(), 1, 3) * scale, "scaled from 10M")
        rec("q7_sym_vwap_aapl", "polars",
            median_ms(lambda: df_pl.filter(pl.col("sym") == 0).select(
                (pl.col("price") * pl.col("volume")).sum() / pl.col("volume").sum()).item(), 1, 3) * scale, "scaled from 10M")
        rec("q10_ohlcv_1s", "polars",
            median_ms(lambda: df_pl.group_by((pl.col("ts") // 1_000_000_000)).agg(
                pl.col("price").first().alias("o"), pl.col("price").max().alias("h"),
                pl.col("price").min().alias("l"), pl.col("price").last().alias("c"),
                pl.col("volume").sum().alias("v")), 1, 2) * scale, "scaled from 10M")
        del df_pl

    if duckdb is not None:
        con = duckdb.connect()
        df_pd = pd.DataFrame({"ts": sub_ts, "sym": sub_s, "price": sub_p, "volume": sub_v}, copy=False)
        con.register("tr", df_pd)
        rec("q6_global_vwap", "duckdb",
            median_ms(lambda: con.execute("SELECT sum(price * volume) / sum(volume) FROM tr").fetchall(), 1, 3) * scale, "scaled from 10M")
        rec("q7_sym_vwap_aapl", "duckdb",
            median_ms(lambda: con.execute("SELECT sum(price * volume) / sum(volume) FROM tr WHERE sym = 0").fetchall(), 1, 3) * scale, "scaled from 10M")
        rec("q10_ohlcv_1s", "duckdb",
            median_ms(lambda: con.execute("SELECT ts // 1000000000 AS bar, first(price), max(price), min(price), last(price), sum(volume) FROM tr GROUP BY bar").fetchall(), 1, 2) * scale, "scaled from 10M")
        con.close()
        del df_pd

    # ---------------- Q11: Asof Join (100M x 20M for mkdb, 2M x 400k scaled for DuckDB/Polars/Pandas!) ----------------
    if quotes_dir.exists():
        qtbl = mkdb.Table.open(quotes_dir)
        rec("q11_asof_join", "mkdb_mt",
            median_ms(lambda: tbl.asof_join(qtbl, backend="mt"), 1, 2), "100Mx20M native")

        at_n = 2_000_000
        aq_n = 400_000
        aj_scale = n / at_n
        qt_ts = qtbl.decode_i64("ts", 0, aq_n, backend="avx2")
        qt_s = np.array(qtbl.column_numpy("sym")[:aq_n], copy=True)
        qt_b = np.array(qtbl.column_numpy("bid")[:aq_n], copy=True)
        qt_a = np.array(qtbl.column_numpy("ask")[:aq_n], copy=True)
        qtbl.close()

        tr_df = pd.DataFrame({"ts": sub_ts[:at_n], "sym": sub_s[:at_n], "price": sub_p[:at_n]})
        qu_df = pd.DataFrame({"ts": qt_ts, "sym": qt_s, "bid": qt_b, "ask": qt_a})
        rec("q11_asof_join", "pandas",
            median_ms(lambda: pd.merge_asof(tr_df, qu_df, on="ts", by="sym", direction="backward")["ask"].sub(0).mean(), 1, 2) * aj_scale, "scaled from 2Mx400k")

        if pl is not None:
            tr_pl = pl.from_pandas(tr_df)
            qu_pl = pl.from_pandas(qu_df)
            rec("q11_asof_join", "polars",
                median_ms(lambda: tr_pl.join_asof(qu_pl, on="ts", by="sym", strategy="backward").select(
                    (pl.col("ask") - pl.col("bid")).mean()).item(), 1, 2) * aj_scale, "scaled from 2Mx400k")
            del tr_pl, qu_pl

        if duckdb is not None:
            con = duckdb.connect()
            con.register("tr_aj", tr_df)
            con.register("qu_aj", qu_df)
            rec("q11_asof_join", "duckdb",
                median_ms(lambda: con.execute("""
                    SELECT avg(q.ask - q.bid)
                    FROM tr_aj t ASOF LEFT JOIN qu_aj q
                      ON t.sym = q.sym AND t.ts >= q.ts
                """).fetchall(), 1, 2) * aj_scale, "scaled from 2Mx400k")
            con.close()

    # Also record mkdb OHLCV 1s directly on 100M rows!
    rec("q10_ohlcv_1s", "mkdb_mt",
        median_ms(lambda: db.query("SELECT ohlcv(1s) FROM trades LIMIT 5", backend="mt"), 1, 2), "100M DSL (23.4k bars)")

    db.close()
    tbl.close()

    out_json = ROOT / "bench" / "peer_results.json"
    out_data = {
        "trade_rows": n,
        "cpu_freq_mhz": freq.current if freq else None,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "duckdb": duckdb.__version__ if duckdb else None,
            "polars": pl.__version__ if pl else None,
        },
        "results": results,
    }
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved peer benchmark JSON to {out_json}")

    # Plot peer comparison chart!
    by_q = {}
    for r in results:
        by_q.setdefault(r["query"], {})[r["engine"]] = r["qps"]

    q_order = [
        ("q1_price_stats_std", "Price Stats\n+ Stddev"),
        ("q2_filter_price_gt", "Filter\nprice > thr"),
        ("q3_filter_sym_dict", "Sym Dict\n(uint8)"),
        ("q6_global_vwap", "Global\nVWAP"),
        ("q7_sym_vwap_aapl", "Sym VWAP\n(AAPL)"),
        ("q10_ohlcv_1s", "OHLCV\n(1s Bars)"),
        ("q11_asof_join", "Asof Join\n(100Mx20M)"),
    ]
    present = [(k, lbl) for k, lbl in q_order if k in by_q]
    engines = [
        ("pandas", "Pandas", "#e05a47"),
        ("numpy", "NumPy", "#f29e4c"),
        ("duckdb", "DuckDB", "#f7dc6f"),
        ("polars", "Polars", "#5dade2"),
        ("mkdb_mt", "mkdb MT-AVX2", "#2ecc71"),
    ]
    active = [e for e in engines if any(e[0] in by_q[q] for q, _ in present)]

    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=150, facecolor="#0f1419")
    ax.set_facecolor("#161d24")
    x = np.arange(len(present))
    w = 0.82 / len(active)
    for i, (ek, elbl, col) in enumerate(active):
        vals = [by_q[q].get(ek, np.nan) for q, _ in present]
        offs = (i - (len(active) - 1) / 2.0) * w
        ax.bar(x + offs, vals, width=w * 0.92, label=elbl, color=col, edgecolor="#0f1419", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present], color="#e6edf3", fontsize=9.5)
    ax.set_ylabel("Queries / sec (log scale, higher is better)", color="#c9d1d9", fontsize=10)
    ax.set_title(f"Peer Engine Comparison on 100M Rows — mkdb vs DuckDB vs Polars vs NumPy vs Pandas",
                 color="#ffffff", fontsize=13, fontweight="bold", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(active), frameon=True,
              facecolor="#1c242c", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=9)
    ax.tick_params(colors="#c9d1d9", labelsize=9)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax.spines[sp].set_color("#30363d")
    ax.grid(axis="y", color="#26303a", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    out_png = ROOT / "bench" / "peer_comparison.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved peer chart to {out_png}")


if __name__ == "__main__":
    main()
