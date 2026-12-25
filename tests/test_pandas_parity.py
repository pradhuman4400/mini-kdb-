import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def assert_close(got, exp, rel=1e-10, label=""):
    scale = max(1.0, abs(got), abs(exp))
    assert math.isfinite(got) and abs(got - exp) <= rel * scale, (
        f"{label}: got={got}, expected={exp}, diff={abs(got - exp)}"
    )


def main():
    root = Path(__file__).resolve().parents[1]
    test_exe = root / "bin" / "mkdb_tests.exe"
    if not test_exe.exists():
        test_exe = root / "bin" / "mkdb_tests"
    assert test_exe.exists(), f"Missing {test_exe}; build first"

    tmp = Path(tempfile.mkdtemp(prefix="mkdb_parity_"))
    try:
        subprocess.run([str(test_exe), "--dump-fixture", str(tmp)], check=True)
        cpp = json.loads((tmp / "cpp_expected.json").read_text())
        trades = pd.read_csv(tmp / "trades.csv")
        quotes = pd.read_csv(tmp / "quotes.csv")

        # 1. Global VWAP
        pv = trades["price"].to_numpy() * trades["volume"].to_numpy(dtype=np.float64)
        vwap = pv.sum() / trades["volume"].to_numpy(dtype=np.float64).sum()
        assert_close(cpp["vwap"], vwap, 1e-12, "vwap")

        # 2. Rolling VWAP (window = 50, min_periods = 1)
        rv_num = pd.Series(pv).rolling(50, min_periods=1).sum()
        rv_den = trades["volume"].astype(np.float64).rolling(50, min_periods=1).sum()
        rvwap = (rv_num / rv_den).to_numpy()
        assert_close(cpp["rolling_vwap_50_sum"], float(rvwap.sum()), 1e-10, "rolling_vwap_50_sum")
        assert_close(cpp["rolling_vwap_50_last"], float(rvwap[-1]), 1e-12, "rolling_vwap_50_last")

        # 3. EMA (alpha = 0.05, adjust=False)
        ema = trades["price"].ewm(alpha=0.05, adjust=False).mean().to_numpy()
        assert_close(cpp["ema_005_sum"], float(ema.sum()), 1e-11, "ema_005_sum")
        assert_close(cpp["ema_005_last"], float(ema[-1]), 1e-12, "ema_005_last")

        # 4. OHLCV 1000s bars
        bar_ns = 1_000_000_000_000
        trades["bar"] = (trades["ts"] // bar_ns) * bar_ns
        grp = trades.groupby("bar", sort=True)
        assert cpp["ohlcv_bars"] == len(grp), f"bars: {cpp['ohlcv_bars']} != {len(grp)}"
        first_bar = next(iter(grp))[1]
        assert_close(cpp["ohlcv_bar0_open"], float(first_bar["price"].iloc[0]), 1e-12, "bar0_open")
        assert_close(cpp["ohlcv_bar0_high"], float(first_bar["price"].max()), 1e-12, "bar0_high")
        assert_close(cpp["ohlcv_bar0_low"], float(first_bar["price"].min()), 1e-12, "bar0_low")
        assert_close(cpp["ohlcv_bar0_close"], float(first_bar["price"].iloc[-1]), 1e-12, "bar0_close")
        assert_close(cpp["ohlcv_bar0_vol"], float(first_bar["volume"].sum()), 1e-12, "bar0_vol")

        # 5. Asof Join (merge_asof backward by sym on ts)
        joined = pd.merge_asof(
            trades.sort_values("ts"),
            quotes.sort_values("ts"),
            on="ts",
            by="sym",
            direction="backward",
        )
        matched = joined.dropna(subset=["bid", "ask"])
        unmatched_n = len(joined) - len(matched)
        assert cpp["aj_matched"] == len(matched), f"aj matched {cpp['aj_matched']} != {len(matched)}"
        assert cpp["aj_unmatched"] == unmatched_n, f"aj unmatched {cpp['aj_unmatched']} != {unmatched_n}"
        mid = 0.5 * (matched["bid"] + matched["ask"])
        spread = matched["ask"] - matched["bid"]
        eff_half = (matched["price"] - mid).abs()
        assert_close(cpp["aj_avg_mid"], float(mid.mean()), 1e-12, "aj_avg_mid")
        assert_close(cpp["aj_avg_spread"], float(spread.mean()), 1e-12, "aj_avg_spread")
        assert_close(cpp["aj_avg_eff_half"], float(eff_half.mean()), 1e-12, "aj_avg_eff_half")

        # 6. Stddev (population, ddof=0)
        assert_close(cpp["stddev"], float(trades["price"].std(ddof=0)), 1e-10, "stddev")

        # 7. Asof join with 10s tolerance
        joined_tol = pd.merge_asof(
            trades.sort_values("ts"),
            quotes.sort_values("ts"),
            on="ts",
            by="sym",
            direction="backward",
            tolerance=10_000_000_000,
        )
        matched_tol = joined_tol.dropna(subset=["bid", "ask"])
        assert cpp["aj_tol_matched"] == len(matched_tol), (
            f"aj_tol_matched {cpp['aj_tol_matched']} != {len(matched_tol)}"
        )

        # 8. Time-based rolling VWAP (50s inclusive window: t - t_head <= 50s)
        dt_idx = pd.to_datetime(trades["ts"], unit="ns")
        pv_ts = pd.Series(pv, index=dt_idx)
        v_ts = pd.Series(trades["volume"].to_numpy(dtype=np.float64), index=dt_idx)
        rvw50s = (pv_ts.rolling("50s", closed="both").sum() / v_ts.rolling("50s", closed="both").sum()).to_numpy()
        assert_close(cpp["rolling_vwap_50s_sum"], float(rvw50s.sum()), 1e-9, "rolling_vwap_50s_sum")
        assert_close(cpp["rolling_vwap_50s_last"], float(rvw50s[-1]), 1e-12, "rolling_vwap_50s_last")

        print("[PASS] Pandas/NumPy parity verified on 20,000 trades x 5,000 quotes:")
        print(f"       VWAP={vwap:.6f}, std={trades['price'].std(ddof=0):.6f}, "
              f"EMA_last={ema[-1]:.6f}, rvw50s_last={rvw50s[-1]:.6f}, "
              f"OHLCV_bars={len(grp)}, AJ_matched={len(matched)}/{len(joined)}, "
              f"AJ_tol10s={len(matched_tol)}, avg_spread={spread.mean():.6f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
