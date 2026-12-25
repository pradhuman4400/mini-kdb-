import ctypes
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import mkdb


def assert_close(a, b, rel=1e-10, label=""):
    scale = max(1.0, abs(a), abs(b))
    assert math.isfinite(a) and abs(a - b) <= rel * scale, f"{label}: {a} != {b}"


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mkdb_py_test_"))
    try:
        wal = tmp / "live.wal"
        hdb_root = tmp / "hdb"

        # 1. RDB + WAL insert & flush -> HDB
        rdb = mkdb.Rdb(wal, recover=False)
        t0 = 1798100000_000_000_000
        for i in range(400):
            sym = "AAPL" if i % 2 == 0 else "MSFT"
            rdb.insert(t0 + i * 1_000_000, sym, 150.0 + i * 0.5, 100 + i, i & 1)
        rdb.sync()
        assert rdb.row_count == 400

        # Simulate crash recovery on fresh RDB handle
        rdb.close()
        rdb2 = mkdb.Rdb(wal, recover=True)
        assert rdb2.recovered_count == 400
        rdb2.flush_to_hdb(hdb_root, "2026.12.25", "trades", parted=True, dec64=False)
        assert rdb2.row_count == 0
        rdb2.close()

        # 2. HDB aggregate with partition pruning
        hdb = mkdb.Hdb(hdb_root, "trades")
        assert hdb.partition_count == 1
        assert hdb.total_rows == 400
        agg = hdb.aggregate(date_from="2026.12.25", date_to="2026.12.25", backend="mt")
        assert agg["count"] == 400
        assert agg["partitions_scanned"] == 1 and agg["partitions_pruned"] == 0
        hdb.close()

        # 3. Zero-copy Table -> NumPy + Arrow C Data Interface
        tbl_dir = hdb_root / "2026.12.25" / "trades"
        with mkdb.Table.open(tbl_dir) as tbl:
            assert tbl.row_count == 400
            assert tbl.is_parted
            price_np = tbl.column_numpy("price")
            assert price_np.shape == (400,) and price_np.dtype == np.float64
            assert not price_np.flags.writeable  # read-only zero-copy mmap view

            # Verify Arrow C Data Interface export points to the exact same mmap address!
            schema, arr = tbl.export_arrow_c("price")
            assert schema.format == b"g"
            assert arr.length == 400 and arr.null_count == 0 and arr.n_buffers == 2
            assert arr.buffers[1] == price_np.ctypes.data, "Arrow export must be zero-copy!"
            arr.release(ctypes.byref(arr))
            schema.release(ctypes.byref(schema))

            fa = tbl.full_agg(with_vol=True, backend="mt")
            assert_close(fa["mean"], float(price_np.mean()), 1e-12, "full_agg mean")
            assert_close(fa["stddev"], float(price_np.std(ddof=0)), 1e-11, "full_agg stddev")
            assert_close(fa["vwap"], agg["vwap"], 1e-12, "table vs hdb vwap")

            vol_np = tbl.decode_i64("volume", backend="avx2").astype(np.float64)
            expected_vwap = float((price_np * vol_np).sum() / vol_np.sum())
            assert_close(tbl.vwap(backend="mt"), expected_vwap, 1e-12, "vwap vs numpy")

            # Verify EMA matches loop recurrence
            ema = tbl.ema(0.1, backend="mt")
            y = float(price_np[0])
            for i in range(1, len(price_np)):
                y = 0.1 * float(price_np[i]) + 0.9 * y
            assert_close(float(ema[-1]), y, 1e-11, "ema last")

            # Verify SQL/DSL query JSON API
            db = mkdb.Database()
            db.mount("trades", tbl_dir)
            qres = db.query("SELECT count(), stddev(price), vwap() FROM trades", backend="mt")
            assert qres["rows_matched"] == 400
            assert qres["columns"] == ["count", "std_price", "vwap"]
            db.close()

        # 4. TCP binary IPC server + persistent keep-alive Python Client roundtrip
        mkdb_bin = ROOT / "bin" / ("mkdb.exe" if sys.platform == "win32" else "mkdb")
        assert mkdb_bin.exists(), f"Missing mkdb binary: {mkdb_bin}"
        proc = subprocess.Popen(
            [str(mkdb_bin), "--serve", "--data", str(hdb_root / "2026.12.25"), "--host", "127.0.0.1", "--port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            banner = proc.stdout.readline().strip()
            m = re.search(r"127\.0\.0\.1:(\d+)", banner)
            assert m, f"Unexpected IPC startup banner: {banner!r}"
            port = int(m.group(1))
            with mkdb.Client("127.0.0.1", port, timeout=5.0) as cli, mkdb.Client("127.0.0.1", port, timeout=5.0) as cli2:
                # 1. MKIP v1 JSON (display-formatted strings)
                r1 = cli.query("SELECT count(), stddev(price), vwap() FROM trades", backend="mt")
                assert r1["rows_matched"] == 400
                assert r1["columns"] == ["count", "std_price", "vwap"]
                assert r1["rows"][0][2] == f"{agg['vwap']:.4f}", (
                    f"IPC v1 vwap mismatch: {r1['rows'][0][2]} vs {agg['vwap']:.4f}"
                )

                # 2. Second concurrent keep-alive client using MKIP v2 lossless IEEE-754 binary!
                rb = cli2.query_binary("SELECT count(), stddev(price), vwap() FROM trades", backend="mt")
                assert rb["rows_matched"] == 400 and rb["n_rows"] == 1
                assert rb["columns"]["count"].dtype == np.int64 and int(rb["columns"]["count"][0]) == 400
                assert rb["columns"]["vwap"].dtype == np.float64
                assert_close(float(rb["columns"]["vwap"][0]), agg["vwap"], 1e-13, "IPC v2 lossless vwap")
                assert_close(float(rb["columns"]["std_price"][0]), agg["stddev"], 1e-12, "IPC v2 lossless stddev")

                # 3. Multi-row OHLCV over MKIP v2 binary columns
                rb_bar = cli2.query_binary("SELECT ohlcv(1m) FROM trades LIMIT 5", backend="mt")
                assert rb_bar["columns"]["bar_ts"].dtype == np.int64
                assert rb_bar["columns"]["open"].dtype == np.float64
                assert rb_bar["columns"]["trades"].dtype == np.int64
                assert rb_bar["n_rows"] >= 1

                # 4. Keep-alive query still works on cli1 while cli2 remained open!
                r2 = cli.query("SELECT min(price), max(price) FROM trades", backend="avx2")
                assert r2["rows_matched"] == 400

                got_err = False
                try:
                    cli.query_binary("SELECT bogus() FROM nonexistent", backend="avx2")
                except RuntimeError:
                    got_err = True
                assert got_err, "Expected RuntimeError for invalid IPC v2 query"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        print("[PASS] Python zero-copy bindings, Arrow C Data Interface, WAL recovery, HDB, and IPC Client tests passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
