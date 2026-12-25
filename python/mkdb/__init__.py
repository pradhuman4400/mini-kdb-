"""Zero-dependency Python bindings for mkdb via the C ABI & Arrow C Data Interface.

Provides zero-copy read-only NumPy views directly over mkdb's MapViewOfFile/mmap buffers,
SIMD-accelerated analytics (VWAP, EMA, fused stats/stddev, asof join with tolerance),
Arrow C Data Interface export, WAL-backed RDB ingest, and date-partitioned HDB queries.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import socket
import struct
from pathlib import Path
from typing import Optional

import numpy as np

BACKENDS = {
    "scalar": 0,
    "autovec": 1,
    "avx2": 2,
    "avx512": 3,
    "mt": 4,
    "mt_avx2": 4,
}


class _AggC(ctypes.Structure):
    _fields_ = [
        ("sum", ctypes.c_double),
        ("min_v", ctypes.c_double),
        ("max_v", ctypes.c_double),
        ("mean", ctypes.c_double),
        ("stddev", ctypes.c_double),
        ("vwap", ctypes.c_double),
        ("vol_sum", ctypes.c_double),
        ("count", ctypes.c_uint64),
    ]


class _AjC(ctypes.Structure):
    _fields_ = [
        ("matched", ctypes.c_uint64),
        ("unmatched", ctypes.c_uint64),
        ("avg_mid", ctypes.c_double),
        ("avg_spread", ctypes.c_double),
        ("avg_eff_half", ctypes.c_double),
    ]


class ArrowSchema(ctypes.Structure):
    pass


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    pass


ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))),
    ("private_data", ctypes.c_void_p),
]


def _load_lib() -> ctypes.CDLL:
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "bin" / "mkdb_c.dll",
        root / "bin" / "libmkdb_c.so",
        root / "bin" / "libmkdb_c.dylib",
    ]
    for p in candidates:
        if p.exists():
            if os.name == "nt":
                os.add_dll_directory(str(p.parent))
                mingw_bin = Path(r"C:\msys64\ucrt64\bin")
                if mingw_bin.exists():
                    os.add_dll_directory(str(mingw_bin))
            lib = ctypes.CDLL(str(p))
            _configure_signatures(lib)
            atexit.register(lib.mkdb_shutdown)
            return lib
    raise FileNotFoundError(f"Could not find mkdb_c shared library in {[str(c) for c in candidates]}")


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.mkdb_shutdown.argtypes = []
    lib.mkdb_shutdown.restype = None
    lib.mkdb_last_error.restype = ctypes.c_char_p
    lib.mkdb_table_open.argtypes = [ctypes.c_char_p]
    lib.mkdb_table_open.restype = ctypes.c_void_p
    lib.mkdb_table_close.argtypes = [ctypes.c_void_p]
    lib.mkdb_table_row_count.argtypes = [ctypes.c_void_p]
    lib.mkdb_table_row_count.restype = ctypes.c_uint64
    lib.mkdb_table_is_parted.argtypes = [ctypes.c_void_p]
    lib.mkdb_table_is_parted.restype = ctypes.c_int
    lib.mkdb_table_raw_bytes.argtypes = [ctypes.c_void_p]
    lib.mkdb_table_raw_bytes.restype = ctypes.c_uint64
    lib.mkdb_table_disk_bytes.argtypes = [ctypes.c_void_p]
    lib.mkdb_table_disk_bytes.restype = ctypes.c_uint64

    lib.mkdb_col_double_ptr.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.mkdb_col_double_ptr.restype = ctypes.POINTER(ctypes.c_double)
    lib.mkdb_col_u8_ptr.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)]
    lib.mkdb_col_u8_ptr.restype = ctypes.POINTER(ctypes.c_uint8)
    lib.mkdb_col_decode_i64.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
    ]
    lib.mkdb_col_decode_i64.restype = ctypes.c_int
    lib.mkdb_col_export_arrow.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p,
        ctypes.POINTER(ArrowSchema), ctypes.POINTER(ArrowArray),
    ]
    lib.mkdb_col_export_arrow.restype = ctypes.c_int

    lib.mkdb_table_full_agg.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_AggC)]
    lib.mkdb_table_full_agg.restype = ctypes.c_int
    lib.mkdb_table_vwap.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_AggC)]
    lib.mkdb_table_vwap.restype = ctypes.c_int
    lib.mkdb_table_ema.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    lib.mkdb_table_ema.restype = ctypes.c_int
    lib.mkdb_table_asof_join.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64,
        ctypes.c_int, ctypes.POINTER(_AjC),
    ]
    lib.mkdb_table_asof_join.restype = ctypes.c_int

    lib.mkdb_db_open.restype = ctypes.c_void_p
    lib.mkdb_db_close.argtypes = [ctypes.c_void_p]
    lib.mkdb_db_mount.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.mkdb_db_mount.restype = ctypes.c_int
    lib.mkdb_table_query_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.mkdb_table_query_json.restype = ctypes.c_int

    lib.mkdb_rdb_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.mkdb_rdb_open.restype = ctypes.c_void_p
    lib.mkdb_rdb_close.argtypes = [ctypes.c_void_p]
    lib.mkdb_rdb_insert.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_double, ctypes.c_int64, ctypes.c_uint8]
    lib.mkdb_rdb_insert.restype = ctypes.c_int
    lib.mkdb_rdb_sync.argtypes = [ctypes.c_void_p]
    lib.mkdb_rdb_sync.restype = ctypes.c_int
    lib.mkdb_rdb_row_count.argtypes = [ctypes.c_void_p]
    lib.mkdb_rdb_row_count.restype = ctypes.c_uint64
    lib.mkdb_rdb_recovered_count.argtypes = [ctypes.c_void_p]
    lib.mkdb_rdb_recovered_count.restype = ctypes.c_uint64
    lib.mkdb_rdb_flush_to_hdb.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.mkdb_rdb_flush_to_hdb.restype = ctypes.c_int

    lib.mkdb_hdb_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.mkdb_hdb_open.restype = ctypes.c_void_p
    lib.mkdb_hdb_close.argtypes = [ctypes.c_void_p]
    lib.mkdb_hdb_partition_count.argtypes = [ctypes.c_void_p]
    lib.mkdb_hdb_partition_count.restype = ctypes.c_uint64
    lib.mkdb_hdb_total_rows.argtypes = [ctypes.c_void_p]
    lib.mkdb_hdb_total_rows.restype = ctypes.c_uint64
    lib.mkdb_hdb_aggregate.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(_AggC), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mkdb_hdb_aggregate.restype = ctypes.c_int


_LIB: Optional[ctypes.CDLL] = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def _bk(backend: str) -> int:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose from {list(BACKENDS)}")
    return BACKENDS[backend]


def _err(lib: ctypes.CDLL) -> str:
    msg = lib.mkdb_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown error"


class Table:
    _h = 0

    def __init__(self, handle: int):
        self._h = handle

    @classmethod
    def open(cls, path: str | os.PathLike) -> "Table":
        lib = _lib()
        h = lib.mkdb_table_open(str(path).encode("utf-8"))
        if not h:
            raise RuntimeError(f"Failed to open table {path}: {_err(lib)}")
        return cls(h)

    def close(self) -> None:
        if self._h:
            _lib().mkdb_table_close(self._h)
            self._h = 0

    def __enter__(self) -> "Table":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def row_count(self) -> int:
        return int(_lib().mkdb_table_row_count(self._h))

    @property
    def is_parted(self) -> bool:
        return bool(_lib().mkdb_table_is_parted(self._h))

    @property
    def raw_bytes(self) -> int:
        return int(_lib().mkdb_table_raw_bytes(self._h))

    @property
    def disk_bytes(self) -> int:
        return int(_lib().mkdb_table_disk_bytes(self._h))

    def column_numpy(self, col: str) -> np.ndarray:
        """Zero-copy read-only NumPy view directly over mkdb's memory-mapped column."""
        lib = _lib()
        length = ctypes.c_uint64(0)
        bcol = col.encode("utf-8")
        dp = lib.mkdb_col_double_ptr(self._h, bcol, ctypes.byref(length))
        if dp:
            arr = np.ctypeslib.as_array(dp, shape=(length.value,))
            arr.setflags(write=False)
            return arr
        up = lib.mkdb_col_u8_ptr(self._h, bcol, ctypes.byref(length))
        if up:
            arr = np.ctypeslib.as_array(up, shape=(length.value,))
            arr.setflags(write=False)
            return arr
        raise RuntimeError(f"Zero-copy view unavailable for column {col!r}: {_err(lib)}")

    def decode_i64(self, col: str, start: int = 0, count: Optional[int] = None, backend: str = "avx2") -> np.ndarray:
        lib = _lib()
        n = self.row_count - start if count is None else count
        out = np.empty(n, dtype=np.int64)
        ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        rc = lib.mkdb_col_decode_i64(self._h, col.encode("utf-8"), start, n, ptr, _bk(backend))
        if rc != 0:
            raise RuntimeError(_err(lib))
        return out

    def export_arrow_c(self, col: str) -> tuple[ArrowSchema, ArrowArray]:
        """Export zero-copy Arrow C Data Interface structs (works with pyarrow/polars/duckdb)."""
        lib = _lib()
        schema = ArrowSchema()
        array = ArrowArray()
        rc = lib.mkdb_col_export_arrow(self._h, col.encode("utf-8"), ctypes.byref(schema), ctypes.byref(array))
        if rc != 0:
            raise RuntimeError(_err(lib))
        return schema, array

    def full_agg(self, with_vol: bool = True, backend: str = "mt") -> dict:
        lib = _lib()
        out = _AggC()
        rc = lib.mkdb_table_full_agg(self._h, int(with_vol), _bk(backend), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(_err(lib))
        return {k: getattr(out, k) for k, _ in _AggC._fields_}

    def vwap(self, sym: str = "", backend: str = "mt") -> float:
        lib = _lib()
        out = _AggC()
        rc = lib.mkdb_table_vwap(self._h, sym.encode("utf-8") if sym else None, _bk(backend), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(_err(lib))
        return float(out.vwap)

    def ema(self, alpha: float, backend: str = "mt") -> np.ndarray:
        lib = _lib()
        out = np.empty(self.row_count, dtype=np.float64)
        rc = lib.mkdb_table_ema(self._h, alpha, _bk(backend), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        if rc != 0:
            raise RuntimeError(_err(lib))
        return out

    def asof_join(self, quotes: "Table", sym: str = "", tolerance_ns: int = -1, backend: str = "mt") -> dict:
        lib = _lib()
        out = _AjC()
        rc = lib.mkdb_table_asof_join(
            self._h, quotes._h, sym.encode("utf-8") if sym else None, tolerance_ns, _bk(backend), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(_err(lib))
        return {k: getattr(out, k) for k, _ in _AjC._fields_}


class Database:
    _h = 0

    def __init__(self):
        self._h = _lib().mkdb_db_open()

    def mount(self, name: str, path: str | os.PathLike) -> None:
        lib = _lib()
        if lib.mkdb_db_mount(self._h, name.encode("utf-8"), str(path).encode("utf-8")) != 0:
            raise RuntimeError(_err(lib))

    def query(self, sql: str, backend: str = "mt") -> dict:
        lib = _lib()
        buf = ctypes.create_string_buffer(1024 * 1024)
        rc = lib.mkdb_table_query_json(self._h, sql.encode("utf-8"), _bk(backend), buf, len(buf))
        if rc < 0:
            raise RuntimeError(_err(lib))
        return json.loads(buf.value.decode("utf-8"))

    def close(self) -> None:
        if self._h:
            _lib().mkdb_db_close(self._h)
            self._h = 0

    def __del__(self) -> None:
        self.close()


class Rdb:
    _h = 0

    def __init__(self, wal_path: str | os.PathLike, recover: bool = True):
        lib = _lib()
        self._h = lib.mkdb_rdb_open(str(wal_path).encode("utf-8"), int(recover))
        if not self._h:
            raise RuntimeError(_err(lib))

    def insert(self, ts_ns: int, sym: str, price: float, volume: int, side: int = 0) -> None:
        lib = _lib()
        if lib.mkdb_rdb_insert(self._h, ts_ns, sym.encode("utf-8"), price, volume, side) != 0:
            raise RuntimeError(_err(lib))

    def sync(self) -> None:
        _lib().mkdb_rdb_sync(self._h)

    @property
    def row_count(self) -> int:
        return int(_lib().mkdb_rdb_row_count(self._h))

    @property
    def recovered_count(self) -> int:
        return int(_lib().mkdb_rdb_recovered_count(self._h))

    def flush_to_hdb(self, hdb_root: str | os.PathLike, date_str: str, table_name: str = "trades",
                     parted: bool = True, dec64: bool = False) -> None:
        lib = _lib()
        rc = lib.mkdb_rdb_flush_to_hdb(
            self._h, str(hdb_root).encode("utf-8"), date_str.encode("utf-8"),
            table_name.encode("utf-8"), int(parted), int(dec64),
        )
        if rc != 0:
            raise RuntimeError(_err(lib))

    def close(self) -> None:
        if self._h:
            _lib().mkdb_rdb_close(self._h)
            self._h = 0

    def __del__(self) -> None:
        self.close()


class Hdb:
    _h = 0

    def __init__(self, root_dir: str | os.PathLike, table_name: str = "trades"):
        lib = _lib()
        self._h = lib.mkdb_hdb_open(str(root_dir).encode("utf-8"), table_name.encode("utf-8"))
        if not self._h:
            raise RuntimeError(_err(lib))

    @property
    def partition_count(self) -> int:
        return int(_lib().mkdb_hdb_partition_count(self._h))

    @property
    def total_rows(self) -> int:
        return int(_lib().mkdb_hdb_total_rows(self._h))

    def aggregate(self, date_from: str = "", date_to: str = "", sym: str = "", backend: str = "mt") -> dict:
        lib = _lib()
        out = _AggC()
        sc = ctypes.c_uint64(0)
        pr = ctypes.c_uint64(0)
        rc = lib.mkdb_hdb_aggregate(
            self._h,
            date_from.encode("utf-8") if date_from else None,
            date_to.encode("utf-8") if date_to else None,
            sym.encode("utf-8") if sym else None,
            _bk(backend), ctypes.byref(out), ctypes.byref(sc), ctypes.byref(pr),
        )
        if rc != 0:
            raise RuntimeError(_err(lib))
        res = {k: getattr(out, k) for k, _ in _AggC._fields_}
        res["partitions_scanned"] = sc.value
        res["partitions_pruned"] = pr.value
        return res

    def close(self) -> None:
        if self._h:
            _lib().mkdb_hdb_close(self._h)
            self._h = 0

    def __del__(self) -> None:
        self.close()


class Client:
    """Zero-dependency TCP binary IPC client for `mkdb --serve`.

    Supports both:
      - `query()` (MKIP v1): compact JSON with display-formatted strings.
      - `query_binary()` (MKIP v2): lossless IEEE-754 `float64` / `int64` binary columns
        decoded zero-copy via `np.frombuffer`.
    """

    _MAGIC = 0x50494B4D  # 'MKIP'
    _VERSION_JSON = 1
    _VERSION_BIN = 2

    def __init__(self, host: str = "127.0.0.1", port: int = 5000, timeout: float = 10.0):
        self.host = host
        self.port = port
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("IPC server closed connection")
            buf.extend(chunk)
        return bytes(buf)

    def _exchange(self, version: int, sql: str, backend: str) -> tuple[int, bytes]:
        payload = sql.encode("utf-8")
        hdr = struct.pack("<IIII", self._MAGIC, version, _bk(backend), len(payload))
        self._sock.sendall(hdr + payload)
        status, body_len = struct.unpack("<II", self._recv_exact(8))
        return status, self._recv_exact(body_len)

    def query(self, sql: str, backend: str = "mt") -> dict:
        status, raw = self._exchange(self._VERSION_JSON, sql, backend)
        body = raw.decode("utf-8")
        parsed = json.loads(body)
        if status != 0:
            raise RuntimeError(parsed.get("error", body))
        return parsed

    def query_binary(self, sql: str, backend: str = "mt") -> dict:
        """Execute query using MKIP v2 lossless binary columnar wire framing."""
        status, raw = self._exchange(self._VERSION_BIN, sql, backend)
        if status != 0:
            body = raw.decode("utf-8")
            parsed = json.loads(body)
            raise RuntimeError(parsed.get("error", body))
        elapsed_ns, rows_scanned, rows_matched, bk_id, n_cols, n_rows = struct.unpack_from("<QQQIII", raw, 0)
        off = 36
        columns: dict[str, np.ndarray | list[str]] = {}
        col_names: list[str] = []
        for _ in range(n_cols):
            name_len, kind, _pad = struct.unpack_from("<HBB", raw, off)
            off += 4
            name = raw[off:off + name_len].decode("utf-8")
            off += name_len
            col_names.append(name)
            if kind == 1:
                nbytes = n_rows * 8
                columns[name] = np.frombuffer(raw, dtype="<i8", count=n_rows, offset=off).copy()
                off += nbytes
            elif kind == 2:
                nbytes = n_rows * 8
                columns[name] = np.frombuffer(raw, dtype="<f8", count=n_rows, offset=off).copy()
                off += nbytes
            else:
                vals: list[str] = []
                for _ri in range(n_rows):
                    (slen,) = struct.unpack_from("<I", raw, off)
                    off += 4
                    vals.append(raw[off:off + slen].decode("utf-8"))
                    off += slen
                columns[name] = vals
        return {
            "elapsed_ms": elapsed_ns / 1e6,
            "rows_scanned": rows_scanned,
            "rows_matched": rows_matched,
            "backend_id": bk_id,
            "n_rows": n_rows,
            "column_names": col_names,
            "columns": columns,
        }

    def close(self) -> None:
        if getattr(self, "_sock", None) is not None:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *args) -> None:
        self.close()
