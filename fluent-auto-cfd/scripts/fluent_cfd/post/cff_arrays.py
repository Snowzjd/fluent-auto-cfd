"""Hash-bound V221 arrays, independent of the native VTK Fluent reader.

The isolated HDF5 worker sends a small ASCII header followed by fixed-layout
little-endian arrays on stdout. Its only file inputs are the pinned DLL and
the final Case/Data pair. The parent owns the anonymous temporary stream,
does not accept pickles or arbitrary dtypes and checks both hashes again.

Coordinates are native SI metres. Connectivity is zero-based, with c1=-1
on boundaries (including coupled and periodic faces). Cell and face zone
metadata retain Fluent's one-based, inclusive native IDs. Cell fields are
in ascending native cell order. Pressure and velocities are NaN in solids.
"""
from __future__ import annotations

import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

from ._hdf_worker import DLL_SHA256, _ARRAY_SCHEMA, _MAX_CELLS, _LIMIT, _array_layout, _local_folder
from .field_reader import _verified_files


_TIMEOUT = 60
_MAX_HEADER = 131072
_FILES = {"final.cas.h5", "final.dat.h5"}


def _bound(folder, files, mode):
    _local_folder(folder, mode)
    if not isinstance(files, dict) or set(files) != _FILES:
        raise ValueError("Expected both final CFF SHA-256 values")
    for name in _FILES:
        path = folder / name
        if path.is_symlink() or path.resolve(strict=True) != path or path.stat().st_nlink != 1:
            raise ValueError("Linked CFF files are unsupported")
    _verified_files(folder, files)


def _zone_extent(zones, *, cells):
    keys = {"id", "minId", "maxId", "zoneType"} | (
        {"cellType", "dimension"} if cells else {"c0", "c1", "shadowZoneId"})
    if not isinstance(zones, dict) or not 1 <= len(zones) <= 128 or (cells and len(zones) != 3):
        raise ValueError("Invalid CFF zone inventory")
    ids, intervals = set(), []
    for name, row in zones.items():
        if (not name or not isinstance(row, dict) or set(row) != keys
                or any(type(value) is not int for value in row.values())
                or row["id"] <= 0 or row["id"] in ids
                or (cells and (row["cellType"] not in (4, 7) or row["dimension"] != 3 or row["zoneType"] != 1))):
            raise ValueError("Unsupported CFF zone record")
        ids.add(row["id"])
        intervals.append((row["minId"], row["maxId"]))
    end = 0
    for lo, hi in sorted(intervals):
        if not (lo == end+1 and lo <= hi <= (_MAX_CELLS if cells else _LIMIT)):
            raise ValueError("Overlapping, missing or oversized CFF ranges")
        end = hi
    return end


def _receive(stream, mode, files):
    stream.seek(0)
    packet = stream.readline(_MAX_HEADER + 1)
    if len(packet) > _MAX_HEADER or not packet.endswith(b"\n"):
        raise ValueError("Invalid CFF worker header size")
    header = json.loads(packet.decode("ascii"))
    if (not isinstance(header, dict) or header.get("schema") != _ARRAY_SCHEMA
            or header.get("mode") != mode or header.get("backend_sha256") != DLL_SHA256
            or header.get("files") != files):
        raise ValueError("CFF worker identity mismatch")
    cells = _zone_extent(header.get("cell_zones"), cells=True)
    if mode == "cell_zones":
        if stream.read(1):
            raise ValueError("Unexpected data in CFF metadata response")
        return header["cell_zones"]
    import numpy as np
    faces = _zone_extent(header.get("face_zones"), cells=False)
    sizes = header.get("sizes")
    if not isinstance(sizes, list) or len(sizes) != 4 or sizes[1] != faces or sizes[3] != cells:
        raise ValueError("CFF array dimensions disagree with the zone inventory")
    layout = _array_layout(*sizes)
    needed = sum(np.dtype(dtype).itemsize * prod(shape) for dtype, shape in layout.values())
    if stream.seek(0, 2) != len(packet) + needed:
        raise ValueError("Truncated or oversized CFF worker payload")
    stream.seek(len(packet))
    arrays = {"cell_zones": header["cell_zones"], "face_zones": header["face_zones"]}
    for name, (dtype, shape) in layout.items():
        value = np.empty(shape, dtype=dtype)
        if stream.readinto(memoryview(value).cast("B")) != value.nbytes:
            raise ValueError(f"Truncated CFF array: {name}")
        arrays[name] = value
    return arrays


def _read(results_dir, files, mode):
    folder = Path(results_dir)
    if folder.name == "results":
        folder = folder.absolute()
    files = files.copy() if isinstance(files, dict) else files
    _bound(folder, files, mode)
    worker = Path(__file__).resolve().with_name("_hdf_worker.py")
    if worker.is_symlink() or not worker.is_file():
        raise ValueError("Missing or linked HDF5 worker")
    request = json.dumps({"folder": str(folder), "files": files, "mode": mode}).encode("ascii")
    with TemporaryFile(mode="w+b") as stream:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(worker)], input=request, cwd=worker.parent,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                stdout=stream, stderr=subprocess.PIPE, timeout=_TIMEOUT, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Isolated CFF worker exceeded {_TIMEOUT} seconds") from exc
        if proc.returncode:
            lines = proc.stderr.decode("utf-8", errors="replace").splitlines()
            error = lines[-1][:300] if lines else "native worker exited unexpectedly"
            raise ValueError(f"Isolated CFF worker failed ({proc.returncode}): {error}")
        _bound(folder, files, mode)
        return _receive(stream, mode, files)


def read_cell_zones(results_dir: Path, *, files: dict) -> dict:
    """Inspect only the zone table. Legacy flat archives require an absolute local directory."""
    return _read(results_dir, files, "cell_zones")


def read_cff_arrays(results_dir: Path, *, files: dict) -> dict:
    """Read a verified V221 two-fluid/one-solid CFF pair without starting a solver."""
    return _read(results_dir, files, "arrays")
