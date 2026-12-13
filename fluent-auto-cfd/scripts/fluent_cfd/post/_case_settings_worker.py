"""Isolated, read-only reader for the native V221 Rampant Variables dataset."""
from __future__ import annotations

import ctypes as c
import json
import os
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fluent_cfd.post._hdf_worker import DLL_SHA256, _I, _N, _P, _S, _U, _Reader, _check, _local_folder, _require


DATASET = "settings/Rampant Variables"
CASE_FILES = {"initial": "setup/initial.cas.h5", "final": "results/final.cas.h5"}
_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
_HASH = re.compile(r"[0-9a-f]{64}")
_MAX_SETTINGS_BYTES = 1024 * 1024
_KEY = rb"pressure/extrapolate-inlet\?"


class _SettingsReader(_Reader):
    def read_settings(self, path):
        with self.handle("F", "Fopen", [_S, c.c_uint, _I], os.fsencode(path), 0, 0) as file:
            key = self.hard_path(file, DATASET)
            with self.handle("D", "Dopen2", [_I, _S, _I], file, key, 0) as dataset, \
                    self.handle("S", "Dget_space", [_I], dataset) as space, \
                    self.handle("T", "Dget_type", [_I], dataset) as dtype, \
                    self.handle("P", "Dget_create_plist", [_I], dataset) as props:
                size = self.call("Tget_size", _U, [_I], dtype)
                _require(0 < size <= _MAX_SETTINGS_BYTES and self.call("Tget_class", _N, [_I], dtype) == 3
                         and self.call("Tis_variable_str", _N, [_I], dtype) == 0
                         and self.call("Sget_simple_extent_npoints", _I, [_I], space) == 1,
                         "Expected one bounded, fixed-width settings string")
                _require(self.call("Pget_layout", _N, [_I], props) == 1
                         and self.call("Pget_external_count", _N, [_I], props) == 0
                         and self.call("Pget_nfilters", _N, [_I], props) == 0
                         and self.call("Dget_storage_size", _U, [_I], dataset) == size,
                         "Expected contiguous settings without external storage or filters")
                raw = c.create_string_buffer(size)
                self.call("Dread", _N, [_I, _I, _I, _I, _I, _P], dataset, dtype, 0, 0, 0, raw)
        return _inlet_pressure_extrapolation(raw.raw)


def _inlet_pressure_extrapolation(raw):
    contents = raw.rstrip(b"\x00")
    _require(b"\x00" not in contents, "Unexpected embedded NUL in native settings")
    rows = re.findall(rb"(?m)^[ \t]*\([ \t]*" + _KEY + rb"(?=[ \t\r\n()]|$)[^\r\n]*", contents)
    _require(len(rows) == 1, "Missing or duplicate native inlet-pressure extrapolation")
    match = re.fullmatch(rb"[ \t]*\([ \t]*" + _KEY + rb"[ \t]+(#[tf])[ \t]*\)[ \t]*", rows[0])
    _require(match is not None, "Malformed native inlet-pressure extrapolation")
    return match[1] == b"#t"


def _inputs(request):
    folder = Path(request["folder"])
    cases = request["cases"]
    _local_folder(folder, "cell_zones")
    _require(_RUN.fullmatch(folder.name) and set(cases) in ({"final"}, {"initial", "final"}),
             "Unexpected settings evidence inventory")
    files = {}
    for role, identity in cases.items():
        run_id, signature = identity["run_id"], identity["sha256"]
        _require(_RUN.fullmatch(run_id) and _HASH.fullmatch(signature)
                 and (role == "initial" or run_id == folder.name), "Invalid settings Case identity")
        path = folder.parent / run_id / CASE_FILES[role]
        _local_folder(path.parent, "cell_zones")
        _require(path.stat().st_nlink == 1, "Linked Case files are unsupported")
        _check(path, signature)
        files[role] = (path, signature)
    return files


def _read(request):
    files = _inputs(request)
    reader = _SettingsReader()
    result = {}
    for role, (path, signature) in files.items():
        value = reader.read_settings(path)
        _check(path, signature)
        result[role] = {"sha256": signature, "inlet_pressure_extrapolation": value}
    return {"backend_sha256": DLL_SHA256, "dataset": DATASET, "cases": result}


if __name__ == "__main__":
    try:
        payload = sys.stdin.read(8193)
        _require(len(payload) <= 8192, "Oversized settings worker request")
        print(json.dumps(_read(json.loads(payload)), allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        detail = "Unable to open a bound native Case file or its HDF5 backend" if isinstance(exc, OSError) else str(exc)
        print(detail, file=sys.stderr)
        raise SystemExit(1) from exc
