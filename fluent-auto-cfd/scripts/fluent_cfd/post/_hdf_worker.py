"""Private, isolated reader for the inspected Windows VTK wheel and V221 face layout.

Never load the native library in the CLI process. No arbitrary library,
dataset, or output filename is accepted. HDF5 file access is read-only.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as c
from hashlib import file_digest
import json
from math import prod
import os
from pathlib import Path
import sys
import sysconfig


DLL_SHA256 = "344158588559dc51a33c6f52174bb3095477f59bee45619540bbf352d055fc78"
_I, _U, _P, _S, _N = c.c_int64, c.c_uint64, c.c_void_p, c.c_char_p, c.c_int
_LIMIT = 2_000_000
_MAX_CELLS, _MAX_NODES, _MAX_REFS = 500_000, 1_000_000, 8_000_000
_ARRAY_SCHEMA = "fluent-auto-cfd/cff-arrays-v1"
_CELL_FIELDS = {"temperature_k": "T", "gauge_pa": "P", "u": "U", "v": "V", "w": "W", "density": "DENSITY"}
_VECTOR_LIMITS = {"names": 1, "ids": 128, "field": _LIMIT, "counts": _LIMIT,
                  "adjacency": _LIMIT, "nodes": _MAX_REFS, "xyz": _MAX_NODES*3, "cell": _MAX_CELLS}


def _array_layout(nodes, faces, references, cells):
    _require(all(type(i) is int and 0 < i <= cap for i, cap in
                 ((nodes, _MAX_NODES), (faces, _LIMIT), (references, _MAX_REFS), (cells, _MAX_CELLS)))
             and 3*faces <= references <= 256*faces, "Invalid or oversized CFF array dimensions")
    return {"xyz": ("<f8", (nodes, 3)), "face_sizes": ("<i4", (faces,)),
            "face_nodes": ("<i4", (references,)), "c0": ("<i4", (faces,)), "c1": ("<i4", (faces,)),
            **{key: ("<f8", (cells,)) for key in _CELL_FIELDS}}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(path, expected):
    _require(path.is_file() and not path.is_symlink() and path.absolute() == path.resolve(),
             "Unsafe or missing native input")
    with path.open("rb") as stream:
        _require(file_digest(stream, "sha256").hexdigest() == expected, "Native input SHA-256 mismatch")


def _worker_entry():
    """Only fixed local worker entry points may instantiate the HDF5 reader."""
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode and sys.argv):
        return False
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if not main_file:
        return False
    actual = Path(main_file).absolute()
    trusted = Path(__file__).resolve().parent
    return (actual == Path(sys.argv[0]).absolute() and actual.parent == trusted
            and actual.name in ("_hdf_worker.py", "_port_temperature_worker.py", "_case_settings_worker.py", "_nitrogen_worker.py")
            and actual.is_file() and not actual.is_symlink() and actual.resolve() == actual)


class _Reader:
    def __init__(self):
        _require(_worker_entry(), "The native reader must run as an isolated child process")
        _require(os.name == "nt" and c.sizeof(_P) == 8 and sys.byteorder == "little",
                 "Only the qualified 64-bit Windows VTK HDF5 backend is supported")
        dll = Path(sysconfig.get_path("purelib")) / "vtk.libs" / "vtkhdf5-9.7.2.dll"
        _check(dll, DLL_SHA256)
        # Restrict dependency lookup to this wheel directory and System32.
        self.lib = c.CDLL(str(dll), winmode=0x100 | 0x800)
        self.remaining = 8_000_000  # maximum number of scalar values read in total
        self.call("PLset_loading_state", _N, [c.c_uint], 0)
        self.call("Eset_auto2", _N, [_I, _P, _P], 0, None, None)

    def call(self, name, result, types, *args):
        function = getattr(self.lib, "vtkhdf5_H5" + name)
        function.argtypes, function.restype = types, result
        value = function(*args)
        _require(value >= 0, f"Unsupported or invalid HDF5 structure at H5{name}")
        return value

    @contextmanager
    def handle(self, kind, name, types, *args):
        value = self.call(name, _I, types, *args)
        try:
            yield value
        finally:
            self.call(kind + "close", _N, [_I], value)

    def hard_path(self, file, path):
        # Reject soft and external links at every level before descending.
        prefix = []
        for name in path.split("/"):
            prefix.append(name)
            info = c.create_string_buffer(128)
            self.call("Lget_info2", _N, [_I, _S, _P, _I], file, "/".join(prefix).encode(), info, 0)
            _require(_N.from_buffer(info).value == 0, "Only hard HDF5 links are supported")
        return path.encode()

    def scalar_id(self, dataset, key):
        with self.handle("A", "Aopen", [_I, _S, _I], dataset, key, 0) as attr, \
                self.handle("S", "Aget_space", [_I], attr) as space, \
                self.handle("T", "Aget_type", [_I], attr) as dtype:
            _require(self.call("Sget_simple_extent_npoints", _I, [_I], space) == 1
                     and self.call("Tget_class", _N, [_I], dtype) == 0
                     and self.call("Tget_size", _U, [_I], dtype) == 8
                     and self.call("Tget_order", _N, [_I], dtype) == 0, "Invalid CFF block identifier")
            value = _U()
            self.call("Aread", _N, [_I, _I, _P], attr, dtype, c.byref(value))
            return value.value

    def dataset(self, file, path, kind):
        import numpy as np
        key = self.hard_path(file, path)
        with self.handle("D", "Dopen2", [_I, _S, _I], file, key, 0) as dataset, \
                self.handle("S", "Dget_space", [_I], dataset) as space, \
                self.handle("T", "Dget_type", [_I], dataset) as dtype, \
                self.handle("P", "Dget_create_plist", [_I], dataset) as props:
            n = self.call("Sget_simple_extent_npoints", _I, [_I], space)
            size = self.call("Tget_size", _U, [_I], dtype)
            cls = self.call("Tget_class", _N, [_I], dtype)
            limit = _VECTOR_LIMITS[kind]
            rank = 2 if kind == "xyz" else 1
            _require(self.call("Sget_simple_extent_ndims", _N, [_I], space) == rank
                     and 0 < n <= min(limit, self.remaining), "Invalid or oversized CFF vector")
            if rank == 2:
                dims = (_U * 2)()
                self.call("Sget_simple_extent_dims", _N, [_I, _P, _P], space, dims, None)
                _require(dims[1] == 3 and dims[0]*3 == n, "Expected an N by 3 CFF coordinate array")
            self.remaining -= n
            if kind == "names":
                _require(cls == 3 and self.call("Tis_variable_str", _N, [_I], dtype) == 0
                         and 0 < size <= 32768, "Expected a fixed-width CFF name vector")
            else:
                _require(self.call("Tget_order", _N, [_I], dtype) == 0
                         and self.call("Tget_precision", _U, [_I], dtype) == 8*size
                         and self.call("Tget_offset", _N, [_I], dtype) == 0, "Unexpected CFF storage encoding")
                if cls == 0:
                    sign = self.call("Tget_sign", _N, [_I], dtype)
                    _require((kind == "ids" and size in (4, 8)) or
                             (kind == "counts" and size == 2 and sign == 1) or
                             (kind in ("nodes", "adjacency") and size == 4 and sign == 0),
                             "Unexpected CFF integer type")
                else:
                    _require(kind in ("field", "xyz", "cell") and cls == 1 and size == 8,
                             "Unexpected CFF scalar type")
            chunk = (_U * rank)()
            _require(self.call("Pget_external_count", _N, [_I], props) == 0
                     and self.call("Pget_layout", _N, [_I], props) == 2
                     and self.call("Pget_chunk", _N, [_I, _N, _P], props, rank, chunk) == rank
                     and 0 < prod(chunk) <= limit,
                     "External, virtual or oversized CFF storage")
            filters = self.call("Pget_nfilters", _N, [_I], props)
            _require(filters == 0 or (filters == 1 and self.call(
                "Pget_filter2", _N, [_I, c.c_uint, _P, _P, _P, _U, _P, _P],
                props, 0, None, None, None, 0, None, None) == 1), "Unsupported CFF compression")
            raw = c.create_string_buffer(n * size)
            self.call("Dread", _N, [_I, _I, _I, _I, _I, _P], dataset, dtype, 0, 0, 0, raw)
            if kind == "names":
                return raw.raw.rstrip(b"\x00").decode("ascii").split(";")
            if kind == "ids":
                return np.frombuffer(raw, dtype=f"<i{size}").tolist()
            if kind in ("counts", "nodes"):
                return np.frombuffer(raw, dtype="<i2" if kind == "counts" else "<u4")
            low, high = (self.scalar_id(dataset, k) for k in (b"minId", b"maxId"))
            _require(1 <= low <= high <= _LIMIT and (high-low+1)*(3 if rank == 2 else 1) == n,
                     "Inconsistent field block size")
            values = np.frombuffer(raw, dtype="<u4" if kind == "adjacency" else "<f8")
            return low, high, values.reshape(-1, 3) if rank == 2 else values

    def group_size(self, file, path):
        with self.handle("G", "Gopen2", [_I, _S, _I], file, self.hard_path(file, path), 0) as group:
            count = _U()
            self.call("Gget_num_objs", _N, [_I, _P], group, c.byref(count))
            _require(1 <= count.value <= 64, "Unexpected CFF field block count")
            return count.value

    def blocks(self, file, path, kind):
        blocks = [self.dataset(file, f"{path}/{i+1}", kind) for i in range(self.group_size(file, path))]
        blocks.sort(key=lambda b: b[0])
        _require(all(a[1] < b[0] for a, b in zip(blocks, blocks[1:])), "Overlapping CFF field blocks")
        return blocks

    def field(self, file, field):
        return self.blocks(file, "results/1/phase-1/faces/SV_" + field, "field")

    def topology(self, file, *, cells=False):
        prefix = "meshes/1/cells/zoneTopology/" if cells else "meshes/1/faces/zoneTopology/"
        names = self.dataset(file, prefix + "name", "names")
        keys = ("id", "minId", "maxId", "zoneType") + (
            ("cellType", "dimension") if cells else ("c0", "c1", "shadowZoneId"))
        columns = {k: self.dataset(file, prefix + k, "ids") for k in keys}
        _require(all(names) and len(set(names)) == len(names) == len(set(columns["id"]))
                 and min(columns["id"]) > 0 and all(len(v) == len(names) for v in columns.values()),
                 "Ambiguous CFF zone inventory")
        end = 0
        for lo, hi in sorted(zip(columns["minId"], columns["maxId"])):
            _require(lo == end+1 and lo <= hi, "Invalid or discontinuous CFF zone ranges")
            maximum = _MAX_CELLS if cells else _LIMIT
            role = "cells" if cells else "faces"
            _require(hi <= maximum, f"This qualified reader supports up to {maximum:,} {role}, got {hi:,}. "
                     "For independent CFF statistics use case cells with the original Case/Data pair.")
            end = hi
        if cells:
            _require(len(names) == 3 and set(columns["dimension"]) == {3} and set(columns["zoneType"]) == {1}
                     and set(columns["cellType"]) <= {4, 7}, "Unsupported CFF cell topology")
        return {z: {k: v[i] for k, v in columns.items()} for i, z in enumerate(names)}


def _slice(blocks, low, high):
    import numpy as np
    hits = [(a, v) for a, b, v in blocks if a <= low <= high <= b]
    _require(len(hits) == 1, "Missing, split or ambiguous CFF zone coverage")
    start, values = hits[0]
    data = values[low-start:high-start+1]
    _require(len(data) == high-low+1 and np.isfinite(data).all(), "Incomplete or nonfinite CFF face data")
    return data


def _reduce(m, t, h, q, inlet):
    import numpy as np
    _require(np.all(t > 0) and np.allclose(h, 4182*(t-298.15), atol=1e-7, rtol=1e-12),
             "Unsupported V221 water enthalpy datum or inconsistent face temperature")
    oriented = -m if inlet else m
    forward, reverse = oriented > 0, oriented < 0
    f, r = float(oriented[forward].sum()), float(abs(oriented[reverse].sum()))
    _require(f > r, "Unresolved or reversed net port direction")
    adv = -m*h
    rest = q-adv
    return {
        "forward_mass_kg_s": f, "reverse_mass_kg_s": r, "reverse_mass_fraction": r/(f+r),
        "forward_faces": int(forward.sum()), "reverse_faces": int(reverse.sum()),
        "zero_flux_faces": int((m == 0).sum()), "mass_inward_kg_s": float(-m.sum()),
        "t_abs_k": float(np.average(t, weights=abs(m))),
        "t_signed_k": float(np.average(t, weights=m)),
        "t_forward_k": float(np.average(t[forward], weights=m[forward])),
        "t_reverse_k": float(np.average(t[reverse], weights=m[reverse])) if r else None,
        "heat_inward_w": float(q.sum()), "enthalpy_inward_w": float(adv.sum()),
        "remainder_w": float(rest.sum()), "forward_remainder_w": float(rest[forward].sum()),
        "reverse_remainder_w": float(rest[reverse].sum()), "zero_flux_remainder_w": float(rest[m == 0].sum()),
        "forward_enthalpy_inward_w": float(adv[forward].sum()), "reverse_enthalpy_inward_w": float(adv[reverse].sum()),
    }


def _local_folder(folder, mode):
    _require(folder.is_absolute() and not folder.drive.startswith("\\\\")
             and (folder.name == "results" or mode == "cell_zones")
             and folder.is_dir() and folder.resolve(strict=True) == folder
             and not folder.is_symlink() and not folder.is_junction(), "Unsafe CFF folder")


def _inputs(request):
    folder = Path(request["folder"])
    _local_folder(folder, request.get("mode"))
    files = ("final.cas.h5", "final.dat.h5")
    _require(set(request["files"]) == set(files), "Unexpected CFF input filenames")
    for name in files:
        _require((folder / name).stat().st_nlink == 1, "Linked CFF files are unsupported")
        _check(folder / name, request["files"][name])
    return folder, files


def _run(request):
    folder, files = _inputs(request)
    reader = _Reader()
    with reader.handle("F", "Fopen", [_S, c.c_uint, _I], os.fsencode(folder / files[0]), 0, 0) as file:
        topology = reader.topology(file)
    with reader.handle("F", "Fopen", [_S, c.c_uint, _I], os.fsencode(folder / files[1]), 0, 0) as file:
        fields = {k: reader.field(file, k) for k in ("FLUX", "T", "H", "HEAT_FLUX")}
    result = {}
    for zone, spec in request["zones"].items():
        z = topology[zone]
        low, high = z["minId"], z["maxId"]
        _require(all(z[k] == spec[k] for k in ("id", "zoneType", "c0", "c1", "shadowZoneId"))
                 and high-low+1 == spec["count"], "CFF boundary differs from verified zone census")
        q = _slice(fields["HEAT_FLUX"], low, high)
        row = {"zone": zone, "zone_id": z["id"], "face_count": len(q), "face_ids": [low, high],
               "heat_inward_w": float(q.sum())}
        if z["zoneType"] in (5, 10):
            row.update(_reduce(*(_slice(fields[k], low, high) for k in ("FLUX", "T", "H")), q, z["zoneType"] == 10))
        result[zone] = row
    return {"backend_sha256": DLL_SHA256, "zones": result}


def _indices(values, maximum):
    """Validate unsigned native IDs before subtracting one in signed storage."""
    import numpy as np
    _require(values.size and values.min() >= 1 and values.max() <= maximum, "CFF connectivity ID out of range")
    return np.subtract(values, 1, dtype=np.int32, casting="unsafe")


def _join(blocks, length, *, cell_count=None):
    """Expand one-based face or field ranges without inventing values in gaps."""
    import numpy as np
    result = np.full(length, -1, dtype="<i4") if cell_count else np.full(length, np.nan, dtype="<f8")
    end = 0
    for lo, hi, values in blocks:
        _require(end < lo <= hi <= length and len(values) == hi-lo+1 and np.isfinite(values).all(),
                 "Malformed or nonfinite CFF block")
        result[lo-1:hi] = _indices(values, cell_count) if cell_count else values
        end = hi
    return result


def _owners(cells, faces, c0, c1):
    import numpy as np
    by_id = {row["id"]: row for row in cells.values()}
    ports = {10: set(), 5: set()}
    for row in faces.values():
        typ = row["zoneType"]
        _require(typ in (2, 3, 5, 8, 10, 12) and row["c0"] in by_id and row["c1"] in {0, *by_id},
                 "Unknown CFF face type or cell-zone ID")
        sl = slice(row["minId"]-1, row["maxId"])
        owner = by_id[row["c0"]]
        _require(c0[sl].min() >= owner["minId"]-1 and c0[sl].max() < owner["maxId"],
                 "CFF owner differs from its face zone")
        if typ == 2:
            _require(row["c1"] == row["c0"] and c1[sl].min() >= owner["minId"]-1
                     and c1[sl].max() < owner["maxId"] and not np.any(c0[sl] == c1[sl]),
                     "Missing or inconsistent internal CFF neighbour")
        else:
            # Coupled and periodic faces have paired zones, not a shared cell
            # adjacency entry. Preserve each side as a separate boundary.
            _require(np.all(c1[sl] == -1), "Unexpected neighbour on a CFF boundary")
        if typ in ports:
            _require(row["c1"] == 0, "Port with a second domain")
            ports[typ].add(row["c0"])
    _require(ports[5] == ports[10] and len(ports[5]) == 2, "Ambiguous CFF fluid zones")
    fluid = np.zeros(max(row["maxId"] for row in cells.values()), dtype=bool)
    for ident in ports[5]:
        z = by_id[ident]
        fluid[z["minId"]-1:z["maxId"]] = True
    return fluid


def _connectivity(reader, file, cells, faces):
    import numpy as np
    n_cells = max(z["maxId"] for z in cells.values())
    n_faces = max(z["maxId"] for z in faces.values())
    path = "meshes/1/nodes/"
    meta = {key: reader.dataset(file, path + "zoneTopology/" + key, "ids")
            for key in ("id", "minId", "maxId", "dimension")}
    _require(all(len(v) == 1 for v in meta.values()) and meta["minId"] == [1] and meta["dimension"] == [3]
             and meta["id"][0] > 0 and reader.group_size(file, path+"coords") == 1,
             "Expected a single 3D node zone")
    lo, hi, xyz = reader.dataset(file, path+"coords/"+str(meta["id"][0]), "xyz")
    _require((lo, hi) == (1, meta["maxId"][0]) and np.isfinite(xyz).all(), "Invalid CFF node coordinates")
    root = "meshes/1/faces/"
    _require(reader.group_size(file, root+"nodes") == 1, "Unsupported face-node partitioning")
    group_path = root + "nodes/1"
    with reader.handle("G", "Gopen2", [_I, _S, _I], file, reader.hard_path(file, group_path), 0) as group:
        _require(reader.scalar_id(group, b"minId") == 1 and reader.scalar_id(group, b"maxId") == n_faces,
                 "Incomplete CFF face-node association")
    counts = reader.dataset(file, group_path+"/nnodes", "counts").astype("<i4")
    _require(len(counts) == n_faces and counts.min() >= 3 and counts.max() <= 256, "Invalid CFF face sizes")
    nodes = reader.dataset(file, group_path+"/nodes", "nodes")
    _require(counts.sum(dtype=np.int64) == len(nodes), "Face sizes and CFF connectivity disagree")
    arrays = {"xyz": xyz, "face_sizes": counts, "face_nodes": _indices(nodes, len(xyz))}
    del nodes
    for name in ("c0", "c1"):
        arrays[name] = _join(reader.blocks(file, root+name, "adjacency"), n_faces, cell_count=n_cells)
    fluid = _owners(cells, faces, arrays["c0"], arrays["c1"])
    return arrays, fluid


def _write_arrays(request, stream):
    import numpy as np
    folder, files = _inputs(request)
    reader = _Reader()
    reader.remaining = 20_100_000
    with reader.handle("F", "Fopen", [_S, c.c_uint, _I], os.fsencode(folder / files[0]), 0, 0) as file:
        cells = reader.topology(file, cells=True)
        header = {"schema": _ARRAY_SCHEMA, "backend_sha256": DLL_SHA256, "files": request["files"],
                  "cell_zones": cells, "mode": request["mode"]}
        if request["mode"] == "cell_zones":
            stream.write((json.dumps(header)+"\n").encode("ascii"))
            return
        _require(request["mode"] == "arrays", "Unknown CFF operation")
        faces = reader.topology(file)
        arrays, fluid = _connectivity(reader, file, cells, faces)
    with reader.handle("F", "Fopen", [_S, c.c_uint, _I], os.fsencode(folder / files[1]), 0, 0) as file:
        for key, name in _CELL_FIELDS.items():
            blocks = reader.blocks(file, "results/1/phase-1/cells/SV_"+name, "cell")
            values = _join(blocks, len(fluid))
            if name in ("T", "DENSITY"):
                _require(np.isfinite(values).all() and values.min() > 0, "Missing or nonpositive CFF cell property")
            else:
                _require(np.array_equal(np.isfinite(values), fluid), "CFF pressure/velocity coverage differs from ports")
            arrays[key] = values
    sizes = [len(arrays["xyz"]), len(arrays["c0"]), len(arrays["face_nodes"]), len(fluid)]
    layout = _array_layout(*sizes)
    header.update(face_zones=faces, sizes=sizes)
    stream.write((json.dumps(header, allow_nan=False)+"\n").encode("ascii"))
    for key, (dtype, shape) in layout.items():
        value = arrays[key]
        _require(value.shape == shape and value.dtype == np.dtype(dtype) and value.flags.c_contiguous,
                 "Unexpected CFF transfer array")
        stream.write(memoryview(value).cast("B"))


if __name__ == "__main__":
    _require(sys.flags.isolated and sys.flags.dont_write_bytecode, "Isolated worker required")
    request = json.load(sys.stdin)
    if "mode" in request:
        _write_arrays(request, sys.stdout.buffer)
    else:
        print(json.dumps(_run(request), allow_nan=False))
