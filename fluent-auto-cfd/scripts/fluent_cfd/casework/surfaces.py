"""Read-only, zone-local sampling of Fluent CFF faces.

Pass the Case metadata from caseio.inspect(...)["case"] or the metadata-only
probe. Pair identity is checked by the caller. This layer checks CFF storage,
dimensions, zone IDs, phase IDs, coverage and the selected numerical data.

Public IDs are one-based. Bounds inside the reader are zero-based, half-open.
Faces, nodes and fields are read in bounded blocks. The ragged CFF node list
does not store offsets. For 3-D only, finding an offset may require a stream
of nnodes counts from the nearer end of the intersecting section. No other
zone's face connectivity, coordinates or field arrays need to be materialized.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass

import h5py
import numpy as np

from .caseio import _OPEN, _origin, _safe, _settings, _single, _text, source_path

__all__ = ["discover", "sample", "sample_many", "sample_zones"]

# (CFF scalar, SI unit). A vector magnitude is only assembled from the same
# source and phase. There is deliberately no fallback to the mixture field.
_SCALARS = {
    "pressure": ("SV_P", "Pa"),
    "temperature": ("SV_T", "K"),
    "u": ("SV_U", "m/s"),
    "v": ("SV_V", "m/s"),
    "w": ("SV_W", "m/s"),
    "density": ("SV_DENSITY", "kg/m^3"),
    "vof": ("SV_VOF", "1"),
    "yplus": ("SV_WALL_YPLUS", "1"),
    "mach": ("SV_MACH", "1"),
    "tke": ("SV_K", "m^2/s^2"),
    "epsilon": ("SV_D", "m^2/s^3"),
    "omega": ("SV_O", "1/s"),
    "viscosity": ("SV_MU_LAM", "Pa s"),
    "mass_flow": ("SV_FLUX", "kg/s"),
    "mass_flux": ("SV_FLUX", "kg/(m^2 s)"),
    "heat_flow": ("SV_HEAT_FLUX", "W"),
    "heat_flux": ("SV_HEAT_FLUX", "W/m^2"),
}
_FLOW = {"mass_flow", "mass_flux", "heat_flow", "heat_flux"}
_KEYS = (*_SCALARS, "speed")
_MAX_TOPOLOGY = 65_536
_MAX_FACES = 16_384  # per block
_MAX_NODES = 131_072  # per block
_MAX_ROWS = 500_000  # only applies to optional per-face JSON records


def _group(root, key):
    obj = _safe(root, key)
    if not isinstance(obj, h5py.Group) or len(obj) > _MAX_TOPOLOGY:
        raise ValueError(f"Invalid CFF group {key}")
    return obj


def _vector(group, key, count=None):
    ds = _safe(group, key)
    if not isinstance(ds, h5py.Dataset) or ds.ndim != 1 or ds.dtype.kind not in "iu":
        raise ValueError(f"Invalid integer vector {key}")
    if count is not None and ds.shape != (count,):
        raise ValueError(f"Wrong CFF index length for {key}")
    return ds


def _span(obj, limit):
    lo, hi = _single(obj.attrs, "minId") - 1, _single(obj.attrs, "maxId")
    if not 0 <= lo < hi <= limit:
        raise ValueError("CFF index range is out of bounds")
    return lo, hi


def _check_order(parts, count, *, complete=False):
    parts.sort(key=lambda p: p[0])
    last = 0
    for lo, hi, _ in parts:
        if lo < last:
            raise ValueError("Overlapping CFF sections")
        if complete and lo != last:
            raise ValueError("Incomplete CFF mesh sections")
        last = hi
    if complete and last != count:
        raise ValueError("Missing CFF mesh sections")
    return parts


def _ranges(group, count, *, integer=False, dim=1, complete=False):
    """Read only dataset metadata, including split fields with real gaps."""
    parts = []
    for key in group:
        ds = _safe(group, key)
        if not isinstance(ds, h5py.Dataset) or ds.dtype.kind not in ("iu" if integer else "f"):
            raise ValueError("Unexpected CFF dataset type")
        lo, hi = _span(ds, count)
        shape = (hi - lo,) if dim == 1 else (hi - lo, dim)
        if ds.shape != shape:
            raise ValueError(f"Invalid CFF dataset shape: {ds.name}")
        parts.append((lo, hi, ds))
    return _check_order(parts, count, complete=complete)


def _coverage(parts, lo, hi):
    overlap = sum(max(0, min(b, hi) - max(a, lo)) for a, b, _ in parts)
    return "complete" if overlap == hi - lo else "partial" if overlap else "missing"


def _gather(parts, unique, *, inverse=None, dim=1, integer=False):
    """Read sorted unique IDs. Reuse one owner permutation across all fields."""
    shape = (len(unique), dim) if dim > 1 else (len(unique),)
    out = np.empty(shape, dtype=np.int64 if integer else np.float64)
    cursor = 0
    for lo, hi, ds in parts:
        start, end = np.searchsorted(unique, [lo, hi])
        if start == end:
            continue
        if start != cursor:
            raise ValueError("Missing CFF values for selected IDs")
        while start < end:
            stop = min(start + 16_384, end)
            first, last = int(unique[start] - lo), int(unique[stop - 1] - lo) + 1
            if last - first == stop - start:
                values = ds[first:last]
            else:
                # A thin cut through a structured mesh often selects one cell
                # per dozens of labels. A bounded contiguous slab plus gather
                # is much cheaper than HDF5 point selections at that density.
                slab = 131_072 // dim
                if last - first > slab:
                    stop = min(stop, int(np.searchsorted(unique, lo + first + slab)))
                    last = int(unique[stop - 1] - lo) + 1
                if last - first <= 64 * (stop - start):
                    values = ds[first:last][unique[start:stop] - lo - first]
                else:
                    # Never allocate a dense slab for widely scattered IDs.
                    stop = min(start + 512, end)
                    values = ds[unique[start:stop] - lo]
            if integer and (np.any(values < 1) or np.any(values > np.iinfo(np.int64).max)):
                raise ValueError("Invalid CFF owner ID")
            out[start:stop] = values
            start = stop
        cursor = end
    if cursor != len(unique):
        raise ValueError("Missing CFF values for selected IDs")
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite CFF value on the selected surface")
    return out if inverse is None else out[inverse.reshape(-1)]


@dataclass(frozen=True)
class _Zone:
    id: int
    name: str
    kind: str
    lo: int
    hi: int
    c0: int = 0
    c1: int = 0

    @property
    def count(self):
        return self.hi - self.lo


def _topology(mesh, kind, size, records):
    group = _group(mesh, kind + "/zoneTopology")
    n = len(_vector(group, "id"))
    if not 0 < n <= _MAX_TOPOLOGY:
        raise ValueError("Invalid number of CFF zones")

    def column(key):
        return [int(v) for v in _vector(group, key, n)[:]]

    labels = None
    if "name" in group:
        labels = _text(group, "name").removesuffix(";").split(";")
        if len(labels) != n:
            raise ValueError("Invalid CFF topology names")
    zones = {}
    c0 = column("c0") if kind == "faces" and "c0" in group else [0] * n
    c1 = column("c1") if kind == "faces" and "c1" in group else [0] * n
    for i, (k, first, last) in enumerate(zip(column("id"), column("minId"), column("maxId"), strict=True)):
        if k not in records or k in zones or not 1 <= first <= last <= size:
            raise ValueError("Invalid CFF zone identity or index range")
        name, role = records[k]
        if labels is not None and labels[i] != name:
            raise ValueError("CFF topology name differs from Case zone")
        zones[k] = _Zone(k, name, role, first - 1, last, c0[i], c1[i])
    _check_order([(z.lo, z.hi, z) for z in zones.values()], size, complete=True)
    return zones


def _model(case, info):
    if info["dimension"] == 3:
        return "3d", "uvw"
    flags = {}
    if "settings" in case and "Rampant Variables" in _group(case, "settings"):
        cfg = _settings(_text(case, "settings/Rampant Variables")).get("case-config", "")
        for key, value in re.findall(r"\((rp-axi\?|sg-swirl\?)\s+\.\s+(#[tf])\)", cfg):
            if key in flags:
                raise ValueError("Ambiguous 2-D Case configuration")
            flags[key] = value == "#t"
    axis = flags.get("rp-axi?", info.get("axisymmetric"))
    if "axisymmetric" in info and axis is not info["axisymmetric"]:
        raise ValueError("Case axisymmetry disagrees with supplied metadata")
    if axis is False:
        return "planar", "uv" if not flags.get("sg-swirl?") else "uvw"
    model = "axisymmetric" if axis is True else "2d-unknown"
    components = {True: "uvw", False: "uv"}.get(flags.get("sg-swirl?"), "")
    return model, components


class _Reader:
    def __init__(self, cf, df, info):
        if info.get("format", "cff") != "cff":
            raise ValueError("Surface sampling requires CFF Case/Data")
        if (
            "release" in info
            and "build" in info
            and (
                _origin(cf) != (info["release"], info["build"])
                or _origin(df) != (info["release"], info["build"])
            )
        ):
            raise ValueError("CFF Case/Data release or build mismatch")
        self.mesh = _group(cf, "meshes/1")
        counts = []
        for key in ("dimension", "faceCount", "cellCount", "nodeCount"):
            value = _single(self.mesh.attrs, key)
            if not 0 < value < 2**48 or value != info[key]:
                raise ValueError(f"Case mesh metadata mismatch: {key}")
            counts.append(value)
        self.dim, self.nfaces, self.ncells, self.nnodes = counts
        if self.dim not in (2, 3):
            raise ValueError("Unsupported mesh dimension")
        self.model, self.components = _model(cf, info)
        self.energy = info.get("energy") is True
        records = {z["id"]: (z["name"], z["kind"]) for z in info["zones"]}
        if len(records) != len(info["zones"]) or len({name for name, _ in records.values()}) != len(
            records
        ):
            raise ValueError("Ambiguous Case zones")
        self.cells = _topology(self.mesh, "cells", self.ncells, records)
        zones = _topology(self.mesh, "faces", self.nfaces, records)
        if self.cells.keys() & zones.keys():
            raise ValueError("CFF cell and face zones share IDs")
        self.zones = {z.name: z for z in zones.values()}
        faces = _group(self.mesh, "faces")
        self.c0 = _ranges(_group(faces, "c0"), self.nfaces, integer=True, complete=True)
        self.c1 = _ranges(_group(faces, "c1"), self.nfaces, integer=True) if "c1" in faces else []
        self.side = {}
        for z in zones.values():
            # Coupled wall shadows can reference another cell zone in the
            # topology table without supplying per-face C1 adjacency.
            status = _coverage(self.c1, z.lo, z.hi)
            if (
                status == "partial"
                or z.kind == "interior"
                and status != "complete"
                or z.kind in _OPEN
                and status != "missing"
            ):
                raise ValueError(f"Inconsistent C1 coverage for {z.name}")
            self.side[z.name] = "internal" if status == "complete" else "boundary"
            if z.c0 and z.c0 not in self.cells or status == "complete" and z.c1 and z.c1 not in self.cells:
                raise ValueError("Unknown owner cell zone")
        base = _group(df, "results/1")
        self.phases = {}
        for key in base:
            if not re.fullmatch(r"phase-[1-9]\d{0,8}", key):
                continue
            g = _group(base, key)
            if "phaseId" in g.attrs and _single(g.attrs, "phaseId") != int(key[6:]):
                raise ValueError("CFF phase ID differs from the phase path")
            self.phases[key] = g
        mp = info.get("phases")
        if "phase-1" not in self.phases or len(self.phases) > 1 and not mp:
            raise ValueError("Case/Data phase inventory mismatch")
        self.aliases = {}
        if mp and len(self.phases) > 1:
            self.aliases["mixture"] = "phase-1"
            pair = [mp.get(key + "_id") for key in ("liquid", "vapor")]
            if (
                mp.get("mechanism")
                in ("vof-lee", "eulerian-boiling", "evaporation-condensation", "boiling", "wall-boiling")
                and all(type(i) is int and i > 1 for i in pair)
                and pair[0] != pair[1]
                and all(f"phase-{i}" in self.phases for i in pair)
            ):
                for alias, i in zip(("liquid", "vapor"), pair, strict=True):
                    self.aliases[alias] = f"phase-{i}"
        self.bands = {}
        self.geometry_index = None
        self.offsets = {}

    def field(self, phase, source, code):
        loc = "faces" if source == "native" else "cells"
        cache_key = phase, loc, code
        if cache_key not in self.bands:
            group = self.phases[phase]
            fields = _group(group, loc) if loc in group else None
            size = self.nfaces if loc == "faces" else self.ncells
            self.bands[cache_key] = (
                _ranges(_group(fields, code), size) if fields is not None and code in fields else []
            )
        return self.bands[cache_key]

    def zone_info(self, zone):
        return {
            "id": zone.id,
            "name": zone.name,
            "kind": zone.kind,
            "side": self.side[zone.name],
            "count": zone.count,
        }

    def owner(self, zone, source):
        key = zone.c1 if source == "c1" else zone.c0
        if key:
            return self.cells[key]
        return next(iter(self.cells.values())) if len(self.cells) == 1 else None

    def status(self, zone, phase, source, key):
        if source == "c1" and self.side[zone.name] != "internal":
            return "missing"
        owner = self.owner(zone, source)
        if (
            owner
            and owner.kind == "solid"
            and (phase != "phase-1" or key not in ("density", "temperature", "heat_flow", "heat_flux"))
        ):
            return "missing"
        if key in _FLOW and (source != "native" or self.model not in ("3d", "planar")):
            return "missing"
        if not self.energy and key in ("temperature", "heat_flow", "heat_flux"):
            return "missing"
        if key == "vof" and len(self.phases) == 1:
            return "missing"
        if key == "yplus" and (source != "native" or zone.kind != "wall"):
            return "missing"
        if key == "w" and "w" not in self.components:
            return "missing"
        if key == "speed" and not self.components:
            return "missing"
        if source == "native":
            lo, hi = zone.lo, zone.hi
        else:
            lo, hi = (owner.lo, owner.hi) if owner else (0, self.ncells)
        keys = self.components if key == "speed" else [key]
        status = {_coverage(self.field(phase, source, _SCALARS[k][0]), lo, hi) for k in keys}
        return "missing" if "missing" in status else "partial" if "partial" in status else "complete"

    def unit(self, key):
        if key == "speed":
            return "m/s"
        if self.dim == 2 and key in ("mass_flow", "heat_flow"):
            return "kg/(m s)" if key == "mass_flow" else "W/m"
        return _SCALARS[key][1]


def _stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


@contextmanager
def _reading(case, data, info):
    try:
        case, ext = source_path(case, "cas")
        data, dext = source_path(data, "dat")
        if (ext, dext) != (".cas.h5", ".dat.h5"):
            raise ValueError("Surface sampling requires .cas.h5 and .dat.h5")
        before = _stamp(case), _stamp(data)
        with (
            h5py.File(case, "r") as cf,
            h5py.File(data, "r") as df,
            np.errstate(invalid="raise", over="raise", divide="raise"),
        ):
            yield _Reader(cf, df, info)
        if before != (_stamp(case), _stamp(data)):
            raise ValueError("Case or Data changed during surface sampling")
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        raise ValueError(f"Surface sampling failed: {exc}") from exc


def _sources(reader, zone):
    return ("native", "c0", "c1") if reader.side[zone.name] == "internal" else ("native", "c0")


def discover(case, data, info, *, zones=()):
    """List zones and complete field ranges without reading any field values.

    Partial native ranges cannot yield a zone statistic. A partially covered
    owner *zone* may cover all the actual owners; sample() checks each ID.
    """
    with _reading(case, data, info) as reader:
        result = {
            "model": reader.model,
            "phases": list(reader.phases),
            "phase_aliases": reader.aliases,
            "units": {},
            "zones": [],
            "notes": [
                "Field availability is based on CFF ranges; values are validated on sampling.",
                "C0/C1 refer to cell-centred projections, never replacements for native face values.",
            ],
        }
        if reader.model in ("axisymmetric", "2d-unknown"):
            result["notes"].append(
                "Only line-length weighting is available; mass and heat rates are withheld."
            )
        selected = set(zones)
        if selected.difference(reader.zones):
            raise ValueError("A requested zone is not a face zone")
        for zone in reader.zones.values():
            if selected and zone.name not in selected:
                continue
            fields, partial = {}, {}
            for phase in reader.phases:
                fields[phase] = {}
                for source in _sources(reader, zone):
                    fields[phase][source] = []
                    for k in _KEYS:
                        status = reader.status(zone, phase, source, k)
                        if status != "missing":
                            result["units"][k] = reader.unit(k)
                        if status == "complete":
                            fields[phase][source].append(k)
                        elif status == "partial":
                            partial.setdefault(phase, {}).setdefault(source, []).append(k)
            result["zones"].append({**reader.zone_info(zone), "fields": fields, "partial": partial})
        return result


def _sizes(ds, start, end, dim):
    sizes = ds[start:end]
    if dim == 2 and np.any(sizes != 2) or dim == 3 and (np.any(sizes < 3) or np.any(sizes > 4096)):
        raise ValueError("Invalid number of nodes on a CFF face")
    return sizes.astype(np.int64)


def _offset(ds, start, total, dim):
    n = len(ds)
    if dim == 2:
        if total != 2 * n:
            raise ValueError("Nonlinear or invalid 2-D edge connectivity")
        return start * 2
    if not 3 * n <= total <= 4096 * n:
        raise ValueError("Invalid 3-D connectivity size")
    # The ID offset is not stored in a mixed polygon section. Consume just
    # the smaller prefix or suffix in bounded chunks, without reading nodes.
    a, b = (0, start) if start <= n - start else (start, n)
    size = sum(int(_sizes(ds, i, min(i + 65_536, b), dim).sum()) for i in range(a, b, 65_536))
    offset = size if a == 0 else total - size
    if not 3 * start <= offset <= total - 3 * (n - start):
        raise ValueError("Inconsistent CFF polygon offset")
    return offset


def _moments(points, counts, dim):
    if dim == 2:
        a, b = points[::2], points[1::2]
        centers = (a + b) / 2
        weights = np.linalg.norm(b - a, axis=1)
    else:
        # Unsigned magnitude of Fluent's polygon area vector, not a sum of
        # absolute triangle magnitudes. Shift to a local origin for precision.
        start = counts.cumsum() - counts
        row = np.repeat(np.arange(len(start)), counts)
        ref = np.add.reduceat(points, start, axis=0) / counts[:, None]
        p = points - ref[row]
        q = np.roll(p, -1, axis=0)
        q[start + counts - 1] = p[start]
        cross = np.cross(p, q) * 0.5
        vectors = np.add.reduceat(cross, start, axis=0)
        weights = np.linalg.norm(vectors, axis=1)
        if np.any(weights <= 0):
            raise ValueError("Degenerate CFF face area")
        areas = np.einsum("ij,ij->i", cross, (vectors / weights[:, None])[row])
        centers = ref + np.add.reduceat(areas[:, None] * (p + q), start, axis=0) / (3 * weights[:, None])
    if not np.isfinite(centers).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid CFF face measure or center")
    return centers, weights


def _geometry_index(reader):
    """Index split face and coordinate sections once per open pair."""
    rings = _group(reader.mesh, "faces/nodes")
    coords = _ranges(_group(reader.mesh, "nodes/coords"), reader.nnodes, dim=reader.dim, complete=True)
    parts = []
    for k in rings:
        part = _group(rings, k)
        lo, hi = _span(part, reader.nfaces)
        parts.append((lo, hi, part))
    return coords, _check_order(parts, reader.nfaces, complete=True)


def _geometry(reader, zone, *, with_vertices=False):
    """Read this zone only. Adjacent zones can reuse a checked end offset."""
    if reader.geometry_index is None:
        reader.geometry_index = _geometry_index(reader)
    coords, parts = reader.geometry_index
    for lo, hi, part in parts:
        a, b = max(zone.lo, lo) - lo, min(zone.hi, hi) - lo
        if a >= b:
            continue
        sizes, nodes = _vector(part, "nnodes", hi - lo), _vector(part, "nodes")
        pos = reader.offsets.get((lo, a))
        if pos is None:
            pos = _offset(sizes, a, len(nodes), reader.dim)
        while a < b:
            counts = _sizes(sizes, a, min(b, a + _MAX_FACES), reader.dim)
            if counts.sum() > _MAX_NODES:
                counts = counts[: np.searchsorted(counts.cumsum(), _MAX_NODES, side="right")]
            end = pos + int(counts.sum())
            if end > len(nodes):
                raise ValueError("CFF face-node range exceeds connectivity")
            labels = nodes[pos:end]
            if np.any(labels < 1) or np.any(labels > reader.nnodes):
                raise ValueError("CFF face node out of bounds")
            # Face-local labels must not repeat, even for polygons that still
            # have a nonzero area after a vertex is duplicated.
            node_ids = labels.astype(np.int64) - 1
            if reader.dim == 3:
                local = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
                if len(np.unique(local * reader.nnodes + node_ids)) != len(node_ids):
                    raise ValueError("Repeated node in CFF face polygon")
            unique, inverse = np.unique(node_ids, return_inverse=True)
            vertices = _gather(coords, unique, inverse=inverse, dim=reader.dim)
            centers, measure = _moments(vertices, counts, reader.dim)
            ids = np.arange(a + lo, a + lo + len(counts), dtype=np.int64)
            c0 = _gather(reader.c0, ids, integer=True) - 1
            c1 = None
            if reader.side[zone.name] == "internal":
                c1 = _gather(reader.c1, ids, integer=True) - 1
                if np.any(c0 == c1):
                    raise ValueError("Internal face has identical owners")
            for owner, cell_ids in (("c0", c0), ("c1", c1)):
                if cell_ids is None:
                    continue
                cell_zone = reader.owner(zone, owner)
                start, stop = (cell_zone.lo, cell_zone.hi) if cell_zone else (0, reader.ncells)
                if np.any(cell_ids < start) or np.any(cell_ids >= stop):
                    raise ValueError(f"Invalid {owner} cell IDs for this face zone")
            block = (ids, c0, c1, centers, measure)
            yield (*block, counts, vertices) if with_vertices else block
            pos, a = end, a + len(counts)
        reader.offsets[lo, a] = pos
        if a == hi - lo and pos != len(nodes):
            raise ValueError("Inconsistent CFF face-node length")


def _values(reader, zone, phase, source, fields, indices, measure, flux_available):
    ids, c0, c1 = indices
    index, inverse = (
        (ids, None)
        if source == "native"
        else np.unique(
            c0 if source == "c0" else c1,
            return_inverse=True,
        )
    )
    inward = reader.side[zone.name] == "boundary"
    cache = {}

    def scalar(key):
        code = _SCALARS[key][0]
        if code not in cache:
            raw = _gather(reader.field(phase, source, code), index, inverse=inverse)
            if key in ("density", "temperature") and np.any(raw <= 0):
                raise ValueError(f"Nonpositive {key} on the selected surface")
            if key == "vof" and np.any((raw < 0) | (raw > 1)):
                raise ValueError("Volume fraction outside [0, 1]; no clamping applied")
            if key == "yplus" and np.any(raw < 0):
                raise ValueError("Negative wall y-plus")
            cache[code] = raw
        return cache[code]

    flux = None
    if flux_available:
        raw = _gather(reader.field(phase, "native", "SV_FLUX"), ids)
        flux = -raw if inward else raw
    values = {}
    for key in fields:
        if key == "speed":
            values[key] = np.sqrt(sum(scalar(k) ** 2 for k in reader.components))
        elif key in ("mass_flow", "mass_flux"):
            values[key] = flux if key == "mass_flow" else flux / measure
        elif key == "heat_flux":
            values[key] = scalar(key) / measure
        else:
            values[key] = scalar(key)
    return flux, values


class _Sums:
    """Accumulate scalars per block, independent of selected zone size."""

    def __init__(self):
        self.terms = {}

    def add(self, key, term):
        value = float(term)
        if not math.isfinite(value):
            raise ValueError("Nonfinite surface reduction")
        self.terms.setdefault(key, []).append(value)

    def total(self, key):
        return math.fsum(self.terms[key])


def _flow(reader, zone, sums, measure):
    key = "area_m2" if reader.dim == 3 else "length_m"
    positive, negative = sums.total("positive"), sums.total("negative")
    gross = positive - negative
    if not math.isfinite(gross):
        raise ValueError("Overflow in total mass flow")
    tolerance = max(1e-30, gross * 1e-12)
    net = sums.total("net")
    result = {
        "unit": reader.unit("mass_flow"),
        "direction": "inward_positive" if reader.side[zone.name] == "boundary" else "file_positive",
        "positive": positive,
        "negative": negative,
        "net": net,
        "gross": gross,
        "mass_tolerance": tolerance,
        "net_near_zero": abs(net) <= tolerance,
    }
    for direction in ("positive", "negative", "zero"):
        part = sums.total(direction + "_measure")
        result[direction + "_count"] = int(sums.total(direction + "_count"))
        result[direction + "_" + key] = part
        result[direction + "_measure_fraction"] = part / measure
    return result


def _stats(key, dim, sums, total, limits, flow):
    stats = {
        "min": limits[0],
        "max": limits[1],
        "area_weighted_mean" if dim == 3 else "length_weighted_mean": sums.total("weighted") / total,
        "mass_weighted_mean": None,
        "positive_mass_weighted_mean": None,
        "negative_mass_weighted_mean": None,
    }
    if key in ("mass_flow", "heat_flow"):
        stats["sum"] = sums.total("sum")
    if flow:
        positive, negative = sums.total("positive"), sums.total("negative")
        if flow["gross"] > flow["mass_tolerance"]:
            stats["mass_weighted_mean"] = (positive + negative) / flow["gross"]
        if flow["positive"] > flow["mass_tolerance"]:
            stats["positive_mass_weighted_mean"] = positive / flow["positive"]
        if -flow["negative"] > flow["mass_tolerance"]:
            stats["negative_mass_weighted_mean"] = negative / -flow["negative"]
    if not all(v is None or math.isfinite(v) for v in stats.values()):
        raise ValueError("Overflow in weighted surface statistics")
    return stats


def _notes(reader, zone, key, source, available):
    notes = []
    if key == "pressure":
        notes.append("SV_P is static gauge pressure. No operating pressure was added.")
    if key in ("heat_flow", "heat_flux"):
        notes.append("SV_HEAT_FLUX retains its file sign. Heat flux is divided by the face measure.")
    if key in ("mass_flow", "heat_flow"):
        notes.append("Sum is the zone total. Means describe individual face rates.")
    if source != "native":
        notes.append(f"{source.upper()} cell-center projection, not a native face value.")
    if reader.model in ("axisymmetric", "2d-unknown"):
        notes.append(
            "Only geometric line lengths are used. No revolved area, mass rate or heat rate inferred."
        )
    elif reader.model == "planar":
        notes.append("Planar flow rates are per unit out-of-plane depth.")
    if available:
        notes.append(
            "Positive mass flow is inward (-SV_FLUX); negative is outward."
            if reader.side[zone.name] == "boundary"
            else "Mass flow uses the native SV_FLUX orientation. Internal faces have no common inlet sign."
        )
        notes.append(
            "Same-phase |SV_FLUX| weighting. gross = positive - negative. "
            "A mean is null when its weight is <= max(1e-30, 1e-12*gross). "
            "Net flow is never used as a denominator."
        )
    else:
        notes.append(
            "Complete, dimensionally supported same-phase SV_FLUX is unavailable; no mass weighting."
        )
    return notes


def _face_rows(ids, c0, c1, centers, measure, measure_key, values, *, keys=None):
    """Share one geometry record across all columns of a wide export."""
    columns = None if keys is None else tuple(values[key] for key in keys)
    for i, face in enumerate(ids):
        row = {
            "face_id": int(face) + 1,
            "c0_cell_id": int(c0[i]) + 1,
            "c1_cell_id": int(c1[i]) + 1 if c1 is not None else None,
            "center_m": centers[i].tolist(),
            measure_key: float(measure[i]),
        }
        if columns is None:
            row["value"] = float(values[i])
        else:
            row["values"] = tuple(float(column[i]) for column in columns)
        yield row


def _reduce(
    reader, zone, phase, source, keys, include_values, on_rows, on_table, *, on_block=None, on_flow=None
):
    measure_key = "area_m2" if reader.dim == 3 else "length_m"
    available = reader.status(zone, phase, "native", "mass_flow") == "complete"
    common = _Sums()
    reductions = {k: _Sums() for k in keys}
    limits = {k: [math.inf, -math.inf] for k in keys}
    rows = {k: [] for k in keys}
    for ids, c0, c1, centers, measure, *geometry in _geometry(
        reader, zone, with_vertices=on_block is not None or on_flow is not None
    ):
        flux, values = _values(reader, zone, phase, source, keys, (ids, c0, c1), measure, available)
        if on_flow is not None and flux is not None:
            on_flow(zone, ids, centers, measure, flux, *geometry)
        if on_block is not None:
            on_block(ids, c0, c1, centers, measure, *geometry, values)
        common.add("measure", measure.sum())
        if flux is not None:
            positive, negative = np.maximum(flux, 0), np.maximum(-flux, 0)
            common.add("positive", positive.sum())
            common.add("negative", -negative.sum())
            common.add("net", math.fsum(flux))
            for direction, mask in (("positive", flux > 0), ("negative", flux < 0), ("zero", flux == 0)):
                common.add(direction + "_measure", measure[mask].sum())
                common.add(direction + "_count", np.count_nonzero(mask))
        for key, v in values.items():
            sums = reductions[key]
            limits[key][0] = min(limits[key][0], float(v.min()))
            limits[key][1] = max(limits[key][1], float(v.max()))
            sums.add("weighted", (v * measure).sum())
            if key in ("mass_flow", "heat_flow"):
                sums.add("sum", math.fsum(v))
            if flux is not None:
                sums.add("positive", (v * positive).sum())
                sums.add("negative", (v * negative).sum())
            if include_values:
                rows[key].extend(_face_rows(ids, c0, c1, centers, measure, measure_key, v))
            if on_rows is not None:
                on_rows(key, _face_rows(ids, c0, c1, centers, measure, measure_key, v))
        if on_table is not None:
            on_table(
                zone.id,
                zone.name,
                phase,
                source,
                _face_rows(ids, c0, c1, centers, measure, measure_key, values, keys=keys),
            )
    total = common.total("measure")
    flow = _flow(reader, zone, common, total) if available else None
    result = {}
    for key in keys:
        result[key] = {
            **reader.zone_info(zone),
            "zone": zone.name,
            "phase": phase,
            "source": source,
            "model": reader.model,
            "field": key,
            "unit": reader.unit(key),
            measure_key: total,
            "stats": _stats(key, reader.dim, reductions[key], total, limits[key], flow),
            "flow": dict(flow) if flow else None,
            "notes": _notes(reader, zone, key, source, available),
        }
        if include_values:
            result[key]["values"] = rows[key]
    return result


def sample_many(
    case,
    data,
    info,
    zone,
    fields,
    *,
    phase="phase-1",
    source="native",
    include_values=False,
    on_rows=None,
    on_table=None,
):
    """Return {field: sample} for a single zone, reusing geometry and vectors.

    Keys and phase aliases come from discover(). C0 and C1 select cell values
    projected without interpolation. The zone must be completely covered.
    Explicit per-face JSON output is limited to 500,000 records across keys.
    on_rows(field, rows) receives a single-pass iterator for each block. When
    include_values=False the callback has no JSON row limit or retained rows.
    on_table(zone_id, name, phase, source, rows) yields a tuple of values in request
    order for each face. Consume immediately and commit only after sampling succeeds.
    """
    if on_rows is not None and not callable(on_rows):
        raise ValueError("on_rows must be callable")

    def sink(_zone, field, rows):
        on_rows(field, rows)

    return sample_zones(
        case,
        data,
        info,
        [zone],
        fields,
        phase=phase,
        source=source,
        include_values=include_values,
        on_rows=None if on_rows is None else sink,
        on_table=on_table,
    )[zone]


def validate_selection(reader, zones, fields, phase, source, include_values=False):
    phase = reader.aliases.get(phase, phase)
    if phase not in reader.phases:
        raise ValueError(f"Unknown or unverified phase: {phase}")
    count = 0
    # Check the whole selection before invoking an output callback.
    for name in zones:
        if name not in reader.zones:
            raise ValueError(f"Unknown face zone: {name}")
        z = reader.zones[name]
        if source not in _sources(reader, z):
            raise ValueError(f"Unavailable surface source for {name}: {source}")
        count += z.count * len(fields)
        if include_values and count > _MAX_ROWS:
            raise ValueError(
                f"Per-face JSON exceeds {_MAX_ROWS} records; omit values or request fewer fields"
            )
        for key in fields:
            status = reader.status(z, phase, source, key)
            if status == "missing" or status == "partial" and source == "native":
                raise ValueError(
                    f"Missing, incomplete or unsupported {source} field {key} for {phase} on {name}"
                )
    return phase


def sample_zones(
    case,
    data,
    info,
    zones,
    fields,
    *,
    phase="phase-1",
    source="native",
    include_values=False,
    on_rows=None,
    on_table=None,
    on_flow=None,
):
    """Read several zones from one immutable pair, without caching full arrays.

    Returns {zone_name: {field: sample}}. The long form callback receives
    (zone_name, field, rows). For other conventions see sample_many().
    """
    if not isinstance(zones, (list, tuple)) or not zones or not all(isinstance(z, str) for z in zones):
        raise ValueError("Choose a nonempty list of surface zones")
    if len(set(zones)) != len(zones):
        raise ValueError("Duplicate surface zone")
    if not isinstance(fields, (list, tuple)) or not fields or any(k not in _KEYS for k in fields):
        raise ValueError("Choose a nonempty list of known surface fields")
    if len(set(fields)) != len(fields):
        raise ValueError("Duplicate surface field")
    if type(include_values) is not bool:
        raise ValueError("include_values must be boolean")
    if on_rows is not None and not callable(on_rows):
        raise ValueError("on_rows must be callable")
    if on_table is not None and not callable(on_table):
        raise ValueError("on_table must be callable")
    with _reading(case, data, info) as reader:
        phase = validate_selection(reader, zones, fields, phase, source, include_values)
        result = {}
        for name in zones:

            def emit(field, rows, zone=name):
                on_rows(zone, field, rows)

            result[name] = _reduce(
                reader,
                reader.zones[name],
                phase,
                source,
                fields,
                include_values,
                emit if on_rows is not None else None,
                on_table,
                on_flow=on_flow,
            )
        return result


def sample(
    case, data, info, zone, field, *, phase="phase-1", source="native", include_values=False, on_rows=None
):
    """Reduce one field on a named zone. See sample_many() for conventions."""
    return sample_many(
        case,
        data,
        info,
        zone,
        [field],
        phase=phase,
        source=source,
        include_values=include_values,
        on_rows=on_rows,
    )[field]
