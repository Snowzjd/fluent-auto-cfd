"""Isolated V221 port-face geometry and temperature statistics.

The request is the JSON envelope used by port_flux._worker. Launch this
worker directly with python -I -B. No VTK CFF reader or Fluent session is used.
"""

from __future__ import annotations

from collections import defaultdict
import ctypes as c
import json
from math import fsum, isfinite, sqrt
import os
from pathlib import Path
import sys


if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        print("The port temperature reader must run with -I -B", file=sys.stderr)
        raise SystemExit(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fluent_cfd.post import _hdf_worker as _hdf

# Normal-distance tests use the maximum component of the face's local
# vertex offsets as the length scale. No fitted radius or flattened face.
_GEOMETRY_RTOL = 1e-10
_ELEMENT_BUDGET = 20_100_000
_SPEC_KEYS = {"id", "count", "zoneType", "c0", "c1", "shadowZoneId"}
_PORT_TYPES = {5, 10}
_FLUX_FIELDS = ("FLUX", "T", "H", "HEAT_FLUX")


def _ports(topology, specs):
    if not isinstance(specs, dict) or not (4 <= len(specs) <= 128):
        raise ValueError("Invalid requested boundary inventory")
    requested = {}
    for name, spec in specs.items():
        if not isinstance(name, str) or name not in topology or not isinstance(spec, dict) or spec.keys() != _SPEC_KEYS:
            raise ValueError("Unknown or malformed requested CFF boundary")
        if any(type(v) is not int or v < 0 for v in spec.values()) or spec["zoneType"] not in (3, 5, 10):
            raise ValueError("Invalid requested CFF boundary identifier")
        native = topology[name]
        if (any(native[k] != spec[k] for k in _SPEC_KEYS - {"count"})
                or native["maxId"] - native["minId"] + 1 != spec["count"]):
            raise ValueError("CFF face zone differs from verified topology")
        if native["zoneType"] in _PORT_TYPES:
            if native["c1"] != 0 or native["shadowZoneId"] != 0:
                raise ValueError("A CFF port cannot be a paired or two-owner face zone")
            requested[name] = native
    owners = {
        kind: [z["c0"] for z in requested.values() if z["zoneType"] == kind] for kind in _PORT_TYPES
    }
    if (set(requested) != {k for k, z in topology.items() if z["zoneType"] in _PORT_TYPES}
            or len(owners[5]) != 2 or len(set(owners[5])) != 2 or sorted(owners[5]) != sorted(owners[10])):
        raise ValueError("Expected exactly one inlet and one outlet for each verified fluid zone")
    return requested


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _simple_polygon(points):
    import numpy as np

    ends = np.roll(points, -1, axis=0)
    edges = ends - points
    length = np.linalg.norm(edges, axis=1)
    previous = np.roll(edges, 1, axis=0)
    turns = _cross2(previous, edges)
    backwards = np.einsum("ij,ij->i", previous, edges) < 0
    if np.any(length <= _GEOMETRY_RTOL) or np.any(backwards & (abs(turns) <= _GEOMETRY_RTOL * np.maximum(length, np.roll(length, 1)))):
        raise ValueError("Degenerate or overlapping adjacent port-face edges")
    i, j = np.triu_indices(len(points), k=2)
    nonadjacent = j - i < len(points) - 1
    pmin, pmax = np.minimum(points, ends), np.maximum(points, ends)
    nearby = np.all((pmax[i] + _GEOMETRY_RTOL >= pmin[j]) & (pmax[j] + _GEOMETRY_RTOL >= pmin[i]), axis=1)
    i, j = i[nonadjacent & nearby], j[nonadjacent & nearby]
    if not i.size:
        return
    a, b = _cross2(edges[i], points[j]-points[i]), _cross2(edges[i], ends[j]-points[i])
    c, d = _cross2(edges[j], points[i]-points[j]), _cross2(edges[j], ends[i]-points[j])
    eps_i, eps_j = _GEOMETRY_RTOL * length[i], _GEOMETRY_RTOL * length[j]
    disjoint = ((np.minimum(a, b) > eps_i) | (np.maximum(a, b) < -eps_i)
                | (np.minimum(c, d) > eps_j) | (np.maximum(c, d) < -eps_j))
    if not disjoint.all():
        raise ValueError("Self-intersecting or touching port-face edges")


def _face_area(points, owner):
    """Measure a simple planar polygon; verify the stored normal points into c0."""
    import numpy as np

    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all()
            or len(np.unique(points, axis=0)) != len(points)):
        raise ValueError("Invalid or repeated port-face vertices")
    coords = points - points[0]
    scale = float(np.max(np.abs(coords)))
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate port-face extent")
    local = coords / scale
    vector = np.cross(local, np.roll(local, -1, axis=0)).sum(axis=0)
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= _GEOMETRY_RTOL:
        raise ValueError("Degenerate or cancelling port-face normal")
    normal = vector / magnitude
    if np.max(np.abs(local @ normal)) > _GEOMETRY_RTOL:
        raise ValueError("Nonplanar CFF port face")
    dominant = int(np.argmax(np.abs(normal)))
    _simple_polygon(local[:, [i for i in range(3) if i != dominant]])
    if owner.ndim != 2 or owner.shape[1] != 3 or not len(owner) or not np.isfinite(owner).all():
        raise ValueError("Invalid port-face owner vertices")
    normal_distance = ((owner-points[0]) / scale) @ normal
    if normal_distance.min() < -_GEOMETRY_RTOL or normal_distance.max() <= _GEOMETRY_RTOL:
        raise ValueError("Port normal does not point into the verified owner cell")
    area = (.5 * magnitude * scale) * scale
    if not isfinite(area) or area <= 0:
        raise ValueError("Invalid integrated port-face area")
    return area


def _owner_vertices(arrays, offsets, ports, fluid):
    import numpy as np

    c0, c1 = arrays["c0"], arrays["c1"]
    cells = np.unique(np.concatenate([c0[z["minId"]-1:z["maxId"]] for z in ports.values()]))
    if not fluid[cells].all():
        raise ValueError("A port face does not belong to a verified fluid cell")
    selected = np.zeros(len(fluid), dtype=bool)
    selected[cells] = True
    related = np.flatnonzero(selected[c0] | ((c1 >= 0) & selected[c1]))
    rings = defaultdict(list)
    for i in related:
        nodes = arrays["face_nodes"][offsets[i]:offsets[i+1]]
        if selected[c0[i]]:
            rings[int(c0[i])].append(nodes)
        if c1[i] >= 0 and selected[c1[i]]:
            rings[int(c1[i])].append(nodes)
    return {owner: arrays["xyz"][np.unique(np.concatenate(parts))] for owner, parts in rings.items()}


def _areas(arrays, ports, fluid):
    import numpy as np

    offsets = np.r_[0, np.cumsum(arrays["face_sizes"], dtype=np.intp)]
    owners = _owner_vertices(arrays, offsets, ports, fluid)
    xyz, nodes, c0 = arrays["xyz"], arrays["face_nodes"], arrays["c0"]
    result = {}
    for name, zone in ports.items():
        areas = []
        for i in range(zone["minId"]-1, zone["maxId"]):
            try:
                points = xyz[nodes[offsets[i]:offsets[i+1]]]
                area = _face_area(points, owners[int(c0[i])])
            except ValueError as exc:
                raise ValueError(f"Port zone {zone['id']}, CFF face {i+1}: {exc}") from exc
            areas.append(area)
        result[name] = np.asarray(areas)
    return result


def _moments(temperatures, weights):
    """Weighted mean, population standard deviation, and mean absolute deviation."""
    import numpy as np

    normalized = weights / fsum(map(float, weights))
    offset = temperatures - temperatures[0]
    center = float(np.average(offset, weights=normalized))
    difference = abs(offset - center)
    scale = float(difference.max())
    std = scale * float(np.sqrt(np.average((difference / scale)**2, weights=normalized))) if scale else 0.
    return float(temperatures[0] + center), std, float(np.average(difference, weights=normalized))


def _temperature_stats(areas, m, t, h, q, inlet):
    """Use polygon area for spatial statistics and outward SV_FLUX for flow.

    Forward is inward at an inlet, outward at an outlet. Reverse mass divides
    by total absolute flux. Reverse area divides by total port area, including
    zero-flux faces. Facet statistics give each face one observation.
    """
    import numpy as np

    if (areas.ndim != 1 or not areas.size or any(v.shape != areas.shape for v in (m, t, h, q))
            or not all(np.isfinite(v).all() for v in (areas, m, t, h, q)) or not np.all(areas > 0)):
        raise ValueError("Mismatched or invalid port-face data")
    flux = _hdf._reduce(m, t, h, q, inlet)
    oriented = -m if inlet else m
    forward, reverse = oriented > 0, oriented < 0
    area = fsum(map(float, areas))
    center, std, mad = _moments(t, areas)
    _, forward_std, _ = _moments(t[forward], oriented[forward])
    _, facet_std, _ = _moments(t, np.ones(t.size))
    facet_sample_std = facet_std * sqrt(t.size / (t.size - 1)) if t.size > 1 else None
    row = {k: flux[k] for k in ("t_abs_k", "t_forward_k", "t_reverse_k", "mass_inward_kg_s",
                                "reverse_mass_fraction", "reverse_faces")}
    row.update(area_m2=area, temperature_area_k=center, temperature_area_std_k=std,
               temperature_area_mad_k=mad, uniformity_area=1 - .5*(mad/abs(center)),
               temperature_min_k=float(t.min()), temperature_max_k=float(t.max()),
               temperature_facet_std_k=facet_std, temperature_facet_sample_std_k=facet_sample_std,
               temperature_forward_std_k=forward_std, reverse_area_fraction=fsum(map(float, areas[reverse]))/area)
    if (not isfinite(row["mass_inward_kg_s"])
            or any(not isfinite(v) or v < 0 for k, v in row.items() if k != "mass_inward_kg_s" and v is not None)
            or any(not 0 <= row[k] <= 1 for k in ("uniformity_area", "reverse_area_fraction", "reverse_mass_fraction"))):
        raise ValueError("Invalid port-temperature reduction")
    return row


def _run(request):
    import numpy as np

    if not isinstance(request, dict) or request.keys() != {"folder", "files", "zones"}:
        raise ValueError("Invalid isolated port-temperature request")
    folder, files = _hdf._inputs(request)
    reader = _hdf._Reader()
    reader.remaining = _ELEMENT_BUDGET
    args = [_hdf._S, c.c_uint, _hdf._I]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            with reader.handle("F", "Fopen", args, os.fsencode(folder / files[0]), 0, 0) as file:
                topology = reader.topology(file)
                ports = _ports(topology, request["zones"])
                cells = reader.topology(file, cells=True)
                arrays, fluid = _hdf._connectivity(reader, file, cells, topology)
                areas = _areas(arrays, ports, fluid)
            with reader.handle("F", "Fopen", args, os.fsencode(folder / files[1]), 0, 0) as file:
                fields = {key: reader.field(file, key) for key in _FLUX_FIELDS}
            result = {}
            for name, zone in ports.items():
                low, high = zone["minId"], zone["maxId"]
                values = [_hdf._slice(fields[k], low, high) for k in _FLUX_FIELDS]
                row = _temperature_stats(areas[name], *values, zone["zoneType"] == 10)
                result[name] = {"zone": name, "zone_id": zone["id"], "face_count": high-low+1,
                                "face_ids": [low, high], **row}
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Numerically invalid port-face geometry or temperature") from exc
    _hdf._inputs(request)
    return {"backend_sha256": _hdf.DLL_SHA256, "zones": result}


if __name__ == "__main__":
    try:
        text = sys.stdin.read(131_073)
        if len(text) > 131_072:
            raise ValueError("Oversized isolated port-temperature request")
        print(json.dumps(_run(json.loads(text)), allow_nan=False))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
    except (OSError, KeyError, TypeError, ImportError):
        print("Unavailable or invalid isolated port-temperature evidence", file=sys.stderr)
        raise SystemExit(1)
