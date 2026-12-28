"""Cell geometry, phase-aware catalogs and sparse sampling for imported CFF snapshots."""

from __future__ import annotations

import math

import numpy as np

from ..post.cell_geometry import _ROUNDOFF
from ..post.cell_slice import _contacts, _cross2, crossing_faces, slice_cells
from . import surfaces


def _ring(edges):
    graph = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    if any(len(v) != 2 or v[0] == v[1] for v in graph.values()) or len(graph) != len(edges):
        raise ValueError("Non-manifold planar cell")
    ring = [next(iter(graph))]
    previous = None
    for i in range(len(edges)):
        candidates = graph[ring[-1]]
        node = candidates[1] if candidates[0] == previous else candidates[0]
        previous = ring[-1]
        if node == ring[0]:
            if i != len(edges) - 1:
                raise ValueError("Disconnected cell polygon")
            break
        ring.append(node)
    if len(ring) != len(edges):
        raise ValueError("Open planar cell boundary")
    return ring


def _rings(edges):
    """Walk unoriented triangle and quadrilateral edges in batches, never sort by angle."""
    rows, n, _ = edges.shape
    row = np.arange(rows)
    ring = np.empty((rows, n), dtype=edges.dtype)
    ring[:, :2] = edges[:, 0]
    unused = np.ones((rows, n), dtype=bool)
    unused[:, 0] = False
    a, b = edges[:, :, 0], edges[:, :, 1]
    if np.any(a == b):
        raise ValueError("Collapsed planar edge")
    for i in range(1, n):
        here = ring[:, i, None]
        match = ((a == here) | (b == here)) & unused
        if not np.all(match.sum(axis=1) == 1):
            raise ValueError("Open or branching planar cell")
        index = match.argmax(axis=1)
        unused[row, index] = False
        other = np.where(a[row, index] == here[:, 0], b[row, index], a[row, index])
        if i == n - 1:
            if not np.array_equal(other, ring[:, 0]):
                raise ValueError("Open planar cell boundary")
        elif (ring[:, :i] == other[:, None]).any():
            raise ValueError("Disconnected cell polygon")
        else:
            ring[:, i + 1] = other
    return ring


def _check_planar(polys):
    """Check actual embedded polygons as well as connectivity, including folded quads."""
    span = np.max(np.ptp(polys, axis=1), axis=1)
    if (span <= 0).any():
        raise ValueError("Degenerate planar cell")
    p = (polys - polys[:, :1, :]) / span[:, None, None]
    edge = np.roll(p, -1, axis=1) - p
    prev = np.roll(edge, 1, axis=1)
    lens = np.hypot(edge[:, :, 0], edge[:, :, 1])
    turn = _cross2(prev, edge)
    near = np.abs(turn) <= _ROUNDOFF * np.maximum(lens, np.roll(lens, 1, axis=1))
    if np.any(lens <= _ROUNDOFF) or np.any(near & (np.sum(prev * edge, axis=2) < 0)):
        raise ValueError("Collapsed or reversed planar edge")
    if p.shape[1] == 3:
        if np.any(near):
            raise ValueError("Degenerate planar triangle")
    else:
        # A strictly convex quadrilateral cannot self-intersect. Longer rings
        # (including star polygons) still need the pairwise edge test.
        if p.shape[1] == 4:
            convex = ~near.any(axis=1) & ((turn < 0).all(axis=1) | (turn > 0).all(axis=1))
            p = p[~convex]
        if any(_contacts(poly, poly, same=True) for poly in p):
            raise ValueError("Self-intersecting planar cell")


def planar_polygons(arrays):
    """Follow edge adjacency per native 2D cell. Centroid sorting can cross concave boundaries."""
    if np.any(arrays["face_sizes"] != 2):
        raise ValueError("Expected two-node planar mesh edges")
    c0, c1 = arrays["c0"], arrays["c1"]
    edges = arrays["face_nodes"].reshape(-1, 2)
    both = np.flatnonzero(c1 >= 0)
    owners = np.concatenate([c0, c1[both]])
    order = np.argsort(owners, kind="stable")
    lens = np.bincount(owners, minlength=len(arrays["fluid"]))
    if np.any(lens < 3):
        raise ValueError("Open two-dimensional cell")
    secondary = order >= len(edges)
    order[secondary] = both[order[secondary] - len(edges)]
    starts = np.cumsum(lens) - lens
    polygons = [None] * len(lens)
    for n in (3, 4):
        ids = np.flatnonzero(lens == n)
        for lo in range(0, len(ids), 16_384):
            group = ids[lo : lo + 16_384]
            bins = starts[group, None] + np.arange(n)
            pts = arrays["xyz"][_rings(edges[order[bins]])]
            _check_planar(pts)
            for i, p in zip(group, pts, strict=True):
                polygons[i] = p
    for i in np.flatnonzero(lens > 4):
        start = starts[i]
        ring = _ring(edges[order[start : start + lens[i]]])
        polygons[i] = arrays["xyz"][ring]
        _check_planar(polygons[i][None, :, :])
    return {"polygons": polygons, "cell_indices": np.arange(len(polygons)), "plane_axes": (0, 1)}


# Stable field names shared with the face reader. The two model-specific
# storage variables are exposed explicitly without inventing source units.
_LABELS = {
    "pressure": ("静压（表压）", "Static gauge pressure", "viridis"),
    "temperature": ("静温", "Static temperature", "inferno"),
    "density": ("密度", "Density", "viridis"),
    "speed": ("速度大小", "Velocity magnitude", "viridis"),
    "u": ("速度 X 分量", "Velocity X", "coolwarm"),
    "v": ("速度 Y 分量", "Velocity Y", "coolwarm"),
    "w": ("速度第三分量", "Velocity W", "coolwarm"),
    "vof": ("相体积分数", "Volume fraction", "cividis"),
    "tke": ("湍动能", "Turbulent kinetic energy", "magma"),
    "epsilon": ("湍流耗散率", "Turbulent dissipation rate", "magma"),
    "omega": ("比耗散率", "Specific dissipation rate", "magma"),
    "viscosity": ("动力黏度", "Dynamic viscosity", "viridis"),
    "mach": ("马赫数", "Mach number", "viridis"),
    "saturation_temperature": ("饱和温度", "Saturation temperature", "inferno"),
    "mass_transfer_raw": ("原始传质场", "SV_MASS_TRANSFER (as stored)", "coolwarm"),
}
FIELDS = tuple(_LABELS)
_EXTRA = {
    "saturation_temperature": ("SV_SAT_TEMPERATURE", "K"),
    "mass_transfer_raw": ("SV_MASS_TRANSFER", "raw"),
}


def label(key):
    if key.startswith("delta_"):
        chinese, english, _ = _LABELS[key[6:]]
        return chinese + "变化量", "Δ " + english, "coolwarm"
    return _LABELS[key]


def variable(key):
    return _EXTRA[key] if key in _EXTRA else surfaces._SCALARS[key]


def unit(key):
    key = key.removeprefix("delta_")
    return "m/s" if key == "speed" else variable(key)[1]


def phase_name(reader, name):
    phase = reader.aliases.get(name, name)
    if phase not in reader.phases:
        raise ValueError(f"Unrecognized phase {name!r}. Use --list-fields for the available phase domains")
    return phase


def phase_label(phase, aliases):
    """Use only model-resolved aliases. Keep the native domain visible on standalone plots."""
    if not phase:
        return None
    for alias, name in aliases.items():
        if phase == name:
            return f"{alias} ({phase})"
    return phase


def cell_zones(reader, names):
    zones = sorted(reader.cells.values(), key=lambda z: z.lo)
    missing = set(names) - {z.name for z in zones}
    if missing:
        raise ValueError(f"Unknown cell zones: {sorted(missing)}. Use case probe for named boundary faces")
    return [z for z in zones if not names or z.name in names]


def _coverage(reader, zone, phase, key):
    if key not in _LABELS:
        raise ValueError(f"Unknown section quantity {key!r}. See case slice --list-fields")
    if zone.kind == "solid" and (phase != "phase-1" or key not in ("temperature", "density")):
        return "missing"
    if zone.kind not in ("solid", "fluid"):
        return "missing"
    if key in ("temperature", "saturation_temperature") and not reader.energy:
        return "missing"
    if key == "vof" and (len(reader.phases) < 2 or phase == "phase-1"):
        return "missing"
    if key in _EXTRA and len(reader.phases) < 2:
        return "missing"
    if key == "w" and "w" not in reader.components:
        return "missing"
    if key == "speed" and not reader.components:
        return "missing"
    keys = reader.components if key == "speed" else [key]
    found = {
        surfaces._coverage(reader.field(phase, "cell", variable(v)[0]), zone.lo, zone.hi) for v in keys
    }
    return "missing" if "missing" in found else "partial" if "partial" in found else "complete"


def catalog(reader, names=(), phase=None):
    """Inspect scalar spans only. No sample cells or nodal arrays are loaded."""
    phases = [phase_name(reader, phase)] if phase else sorted(reader.phases)
    rows = []
    for z in cell_zones(reader, names):
        available, skipped = {}, {}
        for ph in phases:
            available[ph] = {}
            for key in FIELDS:
                try:
                    coverage = _coverage(reader, z, ph, key)
                except ValueError:
                    # Incompatible shapes of unrequested optional storage don't
                    # block discovery of other scalar, per-cell arrays.
                    coverage = "incompatible"
                if coverage == "complete":
                    available[ph][key] = unit(key)
                elif coverage != "missing":
                    skipped.setdefault(ph, {})[key] = coverage
        rows.append(
            {
                "id": z.id,
                "name": z.name,
                "kind": z.kind,
                "cells": z.count,
                "fields": available,
                "unavailable": skipped,
            }
        )
    return {
        "geometry": reader.model,
        "velocity_components": list(reader.components),
        "phase_aliases": reader.aliases,
        "zones": rows,
    }


def active_zones(reader, phase, zones, keys, explicit):
    result = {}
    for key in keys:
        enabled = set()
        for z in zones:
            coverage = _coverage(reader, z, phase, key)
            if coverage == "complete":
                enabled.add(z.id)
            elif coverage == "partial":
                raise ValueError(f"Partial {key} coverage of zone {z.name} in {phase}")
        if not enabled:
            raise ValueError(
                f"No complete {key} field for the selected cell zones in {phase}. Use --list-fields"
            )
        result[key] = enabled
    if explicit:
        used = set().union(*result.values())
        inactive = [z.name for z in zones if z.id not in used]
        if inactive:
            raise ValueError(f"No requested field available in {inactive}")
    return result


def overlay_zones(reader, name, zones, active):
    """Restrict velocity vectors to actual scalar coverage. Never substitute a different phase."""
    if not name:
        return None, set()
    phase = phase_name(reader, name)
    velocities = active_zones(reader, phase, zones, ["speed"], False)["speed"]
    common = set()
    for key, ids in active.items():
        both = velocities & ids
        if not both:
            raise ValueError(f"Selected velocity and scalar have no common zone ({key})")
        common.update(both)
    return phase, common


def _safe_positions(coords, lower, upper):
    """Offer coordinates on both sides of a vertex, never move an explicit cut."""
    left = coords[coords < lower]
    right = coords[coords > upper]
    values = []
    if left.size:
        values.append((float(left.max()) + lower) * 0.5)
    if right.size:
        values.append((float(right.min()) + upper) * 0.5)
    return values


def _positions(coords, values, fractions, axis):
    lo, hi = float(coords.min()), float(coords.max())
    if hi <= lo:
        raise ValueError("Degenerate section extent")
    if values:
        if any(not lo < v < hi for v in values):
            raise ValueError(f"Plane must lie strictly inside {axis} = ({lo:.12g}, {hi:.12g}) m")
        return values
    if fractions:
        return [lo + f * (hi - lo) for f in fractions]
    # A center plane may pass through an entire layer of mesh vertices.
    # Prefer it where resolvable. Otherwise choose a neighboring cell interior.
    center = lo + 0.5 * (hi - lo)
    tol = max(1e-12 * (hi - lo), 16 * math.ulp(center))
    if np.min(np.abs(coords - center)) > tol:
        return [center]
    options = _safe_positions(coords, center - tol, center + tol)
    return [min(options, key=lambda pos: abs(pos - center))] if options else [center]


def _one_plane(arrays, axis, pos):
    try:
        cut = slice_cells(arrays, axis=axis, position_m=pos, allow_planar_center=True)
    except ValueError as exc:
        if "numerical tolerance" not in str(exc):
            raise
        coords = arrays["xyz"][:, axis]
        tol = max(1e-12 * float(np.ptp(coords)), 16 * math.ulp(pos))
        choices = _safe_positions(coords, pos - tol, pos + tol)
        options = " or ".join(f"--position-m {v:.15g}" for v in choices)
        hint = f". Try {options}" if choices else ""
        raise _Unavailable(
            f"Requested {'xyz'[axis]} = {pos:.15g} m is ambiguous on this mesh: {exc}{hint}"
        ) from exc
    return cut


class _Unavailable(ValueError):
    """Only ambiguity or missing local coverage can justify selecting a different normal."""


def _zone_ids(reader, indices):
    zones = sorted(reader.cells.values(), key=lambda z: z.hi)
    loc = np.searchsorted([z.hi for z in zones], indices, side="right")
    return np.asarray([z.id for z in zones], dtype=np.int64)[loc]


def _filter(cut, reader, active):
    """Return compact polygons. Repeated native IDs are distinct section pieces."""
    indices = cut["cell_indices"]
    ids = _zone_ids(reader, indices)
    keep = np.flatnonzero(np.isin(ids, list(set().union(*active.values()))))
    if not len(keep):
        raise _Unavailable("Plane does not intersect any active selected cell zone")
    present = set(np.unique(ids[keep]))
    absent = [key for key, allowed in active.items() if not present.intersection(allowed)]
    if absent:
        raise _Unavailable(f"Plane misses all active cell zones for {', '.join(absent)}")
    if len(keep) != len(indices):
        cut["polygons"] = [cut["polygons"][i] for i in keep]
        if "areas_m2" in cut:
            cut["areas_m2"] = cut["areas_m2"][keep]
    cut["cell_indices"] = indices[keep]
    cut["zone_ids"] = ids[keep]
    return cut


def _rank_planes(arrays, reader, active, candidates):
    """Prefer directions cutting every field and most selected zones, without constructing polygons."""
    requested = set().union(*active.values())
    if len(candidates) < 2 or (len(reader.cells) == 1 and len(candidates[0][1]) == 1):
        return candidates
    ranks = []
    starts = np.cumsum(arrays["face_sizes"], dtype=np.int64) - arrays["face_sizes"]
    for ix, points in candidates:
        score = 0
        coords = arrays["xyz"][:, ix]
        span = float(np.ptp(coords))
        for pos in points:
            if np.min(np.abs(coords - pos)) <= max(_ROUNDOFF * span, 8 * math.ulp(pos)):
                score = -1
                break
            faces = crossing_faces(coords < pos, arrays["face_nodes"], starts)
            owners = np.concatenate((arrays["c0"][faces], arrays["c1"][faces]))
            present = set(np.unique(_zone_ids(reader, owners[owners >= 0]))) & requested
            if not all(present & allowed for allowed in active.values()):
                score = -1
                break
            score += len(present)
        if score == len(requested) * len(points):
            return [(ix, points)] + [r for r in candidates if r[0] != ix]
        ranks.append((score, ix, points))
    return [(ix, points) for _, ix, points in sorted(ranks, key=lambda r: -r[0])]


def sections(arrays, reader, active, *, axis, fractions, positions, profile_axes=()):
    if reader.dim == 2:
        if axis != "auto" or fractions or positions:
            raise ValueError("A two-dimensional Case uses its native plane. Omit axis and cut coordinates")
        yield _filter(planar_polygons(arrays), reader, active)
        return
    if axis == "auto":
        if positions:
            raise ValueError("--position-m requires an explicit --axis x, y or z")
        short, middle, long = map(int, np.argsort(np.ptp(arrays["xyz"], axis=0)))
        normals = [middle, short, long]
    else:
        normals = ["xyz".index(axis)]
    normals = [i for i in normals if "xyz"[i] not in profile_axes]
    if not normals:
        raise ValueError("Profile coordinates must lie on the selected plane, distinct from its normal")
    candidates = [(i, _positions(arrays["xyz"][:, i], positions, fractions, "xyz"[i])) for i in normals]
    candidates = _rank_planes(arrays, reader, active, candidates)
    for ix, points in candidates:
        # Preserve one orientation for a whole series. Only automatic normals can
        # be changed. Never hide corrupt geometry behind a more favorable view.
        if len(set(points)) != len(points):
            raise ValueError("Coordinates resolve to the same plane at this numerical precision")
        try:
            first = _filter(_one_plane(arrays, ix, points[0]), reader, active)
        except _Unavailable:
            if ix == candidates[-1][0]:
                raise
            continue
        yield first
        del first
        for pos in points[1:]:
            yield _filter(_one_plane(arrays, ix, pos), reader, active)
        return


def neighbors(arrays, cut):
    """Native two-sided face connectivity for streamline tracing.

    Distinct walls can coincide geometrically. Never infer a fluid connection
    across them from coincident polygon vertices alone.
    """
    member = np.zeros(len(arrays["fluid"]) + 1, dtype=bool)
    member[cut["cell_indices"]] = True
    c0, c1 = arrays["c0"], arrays["c1"]
    paired = member[c0] & member[c1]  # c1 == -1 addresses the False sentinel.
    return np.column_stack([c0[paired], c1[paired]])


def polygon_measures(cut):
    """Signed shoelace moments in local coordinates to limit cancellation on translated meshes."""
    polygons = cut["polygons"]
    areas = np.empty(len(polygons))
    centers = np.empty((len(polygons), 2))
    for i in range(0, len(polygons), 16_384):
        block = polygons[i : i + 16_384]
        counts = np.fromiter(map(len, block), dtype=np.int64, count=len(block))
        starts = np.r_[0, np.cumsum(counts[:-1])]
        xyz = np.vstack(block)
        origins = xyz[starts]
        a = xyz - np.repeat(origins, counts, axis=0)
        b = np.roll(a, -1, axis=0)
        b[starts - 1] = 0
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        signed = np.add.reduceat(cross, starts)
        if not np.isfinite(signed).all() or np.any(signed == 0):
            raise ValueError("Degenerate section polygon")
        moment = np.add.reduceat((a + b) * cross[:, None], starts, axis=0)
        centers[i : i + len(block)] = origins + moment / (3 * signed[:, None])
        areas[i : i + len(block)] = np.abs(signed) / 2
    if not np.isfinite(centers).all() or not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Invalid section area or centroid")
    if "areas_m2" in cut and not np.allclose(areas, cut["areas_m2"], rtol=1e-8, atol=0):
        raise ValueError("Inconsistent native section areas")
    return areas, centers


def sample(reader, phase, cut, active, streamlines):
    """Gather only the scalar components required at intersected native cell IDs."""
    n = len(cut["cell_indices"])
    cache = {}

    def fetch(key, zone_ids):
        cache_key = (key, tuple(sorted(zone_ids)))
        if cache_key not in cache:
            mask = np.isin(cut["zone_ids"], list(zone_ids))
            vals = np.full(n, np.nan)
            if mask.any():
                unique, inverse = np.unique(cut["cell_indices"][mask], return_inverse=True)
                bands = reader.field(phase, "cell", variable(key)[0])
                vals[mask] = surfaces._gather(bands, unique, inverse=inverse)
            cache[cache_key] = vals
        return cache[cache_key]

    result = {}
    vector = None
    for key, zones in active.items():
        if key == "speed":
            parts = [fetch(v, zones) for v in reader.components]
            magnitude = np.hypot(parts[0], parts[1])
            if len(parts) > 2:
                magnitude = np.hypot(magnitude, parts[2])
            if streamlines:
                vector = np.column_stack([parts[i] for i in cut["plane_axes"]])
            result[key] = magnitude
        else:
            result[key] = fetch(key, zones)
        if not np.isfinite(result[key]).any():
            raise ValueError(f"The section has no active {key} cells in {phase}")
    return result, vector
