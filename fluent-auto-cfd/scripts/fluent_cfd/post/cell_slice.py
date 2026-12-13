"""Exact plane sections of CFF faces, using the cell integration surface convention."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite, ulp
from numbers import Real

import numpy as np

from .cell_geometry import _ROUNDOFF, _validated


_PAIR_BLOCK = 65_536


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _face_center(points):
    """Return the same area-weighted center used for the final volume fan."""
    origin = points[0]
    p = points - origin
    q = np.roll(p, -1, axis=0)
    mean = p.mean(axis=0)
    u, v = p - mean, q - mean
    cross = np.cross(u, v)
    weights = np.linalg.norm(cross, axis=1)
    normal = cross.sum(axis=0)
    net = np.linalg.norm(normal)
    total = weights.sum()
    if net <= _ROUNDOFF * total:
        raise ValueError("Degenerate CFF face in section")
    normal /= net
    center = np.sum(weights[:, None] * (p + q + mean), axis=0) / (3 * total)
    radius = np.max(np.linalg.norm(u, axis=1))
    planar = np.max(np.abs(u @ normal)) <= _ROUNDOFF * radius
    if planar:
        if len(p) >= 4:
            # Drop the dominant normal axis to check the true face ring in
            # a well-conditioned orthographic projection.
            dominant = int(np.argmax(np.abs(normal)))
            projected = p[:, [i for i in range(3) if i != dominant]] / radius
            if _contacts(projected, projected, same=True):
                raise ValueError("Self-intersecting CFF face boundary")
    else:
        # A folded fan has no unambiguous surface. Radial projection on the
        # face normal must make one positively oriented revolution.
        u = p - center
        v = q - center
        sine = np.cross(u, v) @ normal
        cosine = np.einsum("ij,ij->i", u, v) - (u @ normal) * (v @ normal)
        turn = float(np.arctan2(sine, cosine).sum())
        if np.any(sine <= _ROUNDOFF * total) or abs(turn - 2 * np.pi) > 1e-10:
            raise ValueError("Warped CFF face has an ambiguous area-weighted fan")
    return origin, center, planar


def _intersection(key, points, deltas):
    a, b = key
    da, db = deltas[a], deltas[b]
    t = da / (da - db)
    if not 0 < t < 1:
        raise ValueError("Degenerate CFF edge-plane intersection")
    return points[a] + t * (points[b] - points[a])


def _face_segments(node_ids, face, xyz, deltas, axis, axes, tolerance, vertices):
    ids = [int(i) for i in node_ids]
    origin, local_center, planar = _face_center(xyz[node_ids])
    height = deltas[ids[0]] + local_center[axis]
    if abs(height) <= tolerance:
        raise ValueError("Section intersects the numerical tolerance of the face center")
    before = deltas[node_ids] < 0
    points = {node: xyz[node, list(axes)] for node in ids}
    signed = {node: deltas[node] for node in ids}
    center = len(xyz) + face

    def edge(a, b):
        key = (min(a, b), max(a, b))
        if key not in vertices:
            vertices[key] = _intersection(key, points, signed)
        return key

    boundary = [
        edge(ids[i], ids[(i + 1) % len(ids)]) if crosses else None
        for i, crosses in enumerate(before != np.roll(before, -1))
    ]
    if planar:
        # In a planar polygon, all edge crossings lie on one line. Pair
        # alternating crossings along that line, including on concave faces.
        breaks = [key for key in boundary if key is not None]
        coords = np.asarray([vertices[key] for key in breaks])
        dim = int(np.argmax(np.ptp(coords, axis=0)))
        breaks.sort(key=lambda key: vertices[key][dim])
        span = np.ptp(coords[:, dim])
        if len(breaks) % 2 or any(
            vertices[b][dim] - vertices[a][dim] <= _ROUNDOFF * span for a, b in zip(breaks, breaks[1:])
        ):
            raise ValueError("Ambiguous crossings in planar CFF face")
        return list(zip(breaks[::2], breaks[1::2]))

    points[center] = (origin + local_center)[list(axes)]
    signed[center] = height
    spokes = [edge(node, center) if negative != (height < 0) else None for node, negative in zip(ids, before)]
    result = []
    for i, side in enumerate(boundary):
        cut = [key for key in (side, spokes[i], spokes[(i + 1) % len(ids)]) if key is not None]
        if cut:
            if len(cut) != 2:
                raise ValueError("Ambiguous crossing within a warped CFF face triangle")
            result.append(tuple(cut))
    return result


def _cycles(segments):
    adj = defaultdict(set)
    for a, b in segments:
        if a == b or b in adj[a]:
            raise ValueError("Repeated CFF section edge")
        adj[a].add(b)
        adj[b].add(a)
    if any(len(neighbours) != 2 for neighbours in adj.values()):
        raise ValueError("Open or branching CFF section contour")
    remaining = set(adj)
    while remaining:
        start = min(remaining)
        ring = [start]
        remaining.remove(start)
        previous, at = start, min(adj[start])
        while at != start:
            if at not in remaining:
                raise ValueError("CFF section contour visits a vertex twice")
            ring.append(at)
            remaining.remove(at)
            previous, at = at, next(iter(adj[at] - {previous}))
        if len(ring) < 3:
            raise ValueError("Numerically degenerate CFF section contour")
        yield ring


def _contacts(p, q, *, same):
    """Find touching or crossed nonadjacent edges in normalized local coordinates."""
    p1, q1 = np.roll(p, -1, axis=0), np.roll(q, -1, axis=0)
    pmin, pmax = np.minimum(p, p1), np.maximum(p, p1)
    qmin, qmax = np.minimum(q, q1), np.maximum(q, q1)
    step = max(1, _PAIR_BLOCK // len(q))
    for lo in range(0, len(p), step):
        hi = min(lo + step, len(p))
        mask = np.all((pmax[lo:hi, None] + _ROUNDOFF >= qmin) & (qmax + _ROUNDOFF >= pmin[lo:hi, None]), axis=2)
        if same:
            separation = np.arange(len(q))[None, :] - np.arange(lo, hi)[:, None]
            mask &= (separation >= 2) & (separation < len(q) - 1)
        i, j = np.nonzero(mask)
        if not i.size:
            continue
        i += lo
        u, v = p1[i] - p[i], q1[j] - q[j]
        pu = _ROUNDOFF * np.linalg.norm(u, axis=1)
        pv = _ROUNDOFF * np.linalg.norm(v, axis=1)
        a, b = _cross2(u, q[j] - p[i]), _cross2(u, q1[j] - p[i])
        c, d = _cross2(v, p[i] - q[j]), _cross2(v, p1[i] - q[j])
        separate = ((np.minimum(a, b) > pu) | (np.maximum(a, b) < -pu)
                    | (np.minimum(c, d) > pv) | (np.maximum(c, d) < -pv))
        if not np.all(separate):
            return True
    return False


def _inside(point, ring):
    # Crossings with a horizontal ray bracketing y are sufficient once
    # boundary contacts have been excluded.
    end = np.roll(ring, -1, axis=0)
    cut = (ring[:, 1] > point[1]) != (end[:, 1] > point[1])
    start, end = ring[cut], end[cut]
    x = start[:, 0] + (point[1] - start[:, 1]) / (end[:, 1] - start[:, 1]) * (end[:, 0] - start[:, 0])
    return np.count_nonzero(x > point[0]) % 2


def _cell_polygons(segments, vertices):
    polygons = [np.asarray([vertices[key] for key in ring]) for ring in _cycles(segments)]
    all_points = np.concatenate(polygons)
    origin = all_points[0]
    diameter = np.max(np.ptp(all_points, axis=0))
    if diameter <= 0:
        raise ValueError("Zero-size CFF section")
    checked = []
    for polygon in polygons:
        normalized = (polygon - origin) / diameter
        forward = np.roll(normalized, -1, axis=0) - normalized
        previous = np.roll(forward, 1, axis=0)
        length = np.linalg.norm(forward, axis=1)
        corner_tol = _ROUNDOFF * np.maximum(length, np.roll(length, 1))
        if np.any(length <= _ROUNDOFF) or np.any(
            (np.abs(_cross2(previous, forward)) <= corner_tol)
            & (np.einsum("ij,ij->i", previous, forward) < 0)
        ):
            raise ValueError("Numerically degenerate or reversed CFF section edge")
        if _contacts(normalized, normalized, same=True):
            raise ValueError("Self-intersecting CFF section contour")
        for other in checked:
            if _contacts(normalized, other, same=False) or _inside(normalized[0], other) or _inside(other[0], normalized):
                raise ValueError("Touching, crossing or nested contours in one CFF cell")
        checked.append(normalized)

        # Compute area after translating near the ring to avoid cancellation
        # from a global coordinate offset. Return the original SI vertices.
        local = normalized - normalized[0]
        twice = _cross2(local, np.roll(local, -1, axis=0))
        signed = float(twice.sum())
        if abs(signed) <= _ROUNDOFF * float(np.abs(twice).sum()):
            raise ValueError("Numerically degenerate CFF section area")
        area = (abs(signed) * diameter / 2) * diameter
        if not isfinite(area) or area <= 0:
            raise ValueError("Nonfinite or nonpositive CFF section area")
        yield polygon if signed > 0 else polygon[::-1].copy(), area


def slice_cells(arrays, *, axis: int, position_m: float) -> dict:
    """Cut native CFF polyhedra at one fixed plane, without field interpolation.

    Each returned CCW ring is a separate polygon in the remaining axes'
    ascending order. A cell cut in two disjoint components repeats its input
    cell index. Nested or touching rings from one cell are rejected.
    """
    if type(axis) is not int or axis not in (0, 1, 2):
        raise ValueError("Choose section axis 0, 1 or 2")
    if isinstance(position_m, (bool, np.bool_)) or not isinstance(position_m, Real):
        raise ValueError("Section position must be a finite numeric metre coordinate")
    try:
        position = float(position_m)
    except OverflowError as exc:
        raise ValueError("Section position must be finite") from exc
    if not isfinite(position):
        raise ValueError("Section position must be finite")
    xyz, sizes, nodes, c0, c1, _ = _validated(arrays)
    axes = tuple(i for i in range(3) if i != axis)
    vertices = {}
    cell_segments = defaultdict(list)
    polygons, indices, areas = [], [], []
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            distances = xyz[:, axis] - position
            span = np.ptp(xyz[:, axis])
            tolerance = max(_ROUNDOFF * span, 8 * ulp(position))
            close = np.flatnonzero(np.abs(distances) <= tolerance)
            if close.size:
                raise ValueError(f"Section intersects the numerical tolerance of CFF mesh vertex {close[0] + 1}")
            offsets = np.r_[0, np.cumsum(sizes)]
            before = distances[nodes] < 0
            across = np.logical_or.reduceat(before, offsets[:-1]) & np.logical_or.reduceat(~before, offsets[:-1])
            for face in np.flatnonzero(across):
                try:
                    segments = _face_segments(nodes[offsets[face]:offsets[face + 1]], int(face), xyz, distances,
                                              axis, axes, tolerance, vertices)
                except ValueError as exc:
                    raise ValueError(f"CFF face {face + 1}: {exc}") from exc
                if not segments:
                    raise ValueError("Crossed CFF face produced no section edge")
                cell_segments[c0[face]].extend(segments)
                if c1[face] >= 0:
                    cell_segments[c1[face]].extend(segments)
            for cell, segments in sorted(cell_segments.items()):
                try:
                    for polygon, area in _cell_polygons(segments, vertices):
                        polygons.append(polygon)
                        indices.append(cell)
                        areas.append(area)
                except ValueError as exc:
                    raise ValueError(f"CFF cell {cell + 1}: {exc}") from exc
    except FloatingPointError as exc:
        raise ValueError("Numerically invalid CFF section geometry") from exc
    return {"axis": axis, "position_m": position_m, "plane_axes": axes, "polygons": polygons,
            "cell_indices": np.asarray(indices, dtype=np.intp), "areas_m2": np.asarray(areas, dtype=float)}
