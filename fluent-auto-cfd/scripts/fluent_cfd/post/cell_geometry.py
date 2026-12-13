"""Signed polyhedron integrals for V221 CFF face rings in native cell order.

First form a triangle fan about the arithmetic vertex mean. Its area-weighted
centroid defines the final fan used for signed volume and first moments.
Planar simple polygons have exact integrals (up to round-off). For a warped
face this is a surface convention, so centroids are diagnostic estimates,
not Fluent's internal cell-centre field. Cells must be closed, orientable
single shells of spherical topology. This is not a self-intersection test.
"""
from __future__ import annotations

import numpy as np


_BLOCK_CORNERS = 131_072
_ROUNDOFF = 256 * np.finfo(np.float64).eps


def _validated(arrays):
    try:
        xyz, sizes, nodes, c0, c1, temperature = (
            np.asarray(arrays[k]) for k in ("xyz", "face_sizes", "face_nodes", "c0", "c1", "temperature_k")
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing CFF geometry or cell inventory") from exc
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 4 or xyz.dtype.kind not in "fiu"
            or not np.isfinite(xyz).all()):
        raise ValueError("Invalid or nonfinite CFF node coordinates")
    if (temperature.ndim != 1 or not temperature.size or temperature.dtype.kind not in "fiu"
            or not np.isfinite(temperature).all()):
        raise ValueError("Invalid CFF temperature cell inventory")
    count = temperature.size
    if (any(a.ndim != 1 or a.dtype.kind not in "iu" for a in (sizes, nodes, c0, c1))
            or not sizes.size or sizes.shape != c0.shape or sizes.shape != c1.shape):
        raise ValueError("Invalid CFF face array shape or index type")
    if (sizes.min() < 3 or sizes.max() > len(xyz) or sizes.sum(dtype=np.int64) != nodes.size
            or nodes.min() < 0 or nodes.max() >= len(xyz)):
        raise ValueError("Invalid CFF polygon sizes or vertex indices")
    if c0.min() < 0 or c0.max() >= count or c1.min() < -1 or c1.max() >= count or np.any(c0 == c1):
        raise ValueError("Invalid CFF face adjacency")
    return (xyz.astype(np.float64, copy=False), sizes.astype(np.intp, copy=False), nodes,
            c0.astype(np.intp, copy=False), c1.astype(np.intp, copy=False), count)


def _check_edges(a, b, cell, first, nfaces, nverts):
    # Within each cell, every directed edge must occur once and have its
    # reverse. Packed int64 keys keep the sort local and lossless.
    if len(first) * nverts**2 > np.iinfo(np.int64).max:
        raise ValueError("CFF mesh exceeds the supported edge index range")
    base = cell * nverts
    edges = np.sort((base + a) * nverts + b)
    if (np.any(edges[1:] == edges[:-1]) or np.any(a == b)
            or not np.array_equal(edges, np.sort((base + b) * nverts + a))):
        raise ValueError("Open, duplicate or inconsistently oriented CFF cell edges")
    # Reject disconnected shells, e.g. two complete cubes under one cell ID.
    vertices = edges // nverts
    unique = np.r_[True, vertices[1:] != vertices[:-1]]
    vertex_count = np.add.reduceat(unique, first)
    edge_count = np.diff(np.r_[first, len(a)]) // 2
    if np.any(vertex_count - edge_count + nfaces != 2):
        raise ValueError("Unsupported CFF cell shell topology (Euler characteristic)")


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _integrate_block(xyz, sizes, offsets, nodes, face, secondary, nfaces):
    # The right-hand normal of a stored V221 ring points INTO c0.
    # Use the opposite order for c0 and the original order for c1.
    lengths = sizes[face]
    ends = np.cumsum(lengths)
    start = ends - lengths
    first = start[np.cumsum(nfaces) - nfaces]
    cell = np.repeat(np.arange(len(first)), np.diff(np.r_[first, ends[-1]]))
    ring = np.repeat(np.arange(len(face)), lengths)
    idx = np.arange(len(ring)) + (offsets[face] - start)[ring]
    a = nodes[idx].astype(np.intp, copy=False)
    b = np.roll(a, -1)
    b[ends - 1] = a[start]
    per_face = np.sort(ring * len(xyz) + a)
    if np.any(per_face[1:] == per_face[:-1]):
        raise ValueError("Repeated vertex in CFF face ring")
    reverse = ~secondary[ring]
    a[reverse], b[reverse] = b[reverse], a[reverse]
    _check_edges(a, b, cell, first, nfaces, len(xyz))

    # Translate before forming means or products. One vertex is a perfectly
    # valid tetrahedron apex even outside a concave cell (signed volumes).
    origin = xyz[a[first]]
    p = xyz[a] - origin[cell]
    q = xyz[b] - origin[cell]
    if np.any(np.all(p == q, axis=1)):
        raise ValueError("Zero-length CFF edge")
    center = (np.add.reduceat(p, start, axis=0) / lengths[:, None])[ring]
    cross = np.cross(p - center, q - center)
    triangle_area2 = np.linalg.norm(cross, axis=1)
    fan_area2 = np.add.reduceat(triangle_area2, start)
    normal = np.add.reduceat(cross, start, axis=0)
    area2 = np.linalg.norm(normal, axis=1)
    if np.any(area2 <= _ROUNDOFF * fan_area2):
        raise ValueError("Degenerate or cancelling CFF face area")
    radius = np.maximum.reduceat(np.linalg.norm(p - center, axis=1), start)
    warp = np.maximum.reduceat(np.abs(_dot(p - center, normal[ring])), start) / (radius * area2)

    # A warped polygon has no unique spanning surface. Use one area-weighted
    # face centroid, then integrate the fan about it. The triangle magnitudes
    # below only define this point. All volume and moment terms stay signed.
    weighted = np.add.reduceat(triangle_area2[:, None] * (p + q + center), start, axis=0)
    center = (weighted / (3 * fan_area2[:, None]))[ring]
    cross = np.cross(p - center, q - center)
    area_sum = np.add.reduceat(np.linalg.norm(cross, axis=1), first)
    closure = np.linalg.norm(np.add.reduceat(cross, first, axis=0), axis=1) / area_sum
    if np.any(closure > 1e-10):
        raise ValueError("CFF cell area vectors do not close")
    six_v = _dot(center, cross)
    total = np.add.reduceat(six_v, first)
    extent = np.maximum.reduceat(np.linalg.norm(p, axis=1), first)
    if np.any(total <= _ROUNDOFF * area_sum * extent):
        raise ValueError("Nonpositive or numerically degenerate signed CFF volume")
    moment = np.add.reduceat(six_v[:, None] * (p + q + center), first, axis=0)
    local = moment / (4 * total[:, None])
    tolerance = _ROUNDOFF * extent[:, None]
    if (np.any(local < np.minimum.reduceat(p, first, axis=0) - tolerance)
            or np.any(local > np.maximum.reduceat(p, first, axis=0) + tolerance)):
        raise ValueError("CFF volume centroid outside its cell bounding box")
    centroids = origin + local
    return total / 6, centroids, float(closure.max()), float(warp.max())


def integrate_cells(arrays: dict) -> dict:
    """Integrate read_cff_arrays output without merging wall or periodic pairs.

    A face winds inward for c0 and outward for c1. Only c1 == -1 denotes
    an absent owner. Report the worst area closure (residual / fan area)
    and face warp (max normal distance from vertex mean / max radius).
    """
    xyz, sizes, nodes, c0, c1, count = _validated(arrays)
    interior = np.flatnonzero(c1 >= 0)
    owners = np.concatenate((c0, c1[interior]))
    nfaces = np.bincount(owners, minlength=count)
    if np.any(nfaces < 4):
        raise ValueError("Missing faces for one or more CFF cells")
    order = np.argsort(owners, kind="stable")
    del owners
    secondary = order >= len(sizes)
    order[secondary] = interior[order[secondary] - len(sizes)]
    offsets = np.cumsum(sizes) - sizes
    face_ptr = np.r_[0, np.cumsum(nfaces)]
    corner_ptr = np.r_[0, np.cumsum(np.add.reduceat(sizes[order], face_ptr[:-1]))]
    if np.any(np.diff(corner_ptr) > _BLOCK_CORNERS):
        raise ValueError("CFF cell exceeds the supported corner budget")
    volumes = np.empty(count)
    centers = np.empty((count, 3))
    closure_max = warp_max = 0.0
    lo = 0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            while lo < count:
                hi = np.searchsorted(corner_ptr, corner_ptr[lo] + _BLOCK_CORNERS, side="right") - 1
                faces = slice(face_ptr[lo], face_ptr[hi])
                volumes[lo:hi], centers[lo:hi], closure, warp = _integrate_block(
                    xyz, sizes, offsets, nodes, order[faces], secondary[faces], nfaces[lo:hi],
                )
                closure_max = max(closure_max, closure)
                warp_max = max(warp_max, warp)
                lo = hi
    except FloatingPointError as exc:
        raise ValueError("Numerically invalid CFF geometry") from exc
    if (not np.isfinite(volumes).all() or np.any(volumes <= 0) or not np.isfinite(centers).all()
            or not np.isfinite([closure_max, warp_max]).all()):
        raise ValueError("Nonfinite or invalid CFF geometry integrals")
    return {"volumes_m3": volumes, "centers_m": centers, "closure_relative_max": closure_max,
            "face_warp_relative_max": warp_max}
