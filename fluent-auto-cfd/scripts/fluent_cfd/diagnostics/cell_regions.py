"""Face-connected components in one independently replayed V221 CFF snapshot."""
from __future__ import annotations

import json
from pathlib import Path

from ..monitoring.diagnosis import _finite
from ..post.cell_audit import _audited_cells
from .spatial import _MAX_REGIONS


def _cell_bounds(arrays, count):
    """Reduce polygon vertices to per-cell bounds, one coordinate at a time."""
    import numpy as np
    xyz, nodes, sizes = (arrays[key] for key in ("xyz", "face_nodes", "face_sizes"))
    c0, c1 = arrays["c0"], arrays["c1"]
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    internal = c1 >= 0
    lower, upper = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    for j in range(3):
        coordinates = xyz[nodes, j]
        for op, bounds in ((np.minimum, lower), (np.maximum, upper)):
            faces = op.reduceat(coordinates, starts)
            op.at(bounds[:, j], c0, faces)
            op.at(bounds[:, j], c1[internal], faces[internal])
    if not np.all(lower < upper):
        raise ValueError("Invalid or missing CFF spatial extent for a volume cell")
    return lower, upper


def _components(n, edges, selected):
    """Hook larger roots to smaller ones and compress paths until no edge crosses roots."""
    import numpy as np
    a, b = edges
    valid = selected[a] & selected[b]
    a, b = a[valid], b[valid]
    parent = np.arange(n, dtype=np.int32)
    while a.size:
        a, b = parent[a], parent[b]
        changed = a != b
        a, b = a[changed], b[changed]
        if not a.size:
            break
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
    return parent[selected]


def _locate(values, mask, volumes, centers, extent, edges, first, *, maximum, min_cells, max_regions):
    import numpy as np
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite CFF detection field")
    selected = np.flatnonzero(mask)
    roots = _components(len(values), edges, mask)
    ids, labels, counts = np.unique(roots, return_inverse=True, return_counts=True)
    weights = np.bincount(labels, weights=volumes[selected])
    eligible = np.flatnonzero(counts >= min_cells)
    ranked = eligible[np.lexsort((ids[eligible], -weights[eligible]))][:max_regions]
    ordered = selected[np.argsort(labels, kind="stable")]
    ends = np.cumsum(counts)
    regions = []
    for k in ranked:
        members = ordered[ends[k]-counts[k]:ends[k]]
        local = values[members]
        extreme = int(members[np.argmax(local) if maximum else np.argmin(local)])
        minimum = extent[0][members].min(axis=0)
        maximum_xyz = extent[1][members].max(axis=0)
        regions.append({
            "first_cell_id": first + int(ids[k]), "cell_count": int(counts[k]),
            "volume_m3": float(weights[k]), "center_m": np.average(
                centers[members], weights=volumes[members], axis=0).tolist(),
            "bounds_m": {axis: [float(minimum[j]), float(maximum_xyz[j])] for j, axis in enumerate("xyz")},
            "value_range": [float(local.min()), float(local.max())],
            "extreme_value": float(values[extreme]), "extreme_cell_center_m": centers[extreme].tolist(),
            "extreme_cell_id": first + extreme, "extreme_cell_index": extreme,
        })
    volume = float(volumes[selected].sum())
    return {"selected_cell_count": len(selected), "selected_volume_m3": volume,
            "selected_volume_fraction": volume / float(volumes.sum()), "component_count": len(ids),
            "components_meeting_min_cells": len(eligible), "components_omitted_by_limit": len(eligible)-len(regions),
            "regions": regions}


def _regions(audit, arrays, geo, thresholds, min_cells, max_regions):
    import numpy as np
    count = audit["cell_count"]
    c0, c1 = arrays["c0"], arrays["c1"]
    if (c0.shape != c1.shape or c0.ndim != 1 or c0.dtype.kind not in "iu" or c1.dtype.kind not in "iu"
            or np.any((c0 < 0) | (c0 >= count) | (c1 < -1) | (c1 >= count) | (c0 == c1))):
        raise ValueError("Invalid CFF face connectivity")
    lower, upper = _cell_bounds(arrays, count)
    result = {}
    for role in ("hot", "cold", "solid"):
        info = audit["domains"][role]
        first, end = info["cell_ids"]
        start = first-1
        sl = slice(start, end)
        # Only true c0/c1 neighbours. Opposite wall or periodic faces have
        # distinct face IDs and no c1 entry, regardless of zone pairing.
        left = (c0 >= start) & (c0 < end) & (c1 >= 0)
        right = (c1 >= start) & (c1 < end)
        if not np.array_equal(left, right):
            raise ValueError("A CFF internal face crosses domain identities")
        edges = (c0[left]-start, c1[left]-start)
        volumes, centers = geo["volumes_m3"][sl], geo["centers_m"][sl]
        axis = info.get("axis")
        conditions = []
        if thresholds["hotspot_k"] is not None:
            t = arrays["temperature_k"][sl]
            conditions.append(("hotspot", t, t >= thresholds["hotspot_k"], True))
        if role != "solid":
            if axis not in ("+x", "-x", "+y", "-y", "+z", "-z"):
                raise ValueError("Missing or invalid declared fluid axis")
            if thresholds["low_speed_m_s"] is not None:
                u, v, w = (arrays[k][sl] for k in "uvw")
                speed = np.hypot(np.hypot(u, v), w)
                conditions.append(("low_speed", speed, speed <= thresholds["low_speed_m_s"], False))
            if thresholds["reverse_speed_m_s"] is not None:
                axial = arrays[dict(x="u", y="v", z="w")[axis[1]]][sl] * (1 if axis[0] == "+" else -1)
                conditions.append(("reverse_axial", axial, axial < -thresholds["reverse_speed_m_s"], False))
        detections = {}
        for name, values, mask, maximum in conditions:
            detections[name] = {
                "value_unit": "K" if name == "hotspot" else "m/s",
                **_locate(values, mask, volumes, centers, (lower[sl], upper[sl]), edges, first,
                          maximum=maximum, min_cells=min_cells, max_regions=max_regions),
            }
        result[role] = {"zone": info["zone"], "zone_id": info["zone_id"], "cell_ids": [first, end],
                        "domain_cell_count": info["count"], "domain_volume_m3": info["volume_m3"],
                        "axis": axis, "detections": detections}
    return result


def cell_regions(directory: Path, *, hotspot_k=None, low_speed_m_s=None, reverse_speed_m_s=None,
                 min_cells=1, max_regions=100) -> dict:
    """Report full-face-connected selections within each native CFF domain."""
    thresholds = {"hotspot_k": hotspot_k, "low_speed_m_s": low_speed_m_s, "reverse_speed_m_s": reverse_speed_m_s}
    if all(value is None for value in thresholds.values()):
        raise ValueError("Supply at least one spatial threshold in SI units")
    for key, value in thresholds.items():
        if value is not None and (not _finite(value) or value < 0 or (key == "hotspot_k" and value == 0)):
            raise ValueError(f"Invalid spatial threshold {key}")
    if type(min_cells) is not int or min_cells < 1 or type(max_regions) is not int or not 1 <= max_regions <= _MAX_REGIONS:
        raise ValueError(f"Require positive min_cells and max_regions from 1 to {_MAX_REGIONS}")
    audit, arrays, geo = _audited_cells(directory)
    domains = _regions(audit, arrays, geo, thresholds, min_cells, max_regions)
    keys = ("run_id", "source_status", "mode", "iteration", "case_sha256", "mesh_sha256", "solver_sha256",
            "native_files", "evidence_sha256", "backend_sha256", "failed_checks", "cell_count",
            "max_relative_volume_error", "max_mean_error_k", "relative_closure_max", "relative_face_warp_max")
    result = {
        "schema": "fluent-auto-cfd/cell-regions-v1", **{k: audit[k] for k in keys},
        "diagnostic_only": True, "verdict_changed": False, "thresholds": thresholds,
        "threshold_definitions": {"hotspot": "cell temperature >= hotspot_k",
                                  "low_speed": "fluid speed magnitude <= low_speed_m_s",
                                  "reverse_axial": "velocity projected on the flow axis < -reverse_speed_m_s"},
        "topology": "Shared internal CFF faces within one domain. No edge, vertex, wall or periodic stitching.",
        "cell_index_basis": "Cell IDs are one-based native CFF IDs. extreme_cell_index is zero-based within its zone.",
        "location": "Volume-weighted cell centroids. Bounds enclose all vertices of the selected cells.",
        "ordering": "Descending component volume, then lowest native cell ID. Totals precede filtering and truncation.",
        "min_cells": min_cells, "max_regions_per_detection": max_regions, "domains": domains,
        "limitations": [*audit["limitations"], "Regions describe one snapshot. Negative axial volume is not outlet reverse mass.",
                        "Thresholding a rejected solution does not qualify it for engineering use."],
    }
    if "scn2_material_readback" in audit:
        result["scn2_material_readback"] = audit["scn2_material_readback"]
    json.dumps(result, allow_nan=False)
    return result
