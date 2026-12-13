"""Localize thresholded regions on the accepted native CHT volume grids."""

from __future__ import annotations

import json
import math
import re

from ..monitoring.diagnosis import _finite
from ..post.field_reader import _expected_domains, field_summary
from ..verification import Verified
from .rules import _verified


_VOLUME_REL_TOL = 2e-6
_MEAN_TEMPERATURE_TOL_K = 0.01
_MAX_REGIONS = 1000


def _bind_fields(verified, fields):
    if verified.g3.get("passed") is not True or verified.g4.get("passed") is not True:
        raise ValueError("Spatial analysis requires accepted G3 and independent G4 field evidence")
    identity = verified.g3.get("files", {})
    for name in ("final.cas.h5", "final.dat.h5"):
        signature = identity.get(name)
        if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature):
            raise ValueError(f"Missing accepted CFF field identity for {name}")
    summary = field_summary(fields)
    domains = _expected_domains(verified.mesh, verified.zones)
    if verified.mesh["cell_count"] != verified.case.mesh.cell_count:
        raise ValueError("Accepted cell census differs from the resolved mesh configuration")
    geometry = verified.setup.get("geometry", {})
    for role, measured in summary.items():
        if measured["count"] != domains[role]["count"]:
            raise ValueError(f"Spatial domain {role} differs from the accepted cell census")
        expected_volume = geometry.get("volumes_m3", {}).get(role)
        if not _finite(expected_volume) or not math.isclose(measured["volume_m3"], expected_volume, rel_tol=_VOLUME_REL_TOL):
            raise ValueError(f"Spatial domain {role} volume differs from the native G2 volume")
        expected_mean = verified.g3.get("metrics", {}).get(role + "_t_bulk_k")
        if (not _finite(expected_mean) or not math.isclose(measured["t_bulk_k"], expected_mean, rel_tol=0,
                                                           abs_tol=_MEAN_TEMPERATURE_TOL_K)):
            raise ValueError(f"Spatial domain {role} mean temperature differs from the native G3 report")
    for axis in "xyz":
        expected = verified.mesh.get("extents_m", {}).get(axis, ())
        values = [row["bounds_m"][axis] for row in summary.values()]
        actual = (min(bounds[0] for bounds in values), max(bounds[1] for bounds in values))
        if len(expected) != 2 or not all(_finite(b) and math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-10)
                                         for a, b in zip(actual, expected)):
            raise ValueError(f"Spatial {axis} bounds differ from the native mesh extent")
    return identity, summary, domains


def _components(grid, selected):
    """Flood-fill only threshold-passing cells using shared full faces."""
    pending = set(map(int, selected))
    components = []
    for first in selected:
        first = int(first)
        if first not in pending:
            continue
        pending.remove(first)
        found = [first]
        for index in found:
            for neighbor in grid.cell_neighbors(index, connections="faces"):
                if neighbor in pending:
                    pending.remove(neighbor)
                    found.append(neighbor)
        components.append(found)
    return components


def _describe_region(np, grid, indices, volumes, centers, values, *, maximum):
    local_volume = volumes[indices]
    volume = float(np.sum(local_volume, dtype=np.float64))
    center = np.dot(local_volume / volume, centers[indices])
    local_values = values[indices]
    extreme = indices[int(np.argmax(local_values) if maximum else np.argmin(local_values))]
    bounds = grid.extract_cells(indices).bounds
    return {"cell_count": len(indices), "volume_m3": volume, "center_m": center.tolist(),
            "bounds_m": {axis: list(bounds[2 * i:2 * i + 2]) for i, axis in enumerate("xyz")},
            "value_range": [float(local_values.min()), float(local_values.max())],
            "extreme_cell_index": extreme, "extreme_value": float(values[extreme]),
            "extreme_cell_center_m": centers[extreme].tolist()}


def _locate(np, grid, values, mask, volumes, centers, *, maximum, min_cells, max_regions):
    selected = np.flatnonzero(mask)
    components = _components(grid, selected)
    qualifying = [row for row in components if len(row) >= min_cells]
    largest = sorted(qualifying, key=lambda ids: (-float(np.sum(volumes[ids], dtype=np.float64)), min(ids)))[:max_regions]
    return {"selected_cell_count": int(selected.size),
            "selected_volume_m3": float(np.sum(volumes[selected], dtype=np.float64)),
            "component_count": len(components), "components_meeting_min_cells": len(qualifying),
            "components_omitted_by_limit": len(qualifying) - len(largest),
            "regions": [_describe_region(np, grid, component, volumes, centers, values, maximum=maximum)
                        for component in largest]}


def locate_regions(verified: Verified, fields: dict, *, hotspot_k: float | None = None,
                   low_speed_m_s: float | None = None, reverse_speed_m_s: float | None = None,
                   min_cells: int = 1, max_regions: int = 100) -> dict:
    """Localize regions in the three grids returned by the accepted CFF field reader.

    Face adjacency is evaluated independently in each block. The caller supplies
    the grids from the matching hash-checked Case/Data pair. This analysis checks
    their census, bounds, domain volumes and reported mean temperatures again.
    """
    _verified(verified)
    thresholds = {"hotspot_k": hotspot_k, "low_speed_m_s": low_speed_m_s, "reverse_speed_m_s": reverse_speed_m_s}
    if all(value is None for value in thresholds.values()):
        raise ValueError("Supply at least one spatial threshold in SI units")
    for key, value in thresholds.items():
        if value is not None and (not _finite(value) or value < 0 or (key == "hotspot_k" and value == 0)):
            raise ValueError(f"Invalid spatial threshold {key}")
    if type(min_cells) is not int or min_cells < 1 or type(max_regions) is not int or not 1 <= max_regions <= _MAX_REGIONS:
        raise ValueError(f"Require positive min_cells and max_regions from 1 to {_MAX_REGIONS}")

    native_files, summary, domains = _bind_fields(verified, fields)
    import numpy as np

    report = {}
    for role, measured in summary.items():
        grid = fields[role]
        _, examples = np.unique(grid.celltypes, return_index=True)
        if any(grid.GetCell(int(index)).GetCellDimension() != 3 for index in examples):
            raise ValueError(f"Spatial domain {role} must contain only three-dimensional volume cells")
        temperature = np.asarray(grid.cell_data["temperature_k"], dtype=float)
        volumes = np.asarray(grid.cell_data["volume_m3"], dtype=float)
        conditions = []
        if hotspot_k is not None:
            conditions.append(("hotspot", temperature, temperature >= hotspot_k, True))
        if role != "solid" and (low_speed_m_s is not None or reverse_speed_m_s is not None):
            velocity = np.asarray(grid.cell_data["velocity_m_s"], dtype=float)
            if low_speed_m_s is not None:
                speed = np.hypot(np.hypot(velocity[:, 0], velocity[:, 1]), velocity[:, 2])
                conditions.append(("low_speed", speed, speed <= low_speed_m_s, False))
            if reverse_speed_m_s is not None:
                sign, axis = getattr(verified.case, role).axis
                axial = velocity[:, "xyz".index(axis)] * (1 if sign == "+" else -1)
                conditions.append(("reverse_axial", axial, axial < -reverse_speed_m_s, False))
        centers = grid.cell_centers(pass_cell_data=False).points if any(np.any(mask) for _, _, mask, _ in conditions) else None
        report[role] = {"zone": domains[role]["name"], "domain_cell_count": measured["count"],
                        "domain_volume_m3": measured["volume_m3"],
                        "axis": getattr(verified.case, role).axis if role != "solid" else None,
                        "detections": {name: {"value_unit": "K" if name == "hotspot" else "m/s",
                                              **_locate(np, grid, values, mask, volumes, centers, maximum=maximum,
                                                        min_cells=min_cells, max_regions=max_regions)}
                                       for name, values, mask, maximum in conditions}}
    result = {"run_id": verified.folder.name, "case_sha256": verified.case.sha256,
              "mesh_sha256": verified.case.mesh.sha256, "native_files": dict(native_files), "thresholds": thresholds,
              "threshold_definitions": {"hotspot": "cell temperature >= hotspot_k",
                                        "low_speed": "fluid speed magnitude <= low_speed_m_s",
                                        "reverse_axial": "velocity projected on the flow axis < -reverse_speed_m_s"},
              "topology": "shared full faces within each native domain block", "cell_index_basis": "zero-based domain grid",
              "location": "volume-weighted mean of native grid cell centers",
              "min_cells": min_cells, "max_regions_per_detection": max_regions, "domains": report}
    json.dumps(result, allow_nan=False)
    return result
