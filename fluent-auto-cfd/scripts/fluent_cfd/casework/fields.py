"""Finite CFF fields and geometry-backed two-phase inventory diagnostics."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np

from .caseio import _safe, _single


def _array(group, key):
    dataset = _safe(group, key)
    if not isinstance(dataset, h5py.Dataset) or dataset.ndim not in (1, 2) or dataset.dtype.kind not in "fiu":
        raise ValueError(f"Invalid CFF array {key}")
    if dataset.size > 500_000_000:
        raise ValueError("Array too large for this in-memory reduction")
    return dataset[()]


def _read_chunks(group, size, *, components=1, missing=False, dtype=float):
    shape = (size, components) if components > 1 else (size,)
    values = np.full(shape, np.nan if dtype is float else 0, dtype=dtype)
    seen = np.zeros(size, dtype=bool)
    for k in group:
        dataset = _safe(group, k)
        lo, hi = _single(dataset.attrs, "minId") - 1, _single(dataset.attrs, "maxId")
        if lo < 0 or hi > size or lo >= hi or seen[lo:hi].any():
            raise ValueError("Overlapping or invalid CFF index ranges")
        arr = _array(group, k)
        if arr.shape != values[lo:hi].shape or not np.isfinite(arr).all():
            raise ValueError("Nonfinite CFF values or mismatched dimensions")
        if dtype is int and arr.dtype.kind not in "iu":
            raise ValueError("Invalid connectivity indices")
        values[lo:hi] = arr
        seen[lo:hi] = True
    if not seen.any() or (not missing and not seen.all()):
        raise ValueError("Missing CFF index ranges")
    return values


def _zone_mask(mesh, info):
    fluid = {z["id"] for z in info["zones"] if z["kind"] == "fluid"}
    cells = info["cellCount"]
    mask = np.zeros(cells, dtype=bool)
    taken = np.zeros(cells, dtype=bool)
    topo = _safe(mesh, "cells/zoneTopology")
    ids, starts, ends = (_array(topo, k) for k in ("id", "minId", "maxId"))
    if not fluid <= set(map(int, ids)):
        raise ValueError("Missing fluid cell zone")
    for i, start, end in zip(ids, starts, ends, strict=True):
        lo, hi = int(start) - 1, int(end)
        if not 0 <= lo < hi <= cells or taken[lo:hi].any():
            raise ValueError("Invalid cell zone ranges")
        taken[lo:hi] = True
        if int(i) in fluid:
            mask[lo:hi] = True
    if not taken.all() or not mask.any():
        raise ValueError("Incomplete cell zone inventory")
    return mask


def geometry(path: Path, info: dict):
    count, dim = info["cellCount"], info["dimension"]
    nfaces, nnodes = info["faceCount"], info["nodeCount"]
    with h5py.File(path, "r") as f:
        mesh = _safe(f, "meshes/1")
        xyz = _read_chunks(_safe(mesh, "nodes/coords"), nnodes, components=dim)
        c0 = _read_chunks(_safe(mesh, "faces/c0"), nfaces, dtype=int) - 1
        c1 = (
            _read_chunks(_safe(mesh, "faces/c1"), nfaces, dtype=int, missing=True) - 1
            if "c1" in _safe(mesh, "faces")
            else np.full(nfaces, -1, dtype=np.int64)
        )
        rings = _safe(mesh, "faces/nodes")
        if list(rings) != ["1"]:
            raise ValueError("This field reduction requires one contiguous face-node array")
        sizes = _array(rings, "1/nnodes").astype(np.int64)
        nodes = _array(rings, "1/nodes").astype(np.int64) - 1
        fluid = _zone_mask(mesh, info)
    if (
        len(sizes) != nfaces
        or sizes.min() < 2
        or sizes.sum() != len(nodes)
        or nodes.min() < 0
        or nodes.max() >= nnodes
        or c0.min() < 0
        or c0.max() >= count
        or c1.min() < -1
        or c1.max() >= count
        or np.any(c0 == c1)
    ):
        raise ValueError("Invalid CFF topology")
    return {
        "xyz": xyz,
        "c0": c0,
        "c1": c1,
        "face_nodes": nodes,
        "face_sizes": sizes,
        "fluid": fluid,
        "temperature_k": np.zeros(count),
    }


def _area(arrays):
    if np.any(arrays["face_sizes"] != 2):
        raise ValueError("Nonlinear two-dimensional cell edges")
    xyz = arrays["xyz"]
    a, b = xyz[arrays["face_nodes"].reshape(-1, 2)].transpose(1, 0, 2)
    shift = np.mean(xyz, axis=0)
    a, b = a - shift, b - shift
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c0, c1 = arrays["c0"], arrays["c1"]
    interior = c1 >= 0
    n = len(arrays["fluid"])
    area = (
        np.abs(np.bincount(c0, cross, minlength=n) - np.bincount(c1[interior], cross[interior], minlength=n))
        / 2
    )
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Nonpositive planar cell area")
    return area


def measures(path: Path, info: dict):
    arrays = geometry(path, info)
    if info["dimension"] == 2:
        return _area(arrays)
    from ..post.cell_geometry import integrate_cells

    return integrate_cells(arrays)["volumes_m3"]


def fields(case_path: Path, data_path: Path, info: dict):
    count = info["cellCount"]
    with h5py.File(case_path, "r") as case:
        fluid = _zone_mask(_safe(case, "meshes/1"), info)
    with h5py.File(data_path, "r") as data:
        base = _safe(data, "results/1")

        def read(name, phase=1, *, optional=False, all_cells=False):
            cells = _safe(base, f"phase-{phase}/cells")
            if optional and name not in cells:
                return None
            v = _read_chunks(_safe(cells, name), count, missing=not all_cells)
            if not np.isfinite(v[fluid]).all():
                raise ValueError(f"Missing {name} in fluid cells")
            if not all_cells:
                v[~fluid] = np.nan
            return v

        out = {"pressure_pa": read("SV_P")}
        mp = info["phases"]
        eulerian = mp and mp["mechanism"] == "eulerian-boiling"

        def velocity(phase, suffix):
            for name, var in zip("xyz"[: info["dimension"]], ("SV_U", "SV_V", "SV_W")):
                out[f"v{name}{suffix}_m_s"] = read(var, phase)
            out[f"speed{suffix}_m_s"] = np.sqrt(
                sum(out[f"v{x}{suffix}_m_s"] ** 2 for x in "xyz"[: info["dimension"]])
            )

        if not eulerian:
            velocity(1, "")
        if info["energy"] and not eulerian:
            out["temperature_k"] = read("SV_T", all_cells=True)
            if np.any(out["temperature_k"] <= 0):
                raise ValueError("Nonpositive absolute temperature")
        if mp:
            for name in ("liquid", "vapor"):
                phase = mp[name + "_id"]
                out[name + "_fraction"] = read("SV_VOF", phase)
                out[name + "_density_kg_m3"] = read("SV_DENSITY", phase)
                if np.any(out[name + "_density_kg_m3"][fluid] <= 0):
                    raise ValueError("Nonpositive phase density")
                if eulerian:
                    velocity(phase, "_" + name)
                    out[name + "_temperature_k"] = read("SV_T", phase)
                    if np.any(out[name + "_temperature_k"][fluid] <= 0):
                        raise ValueError("Nonpositive phase temperature")
            if eulerian:
                sat = read("SV_SAT_TEMPERATURE", optional=True)
                if sat is not None and np.all(sat[fluid] > 0):
                    out["saturation_temperature_k"] = sat
            for key, var, phase in [
                ("prior_vapor_fraction", "SV_VOF_M1", mp["vapor_id"]),
                ("mass_transfer_raw", "SV_MASS_TRANSFER", 1),
                ("mixture_density_kg_m3", "SV_DENSITY", 1),
            ]:
                v = read(var, phase, optional=True)
                if v is not None:
                    out[key] = v
    return fluid, out


_WALL_RATES = {
    "rpi_evaporation_w": "SV_EVAP_FLUX",
    "rpi_quenching_w": "SV_QUENCH_FLUX",
    "rpi_liquid_w": "SV_LIQUID_PHASE_FLUX",
    "rpi_vapor_w": "SV_VAPOR_PHASE_FLUX",
}


def _wall_window(group, start, end, count):
    """Sum a contiguous native zone. Read only overlapping slices of a split field."""
    last, values = 0, []
    for name in sorted(group, key=lambda k: _single(_safe(group, k).attrs, "minId")):
        ds = _safe(group, name)
        lo, hi = _single(ds.attrs, "minId") - 1, _single(ds.attrs, "maxId")
        if not last <= lo < hi <= count or ds.shape != (hi - lo,) or ds.dtype.kind != "f":
            raise ValueError("Invalid RPI face array")
        last = hi
        if hi <= start or end <= lo:
            continue
        if lo > start:
            return None
        while start < min(hi, end):
            stop = min(start + 65536, hi, end)
            a = ds[start-lo:stop-lo]
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite wall heat contribution")
            values.append(float(np.sum(a, dtype=np.float64)))
            start = stop
    return math.fsum(values) if start == end else None


def rpi_walls(case_path, data_path, info, native):
    """Use 3D face-integrated components only when their sum matches Fluent."""
    mp = info.get("phases")
    if not mp or not mp.get("rpi") or info["dimension"] != 3:
        return {}
    walls = {z["id"]: z["name"] for z in info["zones"] if z["kind"] == "wall"}
    result = {}
    with h5py.File(case_path, "r") as case, h5py.File(data_path, "r") as data:
        topo = _safe(case, "meshes/1/faces/zoneTopology")
        base = _safe(data, "results/1/phase-1")
        if "faces" not in base:
            return {}
        faces = _safe(base, "faces")
        count = info["faceCount"]
        ids, starts, ends = (_array(topo, k) for k in ("id", "minId", "maxId"))
        spans = sorted(zip(starts, ends, ids, strict=True))
        previous = 0
        for start, end, zone_id in spans:
            start, end = int(start) - 1, int(end)
            if not previous <= start < end <= count:
                raise ValueError("Overlapping or invalid face zones")
            previous = end
            if int(zone_id) not in walls:
                continue
            zone = walls[int(zone_id)]
            if zone in result:
                raise ValueError("Duplicate wall heat report")
            row = {}
            for key, code in _WALL_RATES.items():
                if code in faces:
                    row[key] = _wall_window(_safe(faces, code), start, end, count)
            if zone not in native or len(row) != 4 or None in row.values():
                result[zone] = {"rpi_status": "unavailable"}
                continue
            difference = math.fsum(row.values()) - native[zone]
            scale = max(abs(native[zone]), math.fsum(map(abs, row.values())))
            match = math.isfinite(difference) and abs(difference) <= 1e-8 + 5e-6 * scale
            result[zone] = {
                "rpi_status": "verified" if match else "mismatch",
                "rpi_sum_minus_report_w": difference,
                **(row if match else {}),
            }
    return result


def _limits(data):
    active = data[np.isfinite(data)]
    if not len(active) or np.isinf(data).any():
        raise ValueError("Nonfinite field")
    return {"min": float(np.min(active)), "max": float(np.max(active)), "cells": len(active)}


def phase_audit(info, fluid, values, measure):
    if measure.shape != fluid.shape or not np.isfinite(measure).all() or np.any(measure <= 0):
        raise ValueError("Invalid physical control volume")
    liquid = values["liquid_fraction"][fluid]
    vapor = values["vapor_fraction"][fluid]
    if not np.isfinite(liquid).all() or not np.isfinite(vapor).all() or not len(liquid):
        raise ValueError("Incomplete phase fractions")
    closure = float(np.max(np.abs(liquid + vapor - 1)))
    if closure > 1e-6 or min(liquid.min(), vapor.min()) < -1e-7 or max(liquid.max(), vapor.max()) > 1.0000001:
        raise ValueError("Invalid vapor/liquid fraction closure or bounds")
    vol = measure[fluid]
    mean = float(np.average(vapor, weights=vol))
    result = {
        "alpha_sum_error_max": closure,
        "vapor_fraction_weighted": mean,
        "weight": "volume" if info["dimension"] == 3 else "planar-area",
        "interface_cells": int(np.count_nonzero((vapor > 1e-6) & (vapor < 1 - 1e-6))),
    }
    if "prior_vapor_fraction" in values:
        result["alpha_jump_max"] = float(np.max(np.abs(vapor - values["prior_vapor_fraction"][fluid])))
    if info["dimension"] == 3:
        result["fluid_volume_m3"] = float(np.sum(vol))
        for name, alpha in (("liquid", liquid), ("vapor", vapor)):
            rho = values[name + "_density_kg_m3"][fluid]
            mass = float(np.sum(vol * alpha * rho))
            if mass < 0 or not math.isfinite(mass):
                raise ValueError("Invalid integrated phase mass")
            result[name + "_mass_kg"] = mass
        result["total_mass_kg"] = result["liquid_mass_kg"] + result["vapor_mass_kg"]
        if "mixture_density_kg_m3" in values:
            mixture = float(np.sum(values["mixture_density_kg_m3"][fluid] * vol))
            if not math.isfinite(mixture) or mixture <= 0:
                raise ValueError("Invalid integrated mixture mass")
            result["phase_mass_discrepancy_kg"] = mixture - result["total_mass_kg"]
            result["mixture_mass_kg"] = mixture
    return result


def audit(case_path, data_path, info, *, measure=None):
    fluid, values = fields(case_path, data_path, info)
    result = {"ranges": {k: _limits(v) for k, v in values.items()}, "fluid_cells": int(fluid.sum())}
    if info["phases"]:
        if measure is None:
            measure = measures(case_path, info)
        result["phases"] = phase_audit(info, fluid, values, measure)
    return result


def compare(source, readback, info):
    """Independent reopen must reproduce the stored primary fields, point by point."""
    return compare_pairs(source / "final", readback / "readback", info)


def compare_pairs(first, second, info):
    """Check ordered CFF fields after validating the mesh and zone identities."""
    _, left = fields(first.with_suffix(".cas.h5"), first.with_suffix(".dat.h5"), info)
    _, right = fields(second.with_suffix(".cas.h5"), second.with_suffix(".dat.h5"), info)
    if left.keys() != right.keys():
        raise ValueError("Reopened field inventory changed")
    errors = {}
    for k in left:
        # Keep the maximum signed-source difference as separate review
        # evidence. Every transported field remains a strict pointwise check.
        if k != "mass_transfer_raw" and not np.allclose(
            left[k], right[k], rtol=1e-10, atol=1e-10, equal_nan=True
        ):
            raise ValueError(f"Reopened field disagrees: {k}")
        errors[k] = float(np.nanmax(np.abs(left[k] - right[k])))
    return errors
