"""Finite CFF fields and geometry-backed two-phase inventory diagnostics."""

from __future__ import annotations

import math
from contextlib import closing
from itertools import zip_longest
from pathlib import Path

import h5py
import numpy as np

from .caseio import _safe, _single, blocks


def _array(group, key):
    dataset = _safe(group, key)
    if (
        not isinstance(dataset, h5py.Dataset)
        or dataset.ndim not in (1, 2)
        or dataset.dtype.kind not in "fiu"
    ):
        raise ValueError(f"Invalid CFF array {key}")
    if dataset.size > 500_000_000:
        raise ValueError("Array too large for this in-memory reduction")
    return dataset[()]


def _read_chunks(group, size, *, components=1, missing=False, dtype=float):
    if size <= 0 or components * size > 500_000_000:
        raise ValueError("Array too large for this in-memory reduction")
    shape = (size, components) if components > 1 else (size,)
    values = np.full(shape, np.nan if dtype is float else 0, dtype=dtype)
    seen = np.zeros(size, dtype=bool)
    for k in group:
        dataset = _safe(group, k)
        lo, hi = _single(dataset.attrs, "minId") - 1, _single(dataset.attrs, "maxId")
        if lo < 0 or hi > size or lo >= hi or seen[lo:hi].any():
            raise ValueError("Overlapping or invalid CFF index ranges")
        if (
            not isinstance(dataset, h5py.Dataset)
            or dataset.dtype.kind not in "fiu"
            or dataset.shape != values[lo:hi].shape
        ):
            raise ValueError("Nonfinite CFF values or mismatched dimensions")
        if dtype is int and dataset.dtype.kind not in "iu":
            raise ValueError("Invalid connectivity indices")
        start = lo
        for chunk in blocks(dataset):
            if not np.isfinite(chunk).all():
                raise ValueError("Nonfinite CFF values or mismatched dimensions")
            if dtype is int and (chunk.min() < 0 or chunk.max() > np.iinfo(np.int64).max):
                raise ValueError("Invalid connectivity indices")
            end = start + len(chunk)
            values[start:end] = chunk
            start = end
        seen[lo:hi] = True
    if not seen.any() or (not missing and not seen.all()):
        raise ValueError("Missing CFF index ranges")
    return values


def fluid_ranges(mesh, info):
    """Return sorted half-open intervals without allocating a byte per cell."""
    fluid = {z["id"] for z in info["zones"] if z["kind"] == "fluid"}
    cells = info["cellCount"]
    topo = _safe(mesh, "cells/zoneTopology")
    arrays = []
    for key in ("id", "minId", "maxId"):
        ds = _safe(topo, key)
        if (
            not isinstance(ds, h5py.Dataset)
            or ds.ndim != 1
            or ds.dtype.kind not in "iu"
            or not 0 < ds.size <= cells
        ):
            raise ValueError("Invalid cell zone ranges")
        arrays.append(_array(topo, key))
    zones = sorted((int(start) - 1, int(end), int(i)) for i, start, end in zip(*arrays, strict=True))
    if not fluid <= {i for _, _, i in zones}:
        raise ValueError("Missing fluid cell zone")
    last = 0
    ranges = []
    for lo, hi, i in zones:
        if last != lo or not lo < hi <= cells:
            raise ValueError("Invalid cell zone ranges")
        last = hi
        if i in fluid:
            ranges.append((lo, hi))
    if last != cells or not ranges:
        raise ValueError("Incomplete cell zone inventory")
    return ranges


def _zone_mask(mesh, info):
    ranges = fluid_ranges(mesh, info)
    mask = np.zeros(info["cellCount"], dtype=bool)
    for lo, hi in ranges:
        mask[lo:hi] = True
    return mask


def _face_rings(rings, nfaces, nnodes, dim):
    """Read one or many ragged CFF sections in native face-ID order.

    Never infer the sequence from HDF5 key order. Validate each part's
    lengths independently before any face-to-cell integration or section.
    """
    if not isinstance(rings, h5py.Group) or not 0 < len(rings) <= 65_536:
        raise ValueError("Invalid CFF face connectivity group")
    sections = []
    for key in rings:
        section = _safe(rings, key)
        if not isinstance(section, h5py.Group):
            raise ValueError("Invalid CFF face section")
        if len(rings) == 1 and key == "1" and not {"minId", "maxId"}.intersection(section.attrs):
            lo, hi = 0, nfaces  # A legacy single section has no offsets.
        elif {"minId", "maxId"}.issubset(section.attrs):
            lo = _single(section.attrs, "minId") - 1
            hi = _single(section.attrs, "maxId")
        else:
            raise ValueError("Missing CFF face section bounds")
        sizes = _safe(section, "nnodes")
        nodes = _safe(section, "nodes")
        if (
            not 0 <= lo < hi <= nfaces
            or not isinstance(sizes, h5py.Dataset)
            or not isinstance(nodes, h5py.Dataset)
            or sizes.shape != (hi - lo,)
            or nodes.ndim != 1
            or sizes.dtype.kind not in "iu"
            or nodes.dtype.kind not in "iu"
            or len(nodes) < dim * (hi - lo)
        ):
            raise ValueError("Invalid CFF face section layout")
        sections.append((lo, hi, sizes, nodes))
    sections.sort(key=lambda v: v[0])
    cursor = 0
    for lo, hi, _, _ in sections:
        if lo != cursor:
            raise ValueError("Gap or overlap in CFF face sections")
        cursor = hi
    if cursor != nfaces:
        raise ValueError("Incomplete CFF face sections")
    total = sum(len(v[3]) for v in sections)
    if total > 500_000_000:
        raise ValueError("Array too large for this in-memory reduction")
    counts = np.empty(nfaces, dtype=np.int64)
    for lo, hi, sizes, nodes in sections:
        ptr = lo
        for block in blocks(sizes):
            if block.min() < dim or block.max() > nnodes or (dim == 2 and block.max() != 2):
                raise ValueError("Invalid CFF face vertex counts")
            counts[ptr : ptr + len(block)] = block
            ptr += len(block)
        if counts[lo:hi].sum() != len(nodes):
            raise ValueError("Inconsistent CFF face section length")
    indices = np.empty(total, dtype=np.int64)
    cursor = 0
    for _, _, _, nodes in sections:
        for block in blocks(nodes):
            if block.min() < 1 or block.max() > nnodes:
                raise ValueError("Invalid CFF face vertex index")
            indices[cursor : cursor + len(block)] = block
            cursor += len(block)
    indices -= 1
    return counts, indices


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
        sizes, nodes = _face_rings(_safe(mesh, "faces/nodes"), nfaces, nnodes, dim)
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
        np.abs(
            np.bincount(c0, cross, minlength=n) - np.bincount(c1[interior], cross[interior], minlength=n)
        )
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


def _fluid_mask(case_path, info):
    with h5py.File(case_path, "r") as case:
        return _zone_mask(_safe(case, "meshes/1"), info)


def _field_items(data_path, info, fluid, *, align_optional=False):
    """Yield one quantity at a time. Only the speed accumulator spans velocity components."""
    count = info["cellCount"]
    with h5py.File(data_path, "r") as data:
        base = _safe(data, "results/1")

        def read(name, phase=1, *, optional=False, all_cells=False):
            cells = _safe(base, f"phase-{phase}/cells")
            if optional and name not in cells:
                return None
            v = _read_chunks(_safe(cells, name), count, missing=not all_cells)
            if not np.all(np.isfinite(v), where=fluid):
                raise ValueError(f"Missing {name} in fluid cells")
            if not all_cells:
                v[~fluid] = np.nan
            return v

        def velocity(phase, suffix):
            speed2 = np.zeros(count, dtype=float)
            for name, var in zip("xyz"[: info["dimension"]], ("SV_U", "SV_V", "SV_W"), strict=False):
                component = read(var, phase)
                speed2 += np.square(component)
                yield f"v{name}{suffix}_m_s", component
                del component
            np.sqrt(speed2, out=speed2)
            if not np.all(np.isfinite(speed2), where=fluid):
                raise ValueError("Nonfinite velocity magnitude")
            yield f"speed{suffix}_m_s", speed2

        mp = info["phases"]
        eulerian = mp and mp["mechanism"] == "eulerian-boiling"
        yield "pressure_pa", read("SV_P")
        if not eulerian:
            yield from velocity(1, "")
            if info["energy"]:
                temp = read("SV_T", all_cells=True)
                if np.any(temp <= 0):
                    raise ValueError("Nonpositive absolute temperature")
                yield "temperature_k", temp
                del temp
        if not mp:
            return
        for name in ("liquid", "vapor"):
            phase = mp[name + "_id"]
            yield name + "_fraction", read("SV_VOF", phase)
            density = read("SV_DENSITY", phase)
            if np.any(density <= 0, where=fluid):
                raise ValueError("Nonpositive phase density")
            yield name + "_density_kg_m3", density
            del density
            if eulerian:
                yield from velocity(phase, "_" + name)
                temp = read("SV_T", phase)
                if np.any(temp <= 0, where=fluid):
                    raise ValueError("Nonpositive phase temperature")
                yield name + "_temperature_k", temp
                del temp
        if eulerian:
            sat = read("SV_SAT_TEMPERATURE", optional=True)
            if sat is not None and np.all(sat > 0, where=fluid):
                yield "saturation_temperature_k", sat
            elif align_optional:
                yield "saturation_temperature_k", None
            del sat
        for key, var, phase in [
            ("prior_vapor_fraction", "SV_VOF_M1", mp["vapor_id"]),
            ("mass_transfer_raw", "SV_MASS_TRANSFER", 1),
            ("mixture_density_kg_m3", "SV_DENSITY", 1),
        ]:
            v = read(var, phase, optional=True)
            if v is not None or align_optional:
                yield key, v
            del v


def fields(case_path: Path, data_path: Path, info: dict):
    """Materialize fields only for callers that need multiple quantities at once."""
    fluid = _fluid_mask(case_path, info)
    return fluid, dict(_field_items(data_path, info, fluid))


def paired_fields(first, second, info, *, allow_missing_optional=False):
    """For identity-checked file pairs, bound memory independently of the total field count."""
    fluid = _fluid_mask(first[0], info)
    if not np.array_equal(fluid, _fluid_mask(second[0], info)):
        raise ValueError("Reopened fluid cell coverage changed")

    def pairs():
        with (
            closing(_field_items(first[1], info, fluid, align_optional=True)) as left,
            closing(_field_items(second[1], info, fluid, align_optional=True)) as right,
        ):
            for a, b in zip_longest(left, right):
                if a is None or b is None or a[0] != b[0]:
                    raise ValueError("Reopened field inventory changed")
                if a[1] is None and b[1] is None:
                    continue
                if not allow_missing_optional and (a[1] is None or b[1] is None):
                    raise ValueError("Reopened field inventory changed")
                yield a[0], a[1], b[1]
                del a, b

    return fluid, pairs()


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
            a = ds[start - lo : stop - lo]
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
    count = int(np.count_nonzero(np.isfinite(data)))
    if not count or np.isinf(data).any():
        raise ValueError("Nonfinite field")
    return {"min": float(np.nanmin(data)), "max": float(np.nanmax(data)), "cells": count}


def phase_audit(info, fluid, values, measure):
    if measure.shape != fluid.shape or not np.isfinite(measure).all() or np.any(measure <= 0):
        raise ValueError("Invalid physical control volume")
    liquid = values["liquid_fraction"][fluid]
    vapor = values["vapor_fraction"][fluid]
    if not np.isfinite(liquid).all() or not np.isfinite(vapor).all() or not len(liquid):
        raise ValueError("Incomplete phase fractions")
    closure = float(np.max(np.abs(liquid + vapor - 1)))
    if (
        closure > 1e-6
        or min(liquid.min(), vapor.min()) < -1e-7
        or max(liquid.max(), vapor.max()) > 1.0000001
    ):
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
    fluid = _fluid_mask(case_path, info)
    ranges, values = {}, {}
    inventory = {
        "liquid_fraction",
        "vapor_fraction",
        "liquid_density_kg_m3",
        "vapor_density_kg_m3",
        "prior_vapor_fraction",
        "mixture_density_kg_m3",
    }
    for key, v in _field_items(data_path, info, fluid):
        ranges[key] = _limits(v)
        if key in inventory:
            values[key] = v
        del v
    result = {"ranges": ranges, "fluid_cells": int(fluid.sum())}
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

    def paths(prefix):
        return prefix.with_suffix(".cas.h5"), prefix.with_suffix(".dat.h5")

    _, pairs = paired_fields(paths(first), paths(second), info)
    errors = {}
    with closing(pairs):
        for k, left, right in pairs:
            maximum = 0.0
            # Preserve the original pointwise tests and independent source review.
            for start in range(0, len(left), 65536):
                x, y = left[start : start + 65536], right[start : start + 65536]
                if k != "mass_transfer_raw" and not np.allclose(
                    x, y, rtol=1e-10, atol=1e-10, equal_nan=True
                ):
                    raise ValueError(f"Reopened field disagrees: {k}")
                maximum = max(maximum, float(np.nanmax(np.abs(x - y), initial=0.0)))
                del x, y
            errors[k] = maximum
            del left, right
    return errors
