"""Read-only V221 VOF/Lee diagnostics in the original CFF cell and face order.

Positive SV_FLUX leaves a boundary cell. Positive Lee rate evaporates liquid.
Neither the post-processed rate nor the reconstructed face product ever replaces
a raw value in conservation checks or changes the solver's acceptance criteria.
"""

from __future__ import annotations

import math

import h5py
import numpy as np

from . import caseio, fields
from .caseio import _safe, _single

ATOL = 1e-9
RTOL = 2e-7
_IN = {"velocity-inlet", "pressure-inlet", "mass-flow-inlet", "inlet-vent"}
_OUT = {"pressure-outlet", "mass-flow-outlet", "outflow", "outlet-vent"}


def supported(info):
    return (
        info.get("format") == "cff"
        and info["dimension"] == 3
        and info["mode"] == "transient"
        and info["energy"]
        and (info.get("phases") or {}).get("mechanism") == "vof-lee"
        and info["release"] == "V221"
        and info["build"] == 10213
    )


def differences(stored, observed, ids):
    if stored.shape != observed.shape or ids.shape != stored.shape or not len(ids):
        raise ValueError("Mismatched Lee cell inventory")
    delta = np.abs(observed - stored)
    ratio = delta / (ATOL + RTOL * np.abs(stored))
    if not np.isfinite(ratio).all():
        raise ValueError("Nonfinite mass transfer discrepancy")
    index = int(np.argmax(ratio))
    return {
        "tested_cells": len(ids),
        "exceed_count": int(np.count_nonzero(ratio > 1)),
        "max_abs_kg_m3_s": float(delta.max()),
        "max_ratio": float(ratio[index]),
        "worst_cell_id": int(ids[index]) if delta[index] else None,
        "stored_at_worst_kg_m3_s": float(stored[index]) if delta[index] else None,
        "compared_at_worst_kg_m3_s": float(observed[index]) if delta[index] else None,
    }


def rates(settings, values, fluid, volumes):
    """Use only this interaction's constant saturation and two frequencies."""
    ts = settings["saturation_temperature_k"]
    evap = settings["lee_evaporation_per_s"]
    cond = settings["lee_condensation_per_s"]
    if None in (ts, evap, cond):
        return {"status": "nonconstant_or_unavailable_parameters"}, None
    if not all(map(math.isfinite, (ts, evap, cond))) or ts <= 0 or min(evap, cond) < 0:
        raise ValueError("Invalid constant Lee coefficients or absolute saturation temperature")
    if any(
        np.any((values[key][fluid] < 0) | (values[key][fluid] > 1))
        for key in ("liquid_fraction", "vapor_fraction")
    ):
        # Do not silently clip a tiny overshoot accepted by the inventory check.
        return {"status": "phase_fraction_out_of_bounds"}, None
    t = values["temperature_k"][fluid]
    excess = t - ts
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            donor = np.where(
                excess > 0,
                evap * values["liquid_fraction"][fluid] * values["liquid_density_kg_m3"][fluid],
                cond * values["vapor_fraction"][fluid] * values["vapor_density_kg_m3"][fluid],
            )
            computed = donor * excess / ts
        except FloatingPointError as exc:
            raise ValueError("Lee rate exceeds the supported numerical range") from exc
    v = volumes[fluid]

    def integrated(source):
        flux = v * source
        if not np.all(np.isfinite(flux)):
            raise ValueError("Nonfinite integrated Lee rate")
        return {
            "evaporation_kg_s": float(np.sum(np.maximum(flux, 0))),
            "condensation_kg_s": float(np.sum(np.maximum(-flux, 0))),
            "net_evaporation_kg_s": float(np.sum(flux)),
        }

    summary = {"formula": integrated(computed)}
    if "mass_transfer_raw" not in values:
        return {"status": "missing_native_source", **summary}, computed
    raw = values["mass_transfer_raw"][fluid]
    delta = differences(raw, computed, np.flatnonzero(fluid) + 1)
    return {
        **summary,
        "native": integrated(raw),
        "delta": delta,
        "status": "review" if delta["exceed_count"] else "within_tolerance",
    }, computed


def _ports(case, info, mesh):
    """Validate face topology against the original Case by numeric zone ID."""
    names = set(caseio.open_ports(info))
    wanted = {z["id"]: z for z in info["zones"] if z["name"] in names}
    with h5py.File(case, "r") as f:
        topo = _safe(f, "meshes/1/faces/zoneTopology")
        ids, starts, ends = (fields._array(topo, k) for k in ("id", "minId", "maxId"))
    if any(a.dtype.kind not in "iu" or a.ndim != 1 for a in (ids, starts, ends)):
        raise ValueError("Invalid integer face-zone arrays")
    spans = sorted(zip(starts, ends, ids, strict=True))
    if len(np.unique(ids)) != len(ids) or not set(wanted) <= set(map(int, ids)):
        raise ValueError("Ambiguous or missing face zones")
    previous = 0
    offsets = np.r_[0, np.cumsum(mesh["face_sizes"])]
    ports = {}
    for start, end, zone in spans:
        lo, hi = int(start) - 1, int(end)
        if not previous == lo < hi <= info["faceCount"]:
            raise ValueError("Overlapping or incomplete face zones")
        previous = hi
        if int(zone) not in wanted:
            continue
        item = wanted[int(zone)]
        c0 = mesh["c0"][lo:hi]
        if np.any(mesh["c1"][lo:hi] != -1) or not mesh["fluid"][c0].all():
            raise ValueError("Expected exterior fluid faces for an open boundary")
        # Magnitude of the polygon area vector, invariant under translation.
        runs = offsets[lo : hi + 1] - offsets[lo]
        xyz = mesh["xyz"][mesh["face_nodes"][offsets[lo] : offsets[hi]]]
        xyz = xyz - np.repeat(xyz[runs[:-1]], np.diff(runs), axis=0)
        nxt = np.roll(xyz, -1, axis=0)
        nxt[runs[1:] - 1] = 0
        area = 0.5 * np.linalg.norm(np.add.reduceat(np.cross(xyz, nxt), runs[:-1], axis=0), axis=1)
        if not np.isfinite(area).all() or (area <= 0).any():
            raise ValueError("Degenerate open boundary face")
        ports[item["name"]] = {
            "zone_id": int(zone),
            "kind": item["kind"],
            "lo": lo,
            "hi": hi,
            "area": area,
            "cell_id": c0 + 1,
        }
    if previous != info["faceCount"]:
        raise ValueError("Missing face zones")
    return ports


def inventory(case, info):
    from ..post.cell_geometry import integrate_cells

    if not supported(info):
        raise ValueError("Expected V221 Build 10213 transient 3D CFF VOF/Lee Case with energy")
    mesh = fields.geometry(case, info)
    volumes = integrate_cells(mesh)["volumes_m3"]
    return {"volumes": volumes, "fluid": mesh["fluid"], "ports": _ports(case, info, mesh)}


def _slices(group, ports, count):
    """Optional native arrays may be absent on one zone. Never fill missing faces with zeros."""
    if not isinstance(group, h5py.Group):
        raise ValueError("Expected a local face field group")  # noqa: TRY004 - invalid CFF content
    spans = []
    for key in group:
        ds = _safe(group, key)
        if not isinstance(ds, h5py.Dataset):
            raise ValueError("Expected a scalar face dataset")  # noqa: TRY004 - invalid CFF content
        lo, hi = _single(ds.attrs, "minId") - 1, _single(ds.attrs, "maxId")
        if not 0 <= lo < hi <= count or ds.shape != (hi - lo,) or ds.dtype.kind != "f":
            raise ValueError("Invalid CFF boundary field")
        spans.append((lo, hi, key))
    previous = 0
    values = {name: np.full(p["hi"] - p["lo"], np.nan) for name, p in ports.items()}
    for lo, hi, key in sorted(spans):
        if lo < previous:
            raise ValueError("Overlapping CFF boundary field spans")
        previous = hi
        for name, p in ports.items():
            a, b = max(lo, p["lo"]), min(hi, p["hi"])
            if a < b:
                data = group[key][a - lo : b - lo]
                if not np.isfinite(data).all():
                    raise ValueError("Nonfinite native boundary field")
                values[name][a - p["lo"] : b - p["lo"]] = data
    return {name: a for name, a in values.items() if np.isfinite(a).all()}


def _face_values(data, info, ports):
    mp = info["phases"]
    variables = {"flux": (1, "SV_FLUX"), "volume": (1, "SV_VFLUX"), "density": (1, "SV_DENSITY")}
    for name in ("liquid", "vapor"):
        phase = mp[name + "_id"]
        variables[name + "_flux"] = (phase, "SV_FLUX")
        variables[name + "_alpha"] = (phase, "SV_VOF")
    result = {k: {} for k in ports}
    with h5py.File(data, "r") as f:
        for label, (phase, field) in variables.items():
            base = _safe(f, f"results/1/phase-{phase}")
            if "faces" not in base:
                continue
            faces = _safe(base, "faces")
            if field in faces:
                for name, values in _slices(_safe(faces, field), ports, info["faceCount"]).items():
                    if label == "density" and np.any(values <= 0):
                        raise ValueError("Nonpositive boundary density")
                    if label.endswith("_alpha") and (values.min() < -1e-7 or values.max() > 1.0000001):
                        raise ValueError("Invalid boundary phase fractions")
                    result[name][label] = values
    return result


def boundary(port, values, native=None):
    """Do not classify a mixed-flow outlet from its signed net value."""
    area = port["area"]
    total = float(area.sum())
    kind = port["kind"]
    row = {"zone_id": port["zone_id"], "kind": kind, "faces": len(area), "area_m2": total}
    if "flux" not in values:
        return {**row, "status": "missing_native_flux"}
    mass = values["flux"]
    incoming = mass < 0
    outgoing = mass > 0
    row.update(
        status="measured",
        inward_faces=int(incoming.sum()),
        outward_faces=int(outgoing.sum()),
        inward_area_fraction=float(area[incoming].sum() / total),
        outward_area_fraction=float(area[outgoing].sum() / total),
        inward_kg_s=float(-mass[incoming].sum()),
        outward_kg_s=float(mass[outgoing].sum()),
        net_outward_kg_s=float(mass.sum()),
    )
    if kind in _OUT | _IN:
        reverse = incoming if kind in _OUT else outgoing
        row.update(
            reverse_faces=int(reverse.sum()),
            reverse_kg_s=float(np.abs(mass[reverse]).sum()),
            reverse_area_fraction=float(area[reverse].sum() / total),
        )
    if "liquid_flux" in values and "vapor_flux" in values:
        row["phase_sum_max_abs_kg_s"] = float(
            np.max(np.abs(values["liquid_flux"] + values["vapor_flux"] - mass))
        )
    if native is not None:
        match = {}
        for field, report in (
            ("flux", "mass_kg_s"),
            ("liquid_flux", "liquid_kg_s"),
            ("vapor_flux", "vapor_kg_s"),
        ):
            if field not in values or report not in native:
                match[report] = None
                continue
            printed = native[report]
            observed = -float(values[field].sum())
            match[report] = math.isclose(observed, printed, abs_tol=1e-12, rel_tol=2e-7)
        row["matches_native_report"] = match
        if not all(match.values()):
            row["status"] = "report_check_required"
    return row


def sample(case, data, info, mesh, *, native=None):
    fluid, values = fields.fields(case, data, info)
    if not np.array_equal(fluid, mesh["fluid"]):
        raise ValueError("Fluid cell inventory changed")
    phases = fields.phase_audit(info, fluid, values, mesh["volumes"])
    source, computed = rates(info["phases"], values, fluid, mesh["volumes"])
    faces = _face_values(data, info, mesh["ports"])
    ports = {}
    for name, port in mesh["ports"].items():
        report = (
            None
            if native is None
            else {
                k: v[name]
                for k, v in native.items()
                if k in ("mass_kg_s", "liquid_kg_s", "vapor_kg_s") and name in v
            }
        )
        ports[name] = boundary(port, faces[name], report)
    inward = [port.get("inward_kg_s") for port in ports.values() if port["kind"] in _IN]
    reference = math.fsum(inward) if inward and None not in inward else None
    for port in ports.values():
        if port["kind"] in _OUT:
            port["reverse_to_inlet"] = (
                port["reverse_kg_s"] / reference if reference and "reverse_kg_s" in port else None
            )
    checks = {"lee": source, "ports": ports}
    reduced = {
        "ranges": {k: fields._limits(v) for k, v in values.items()},
        "fluid_cells": int(fluid.sum()),
        "phases": phases,
    }
    # Extra transported turbulence fields, when available, must agree too.
    # Keep this stronger comparison separate from the legacy replay inventory.
    with h5py.File(data, "r") as f:
        cells = _safe(f, "results/1/phase-1/cells")
        for field in ("SV_K", "SV_O", "SV_D", "SV_NUT"):
            if field in cells:
                v = fields._read_chunks(_safe(cells, field), len(fluid), missing=True)
                if not np.isfinite(v[fluid]).all():
                    raise ValueError(f"Incomplete turbulence field {field}")
                v[~fluid] = np.nan
                values[field] = v
    return {"audit": checks, "fields": reduced, "values": values, "computed": computed, "faces": faces}


def _pure(face):
    if not {"volume", "density", "liquid_flux", "vapor_flux", "liquid_alpha", "vapor_alpha"} <= face.keys():
        return False
    liquid, vapor = face["liquid_alpha"], face["vapor_alpha"]
    if not np.all(((liquid == 1) & (vapor == 0)) | ((liquid == 0) & (vapor == 1))):
        return False
    return np.array_equal(face["liquid_flux"], liquid * face["flux"]) and np.array_equal(
        face["vapor_flux"], vapor * face["flux"]
    )


def compare_faces(before, after):
    if "flux" not in before or "flux" not in after:
        return {"status": "missing_native_flux"}
    change = np.abs(after["flux"] - before["flux"])
    same_flux = np.array_equal(after["flux"], before["flux"])
    unchanged = before.keys() == after.keys() and all(np.array_equal(before[k], after[k]) for k in before)
    factors = (
        _pure(before)
        and _pure(after)
        and all(
            np.array_equal(before[k], after[k])
            for k in ("density", "volume", "liquid_alpha", "vapor_alpha")
        )
    )
    result = {
        "changed_faces": int(np.count_nonzero(change)),
        "max_abs_kg_s": float(change.max()),
        "mixture_flux_unchanged": same_flux,
        "exact_pure_phase_factors": factors,
    }
    if factors:
        product = before["volume"] * before["density"]
        result["matches_product_faces"] = int((product == after["flux"]).sum())
        if np.array_equal(product, after["flux"]) and not unchanged:
            return {**result, "status": "exact_face_product"}
    return {**result, "status": "unchanged" if unchanged else "unexplained_change"}


def compare(left, right, mesh):
    """Check tested cell fields bit-for-value, separately from derived source differences."""
    a, b = left["values"], right["values"]
    if a.keys() != b.keys() or left["faces"].keys() != right["faces"].keys():
        raise ValueError("Readback field or port inventory differs")
    changed = [k for k in a if k != "mass_transfer_raw" and not np.array_equal(a[k], b[k], equal_nan=True)]
    result = {
        "checked_cell_fields": sorted(a.keys() - {"mass_transfer_raw"}),
        "changed_cell_fields": sorted(changed),
        "ports": {k: compare_faces(v, right["faces"][k]) for k, v in left["faces"].items()},
    }
    computed = right["computed"]
    if "mass_transfer_raw" in a:
        fluid = mesh["fluid"]
        source = b["mass_transfer_raw"][fluid]
        result["raw_delta"] = differences(a["mass_transfer_raw"][fluid], source, np.flatnonzero(fluid) + 1)
        if computed is None:
            return result
        exact = bool(
            np.all(np.abs(source - computed) <= 64 * np.finfo(float).eps * np.maximum(1, np.abs(computed)))
        )
        result["readback_matches_lee_roundoff"] = exact
        result["consistent_with_lee_rebuild"] = not changed and exact
    return result
