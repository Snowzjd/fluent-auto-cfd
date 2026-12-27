"""Read-only, reproducible time-step comparisons of verified existing-Case runs.

Use the committed physical steps, including subdivided and shortened steps.
Neither a planned duration nor a nominal time step establishes comparability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import groupby, zip_longest
from pathlib import Path

import numpy as np

from . import fields
from .analysis import boiling_balance, net_quality, pressure_drop
from .replay import replay
from .storage import bound, canonical, identity

SCHEMA = "fluent-case-stepcheck/v1"
_SIDES = ("first", "second")
_CELL_BLOCK = 131_072


@dataclass
class _Run:
    root: Path
    info: dict
    source: dict
    steps: dict | None
    balance: dict | None
    initial: str
    final: str

    def pair(self, stage):
        part = self.initial if stage == "initial" else self.final
        return tuple(bound(self.root, f"{part}/{stage}.{ext}.h5") for ext in ("cas", "dat"))


def _clock(value):
    return {key: value[key] for key in ("time_s", "step", "iteration")}


def _steps(checked, records):
    dt = [r["dt"] for r in records]
    if not dt or not all(math.isfinite(v) and v > 0 for v in dt):
        raise ValueError("Missing or nonpositive physical time step")
    # Collapse consecutive identical dt only. A nominal step can cover many
    # physical steps, and a retry must never count twice.
    series = [{"dt_s": v, "count": sum(1 for _ in g)} for v, g in groupby(dt)]
    parts = checked["parts"]
    first, last = parts[0]["initial"], parts[-1]["final"]
    if len(dt) != last["step"] - first["step"] or len(dt) != checked["receipt"]["physical_steps"]:
        raise ValueError("Physical step count differs from the saved Data clock")
    seconds = math.fsum(dt)
    return {
        "nominal_dt_s": checked["bundle"]["plan"]["dt"],
        "actual": series,
        "count": len(dt),
        "min_dt_s": min(dt),
        "max_dt_s": max(dt),
        "mean_dt_s": seconds / len(dt),
        "sum_dt_s": seconds,
        "advanced_s": last["time_s"] - first["time_s"],
        "target_time_s": checked["receipt"]["target_time_s"],
        "restarts_s": [p["final"]["time_s"] for p in parts[:-1]],
    }


def _balance(parts, records, info):
    last = records[-1]
    start = (parts[0]["initial_fields"] or {}).get("phases")
    end = parts[-1]["fields"].get("phases")
    storage = boiling_balance(start, end, records) if start and end else None
    # Opposing local defects can cancel over the entire window. Retain the
    # worst native checkpoint interval that the replay guard evaluated.
    worst = None
    if storage:
        before = start
        for part in parts:
            after = part["fields"]["phases"]
            local = storage if len(parts) == 1 else boiling_balance(before, after, part["records"])
            before = after
            ratio = local["normalized_difference"]
            if ratio is not None and (worst is None or ratio > worst["normalized_difference"]):
                worst = {"start_s": part["initial"]["time_s"], "end_s": part["final"]["time_s"], **local}
    rates = ("mass_kg_s", "liquid_kg_s", "vapor_kg_s", "heat_w")
    return {
        "initial_inventory": start,
        "final_inventory": end,
        "storage": storage,
        "worst_storage_window": worst,
        "final_rates": {key: last[key] for key in rates if key in last},
        "final_ports": {k: v for k, v in last.items() if k == "pressure_pa" or k.endswith("temperature_k")},
        "final_rpi_walls": parts[-1]["fields"].get("rpi_walls"),
        "final_pressure_drop_pa": pressure_drop(last, info),
        "final_outlet_mass_quality": net_quality(last, info),
        "end_step_net_inflow_kg": math.fsum(r["mass_kg_s"]["Net"] * r["dt"] for r in records),
        "peak_abs_net_mass_rate_kg_s": max(abs(r["mass_kg_s"]["Net"]) for r in records),
        "peak_residual_ratio": max(r["residual_max_ratio"] for r in records),
        "max_inner_iterations": max(r["inner_iterations"] for r in records),
    }


def _extract(checked):
    """Keep only compact evidence from the first replay while loading the second."""
    bundle, receipt, manifest = (checked[k] for k in ("bundle", "receipt", "manifest"))
    source, plan, request = (bundle[k] for k in ("source", "plan", "request"))
    parts = checked["parts"]
    info = source["case"]
    files = source["files"]
    saved = [a["name"] for a in manifest["attempts"] if a["verdict"] == "saved"]
    first, last = parts[0], parts[-1]
    controls = []
    for part in parts:
        values = part["controls"]
        effective = {
            "inner": values["inner"],
            "pressure": values["pressure"] if values["pressure"] is not None else info["pressure_relaxation"],
            "momentum": values["momentum"] if values["momentum"] is not None else info["momentum_relaxation"],
            "version": part["solver"]["version"],
            "build": part["solver"]["build"],
        }
        if not controls or controls[-1]["settings"] != effective:
            controls.append({"from_s": part["initial"]["time_s"], "settings": effective})
    data = next((v for k, v in files.items() if k.startswith("source.dat")), None)
    readback = manifest.get("readback") or {}
    meta = {
        "manifest_sha256": receipt["manifest_sha256"],
        "status": receipt["status"],
        "review": receipt.get("review"),
        "readback_review": readback.get("review"),
        "mass_transfer_reopen_error": readback.get("maximum_absolute_error", {}).get("mass_transfer_raw"),
        "mass_transfer_reopen_tolerance": readback.get("source_tolerance"),
        "reopened": receipt["reopened"],
        "mode": plan["mode"],
        "dimension": info["dimension"],
        "cell_count": info["cellCount"],
        "phase_model": (info["phases"] or {}).get("mechanism"),
        "storage_limit": request.get("storage_limit") if info["phases"] else None,
        "source_case_sha256": next(v for k, v in files.items() if k.startswith("source.cas")),
        "source_data_sha256": data,
        "udf_inventory_sha256": identity(bundle["udf"]),
        "initialization": plan["initialize"] if data is None else "restart",
        "initial": _clock(first["initial"]),
        "final": _clock(last["final"]),
        "scheme": first.get("native_scheme_change", {}).get("after", info["scheme"]),
        "solver_sha256": manifest["solver_sha256"],
        "experimental": receipt["experimental"],
        "cores": plan["cores"],
        "controls": controls,
        "residual_limits": {k: request[k] for k in ("residual_limit", "energy_limit")},
        "residual_target_all_steps": receipt["residual_target_all_steps"],
        "discarded_attempts": len(manifest["attempts"]) - len(saved),
        "solver_warnings": sorted({w for p in parts for w in p["solver"]["warnings"]}),
        **{k: manifest[k] for k in ("geometry_sha256", "physics_sha256", "boundary_sha256")},
    }
    steps = balance = None
    if plan["mode"] == "transient":
        records = [r for p in parts for r in p["records"]]
        steps = _steps(checked, records)
        balance = _balance(parts, records, info)
    return _Run(checked["root"], info, meta, steps, balance, saved[0], manifest["checkpoint"])


def _open(path, expected, side):
    try:
        return _extract(replay(Path(path), expected=expected))
    except (ValueError, OSError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError) as exc:
        raise ValueError(f"Could not replay {side} Case archive: {exc}") from exc


def _tolerance(a, b):
    # A large restart time must not make different end times compare equal.
    # Bound roundoff both by the elapsed window and the shortest physical step.
    shortest = min(a.steps["min_dt_s"], b.steps["min_dt_s"])
    elapsed = max(a.steps["sum_dt_s"], b.steps["sum_dt_s"])
    ulp = max(math.ulp(run.source["final"]["time_s"]) for run in (a, b))
    return min(1e-5 * shortest, max(32 * ulp, elapsed * 1e-10))


def _aligned(a, b, tolerance):
    return len(a) == len(b) and all(abs(x - y) <= tolerance for x, y in zip(a, b, strict=True))


def _compatibility(a, b):
    left, right = a.source, b.source
    reasons, confounders = [], []
    transient = a.steps is not None and b.steps is not None
    if not transient:
        reasons.append("transient_required")
    if not (left["reopened"] and right["reopened"]):
        reasons.append("independent_reopen_required")
    for key in (
        "geometry_sha256",
        "boundary_sha256",
        "physics_sha256",
        "udf_inventory_sha256",
        "source_case_sha256",
        "source_data_sha256",
        "initialization",
        "initial",
    ):
        if left[key] != right[key]:
            reasons.append(key)
    for key in ("dimension", "cellCount", "zones", "phases", "energy"):
        if a.info[key] != b.info[key]:
            reasons.append(key)
    for key in ("scheme", "cores", "solver_sha256", "residual_limits"):
        if left[key] != right[key]:
            confounders.append(key)
    tolerance = None
    if transient:
        tolerance = _tolerance(a, b)
        if any(
            run.steps["advanced_s"] <= 0 or abs(run.steps["advanced_s"] - run.steps["sum_dt_s"]) > tolerance
            for run in (a, b)
        ):
            reasons.append("unresolved_data_clock")
        if abs(left["final"]["time_s"] - right["final"]["time_s"]) > tolerance:
            reasons.append("physical_end_time")
        if abs(a.steps["sum_dt_s"] - b.steps["sum_dt_s"]) > tolerance:
            reasons.append("elapsed_duration")
        if not _aligned(a.steps["restarts_s"], b.steps["restarts_s"], tolerance):
            confounders.append("restart_schedule")
        lc, rc = left["controls"], right["controls"]
        if not _aligned([x["from_s"] for x in lc], [x["from_s"] for x in rc], tolerance) or any(
            x["settings"] != y["settings"] for x, y in zip(lc, rc, strict=True)
        ):
            confounders.append("solver_controls")
    return {
        "reasons": reasons,
        "confounders": confounders,
        "clock_tolerance_s": tolerance,
        "initial_fields": "unchecked",
    }


def _intervals(steps):
    origin = 0.0
    for group in steps["actual"]:
        dt = group["dt_s"]
        for n in range(1, group["count"] + 1):
            yield dt, origin + n * dt
        origin += group["count"] * dt


def _timing(a, b, checks):
    timelines = {"first": a.steps, "second": b.steps}
    if a.steps is None or b.steps is None:
        return timelines
    different = next(
        (
            i
            for i, (x, y) in enumerate(zip_longest(_intervals(a.steps), _intervals(b.steps)), 1)
            if x is None or y is None or not math.isclose(x[0], y[0], rel_tol=1e-12)
        ),
        None,
    )
    timelines.update(same_sequence=different is None, first_different_interval=different)
    if checks["reasons"]:
        return timelines
    # A smaller mean dt alone does not establish refinement. Count common
    # physical boundaries in one ordered pass without interpolating fields.
    left, right = _intervals(a.steps), _intervals(b.steps)
    x, y = next(left), next(right)
    common = 0
    while x and y:
        if abs(x[1] - y[1]) <= checks["clock_tolerance_s"]:
            common += 1
            x, y = next(left, None), next(right, None)
        elif x[1] < y[1]:
            x = next(left, None)
        else:
            y = next(right, None)
    na, nb = a.steps["count"], b.steps["count"]
    relation = "non_nested"
    if different is None:
        relation = "same"
    elif common == na < nb:
        relation = "second_refines_first"
    elif common == nb < na:
        relation = "first_refines_second"
    timelines.update(common_step_ends=common, relation=relation)
    return timelines


def _pairs(a, b, stage):
    """Keep only one pair of corresponding fields in memory."""
    return fields.paired_fields(a.pair(stage), b.pair(stage), a.info, allow_missing_optional=True)


def _initial_check(a, b, checks):
    if checks["reasons"]:
        return
    if a.source["source_data_sha256"] is not None and a.info["format"] == "cff":
        # Each replay already checked the initial transported fields against
        # the same, byte-identical input Data after verifying its identity.
        checks["initial_fields"] = "verified_against_shared_data"
        return
    _, pairs = _pairs(a, b, "initial")
    mismatch = [
        name
        for name, left, right in pairs
        if name != "mass_transfer_raw"
        and (
            left is None
            or right is None
            or not np.allclose(left, right, rtol=1e-10, atol=1e-10, equal_nan=True)
        )
    ]
    if mismatch:
        checks["reasons"].append("initial_fields")
        checks["initial_mismatches"] = mismatch
    checks["initial_fields"] = "mismatch" if mismatch else "pointwise_checked"


def _partial(left, right, weight, start, indices):
    """Partial moments use global normalized weights. Scale before squaring."""
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite result within the compared cell set")

    def mean(x):
        return float(np.sum(x * weight, dtype=np.float64))

    def rms(x, peak):
        return peak * math.sqrt(mean(np.square(x / peak))) if peak else 0.0

    def stats(x):
        lo, hi = float(x.min()), float(x.max())
        return {"min": lo, "max": hi, "mean": mean(x), "rms": rms(x, max(abs(lo), abs(hi)))}

    first, second = stats(left), stats(right)
    diff = right - left
    signed = mean(diff)
    np.abs(diff, out=diff)
    peak = int(np.argmax(diff))
    maximum = float(diff[peak])
    return {
        "first": first,
        "second": second,
        "mean_delta": signed,
        "mean_absolute_difference": mean(diff),
        "rms_difference": rms(diff, maximum),
        "max_absolute_difference": maximum,
        "peak_cell_id": int(indices[peak] if indices is not None else start + peak) + 1 if maximum else None,
    }


def _norms(left, right, weight, indices):
    """Bound temporary arrays even for very large solid/fluid selections."""
    partials = []
    for start in range(0, len(weight), _CELL_BLOCK):
        section = slice(start, start + _CELL_BLOCK)
        ids = indices[section] if indices is not None else None
        take = section if ids is None else ids
        partials.append(_partial(left[take], right[take], weight[section], start, ids))

    def stats(side):
        return {
            "min": min(p[side]["min"] for p in partials),
            "max": max(p[side]["max"] for p in partials),
            "mean": math.fsum(p[side]["mean"] for p in partials),
            "rms": math.hypot(*(p[side]["rms"] for p in partials)),
        }

    first = stats("first")
    error = math.hypot(*(p["rms_difference"] for p in partials))
    relative = error / first["rms"] if first["rms"] else None
    peak = max(partials, key=lambda p: p["max_absolute_difference"])
    return {
        "cells": len(weight),
        "first": first,
        "second": stats("second"),
        "mean_delta": math.fsum(p["mean_delta"] for p in partials),
        "mean_absolute_difference": math.fsum(p["mean_absolute_difference"] for p in partials),
        "rms_difference": error,
        "relative_rms_to_first": relative if relative is not None and math.isfinite(relative) else None,
        "max_absolute_difference": peak["max_absolute_difference"],
        "peak_cell_id": peak["peak_cell_id"],
    }


def _weights(w):
    total = float(np.sum(w, dtype=np.float64))
    if not math.isfinite(total) or total <= 0 or np.any(w <= 0):
        raise ValueError("Invalid cell measures for step comparison")
    return w / total


def _fields(a, b, warnings):
    # Compare in native order only after matching both mesh identities.
    # 2-D planar areas do not establish physical volumes or inventories.
    weighting = "volume" if a.info["dimension"] == 3 else "planar-area"
    try:
        measure = fields.measures(a.pair("final")[0], a.info)
    except ValueError:
        if a.info["phases"]:
            raise
        warnings.append(
            "Cell measures unavailable. Equal-cell statistics have no geometric integral meaning."
        )
        weighting = "equal-cell"
        measure = np.ones(a.info["cellCount"], dtype=np.float64)
    fluid, pairs = _pairs(a, b, "final")
    if measure.shape != fluid.shape:
        raise ValueError("Cell measure count differs from the verified field size")
    weights = _weights(measure)
    indices = None if fluid.all() else np.flatnonzero(fluid)
    fluid_weights = weights if indices is None else _weights(measure[indices])
    metrics, omitted = {}, {}
    for name, left, right in pairs:
        if name == "prior_vapor_fraction":
            omitted[name] = "previous physical time"
        elif left is None or right is None:
            omitted[name] = "missing in first" if left is None else "missing in second"
            warnings.append(f"{name} absent from one field inventory.")
        elif name == "temperature_k" and indices is not None:
            stats = _norms(left, right, weights, None)
            stats["fluid"] = _norms(left, right, fluid_weights, indices)
            solid = np.flatnonzero(~fluid)
            stats["solid"] = _norms(left, right, _weights(measure[solid]), solid)
            metrics[name] = {"domain": "all", **stats}
        else:
            metrics[name] = {"domain": "fluid", **_norms(left, right, fluid_weights, indices)}
    if "mass_transfer_raw" in metrics:
        warnings.append(
            "mass_transfer_raw is a reconstructed source diagnostic, not an integrated phase rate."
        )
    return {"weight": weighting, "metrics": metrics, "omitted": omitted}


def _deltas(x, y):
    if isinstance(x, dict) and isinstance(y, dict):
        return {k: _deltas(x[k], y[k]) for k in sorted(x.keys() & y.keys())}
    if type(x) in (int, float) and type(y) in (int, float):
        return y - x
    return None


def _report(a, b):
    checks = _compatibility(a, b)
    _initial_check(a, b, checks)
    time_steps = _timing(a, b, checks)
    warnings = []
    for side, run in zip(_SIDES, (a, b), strict=True):
        meta = run.source
        if meta["status"] == "review_required":
            warnings.append(f"{side} requires review ({meta['review']}). No acceptance is implied.")
        if meta["residual_target_all_steps"] is False:
            warnings.append(f"{side} missed a residual target. Iterative error may affect differences.")
        if meta["experimental"]:
            warnings.append(f"{side} used an experimental solver configuration.")
    if a.source["manifest_sha256"] == b.source["manifest_sha256"]:
        warnings.append("Identical archive evidence does not constitute an independent rerun.")
    if checks["confounders"]:
        warnings.append("Other numerical settings differ. Differences cannot be attributed solely to dt.")
    comparable = not checks["reasons"]
    category = "incompatible"
    result, balances = {}, {}
    scope = "No endpoint field or balance comparison. Resolve the listed incompatibilities first."
    if comparable:
        if time_steps["same_sequence"]:
            category = "reproduction"
            scope = "The physical time steps are identical. This checks repeatability only."
        elif checks["confounders"]:
            category = "mixed_sensitivity"
            scope = "The matched endpoint reflects changes in time steps and other numerical settings."
        else:
            category = "time_step_sensitivity"
            scope = "Endpoint differences at a common physical time for two observed time-step schedules."
        result = _fields(a, b, warnings)
        balances = {"first": a.balance, "second": b.balance, "delta": _deltas(a.balance, b.balance)}
        # The worst individual intervals need not cover the same time span.
        balances["delta"].pop("worst_storage_window")
        if not (a.balance["storage"] and b.balance["storage"]):
            warnings.append(
                "No paired 3-D mass inventories. Transient mass closure cannot be inferred from Net."
            )
    review = any(run.source["status"] == "review_required" for run in (a, b))
    return {
        "schema": SCHEMA,
        "classification": category,
        "comparable": comparable,
        "review_required": review,
        "source": {"first": a.source, "second": b.source},
        "compatibility": checks,
        "time_steps": time_steps,
        "fields": result,
        "balances": balances,
        "warnings": warnings,
        "conclusions": {
            "scope": scope,
            "limits": [
                "Two endpoint samples cannot establish temporal convergence, order, or time-step independence.",
                "No grid independence, physical validation, or engineering acceptance follows.",
                "Signed differences are second minus first. Relative RMS uses the first field, null at zero.",
                "Integrated Net uses end-of-step quadrature. Storage and port fluxes have separate meanings.",
            ],
        },
        "solver_started": False,
    }


def compare(
    first: Path, second: Path, *, expected_first: str | None = None, expected_second: str | None = None
) -> dict:
    """Replay two archives, then compare or return explicit reasons for incompatibility.

    Paths refer to directories accepted by case verify. Optional SHA-256 pins
    come from the caller. No credentials, absolute paths or pinning state are
    serialized, so the same evidence can be moved to a different machine.
    """
    a = _open(first, expected_first, "first")
    if Path(first).resolve() == Path(second).resolve():
        if expected_second is not None and (
            not isinstance(expected_second, str) or expected_second.lower() != a.source["manifest_sha256"]
        ):
            raise ValueError("Second Case manifest SHA-256 mismatch")
        b = a
    else:
        b = _open(second, expected_second, "second")
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            report = _report(a, b)
            canonical(report)  # Require finite, portable JSON even for extreme inputs.
            return report
    except (OSError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError) as exc:
        raise ValueError(f"Unable to compare verified Case evidence: {exc}") from exc


def verify(
    first: Path,
    second: Path,
    report: dict,
    *,
    expected_first: str | None = None,
    expected_second: str | None = None,
) -> dict:
    """Recompute all evidence. Verification authenticates no engineering claim."""
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("Expected a time-step comparison object")
    try:
        recorded = canonical(report)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid JSON in time-step comparison") from exc
    actual = compare(first, second, expected_first=expected_first, expected_second=expected_second)
    if canonical(actual) != recorded:
        raise ValueError("Time-step comparison does not reproduce from the two archives")
    return {
        "verified": True,
        "canonical_report_sha256": identity(actual),
        "integrity": {
            "first": "pinned" if expected_first else "self_consistency",
            "second": "pinned" if expected_second else "self_consistency",
        },
        **{
            k: actual[k]
            for k in ("schema", "classification", "comparable", "review_required", "solver_started")
        },
    }
