"""Prepare an offline, provenance-bound dataset from a sealed steady batch.

Only successful native replays supply targets. Failed attempts remain labels.
The split uses declared SI input ranges and no responses or fitted statistics.
"""
from __future__ import annotations

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..batch.compare import (
    INLET_PRESSURE_POWER, INLET_PRESSURE_POWER_DEFINITION, INLET_PRESSURE_POWER_SCOPE, INLET_PRESSURE_POWER_UNIT,
    Comparison, check_outlets as _outlets,
)
from ..batch.parameters import _parameters
from ..batch.runner import inspect_batch
from ..results import read_bound as _read_bound
from ..monitoring.conservation import sensible_qualified
from ..physics.nitrogen import is_nitrogen
from ..verification import verified_run
from .surrogate import MAX_TRAIN, _distinct


_WALL_AND_PRESSURE = {f"{side}.{field}" for side in ("hot", "cold")
                      for field in ("duty_w", "q_wall_w", "dp_pa")}


def _objectives_without_sensible(run, objectives):
    selected = set(objectives)
    if INLET_PRESSURE_POWER in selected:
        if not is_nitrogen(run.case):
            raise ValueError("Inlet pressure power requires the qualified SCN2 source")
        selected.remove(INLET_PRESSURE_POWER)
    return _WALL_AND_PRESSURE.issuperset(selected)


def _split(samples, bounds, fraction, separation, seed):
    accepted = [i for i, row in enumerate(samples) if row["status"] == "passed"]
    n = len(accepted)
    values = np.array([samples[i]["x"] for i in accepted])
    lo, hi = np.asarray(bounds).T
    points = (values - lo) / (hi - lo)
    _distinct(points, "accepted designs")
    tree = cKDTree(points)
    # Connected components include transitive neighbours. The small absolute
    # margin only expands groups at floating-point ties on the threshold.
    groups, seen = [], set()
    for i in range(n):
        if i in seen:
            continue
        seen.add(i)
        component = [i]
        for current in component:
            for j in tree.query_ball_point(points[current], separation + 1e-14):
                if j not in seen:
                    component.append(j)
                    seen.add(j)
        groups.append(sorted(component))
    # Subset sum gives the nearest attainable training size without splitting
    # any group. Seed controls only tie order, never target-dependent selection.
    order = sorted(range(len(groups)), key=lambda j: sha256(f"{seed}/{j}".encode()).digest())
    previous = {0: None}
    for j in order:
        size = len(groups[j])
        for count in list(previous):
            if count + size <= min(n-1, MAX_TRAIN):
                previous.setdefault(count + size, (count, j))
    choices = [k for k in previous if k >= 2]
    if not choices:
        raise ValueError("No leakage-free split with two training rows and one holdout within GP limits")
    k = min(choices, key=lambda count: (abs(count - n*(1-fraction)), -count))
    training = set()
    while k:
        k, j = previous[k]
        training.add(j)
    for j, group in enumerate(groups):
        for i in group:
            samples[accepted[i]].update(group=j, split="train" if j in training else "holdout")
    parts = {key: [i for i, row in enumerate(samples) if row["split"] == key]
             for key in ("train", "holdout", "excluded")}
    train = np.array([samples[i]["split"] == "train" for i in accepted])
    distance = float(np.min(cKDTree(points[train]).query(points[~train])[0]))
    if distance <= separation:
        raise ValueError("Adjacent designs crossed the holdout boundary")
    return {**parts, "seed": seed, "holdout_fraction": fraction, "separation": separation,
            "actual_holdout_fraction": len(parts["holdout"]) / n, "min_cross_distance": distance,
            "group_count": len(groups), "distance": "Euclidean after scaling each declared bound to [0,1]",
            "index_basis": "zero-based samples indices", "method": "connected-components, nearest feasible size"}


def prepare_dataset(batch: Path, *, objectives: list[str], holdout_fraction: float = .2,
                    separation: float = .05, seed: int = 0) -> dict:
    """Replay a finished batch, retaining the original row order and SI units."""
    if (not isinstance(objectives, list) or not 1 <= len(objectives) <= 2
            or not all(type(v) is str and v for v in objectives) or len(set(objectives)) != len(objectives)):
        raise ValueError("Specify one or two distinct engineering objectives")
    if (type(seed) is not int or not 0 <= seed < 2**32
            or type(holdout_fraction) not in (int, float) or not 0 < holdout_fraction < 1
            or type(separation) not in (int, float) or not 0 < separation < float("inf")):
        raise ValueError("Invalid holdout fraction, positive normalized separation or unsigned 32-bit seed")
    audit = inspect_batch(Path(batch))
    folder = Path(audit["directory"])
    entries = audit["cases"]
    if (audit["status"] not in ("passed", "failed")
            or any(row["status"] not in ("passed", "failed") for row in entries)):
        raise ValueError("A completed batch is required")
    if sum(row["status"] == "passed" for row in entries) < 3:
        raise ValueError("Need at least three accepted steady designs for a holdout")
    # inspect_batch has replayed the plan, mesh, case bytes and ledger. Bind
    # the missing design limits to those exact bytes, never to sample extrema.
    plan = json.loads(_read_bound(folder / "batch.json", audit["plan_sha256"]))
    parameters = _parameters(plan["parameters"])
    columns = [p.field for p in parameters]
    bounds = [[p.lower, p.upper] for p in parameters]
    if separation >= len(bounds)**.5:
        raise ValueError("No leakage-free split at or above the normalized domain diagonal")
    samples, active = [], []
    series = Comparison(parameters)
    purpose = None
    for entry in entries:
        relative = entry["run_directory"]
        receipt = entry["attempts"][-1]["detail"]
        sample = {"id": entry["id"], "row": entry["row"], "case_sha256": entry["case_sha256"],
                  "run_id": Path(relative).name if relative else None, "status": entry["status"],
                  "attempt_statuses": [a["status"] for a in entry["attempts"]],
                  "manifest_sha256": receipt.get("manifest_sha256"),
                  "x": [entry["parameters"][key] for key in columns], "y": None,
                  "group": None, "split": "excluded"}
        samples.append(sample)
        if entry["status"] == "failed":
            sample["failed_stage"] = receipt.get("failed_stage")
            continue
        directory = folder / relative
        run = verified_run(directory)
        _read_bound(directory / "run-manifest.json", sample["manifest_sha256"])
        if (run.folder != directory or run.case.sha256 != entry["case_sha256"]
                or run.case.mesh.sha256 != audit["mesh_sha256"]
                or run.manifest["solver_sha256"] != audit["solver_sha256"]
                or run.g3["files"] != receipt["native_files"] or run.case.control.mode != "steady"):
            raise ValueError("Steady replay disagrees with the sealed batch receipt")
        sample["outlet_warning_history"] = _outlets(run)
        balance = run.g3["balance"]
        advective_ok = sensible_qualified(run.g3, run.g4)
        native_only = _objectives_without_sensible(run, objectives)
        if not advective_ok and not native_only:
            raise ValueError("Failed sensible-heat diagnostic permits only wall duty and static pressure drop")
        if balance.get("face_audit_required") is True:
            sample["face_audit_required"] = True
        sample.update(native_files=run.g3["files"], iteration=run.g3["iteration"],
                      sensible_heat_passed=advective_ok, wall_mismatch=balance["wall_mismatch"],
                      wall_mismatch_status=balance["wall_mismatch_status"],
                      advective_status=balance["advective_status"])
        series.add(run)
        purpose = run.case.purpose
        active.append(sample)
    comparison = series.result()
    units = {}
    for sample, row in zip(active, comparison["runs"], strict=True):
        if (row["run_id"] != sample["run_id"] or row["case_sha256"] != sample["case_sha256"]
                or [row["inputs"][key] for key in columns] != sample["x"]):
            raise ValueError("Comparison row does not match its audited input design")
        targets = []
        for name in objectives:
            metric = row["metrics"].get(name)
            if (not metric or metric["unavailable_reason"] is not None
                    or type(metric["value"]) not in (float, int) or not isfinite(metric["value"])
                    or (name == INLET_PRESSURE_POWER and
                        (metric["unit"] != INLET_PRESSURE_POWER_UNIT or metric["value"] <= 0))):
                raise ValueError(f"{sample['run_id']}: unknown or undefined objective {name}")
            if units.setdefault(name, metric["unit"]) != metric["unit"]:
                raise ValueError("Inconsistent objective units")
            targets.append(metric["value"])
        sample["y"] = targets
    split = _split(samples, bounds, holdout_fraction, separation, seed)
    limitations = [
        "Verified steady V221 G3/G4 integral targets on one mesh. Grid, experimental and model uncertainty unquantified.",
        "Input separation prevents local train/test overlap, not physical independence or calibrated prediction intervals.",
        "Failed runs are excluded from regression. Absence of failure labels does not establish feasibility.",
        "Static pressure drop includes entrance, developing-flow and local effects.",
    ]
    if any(row.get("face_audit_required") is True for row in active):
        limitations.append("The V221 owner-cell rate is diagnostic. Terminal face audits are separate. "
                           "The full-window port effectiveness is unavailable. Wall duty is a regression response.")
    elif not all(row["sensible_heat_passed"] for row in active):
        limitations.append("Sensible-heat diagnostic failed. Wall duty is a regression quantity only, not recovery or efficiency.")
    if INLET_PRESSURE_POWER in objectives:
        limitations.extend((INLET_PRESSURE_POWER_DEFINITION, INLET_PRESSURE_POWER_SCOPE))
    return {"schema": "fluent-auto-cfd/dataset-v1", "units": "SI", "purpose": purpose,
            **{key: audit[key] for key in ("plan_sha256", "mesh_sha256", "solver_sha256")},
            "parameters": comparison["parameters"], "input_columns": columns, "bounds": bounds,
            "objectives": list(objectives), "objective_units": units, "samples": samples,
            "split": split, "limitations": limitations}
