"""Offline replay of frozen studies and comparison with independent CFD."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from ..batch.compare import INLET_PRESSURE_POWER, INLET_PRESSURE_POWER_UNIT, compare_runs
from ..batch.ledger import _DATABASE, open_ledger
from ..batch.parameters import _parameters
from ..config.loader import load_config
from ..results import digest
from ..monitoring.conservation import sensible_qualified
from ..verification import verified_run
from .dataset import _objectives_without_sensible, _outlets, _read_bound, prepare_dataset
from .study import _assessment, _predict


_STUDY_FILES = {"dataset.json", "assessment.json"}
_RECOMMENDATIONS = "recommendations.json"
_HASH = re.compile(r"[a-f0-9]{64}")
_UTC = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)")
_TIME_BASIS = "Local UTC order from the batch ledger and study record, with second-resolution study timestamps."
_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
_TICKS_PER_SECOND = 10_000_000
_RUN = re.compile(r"(\d{8}T\d{6}Z)-[a-f0-9]{12}")


def _canonical(obj):
    """Compare JSON by value and type, independent of object key order."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strict_load(raw):
    def distinct(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate study field")
            result[k] = v
        return result
    obj = json.loads(raw, object_pairs_hook=distinct)
    if not isinstance(obj, dict):
        raise ValueError("Study data must be JSON objects")
    _canonical(obj)
    return obj


def _sha256(value, label):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"Invalid {label} SHA-256")
    return value


def _utc(value, label):
    if not isinstance(value, str) or not _UTC.fullmatch(value):
        raise ValueError(f"A UTC {label} timestamp is required")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid UTC {label} timestamp") from exc


def _filetime(utc):
    delta = utc - _FILETIME_EPOCH
    return (delta.days * 86400 + delta.seconds) * _TICKS_PER_SECOND + delta.microseconds * 10


def _filetime_utc(ticks):
    seconds, fraction = divmod(ticks, _TICKS_PER_SECOND)
    value = _FILETIME_EPOCH + timedelta(seconds=seconds)
    return f"{value.isoformat(timespec='seconds')[:-6]}.{fraction:07d}+00:00"


def _process_times(identities):
    # A verified cold run has separate roots for setup, solve and reopen.
    # Compare ticks directly to keep the last decimal digit of FILETIME.
    end = _filetime(datetime.max.replace(tzinfo=timezone.utc)) + 9
    if not isinstance(identities, (list, tuple)) or len(identities) < 3:
        raise ValueError("Missing native process identities for setup, solve and reopen")
    times = []
    for entry in identities:
        if (not isinstance(entry, tuple) or len(entry) != 2
                or any(type(v) is not int or v <= 0 for v in entry)
                or entry[1] > end):
            raise ValueError("Native process identity requires a positive PID and valid Windows FILETIME")
        times.append(entry[1])
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Native process creation times must increase strictly in stage order")
    return times


def _candidate_times(name, identities, issued, *, whole_seconds):
    match = _RUN.fullmatch(name)
    if not match:
        raise ValueError("Invalid native candidate run ID")
    allocated = datetime.strptime(match[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    times = _process_times(identities)
    allocation = _filetime(allocated)
    forecast = _filetime(issued)
    earliest = forecast + (_TICKS_PER_SECOND if whole_seconds else 1)
    # The ID is reserved before G0/G1 and gives a lower bound on setup time.
    if allocation < earliest or times[0] < earliest:
        raise ValueError("The cold run must start after recording the forecast")
    if times[0] < allocation:
        raise ValueError("Native process creation precedes the candidate run ID allocation")
    return allocated, times


def _source_timing(folder, plan_sha256, issued, *, whole_seconds):
    """Use the original terminal receipts, independent of file modification times."""
    with open_ledger(folder, plan_sha256) as ledger:
        attempts, events = ledger.attempts(), ledger.events()
    if not attempts or any(row["status"] == "running" for row in attempts):
        raise ValueError("A completed batch ledger is required for study replay")
    windows = [(_utc(row["started_at"], "attempt start"), _utc(row["finished_at"], "attempt finish"))
               for row in attempts]
    event_times = [_utc(event["at"], "ledger event") for event in events]
    if (not events or events[0]["kind"] != "created" or event_times != sorted(event_times)
            or any(not event_times[0] <= start <= finish for start, finish in windows)):
        raise ValueError("Inconsistent batch ledger chronology")
    latest = max(finish for _, finish in windows)
    # Prefer the close event for the completed execution when it was recorded.
    # Later no-op invocations do not invalidate this original chronology.
    closed = next((at for event, at in zip(events, event_times)
                   if at >= latest and event["kind"] in ("passed", "failed")
                   and type(event["detail"].get("new_attempts")) is int and event["detail"]["new_attempts"] > 0),
                  latest)
    comparable = closed.replace(microsecond=0) if whole_seconds else closed
    if comparable > issued:
        raise ValueError("The study must be recorded after the source batch completed")
    return closed


def _check_pool(pool, expected):
    if pool.is_symlink() or not pool.is_file():
        raise ValueError("Candidate pool must be a local file")
    limit = 1024 * 1024
    with pool.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or sha256(raw).hexdigest() != expected:
        raise ValueError("Candidate pool does not match the frozen SHA-256")
    # Validate the pool's declared ranges independently. Python's equality
    # would otherwise accept false as a numeric zero in matching definitions.
    _parameters(_strict_load(raw).get("parameters"))


def _replay_study(batch, study, candidates, expected_sha256, *, require_report):
    root = Path(study).resolve(strict=True)
    path = root / "study.json"
    manifest = _strict_load(_read_bound(path, _sha256(expected_sha256, "study")))
    signatures = manifest.get("files")
    if (manifest.get("schema") != "fluent-auto-cfd/study-v1" or manifest.get("execution_authorized") is not False
            or manifest.get("solver_started") is not False or not isinstance(signatures, dict)
            or signatures.keys() not in (_STUDY_FILES, _STUDY_FILES | {_RECOMMENDATIONS})):
        raise ValueError("Require a sealed, non-executing study")
    timestamp = manifest.get("recorded_utc")
    issued = _utc(timestamp, "study")
    batch_sha256 = _sha256(manifest.get("plan_sha256"), "batch plan")
    has_recommendations = _RECOMMENDATIONS in signatures
    if has_recommendations != (candidates is not None):
        raise ValueError("Supply the original candidate pool for a recommendation study only")

    report_hash = manifest.get("report_sha256")
    if require_report or "report_sha256" in manifest:
        _sha256(report_hash, "HTML report")
    files = {name: _strict_load(_read_bound(root / name, _sha256(signature, name)))
             for name, signature in signatures.items()}
    artifacts = dict(signatures)
    data = files["dataset.json"]
    split = data.get("split")
    if not isinstance(split, dict) or not {"holdout_fraction", "separation", "seed"} <= split.keys():
        raise ValueError("Study dataset is missing grouped holdout settings")
    if data.get("plan_sha256") != batch_sha256:
        raise ValueError("Study and dataset batch plan hashes differ")

    plan_path = Path(batch) / "batch.json"
    ledger_path = Path(batch) / _DATABASE
    _read_bound(plan_path, batch_sha256)
    ledger_hash = digest(ledger_path)
    closed = _source_timing(batch, batch_sha256, issued, whole_seconds="." not in timestamp)
    pool = Path(candidates) if candidates is not None else None
    pool_hash = None
    if pool is not None:
        pool_hash = _sha256(files[_RECOMMENDATIONS].get("pool_sha256"), "candidate pool")
        _check_pool(pool, pool_hash)
    if report_hash is not None:
        artifacts["report.html"] = report_hash
        html = _read_bound(root / "report.html", report_hash)
    fresh = prepare_dataset(batch, objectives=data.get("objectives"), holdout_fraction=split["holdout_fraction"],
                            separation=split["separation"], seed=split["seed"])
    if _canonical(data) != _canonical(fresh):
        raise ValueError("Recomputed samples or grouped holdout differ from the forecast")
    fitted = _assessment(fresh)
    if _canonical(files["assessment.json"]) != _canonical(fitted):
        raise ValueError("Recomputed holdout evaluation or fit differs from the recorded assessment")

    replay = None
    if pool is not None:
        prior = files[_RECOMMENDATIONS]
        replay = _predict(batch, fresh, pool, budget=prior.get("budget"), directions=prior.get("directions"),
                          reference=prior.get("reference"))
        if _canonical(prior) != _canonical(replay):
            raise ValueError("Candidate selection or objective values cannot be reproduced")
    if report_hash is not None:
        from .report import render_study

        revision = manifest.get("report_revision",1)
        if render_study(fresh, fitted, replay, revision=revision).encode("utf-8") != html:
            raise ValueError("Regenerated HTML differs from the frozen study report")
    if (digest(ledger_path) != ledger_hash or digest(plan_path) != batch_sha256
            or (pool is not None and digest(pool) != pool_hash)):
        raise ValueError("Source plan, ledger or candidate pool changed during study replay")
    for name, signature in artifacts.items():
        _read_bound(root / name, signature)
    _read_bound(path, expected_sha256)
    return fresh, fitted, replay, issued, closed, manifest


def _restore(batch, study, candidates, expected_sha256):
    """Restore the forecast used by reconcile, including legacy studies without HTML."""
    if candidates is None:
        raise ValueError("Reconciliation requires the original candidate pool")
    data, _, recommendations, issued, _, manifest = _replay_study(
        batch, study, candidates, expected_sha256, require_report=False
    )
    return data, recommendations, issued, "." not in manifest["recorded_utc"]


def verify_study(batch, study, *, study_sha256, candidates=None):
    """Replay frozen CFD targets, fit, recommendations and HTML without starting Fluent."""
    folder = Path(batch).resolve(strict=True)
    data, assessment, recommendation, issued, closed, manifest = _replay_study(
        folder, study, candidates, study_sha256, require_report=True
    )
    rec = recommendation or {}
    checks = {}
    if manifest.get("report_revision") == 3:
        from .validation import check_study
        checks = {"support":check_study(data,assessment,recommendation)}
    return {**checks,
        "schema": "fluent-auto-cfd/study-replay-v1",
        "passed": True, "study_sha256": study_sha256,
        **{key: data[key] for key in ("plan_sha256", "mesh_sha256", "solver_sha256", "purpose", "limitations")},
        "files": {**manifest["files"], "report.html": manifest["report_sha256"]},
        "recorded_utc": issued.isoformat(), "batch_closed_utc": closed.isoformat(),
        "time_basis": _TIME_BASIS, "independent_timestamp": False,
        **{part: len(data["split"][part]) for part in ("train", "holdout", "excluded")},
        "group_count": data["split"]["group_count"],
        "metrics": {
            key: {name: model[name] for name in ("unit", "mae", "rmse", "max_abs_error", "coverage_95")}
            for key, model in assessment["models"].items()
        },
        "candidate_pool": rec.get("pool_size", 0), "eligible_candidates": rec.get("eligible_count", 0),
        "recommendations": len(rec.get("recommendations", [])), "pool_sha256": rec.get("pool_sha256"),
        "scope": assessment["scope"], "approved_for_design": False,
        "solver_started": False, "execution_authorized": False,
    }


def _compare_objectives(dataset, selected, metrics):
    keys = dataset["objectives"]
    def number(name, i):
        v = selected[name] if len(keys) == 1 else selected[name][i]
        if type(v) not in (float,int) or not isfinite(v):
            raise ValueError("Expected finite objective predictions")
        return v
    errors = {}
    for i, key in enumerate(keys):
        metric = metrics.get(key, {})
        exact = metric.get("value")
        if (metric.get("unit") != dataset["objective_units"][key] or metric.get("unavailable_reason") is not None
                or type(exact) not in (float,int) or not isfinite(exact)
                or (key == INLET_PRESSURE_POWER and (metric["unit"] != INLET_PRESSURE_POWER_UNIT or exact <= 0))):
            raise ValueError("Missing, nonfinite or incompatible CFD objective")
        center = number("mean",i)
        lower, upper = number("lower95",i), number("upper95",i)
        if not lower <= center <= upper:
            raise ValueError("Invalid predictive interval")
        delta = center - exact
        relative = delta/abs(exact) if exact != 0 else None
        if not isfinite(delta) or (relative is not None and not isfinite(relative)):
            raise ValueError("Nonfinite CFD comparison")
        errors[key] = {"unit":dataset["objective_units"][key], "prediction":center, "lower95":lower,
                       "upper95":upper, "cfd":exact, "signed_error":delta, "absolute_error":abs(delta),
                       "relative_error":relative, "in_model_interval":lower <= exact <= upper}
    return errors


def reconcile(batch: Path, study: Path, candidates: Path, reference_case: Path, actual: Path, *,
              study_sha256: str) -> dict:
    """Replay an immutable forecast before opening a separately supplied cold run.

    A local time order is checked, not asserted to be a third-party timestamp.
    Supplying a case here never constitutes approval for any future CFD job.
    """
    folder = Path(batch).resolve(strict=True)
    data, recommendation, issued, whole_seconds = _restore(folder,study,candidates,study_sha256)
    case = load_config(reference_case)
    selected = [r for r in recommendation["recommendations"] if r["case_sha256"] == case.sha256]
    if len(selected) != 1:
        raise ValueError("This case was not among the original feasible recommendations")
    point, = selected
    archive = Path(actual).resolve(strict=True)
    if archive.is_relative_to(folder):
        raise ValueError("Candidate CFD must be independent of the source batch")
    run = verified_run(archive)
    if (run.case.sha256 != case.sha256 or run.case.canonical() != case.canonical()
            or run.manifest["solver_sha256"] != data["solver_sha256"]
            or run.case.mesh.sha256 != data["mesh_sha256"] or run.manifest.get("resumed_from")
            or run.case.control.mode != "steady"):
        raise ValueError("The independent CFD case, mesh or solver differs from the forecast")
    if any(r["run_id"] == archive.name or r["case_sha256"] == run.case.sha256 for r in data["samples"]):
        raise ValueError("Training, failed or holdout members cannot be fresh candidate runs")
    allocated, creation_times = _candidate_times(archive.name, run.identities, issued, whole_seconds=whole_seconds)
    forecast_ticks = _filetime(issued)
    _outlets(run)
    sensible = sensible_qualified(run.g3, run.g4)
    native_only = _objectives_without_sensible(run, data["objectives"])
    if not sensible and not native_only:
        raise ValueError("Sensible-heat diagnostics do not qualify this objective")
    # Archive names and case digests alone do not establish a distinct run.
    # Check every fitted or held-out process, retaining only one scalar anchor.
    base_run = None
    seen = set(run.identities)
    for sample in data["samples"]:
        if sample["split"] not in ("train","holdout"):
            continue
        prior_folder = folder/"runs"/sample["run_id"]
        prior = verified_run(prior_folder)
        if (digest(prior_folder/"run-manifest.json") != sample.get("manifest_sha256")
                or prior.case.sha256 != sample["case_sha256"]):
            raise ValueError("An observation changed during independent verification")
        prior_times = _process_times(prior.identities)
        if seen.intersection(prior.identities):
            raise ValueError("Repeated native process identity")
        if prior_times[-1] >= forecast_ticks:
            raise ValueError("Every training and holdout process must precede the forecast record")
        seen.update(prior.identities)
        if base_run is None and sample["split"] == "train":
            base_run = prior
    if base_run is None:
        raise ValueError("Candidate needs a verified training reference")
    pair = compare_runs([base_run,run],_parameters(data["parameters"]))
    if pair["runs"][1]["inputs"] != point["inputs"]:
        raise ValueError("Input values differ from the predicted point")
    comparison = _compare_objectives(data,point,pair["runs"][1]["metrics"])
    if digest(Path(study)/"study.json") != study_sha256:
        raise ValueError("Study changed while comparing the candidate")
    return {"schema":"fluent-auto-cfd/candidate-comparison-v1", "study_sha256":study_sha256,
            "forecast_utc":issued.isoformat(), "allocated_utc":allocated.isoformat(), "run_id":archive.name,
            "started_utc":_filetime_utc(creation_times[0]),
            "native_process_creation_utc":[_filetime_utc(t) for t in creation_times],
            "plan_sha256":data["plan_sha256"],"case_sha256":case.sha256, "mesh_sha256":case.mesh.sha256,
            "solver_sha256":data["solver_sha256"], "native_files":run.g3["files"],
            "verified_gates":run.manifest["passed_gates"],"purpose":case.purpose,"inputs":point["inputs"],
            "sensible_heat_passed":sensible,"objectives":comparison,
            "definition":"Signed error = prediction - CFD. Relative error divides by absolute CFD unless zero.",
            "time_basis":"Local UTC ledger, run ID allocation and Windows process FILETIME. No independently trusted timestamp.",
            "solver_started":False, "engineering_approval":False, "limitations":data["limitations"]}
