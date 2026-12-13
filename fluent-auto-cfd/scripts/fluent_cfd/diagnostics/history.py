"""Search explicitly supplied v2 archives using verified native evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from ..batch.parameters import _UNITS
from ..config.loader import _unique, load_config
from ..config.migrations import differences
from ..config.models import CaseConfig
from ..config.physics_rules import validate_v221
from ..physics.solution_plan import segments
from ..results import digest
from ..verification import _RUN, replay_rejection, verified_run


_MAX_DIRECTORIES = 128
_MAX_RESULTS = 100
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_ARCHIVE_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)
_NATIVE_EVIDENCE = ("setup/fluent.trn", "solve/fluent.trn", "results/g3.json", "reopen/fluent.trn", "results/g4.json")
_SHA = re.compile(r"[0-9a-f]{64}")


def _sha(value):
    return value if isinstance(value, str) and _SHA.fullmatch(value) else None


def _member(folder: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or any(char in name for char in ("\\", ":", "\x00")):
        raise ValueError("Invalid archive member path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Archive member leaves the declared run directory")
    path = folder
    for part in relative.parts:
        path /= part
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError("Linked archive member is not admissible")
    if not path.resolve().is_relative_to(folder):
        raise ValueError("Archive member leaves the declared run directory")
    return path


def _document(path: Path) -> tuple[dict, str]:
    with path.open("rb") as stream:
        payload = stream.read(_MAX_MANIFEST_BYTES + 1)
    if not payload or len(payload) > _MAX_MANIFEST_BYTES:
        raise ValueError("Missing or oversized archive manifest")
    record = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(record, dict):
        raise ValueError("Expected a v2 archive manifest object")
    return record, hashlib.sha256(payload).hexdigest()


def _open_archive(directory: Path) -> tuple[Path, dict, str]:
    supplied = Path(directory).absolute()
    if ".." in supplied.parts or supplied.is_symlink():
        raise ValueError("Use a direct, explicit archive directory")
    folder = supplied.resolve(strict=True)
    if folder != supplied or not folder.is_dir() or not _RUN.fullmatch(folder.name):
        raise ValueError("Expected a regular v2 archive directory")
    record, signature = _document(_member(folder, "run-manifest.json"))
    if record.get("run_id") != folder.name or record.get("command") != "simulate":
        raise ValueError("Archive manifest does not identify this configured run")
    if record.get("status") not in ("passed", "failed", "paused"):
        raise ValueError("Unsupported archived run status")
    evidence = record.get("evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("Invalid archive evidence index")
    for name in evidence:
        _member(folder, name)
    for name in ("resolved-case.json", "preflight.json", "mesh-audit.json", "mesh-binding.json", "zones.json",
                 "lineage.json", "failure.json", *_NATIVE_EVIDENCE):
        _member(folder, name)
    source = record.get("source")
    if source is not None:
        if not isinstance(source, dict) or source.get("file") not in ("source.json", "source.yaml", "source.yml"):
            raise ValueError("Invalid archived configuration source path")
        _member(folder, source["file"])
    return folder, record, signature


def _planned_transcripts(folder: Path) -> list[str]:
    configuration = _member(folder, "resolved-case.json")
    if not configuration.is_file():
        return []
    case = load_config(configuration)
    names = [f"{part.directory}/fluent.trn" for part in segments(case)]
    for name in names:
        _member(folder, name)
    return names


def _verified_archive(folder: Path, record: dict, signature: str):
    run = verified_run(folder)
    if run.manifest != record or digest(_member(folder, "run-manifest.json")) != signature:
        raise ValueError("Run manifest changed during native evidence replay")
    return run


def _failure_replay(folder: Path, record: dict, signature: str) -> dict | None:
    failure, _ = _document(_member(folder, "failure.json"))
    if failure != record or record.get("failed_stage") not in ("G0", "G1", "G2", "G3", "G4"):
        raise ValueError("Archived failure is inconsistent with the run manifest")
    if (record["failed_stage"] != "G3" or record.get("outcome") != "acceptance_failed"
            or "resumed_from" in record):
        return None
    planned = _planned_transcripts(folder)
    if not planned:
        raise ValueError("A claimed G3 rejection requires its archived configuration")
    if len(planned) != 1:
        return None
    result = replay_rejection(folder)
    if result.get("verified_rejection") is not True or result.get("accepted") is not False:
        raise ValueError("Native replay did not reproduce a G3 rejection")
    if result["raw_evidence_sha256"].get("run-manifest.json") != signature:
        raise ValueError("Failure manifest changed during native evidence replay")
    return result


def _inputs(case: CaseConfig) -> dict[str, float]:
    result = {}
    for field in _UNITS:
        side, key = field.split(".")
        result[field] = getattr(getattr(case, side), key)
    return result


def _distance(query: CaseConfig, candidate: CaseConfig) -> tuple[float, dict]:
    baseline, tested = _inputs(query), _inputs(candidate)
    details = {}
    for field, unit in _UNITS.items():
        target, value = baseline[field], tested[field]
        if unit == "K":
            scale = max(1.0, query.hot.inlet_temperature_k - query.cold.inlet_temperature_k)
        elif unit == "Pa":
            scale = max(1.0, abs(target))
        else:
            scale = max(1e-12, abs(target))
        delta = value - target
        relative = delta / scale
        if not math.isfinite(delta) or not math.isfinite(relative):
            raise ValueError("SI parameter distance exceeds the finite numeric range")
        details[field] = {"query": target, "candidate": value, "delta": delta, "unit": unit,
                          "scale": scale, "normalized_delta": relative}
    root_count = math.sqrt(len(details))
    score = math.hypot(*(row["normalized_delta"] / root_count for row in details.values()))
    if not math.isfinite(score):
        raise ValueError("SI parameter distance exceeds the finite numeric range")
    return score, details


def _same_physical_case(case: CaseConfig) -> str:
    data = case.model_dump(mode="json")
    del data["name"]
    for field, value in _inputs(case).items():
        if value == 0:
            side, key = field.split(".")
            data[side][key] = 0.0
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _input_record(folder, record, signature):
    source = record.get("source")
    archived = {"file": source["file"], "sha256": _sha(source.get("sha256"))} if source else None
    return {"directory": str(folder), "run_id": folder.name, "reported_status": record["status"],
            "manifest_sha256": signature, "case_sha256": _sha(record.get("case_sha256")),
            "mesh_sha256": _sha(record.get("mesh_sha256")), "solver_sha256": _sha(record.get("solver_sha256")),
            "configuration_source": archived}


def search_history(query: CaseConfig, directories: list[Path], *, limit: int = 10) -> dict:
    """Rank verified compatible cases with an SI-derived normalized RMS distance.

    Read only the listed run archives and registered replay evidence. Keep
    failures and incompatible runs separate from the ranking. Identical
    physical cases are linked as replicate archives of the most recent run.
    """
    if not isinstance(query, CaseConfig):
        raise ValueError("History requires an immutable query CaseConfig")
    query = CaseConfig.model_validate(query)
    validate_v221(query)
    if not isinstance(directories, list) or not 1 <= len(directories) <= _MAX_DIRECTORIES:
        raise ValueError(f"History requires 1–{_MAX_DIRECTORIES} explicit directories")
    if type(limit) is not int or not 1 <= limit <= _MAX_RESULTS:
        raise ValueError(f"History limit must be an integer from 1 to {_MAX_RESULTS}")

    comparable, incompatible, failed, invalid, duplicates = [], [], [], [], []
    seen = {}
    for directory in directories:
        item = {"directory": str(directory)}
        try:
            supplied = Path(directory).absolute()
            if supplied in seen:
                duplicates.append({**seen[supplied], "reason": "duplicate_directory"})
                continue
            seen[supplied] = item
            folder, record, signature = _open_archive(supplied)
            item = _input_record(folder, record, signature)
            seen[supplied] = item
            if record["status"] == "failed":
                rejection = _failure_replay(folder, record, signature)
                failed.append({**item, "accepted": False, "failed_stage": record["failed_stage"],
                               "evidence_status": "verified_g3_rejection" if rejection else "recorded_failure",
                               "failed_checks": rejection["failed_checks"] if rejection else [],
                               "evidence_sha256": rejection["raw_evidence_sha256"] if rejection else {}})
                continue
            if record["status"] == "paused":
                incompatible.append({**item, "accepted": False, "reason": "paused_incomplete"})
                continue

            run = _verified_archive(folder, record, signature)
            changed = [row["field"] for row in differences(query, run.case)
                       if row["field"] not in _UNITS and row["field"] != "name"]
            evidence = {name: record["evidence"][name] for name in _NATIVE_EVIDENCE if name in record["evidence"]}
            item.update(accepted=True, outcome=run.g3["status"], mode=run.case.control.mode, evidence_sha256=evidence)
            if changed:
                incompatible.append({**item, "reason": "fixed_basis_differs", "different_fields": changed})
                continue
            distance, components = _distance(query, run.case)
            identity = (_same_physical_case(run.case), item["solver_sha256"])
            comparable.append((identity, {**item, "distance": distance, "parameter_distance": components, "replicates": []}))
        except _ARCHIVE_ERRORS as exc:
            invalid.append({**item, "accepted": False, "reason": "archive_unverified", "error_type": type(exc).__name__})

    unique = {}
    for identity, item in sorted(comparable, key=lambda pair: pair[1]["run_id"], reverse=True):
        if identity in unique:
            replica = {key: item[key] for key in ("run_id", "directory", "case_sha256", "manifest_sha256", "solver_sha256")}
            unique[identity]["replicates"].append(replica)
            duplicates.append({**replica, "reason": "replicate_configuration"})
        else:
            unique[identity] = item
    ranked = sorted(unique.values(), key=lambda row: row["distance"])
    return {"query": {"case_sha256": query.sha256, "mesh_sha256": query.mesh.sha256, "mode": query.control.mode},
            "distance_definition": {"norm": "RMS of six normalized SI input differences",
                                    "velocity_scale": "max(abs(query inlet velocity), 1e-12 m/s)",
                                    "temperature_scale": "max(query hot-cold inlet difference, 1 K)",
                                    "pressure_scale": "max(abs(query outlet gauge pressure), 1 Pa)"},
            "limit": limit, "counts": {"comparable": len(ranked), "incompatible": len(incompatible),
                                      "failed": len(failed), "invalid": len(invalid), "duplicates": len(duplicates)},
            "comparable": ranked[:limit], "incompatible": incompatible, "failed": failed,
            "invalid": invalid, "duplicates": duplicates}
