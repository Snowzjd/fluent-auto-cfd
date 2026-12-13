"""Offline audit of saved V221 Case settings and their native run identity."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from ..config.loader import load_config
from ..verification import _RUN, replay_rejection, verified_run
from ._case_settings_worker import CASE_FILES, DATASET, DLL_SHA256
from .report_verification import _decode, _directory, _file, _sha


_TIMEOUT = 45
_CONFIG = "resolved-case.json"
_MANIFEST = "run-manifest.json"
_SETUP = "setup/setup-readback.json"
_G3 = "results/g3.json"


def _bound_object(path, signature=None):
    raw = _file(path)
    observed = sha256(raw).hexdigest()
    if signature is not None and signature != observed:
        raise ValueError(f"Changed native evidence: {path.name}")
    data, _ = _decode(raw, path.name)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a native evidence object: {path.name}")
    return data, observed


def _initial_origin(folder, manifest, case_sha256):
    """Recover the cold setup location through the hash-bound checkpoint chain."""
    reference = manifest.get("resumed_from")
    origin = folder.name
    limit = None
    while reference is not None:
        if not isinstance(reference, dict):
            raise ValueError("Invalid Case checkpoint lineage")
        run_id, step = reference.get("run_id"), reference.get("completed")
        if (not isinstance(run_id, str) or not _RUN.fullmatch(run_id) or type(step) is not int or step <= 0
                or (limit is not None and step >= limit) or reference.get("case_sha256") != case_sha256
                or not _sha(reference.get("receipt_sha256"))):
            raise ValueError("Invalid Case checkpoint lineage")
        checkpoints = _directory(folder.parent / run_id / "checkpoints")
        receipt, _ = _bound_object(checkpoints / f"cp-{step:08d}.json", reference["receipt_sha256"])
        if any(receipt.get(key) != reference.get(key) for key in ("run_id", "completed", "case_sha256", "files")):
            raise ValueError("Case checkpoint identity differs from the verified lineage")
        origin, limit, reference = run_id, step, receipt.get("resumed_from")
    return origin


def _read_cases(folder, cases):
    worker = Path(__file__).with_name("_case_settings_worker.py")
    if worker.resolve(strict=True) != worker.absolute() or worker.is_symlink() or not worker.is_file():
        raise ValueError("Missing or linked Case settings worker")
    payload = json.dumps({"folder": str(folder), "cases": cases}, allow_nan=False)
    try:
        process = subprocess.run([sys.executable, "-I", "-B", str(worker)], input=payload, capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=_TIMEOUT, check=False, cwd=worker.parent)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Isolated Case settings read timed out") from exc
    if process.returncode:
        lines = process.stderr.strip().splitlines()
        detail = lines[0][:220] if lines else "worker exited without a diagnostic"
        raise ValueError(f"Isolated Case settings read failed: {detail}")
    data, _ = _decode(process.stdout.encode("utf-8"), "Case settings worker receipt")
    if (not isinstance(data, dict) or data.get("backend_sha256") != DLL_SHA256 or data.get("dataset") != DATASET
            or not isinstance(data.get("cases"), dict) or data["cases"].keys() != cases.keys()):
        raise ValueError("Unexpected Case settings worker identity or inventory")
    return data["cases"]


def audit_settings(directory: Path) -> dict:
    """Verify saved inlet-pressure extrapolation against a replayed v2 run.

    This attests to the native settings stored in Case files. The original G3
    or G4 verdict and all source artifacts remain untouched.
    """
    folder = _directory(directory)
    record, manifest_sha = _bound_object(folder / _MANIFEST)
    _, config_file_sha = _bound_object(folder / _CONFIG)
    status = record.get("status")
    if (not _RUN.fullmatch(folder.name) or record.get("run_id") != folder.name
            or record.get("command") != "simulate" or record.get("version") != "V221"
            or status not in ("passed", "failed")):
        raise ValueError("Expected a complete verified V221 v2 run or replayable G3 rejection")
    accepted = status == "passed"
    if accepted:
        run = verified_run(folder)
        case, g3, setup = run.case, run.g3, run.setup
        if run.manifest != record or g3.get("passed") is not True:
            raise ValueError("Accepted run identity changed during replay")
    else:
        setup, setup_sha = _bound_object(folder / _SETUP)
        proof = replay_rejection(folder)
        source_hashes = proof["raw_evidence_sha256"]
        if (proof.get("verified_rejection") is not True or proof.get("accepted") is not False
                or proof.get("case_sha256") != record.get("case_sha256")
                or source_hashes.get(_MANIFEST) != manifest_sha or not _sha(source_hashes.get(_G3))):
            raise ValueError("Incomplete or changed rejected run evidence")
        _bound_object(folder / _SETUP, setup_sha)
        g3, _ = _bound_object(folder / _G3, source_hashes[_G3])
        case = load_config(folder / _CONFIG)
        if g3.get("passed") is not False:
            raise ValueError("Rejected run has no bound G3 rejection")
    if (case.sha256 != record.get("case_sha256") or case.mesh.sha256 != record.get("mesh_sha256")
            or not _sha(record.get("solver_sha256"))):
        raise ValueError("Case settings are not bound to the verified configuration")

    final_sha = g3["files"].get("final.cas.h5")
    if not _sha(final_sha):
        raise ValueError("Missing verified final Case SHA-256")
    cases = {"final": {"run_id": folder.name, "sha256": final_sha}}
    initial_sha = setup.get("files", {}).get("initial.cas.h5")
    if initial_sha is not None:
        if not _sha(initial_sha):
            raise ValueError("Invalid verified initial Case SHA-256")
        cases["initial"] = {"run_id": _initial_origin(folder, record, case.sha256), "sha256": initial_sha}
    result = _read_cases(folder, cases)
    expected = case.numerics.inlet_pressure_extrapolation
    checked = {}
    for role, identity in cases.items():
        observed = result[role]
        if not isinstance(observed, dict) or observed.get("sha256") != identity["sha256"]:
            raise ValueError(f"Unexpected {role} Case SHA-256 from reader")
        if observed.get("inlet_pressure_extrapolation") is not expected:
            raise ValueError(f"Saved {role} inlet-pressure extrapolation differs from verified configuration")
        checked[role] = {"verified": True, "source_run_id": identity["run_id"], "case_file": CASE_FILES[role],
                         "case_file_sha256": identity["sha256"], "inlet_pressure_extrapolation": expected}
    _bound_object(folder / _MANIFEST, manifest_sha)
    _bound_object(folder / _CONFIG, config_file_sha)
    if not accepted:
        _bound_object(folder / _SETUP, setup_sha)
        _bound_object(folder / _G3, source_hashes[_G3])
    return {"schema": "fluent-auto-cfd/case-settings-v1", "run_id": folder.name, "verified": True,
            "accepted": accepted, "status": status, "mode": case.control.mode, "verdict_changed": False,
            "case_sha256": case.sha256, "resolved_case_file_sha256": config_file_sha,
            "mesh_sha256": case.mesh.sha256, "solver_sha256": record["solver_sha256"],
            "run_manifest_sha256": manifest_sha, "backend_sha256": DLL_SHA256, "dataset": DATASET,
            "expected_inlet_pressure_extrapolation": expected, "solver_started": False,
            "initial": checked.get("initial", {"verified": False, "reason": "No verified initial Case binding"}),
            "final": checked["final"]}
