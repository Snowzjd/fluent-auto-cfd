"""Optional bounded cold retries. No mutation of the request or of earlier run directories."""
from __future__ import annotations

import json
from pathlib import Path

from ..config.loader import load_config
from ..config.physics_rules import validate_v221
from ..environment import select_fluent
from ..results import digest, document, new_directory, read
from .recovery import proposed, rollback, validate_change


def _reason(record: dict) -> str | None:
    if (record.get("status") != "failed" or record.get("failed_stage") != "G3"
            or record.get("outcome") != "acceptance_failed"):
        return None
    folder = Path(record["directory"])
    verdict = json.loads(read(folder / "results/g3.json"))
    if verdict["passed"] or any(f["severity"] == "error" for f in
                                json.loads(read(folder / "results/diagnosis.json"))["findings"]):
        return None
    failed = [name for name, ok in verdict["checks"].items() if not ok]
    # Never act on missing evidence, a balance failure alone or a reversal of a physical boundary.
    numerical = any(name.startswith("residual_") or name == "inner_residuals" for name in failed)
    unsafe = any(name.endswith(("_direction", "_inlet_flow", "_inlet_mass", "_inlet_temperature"))
                 or name in ("temperature_envelope", "clock", "constant_materials") for name in failed)
    if not numerical or unsafe:
        return None
    codes = record.get("diagnostic_codes", [])
    return next((reason for code, reason in (
        ("divergence","divergence"), ("residual_stagnation","stagnation"), ("monitor_oscillation","oscillation"))
        if code in codes), "nonconvergence")


def run_with_retries(mesh, root, *, case, attempts, **kwargs):
    from ..simulation import simulate
    if type(attempts) is not int or attempts not in (1, 2):
        raise ValueError("Explicitly select one or two recovery attempts")
    if kwargs.get("pause_after") is not None or kwargs.get("resume_from") is not None:
        raise ValueError("A cold numerical retry cannot be combined with a checkpoint action")
    original = load_config(case)
    validate_v221(original)
    original_sha = original.sha256
    launcher = select_fluent(kwargs.get("exe"), kwargs.get("version", "V221"))
    initial_solver = digest(launcher)
    kwargs["exe"] = launcher
    audit = new_directory(Path(root) / "recovery")
    document(audit / "original.json", original.model_dump(mode="json"))
    current = original
    plan = {"original_sha256": original_sha, "max_retries": attempts, "runs": [], "changes": [],
            "solver_sha256": initial_solver, "mesh_sha256": original.mesh.sha256}
    document(audit / "request.json", plan)
    path = audit / "original.json"
    current_run = None
    for attempt in range(attempts + 1):
        try:
            if load_config(path).sha256 != current.sha256 or load_config(case).sha256 != original_sha:
                raise ValueError("Recovery candidate or source changed before execution")
            if digest(launcher) != initial_solver:
                raise ValueError("Solver changed before recovery")
            current_run = simulate(mesh, root, case=path, expected_solver_sha256=initial_solver,
                                   expected_case_sha256=current.sha256, **kwargs)
            if current_run.get("failed_stage") != "G0" and (
                    current_run.get("case_sha256") != current.sha256
                    or current_run.get("solver_sha256") != initial_solver
                    or current_run.get("mesh_sha256") != original.mesh.sha256):
                raise ValueError("The running grid, solver or configuration changed")
        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
            document(audit / "recovery.json", {**plan, "status": "interrupted", "selected_run": None,
                     "applied_to_source": False, "stop_reason": str(exc) or type(exc).__name__})
            raise
        closing = {"attempt":attempt,"run_id":current_run["run_id"],"case_sha256":current.sha256,
                   "status":current_run["status"],"failed_stage":current_run.get("failed_stage"),
                   "error":current_run.get("error")}
        plan["runs"].append(closing)
        document(audit / f"run-{attempt}.json", closing)
        reason = _reason(current_run)
        if not reason or attempt == attempts:
            break
        try:
            candidate = proposed(current, attempt=attempt + 1, reason=reason, enabled=True)
        except ValueError as exc:
            plan["stop_reason"] = str(exc)
            break
        validate_v221(candidate)
        change = validate_change(current, candidate)
        change.update(reason=reason, attempt=attempt + 1, previous_run=current_run["run_id"])
        document(audit / f"change-{attempt+1}.json", change)
        plan["changes"].append(change)
        current = candidate
        path = audit / f"candidate-{attempt+1}.json"
        document(path, current.model_dump(mode="json"))
    restored = rollback(load_config(audit / "original.json"), expected_sha256=original_sha)
    plan.update(status=current_run["status"], original_preserved=load_config(case).sha256 == original_sha,
                original_snapshot_sha256=digest(audit / "original.json"),
                rollback_sha256=restored.sha256, applied_to_source=False,
                selected_run=current_run["run_id"] if current_run["status"] == "passed" else None)
    document(audit / "recovery.json", plan)
    return {**current_run, "recovery_log":str(audit / "recovery.json"),
            "attempts_used":len(plan["changes"]), "original_preserved":plan["original_preserved"]}


def verify_recovery(directory: Path) -> dict:
    """Reconcile the immutable request, every cold run and the bounded change log."""
    from ..verification import verified_run, replay_rejection, _require, _RUN
    audit = Path(directory).resolve(strict=True)
    _require(_RUN.fullmatch(audit.name) and audit.parent.name == "recovery",
             "recovery directory under the original run root")
    root = audit.parent.parent
    plan = json.loads(read(audit / "recovery.json"))
    request = json.loads(read(audit / "request.json"))
    original = load_config(audit / "original.json")
    budget = request["max_retries"]
    _require(type(budget) is int and budget in (1, 2) and request["runs"] == request["changes"] == []
             and all(plan[k] == v for k, v in request.items() if k not in ("runs", "changes")),
             "original recovery request")
    _require(plan["applied_to_source"] is False and plan["original_preserved"] is True
             and plan["original_snapshot_sha256"] == digest(audit / "original.json")
             and original.sha256 == plan["original_sha256"] == plan["rollback_sha256"]
             and original.mesh.sha256 == plan["mesh_sha256"], "rollback snapshot")
    runs, changes = plan["runs"], plan["changes"]
    _require(1 <= len(runs) == len(changes) + 1 <= budget + 1, "attempt budget")
    candidate, receipts, ids = original, [], set()
    for i, item in enumerate(runs):
        name = item["run_id"]
        _require(_RUN.fullmatch(name) and name not in ids and (root / name).resolve().parent == root,
                 "unique recovery run directory")
        ids.add(name)
        folder = root / name
        record = json.loads(read(folder / "run-manifest.json"))
        _require(item == json.loads(read(audit / f"run-{i}.json"))
                 and item["attempt"] == i and item["case_sha256"] == candidate.sha256
                 and all(record.get(k) == item.get(k) for k in
                         ("run_id", "status", "case_sha256", "failed_stage", "error"))
                 and record["solver_sha256"] == plan["solver_sha256"]
                 and record["mesh_sha256"] == plan["mesh_sha256"], "cold run identity")
        if item["status"] == "passed":
            accepted = verified_run(folder)
            _require(i == len(runs)-1 and not accepted.manifest.get("resumed_from"), "terminal recovery")
            receipts.append({"run_id": name, "accepted": True, "case_sha256": accepted.case.sha256})
        else:
            receipts.append(replay_rejection(folder))
        if i < len(changes):
            reason = _reason({**record, "directory": str(folder)})
            expected = proposed(candidate, attempt=i+1, reason=reason, enabled=True)
            action = validate_change(candidate, expected)
            action.update(reason=reason, attempt=i+1, previous_run=name)
            _require(changes[i] == action == json.loads(read(audit / f"change-{i+1}.json"))
                     and load_config(audit / f"candidate-{i+1}.json").sha256 == expected.sha256,
                     "allowlisted relaxation update")
            candidate = expected
    last = runs[-1]
    _require(plan["status"] == last["status"] and plan["selected_run"] ==
             (last["run_id"] if last["status"] == "passed" else None), "recovery outcome")
    return {"audit_id": audit.name, "verified": True, "status": last["status"], "runs": receipts,
            "changes": changes, "max_retries": budget, "selected_run": plan["selected_run"],
            "original_sha256": original.sha256, "rollback_sha256": plan["rollback_sha256"],
            "applied_to_source": False, "log_sha256": digest(audit / "recovery.json")}
