"""Schedule frozen V221 cases serially and replay existing completion evidence."""

from __future__ import annotations

from ..physics.case import uses_pinned_grid

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from shutil import copyfile
from time import monotonic
from uuid import uuid4

import psutil

from ..config.models import CaseConfig
from ..environment import select_fluent
from ..mesh_input import bind_mesh
from ..results import digest, native_files, new_run_id
from ..simulation import simulate
from ..verification import verified_run
from .ledger import open_ledger
from .parameters import _parameters, _rows, expand_cases
from .resources import BatchBusy, batch_slot, resource_report, stop_reason, thresholds


_PLAN = "batch.json"
_SCHEMA = "fluent-auto-cfd/batch-v1"
_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
_MAX_RETRIES = 5
_CASE_DATA = ("final.cas.h5", "final.dat.h5")
_HARD_STOPS = {"evidence_invalid", "cleanup_unverified"}
_REPLAY_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, AttributeError)


def _safe(folder, *parts):
    path = folder.joinpath(*parts)
    if path.is_symlink() or path.is_junction() or path.resolve() != path.absolute():
        raise ValueError(f"Unsafe batch artifact path: {path}")
    return path


def _folder(directory):
    folder = Path(directory).absolute()
    if folder.is_symlink() or folder.is_junction() or folder.resolve() != folder:
        raise ValueError("Batch directory cannot be a linked path")
    return folder


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def _bytes(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=True, separators=(",", ":")) + "\n").encode()


def _object(path, raw=None):
    try:
        result = json.loads(path.read_bytes() if raw is None else raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid batch evidence JSON: {path}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected a batch evidence object at {path}")
    return result


def _entries(cases, rows):
    return [
        {"id": f"case-{index:04d}-{case.sha256[:12]}", "row": index, "parameters": row, "case_sha256": case.sha256}
        for index, (case, row) in enumerate(zip(cases, rows), start=1)
    ]


def create_batch(
    directory: Path, *, base: CaseConfig, parameters: list, rows: list[dict], mesh: Path,
    exe: Path | None = None, metadata: Path | None = None, version: str = "V221",
) -> dict:
    """Freeze validated cases, native mesh bytes and the selected solver identity."""
    if not isinstance(version, str) or version.upper() != "V221":
        raise ValueError("Batch execution is qualified for V221 only")
    checked = _parameters(parameters)
    rows = _rows(checked, rows)
    cases = expand_cases(base, checked, rows)
    mesh_binding = bind_mesh(mesh, metadata=metadata, expected_sha256=base.mesh.sha256)
    if mesh_binding["format"] == "fluent_msh" and mesh_binding["unit"] not in (None, "m"):
        raise ValueError("ASCII mesh must be in metres for V221 batch execution")
    solver = select_fluent(exe, "V221")
    solver_sha = digest(solver)
    suffix = ".msh.h5" if mesh_binding["format"] == "fluent_msh_h5" else ".msh"
    folder = _folder(directory)
    folder.mkdir(parents=True, exist_ok=False)
    _safe(folder, "runs").mkdir()
    inputs = _safe(folder, "inputs")
    inputs.mkdir()
    mesh_file = inputs / ("input" + suffix)
    copyfile(mesh_binding["path"], mesh_file)
    if digest(mesh_file) != mesh_binding["sha256"]:
        raise ValueError("Original mesh changed during the frozen batch copy")
    mesh_metadata = inputs / "mesh.json"
    _write(mesh_metadata, _bytes({"unit": mesh_binding["unit"], "mesh_sha256": mesh_binding["sha256"]}))
    entries = _entries(cases, rows)
    for entry, case in zip(entries, cases):
        location = _safe(folder, "cases", entry["id"])
        location.mkdir(parents=True)
        _write(location / "case.json", case.canonical())
    plan = {
        "schema": _SCHEMA, "base": base.model_dump(mode="json"),
        "parameters": [parameter.model_dump(mode="json") for parameter in checked], "cases": entries,
        "mesh": {"sha256": mesh_binding["sha256"], "file": mesh_file.name, "format": mesh_binding["format"],
                 "unit": mesh_binding["unit"], "metadata_sha256": digest(mesh_metadata)},
        "solver": {"path": str(solver), "sha256": solver_sha, "version": "V221"},
    }
    plan_path = folder / _PLAN
    _write(plan_path, _bytes(plan))
    with open_ledger(folder, digest(plan_path), create=True) as ledger:
        ledger.event("created", case_count=len(entries))
    return inspect_batch(folder)


def _read_plan(folder):
    path = _safe(folder, _PLAN)
    raw = path.read_bytes()
    plan = _object(path, raw)
    if plan.get("schema") != _SCHEMA:
        raise ValueError("Unsupported frozen batch plan schema")
    if not isinstance(plan.get("cases"), list) or any(not isinstance(row, dict) for row in plan["cases"]):
        raise ValueError("Invalid frozen batch cases")
    base = CaseConfig.model_validate(plan["base"], strict=True)
    parameters = _parameters(plan["parameters"])
    rows = _rows(parameters, [entry.get("parameters") for entry in plan["cases"]])
    cases = expand_cases(base, parameters, rows)
    if _entries(cases, rows) != plan["cases"]:
        raise ValueError("Frozen batch cases disagree with the approved parameter rows")
    mesh, metadata = _check_inputs(folder, plan)
    exe = _solver_file(plan)
    if plan["mesh"]["sha256"] != base.mesh.sha256:
        raise ValueError("Frozen native mesh differs from the case")
    for entry in plan["cases"]:
        _case_file(folder, entry)
    return plan, sha256(raw).hexdigest(), (mesh, metadata, exe)


def _check_inputs(folder, plan):
    native = plan["mesh"]
    if native["file"] not in ("input.msh", "input.msh.h5"):
        raise ValueError("Invalid frozen mesh entry")
    mesh = _safe(folder, "inputs", native["file"])
    metadata = _safe(folder, "inputs", "mesh.json")
    if digest(metadata) != native["metadata_sha256"]:
        raise ValueError("Frozen mesh metadata SHA-256 mismatch")
    binding = bind_mesh(mesh, metadata=metadata, expected_sha256=native["sha256"])
    if binding["format"] != native["format"] or binding["unit"] != native["unit"]:
        raise ValueError("Frozen mesh format or unit changed")
    return mesh, metadata


def _solver_file(plan, *, require_current=False):
    launcher = plan["solver"]
    signature = launcher["sha256"]
    exe = Path(launcher["path"])
    if (launcher["version"] != "V221" or not exe.is_absolute() or not isinstance(signature, str)
            or not re.fullmatch(r"[0-9a-f]{64}", signature)):
        raise ValueError("Invalid frozen solver identity")
    if require_current:
        try:
            matches = exe.resolve(strict=True) == exe and digest(exe) == signature
        except (OSError, ValueError) as exc:
            raise ValueError("Frozen solver executable is missing or invalid") from exc
        if not matches:
            raise ValueError("Frozen solver SHA-256 or executable path mismatch")
    return exe


def _case_file(folder, entry):
    path = _safe(folder, "cases", entry["id"], "case.json")
    if digest(path) != entry["case_sha256"]:
        raise ValueError(f"Frozen case SHA-256 mismatch: {entry['id']}")
    return path


def _native_inventory(folder):
    root = _safe(folder, "runs")
    if not root.is_dir():
        raise ValueError("Missing shared native run directory")
    names = set()
    for path in root.iterdir():
        if _RUN.fullmatch(path.name) is None or not _safe(root, path.name).is_dir():
            raise ValueError(f"Unsafe or unrecognized native run directory: {path}")
        names.add(path.name)
    return names


def _inventory_hash(names):
    return {"count": len(names), "sha256": sha256(_bytes(sorted(names))).hexdigest()}


def _owned_run(folder, relative):
    if relative is None:
        return None
    if type(relative) is not str or not relative.startswith("runs/") or _RUN.fullmatch(relative[5:]) is None:
        raise ValueError("Unsafe native run receipt path in batch ledger")
    path = _safe(folder, "runs", relative[5:])
    if not path.is_dir():
        raise ValueError("Previously audited native run is missing")
    return path


def _read_manifest(path):
    if path is None:
        return None
    manifest_path = _safe(path, "run-manifest.json")
    if not manifest_path.exists() or not manifest_path.stat().st_size:
        return None
    return _object(manifest_path)


def _verified_receipt(folder, path, entry, plan):
    filename = _safe(path, "run-manifest.json")
    before = digest(filename)
    verified = verified_run(path)
    if (
        verified.folder != path or verified.case.sha256 != entry["case_sha256"]
        or verified.case.mesh.sha256 != plan["mesh"]["sha256"]
        or verified.manifest.get("solver_sha256") != plan["solver"]["sha256"]
        or verified.manifest.get("status") != "passed"
        or digest(filename) != before
    ):
        raise ValueError(f"Native completion does not match frozen batch identities: {entry['id']}")
    result_hashes = native_files(_safe(path, "results"), *_CASE_DATA)
    if result_hashes != verified.g3["files"]:
        raise ValueError(f"Native result SHA-256 differs from verified G4 evidence: {entry['id']}")
    return {
        "run_directory": path.relative_to(folder).as_posix(), "manifest_sha256": before,
        "native_files": result_hashes, "case_sha256": entry["case_sha256"],
        "mesh_sha256": plan["mesh"]["sha256"], "solver_sha256": plan["solver"]["sha256"],
    }


def _elapsed(attempt, path):
    started = datetime.fromisoformat(attempt["started_at"])
    if started.tzinfo is None:
        raise ValueError("Batch attempt timestamp needs a timezone")
    if path is not None and (path / "run-manifest.json").is_file():
        finish = datetime.fromtimestamp((path / "run-manifest.json").stat().st_mtime, timezone.utc)
        return max(0.0, (finish - started).total_seconds()), "recovered_manifest_timestamp"
    return max(0.0, (datetime.now(timezone.utc) - started).total_seconds()), "interruption_observed"


def _attempt_detail(folder, path, entry, plan):
    return {
        "run_directory": path.relative_to(folder).as_posix() if path else None,
        "case_sha256": entry["case_sha256"], "mesh_sha256": plan["mesh"]["sha256"],
        "solver_sha256": plan["solver"]["sha256"],
    }


def _blocked_evidence(path, detail, exc):
    detail.update(native_claimed_status="passed", stop_reason="evidence_invalid",
                  replay_error=str(exc) or type(exc).__name__, replay_exception=type(exc).__name__)
    try:
        detail["manifest_sha256"] = digest(_safe(path, "run-manifest.json"))
    except (ValueError, OSError):
        detail["manifest_sha256"] = None
    return "blocked", detail, "evidence_invalid"


def _conclude(folder, path, entry, plan, manifest, *, unfinished=False):
    detail = _attempt_detail(folder, path, entry, plan)
    if manifest is not None:
        matches = manifest.get("run_id") == path.name and manifest.get("command") == "simulate"
        if manifest.get("status") == "passed":
            try:
                if not matches:
                    raise ValueError("Unexpected native manifest identity in batch attempt")
                return "passed", _verified_receipt(folder, path, entry, plan), None
            except _REPLAY_ERRORS as exc:
                return _blocked_evidence(path, detail, exc)
        if not matches:
            raise ValueError("Unexpected native manifest identity in batch attempt")
        if manifest.get("status") != "failed":
            raise ValueError("Unexpected native status in batch attempt")
        if any(manifest[key] != detail[key] for key in ("case_sha256", "mesh_sha256", "solver_sha256") if key in manifest):
            raise ValueError("Failed native run disagrees with frozen batch identities")
        detail.update(manifest_sha256=digest(path / "run-manifest.json"), failed_stage=manifest.get("failed_stage"))
        message = str(manifest.get("error") or "Native case execution failed")
        reason = stop_reason(message, path)
        if reason == "interrupted" or (reason != "cleanup_unverified" and manifest.get("exception") == "KeyboardInterrupt"):
            return "interrupted", {**detail, "error": message, "stop_reason": "interrupted"}, "interrupted"
        if reason:
            return "blocked", {**detail, "error": message, "stop_reason": reason}, reason
        return "failed", {**detail, "error": message}, None
    if unfinished:
        return "interrupted", {**detail, "error": "No complete native manifest at recovery"}, None
    return "failed", {**detail, "error": "No complete native manifest after execution"}, None


def _inventory(folder, plan, ledger, *, recover):
    entries = {entry["id"]: entry for entry in plan["cases"]}
    history = {ident: [] for ident in entries}
    recovered_stop = None
    recorded = ledger.attempts()
    paths, owned = {}, set()
    active = [row for row in recorded if row["status"] == "running"]
    if len(active) > 1:
        raise ValueError("Multiple unclosed native attempts in a serial batch")
    for attempt in recorded:
        if attempt["status"] == "running":
            continue
        path = _owned_run(folder, attempt["detail"].get("run_directory"))
        if path is not None:
            if path.name in owned:
                raise ValueError("One native run was assigned to multiple attempts")
            owned.add(path.name)
        paths[attempt["case_id"], attempt["number"]] = path
    actual = _native_inventory(folder)
    unassigned = actual - owned
    if (not active and unassigned) or len(unassigned) > 1 or owned - actual:
        raise ValueError("Ambiguous or untracked native run folders in the shared batch directory")
    if active and active[0]["detail"].get("run_inventory") != _inventory_hash(owned):
        raise ValueError("Native run inventory does not match the interrupted attempt allocation")
    if active:
        reserved = active[0]["detail"].get("reserved_run_id")
        if reserved is not None and (not isinstance(reserved,str) or not _RUN.fullmatch(reserved)
                                     or reserved in owned or (unassigned and unassigned != {reserved})):
            raise ValueError("Unfinished attempt does not own the reserved native run ID")

    for attempt in recorded:
        if attempt["case_id"] not in entries:
            raise ValueError("Batch ledger contains an unknown case")
        entry = entries[attempt["case_id"]]
        prior = history[entry["id"]]
        if attempt["number"] != len(prior) + 1 or (prior and prior[-1]["status"] in ("passed", "running")):
            raise ValueError(f"Unexpected batch attempt sequence for {entry['id']}")
        if attempt["status"] == "running":
            path = _safe(folder, "runs", next(iter(unassigned))) if unassigned else None
        else:
            path = paths[entry["id"], attempt["number"]]
        detail = attempt["detail"]
        if path is not None and detail.get("reserved_run_id",path.name) != path.name:
            raise ValueError("Native receipt does not match the reserved run identifier")
        if attempt["status"] == "passed":
            if path is None:
                raise ValueError("Previously accepted native run is missing")
            verified = _verified_receipt(folder, path, entry, plan)
            if any(detail.get(key) != value for key, value in verified.items()):
                raise ValueError("Previously accepted native evidence changed")
        elif attempt["status"] == "running" and recover:
            try:
                native = _read_manifest(path)
            except ValueError as exc:
                if path is None or not isinstance(exc.__cause__, (UnicodeError, json.JSONDecodeError)):
                    raise
                native = None
            status, detail, stopped = _conclude(folder, path, entry, plan, native, unfinished=True)
            recovered_stop = stopped
            elapsed, basis = _elapsed(attempt, path)
            detail["elapsed_basis"] = basis
            if "reserved_run_id" in attempt["detail"]:
                detail["reserved_run_id"] = attempt["detail"]["reserved_run_id"]
            ledger.finish(attempt, status, elapsed, detail)
            ledger.event("recovered", case_id=entry["id"], attempt=attempt["number"], status=status, stop_reason=stopped)
            attempt = next(row for row in ledger.attempts()
                           if (row["case_id"], row["number"]) == (attempt["case_id"], attempt["number"]))
        elif attempt["status"] != "running":
            if detail.get("manifest_sha256") is not None and (
                path is None or digest(_safe(path, "run-manifest.json")) != detail["manifest_sha256"]
            ):
                raise ValueError("Failed or stopped native manifest changed since execution")
        prior.append(attempt)
    return history, recovered_stop


def _hard_stop(history):
    for rows in history.values():
        if rows and rows[-1]["status"] == "blocked":
            attempt = rows[-1]
            reason = attempt["detail"].get("stop_reason")
            if reason in _HARD_STOPS:
                return reason, attempt["case_id"]
    return None, None


def _supervisor():
    try:
        process = psutil.Process()
        return {"pid": process.pid, "creation_time_s": process.create_time()}
    except (OSError, psutil.Error):
        return None


def _activity(events, active):
    begin = next((event for event in reversed(events)
                  if event["kind"] == "execution_requested" and event["at"] <= active["started_at"]), None)
    if begin is None:
        return "unknown"
    detail = begin["detail"]
    invocation = detail.get("invocation")
    owner = detail.get("supervisor")
    if not isinstance(invocation, str) or not isinstance(owner, dict):
        return "unknown"
    if any(event["kind"] == "supervisor_released" and event["detail"].get("invocation") == invocation for event in events):
        return "inactive"
    pid, created = owner.get("pid"), owner.get("creation_time_s")
    if type(pid) is not int or pid <= 0 or type(created) not in (int, float) or not isfinite(created) or created <= 0:
        return "unknown"
    try:
        process = psutil.Process(pid)
        return "active" if process.create_time() == created and process.is_running() else "inactive"
    except psutil.NoSuchProcess:
        return "inactive"
    except (OSError, psutil.Error):
        return "unknown"


@contextmanager
def _execution(ledger, **request):
    invocation = uuid4().hex
    ledger.event("execution_requested", invocation=invocation, supervisor=_supervisor(), **request)
    try:
        yield invocation
    except BaseException:
        try:
            ledger.event("supervisor_released", invocation=invocation)
        except Exception:
            # Keep the original failure when the storage itself is unavailable.
            pass
        raise


def _summary(folder, plan, plan_sha, ledger, history, *, status=None, reason=None):
    cases = []
    for entry in plan["cases"]:
        attempts = history[entry["id"]]
        latest = attempts[-1] if attempts else None
        state = latest["status"] if latest else "pending"
        cases.append({
            **entry, "status": state, "attempts": attempts,
            "run_directory": latest["detail"].get("run_directory") if latest else None,
            "elapsed_s": round(sum(row.get("elapsed_s") or 0.0 for row in attempts), 6),
        })
    states = {case["status"] for case in cases}
    events = ledger.events()
    active = next((rows[-1] for rows in history.values() if rows and rows[-1]["status"] == "running"), None)
    activity = _activity(events, active) if active else None
    if status is None:
        if states == {"passed"}:
            status = "passed"
        elif active:
            status = {"active": "running", "inactive": "recovery_required", "unknown": "unclosed"}[activity]
        elif (blocked_reason := _hard_stop(history)[0]) is not None:
            status, reason = "blocked", blocked_reason
        elif events and events[-1]["kind"] in ("paused", "blocked", "failed"):
            status = events[-1]["kind"]
            reason = events[-1]["detail"].get("reason")
        elif "failed" in states and not states.intersection({"pending", "interrupted", "blocked"}):
            status = "failed"
        else:
            status = "ready"
    result = {
        "directory": str(folder), "plan_sha256": plan_sha, "status": status,
        "passed": status == "passed", "mesh_sha256": plan["mesh"]["sha256"],
        "solver_sha256": plan["solver"]["sha256"], "cases": cases, "events": events,
    }
    if reason:
        result["reason"] = reason
    if active:
        result.update(reporting="unclosed_attempt", supervisor_activity=activity,
                      active_attempt={"case_id": active["case_id"], "number": active["number"]})
    return result


def inspect_batch(directory: Path) -> dict:
    """Read batch audit state and independently verify every accepted run."""
    folder = _folder(directory)
    plan, plan_sha, _ = _read_plan(folder)
    with open_ledger(folder, plan_sha) as ledger:
        history, _ = _inventory(folder, plan, ledger, recover=False)
        return _summary(folder, plan, plan_sha, ledger, history)


def _eligible(rows, retries):
    if not rows:
        return True
    status = rows[-1]["status"]
    failures = sum(row["status"] == "failed" for row in rows)
    return (status == "interrupted" or (status == "blocked" and rows[-1]["detail"].get("stop_reason") not in _HARD_STOPS)
            or (status == "failed" and failures <= retries))


def _attempt(folder, plan, entry, ledger, history, limits, invocation):
    number = len(history) + 1
    if number > 999999:
        raise ValueError("Batch attempt number exceeds the audit namespace")
    location = _safe(folder, "runs")
    before = _native_inventory(folder)
    reserved = new_run_id()
    if reserved in before:
        raise ValueError("Reserved native run ID already exists")
    started = ledger.start(entry["id"], number, inventory=_inventory_hash(before),
                           reserved_run_id=reserved,invocation=invocation)
    if started is None:
        return "pause_requested"
    mesh, metadata = _check_inputs(folder, plan)
    exe = _solver_file(plan, require_current=True)
    case = _case_file(folder, entry)
    clock = monotonic()
    try:
        returned = simulate(
            mesh, location, case=case, exe=exe, metadata=metadata, version=plan["solver"]["version"], limits=limits,
            expected_sha256=plan["mesh"]["sha256"], expected_solver_sha256=plan["solver"]["sha256"],
            expected_case_sha256=entry["case_sha256"], reserved_run_id=reserved,
        )
    except KeyboardInterrupt:
        returned = None
        interrupted = True
        raised = None
    except (OSError, ValueError, RuntimeError) as exc:
        returned = None
        interrupted = False
        raised = exc
    else:
        interrupted = False
        raised = None
    _check_inputs(folder, plan)
    _solver_file(plan, require_current=True)
    _case_file(folder, entry)
    after = _native_inventory(folder)
    added = after - before
    if before - after or (added and added != {reserved}):
        raise ValueError("Native run inventory changed unexpectedly during the active attempt")
    path = _safe(location, next(iter(added))) if added else None
    manifest = _read_manifest(path)
    if not interrupted and raised is None and (
        manifest is None or not isinstance(returned, dict) or returned.get("run_id") != manifest.get("run_id")
        or returned.get("status") != manifest.get("status")
    ):
        exc = ValueError("Simulation return disagrees with native run manifest")
        if not manifest or manifest.get("status") != "passed":
            raise exc
        status, detail, stopped = _blocked_evidence(path, _attempt_detail(folder, path, entry, plan), exc)
    else:
        status, detail, stopped = _conclude(folder, path, entry, plan, manifest, unfinished=interrupted)
    if raised is not None and manifest is None:
        detail["error"] = str(raised) or type(raised).__name__
        stopped = stop_reason(detail["error"], path)
        if stopped is not None:
            status = "interrupted" if stopped == "interrupted" else "blocked"
            detail["stop_reason"] = stopped
    if interrupted:
        stopped = stopped or "interrupted"
    detail["reserved_run_id"] = reserved
    detail["elapsed_basis"] = "supervisor_monotonic"
    ledger.finish(started, status, round(monotonic() - clock, 6), detail)
    return stopped


def run_batch(
    directory: Path, *, max_cases: int | None = None, retry_failed: int = 0,
    limits: dict | None = None, resources: dict | None = None,
) -> dict:
    """Replay, run eligible cases one at a time, and preserve every attempt."""
    if max_cases is not None and (type(max_cases) is not int or max_cases <= 0):
        raise ValueError("max_cases must be a positive attempt budget")
    if type(retry_failed) is not int or not 0 <= retry_failed <= _MAX_RETRIES:
        raise ValueError(f"retry_failed must be between 0 and {_MAX_RETRIES}")
    if limits is not None and (
        not isinstance(limits, dict) or limits.keys() - {"timeout_s", "startup_s", "stall_s"}
        or any(type(x) not in (float, int) or not isfinite(x) or x <= 0 for x in limits.values())
    ):
        raise ValueError("Invalid native session time limits")
    thresholds(resources)
    folder = _folder(directory)
    try:
        with batch_slot():
            plan, plan_sha, _ = _read_plan(folder)
            _solver_file(plan, require_current=True)
            with open_ledger(folder, plan_sha) as ledger:
                history, recovered_stop = _inventory(folder, plan, ledger, recover=True)
                unresolved, case_id = _hard_stop(history)
                if reason := unresolved or recovered_stop:
                    status = "paused" if reason == "interrupted" else "blocked"
                    ledger.event(status, reason=reason, case_id=case_id, new_attempts=0)
                    return _summary(folder, plan, plan_sha, ledger, history, status=status, reason=reason)
                with _execution(ledger, max_cases=max_cases, retry_failed=retry_failed, limits=limits, resources=resources) as invocation:
                    count, stop, reason = 0, None, None
                    for entry in plan["cases"]:
                        case_id = entry["id"]
                        while _eligible(history[case_id], retry_failed):
                            if max_cases is not None and count >= max_cases:
                                stop, reason = "paused", "attempt_budget"
                                break
                            # Same pinned-grid resource policy as single-run preflight.
                            try:
                                measured = resource_report(folder, double_pipe=uses_pinned_grid(plan["mesh"]["sha256"]),
                                                           options=resources)
                            except (OSError, RuntimeError) as exc:
                                measured = {"ok": False, "error": str(exc)}
                            ledger.event("resource_check", case_id=case_id, report=measured)
                            if not measured["ok"]:
                                stop, reason = "blocked", "resource"
                                break
                            blocked = _attempt(folder, plan, entry, ledger, history[case_id], limits, invocation)
                            if blocked == "pause_requested":
                                stop, reason = "paused", "operator_request"
                                break
                            count += 1
                            history[case_id] = [row for row in ledger.attempts() if row["case_id"] == case_id]
                            if blocked:
                                stop, reason = ("paused" if blocked == "interrupted" else "blocked"), blocked
                                break
                        if stop:
                            break
                    if stop is None:
                        stop = "passed" if all(rows and rows[-1]["status"] == "passed" for rows in history.values()) else "failed"
                    ledger.event(stop, reason=reason, new_attempts=count)
                    return _summary(folder, plan, plan_sha, ledger, history, status=stop, reason=reason)
    except BatchBusy as exc:
        return {"directory": str(folder), "status": "blocked", "passed": False, "reason": "slot_busy", "error": str(exc)}


def request_pause(directory: Path) -> dict:
    """Stop at the next allocation boundary, without killing an active native session."""
    folder = _folder(directory)
    _, plan_sha, _ = _read_plan(folder)
    with open_ledger(folder, plan_sha) as ledger:
        with ledger.connection:
            ledger.connection.execute("BEGIN IMMEDIATE")
            events = ledger.events()
            active = [a for a in ledger.attempts() if a["status"] == "running"]
            if len(active) != 1 or _activity(events,active[0]) != "active":
                raise ValueError("No confirmed active batch attempt to pause")
            start = next(e for e in reversed(events) if e["kind"] == "execution_requested")
            invocation = start["detail"]["invocation"]
            prior = any(event["kind"]=="pause_requested" and
                        event["detail"].get("invocation")==invocation for event in events)
            if not prior:
                ledger.event("pause_requested",invocation=invocation,after_case_id=active[0]["case_id"],
                             attempt=active[0]["number"])
            return {"status":"pause_requested", "plan_sha256":plan_sha, "after_case_id":active[0]["case_id"],
                    "already_requested":prior, "active_solver_terminated":False}
