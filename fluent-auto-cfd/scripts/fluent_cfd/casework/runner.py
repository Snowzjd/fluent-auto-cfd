"""One local, append-only existing Case calculation. Every solve uses a private Job."""

from __future__ import annotations

import math
import os
import re
import time
from hashlib import sha256
from pathlib import Path

from ..environment import select_fluent
from ..results import document
from ..runtime import run_fluent
from . import (
    caseio,
    evidence,
    fields,
    journal,
    lee_audit,
    model,
    phase_audit,
    pseudo,
    telemetry,
)
from .analysis import boiling_balance
from .model import Control, Request
from .phases import udf_hashes
from .storage import (
    SCHEMA,
    atomic,
    bound,
    fresh,
    identity,
    read_json,
    signature,
    snapshot,
)


def _write(folder: Path, text: str):
    path = folder / "run.jou"
    with path.open("x", encoding="ascii", newline="\n") as out:
        out.write(text)
    return path


def _inputs(case, data, info, udf_dir):
    result = {k: case if k.startswith("source.cas") else data for k in info["files"]}
    if info["case"]["udf"]:
        result.update({k: udf_dir / k for k in info["case"]["udf"]["files"]})
    return result


def _initial_source(source):
    return "../input/" + next(k for k in source["files"] if k.startswith("source.cas"))


def _guard_pair(original, observed, plan, stem):
    """Allow a measured V221 conversion only at its zero-iteration initial save.

    The accepted initial file then becomes the reference for every solve
    segment and the independent reopen. A later algorithm switch is invalid.
    """
    reference = original
    if (
        stem == "initial"
        and plan.get("convert") is True
        and plan["mode"] == "transient"
        and original["mode"] == "steady"
        and original["scheme"] == 24
        and observed["scheme"] == 20
        and not original["phases"]
        and all(
            item["format"] == "cff" and item["release"] == "V221" and item["build"] == 10213
            for item in (original, observed)
        )
    ):
        reference = {**original, "scheme": 20}
    caseio.guard(reference, observed, mode=plan["mode"])
    if (
        plan["mode"] == "steady"
        and "pseudo_time" in original
        and not plan.get("pseudo_time")
        and original["pseudo_time"] != observed.get("pseudo_time")
    ):
        raise ValueError("Unexpected change of preserved pseudo-time settings")


def _pair(folder, stem, original, plan, *, baseline=None):
    case_path = folder / (stem + ".cas.h5")
    data_path = folder / (stem + ".dat.h5")
    info = caseio.case_info(case_path)
    _guard_pair(baseline or original, info, plan, stem)
    if info["release"] != plan["release"]:
        raise ValueError("Saved Case release differs from the requested solver")
    return info, caseio.data_info(data_path, info)


def _check_controls(info, control, expected, plan):
    pseudo.validate(info, plan, control, saved=True)
    for key, new in (("pressure_relaxation", control.pressure), ("momentum_relaxation", control.momentum)):
        if not math.isclose(info[key], new if new is not None else expected[key], rel_tol=1e-9):
            raise ValueError(f"Solver did not retain requested {key}")
    if plan["mode"] == "transient" and not math.isclose(
        info["dt"], plan["dt"] / control.subdivisions, rel_tol=1e-10
    ):
        raise ValueError("Saved physical time-step differs from plan")


def _accepted(
    folder, source, req, plan, control, before, count, *, first, baseline, measure, paused, audit_mesh=None
):
    info = source["case"]
    text, solver = evidence.session(folder, plan["release"], info, experimental=req.experimental)
    grid = evidence.grid(text) if first else None
    if first and info["format"] == "legacy":
        baseline = caseio.case_info(folder / "baseline.cas.h5")
        caseio.guard(info, baseline, mode=info["mode"], allow_legacy=True)
    initial_fields = None
    import_errors = None
    transition = {}
    if first:
        start, initial = _pair(folder, "initial", info, plan, baseline=baseline)
        if plan.get("pseudo_time"):
            _check_controls(start, control, info, plan)
        if start["scheme"] != info["scheme"]:
            baseline = start
            transition = {"native_scheme_change": {"before": info["scheme"], "after": start["scheme"]}}
        if before and (
            not evidence.same_clock(initial, before) or initial["iteration"] != before["iteration"]
        ):
            raise ValueError("Initial Data differs from the supplied restart clock")
        if not before and (initial["iteration"] or initial["step"] or initial["time_s"]):
            raise ValueError("Unexpected initialization time or iteration count")
        if before and info["format"] == "cff":
            import_errors = fields.compare_pairs(
                folder.parent / "input" / "source", folder / "initial", start
            )
        if info["phases"]:
            initial_fields = fields.audit(
                folder / "initial.cas.h5", folder / "initial.dat.h5", start, measure=measure
            )
    else:
        initial = before
    final_info, final = _pair(folder, "final", info, plan, baseline=baseline)
    _check_controls(final_info, control, info, plan)
    parsed = evidence.parse(text, info, req, plan, control, initial, final, count=count, paused=paused)
    if audit_mesh is not None:
        current = lee_audit.sample(
            folder / "final.cas.h5",
            folder / "final.dat.h5",
            final_info,
            audit_mesh,
            native=parsed["records"][-1],
        )
        meta = current["fields"]
        transition["phase_monitor"] = phase_audit.entry(folder.name, final, current)
    else:
        meta = fields.audit(folder / "final.cas.h5", folder / "final.dat.h5", final_info, measure=measure)
    if final_info.get("phases") and final_info["phases"].get("rpi"):
        meta["rpi_walls"] = fields.rpi_walls(
            folder / "final.cas.h5", folder / "final.dat.h5", final_info, parsed["records"][-1]["heat_w"]
        )
    return {
        "initial": initial,
        "final": final,
        "fields": meta,
        "initial_fields": initial_fields,
        **transition,
        "import_field_error": import_errors,
        "solver": solver,
        "mesh": grid,
        "controls": control.model_dump(),
        **parsed,
    }, baseline


def _readback(folder, source, req, plan, baseline, last, setup):
    info = source["case"]
    text, solver = evidence.session(folder, plan["release"], info, experimental=req.experimental)
    result_info, saved = _pair(folder, "readback", info, plan, baseline=baseline)
    if plan.get("pseudo_time"):
        _check_controls(result_info, Control(**last["controls"]), info, plan)
    if not evidence.same_clock(saved, last["final"]) or saved["iteration"] != last["final"]["iteration"]:
        raise ValueError("Independent readback modified the clock")
    boundary_change = None
    try:
        report = evidence.parse_reopen(text, info, saved, last["records"][-1])
    except evidence.ReopenFluxError as exc:
        # Preserve the original tolerance failure. Only an unambiguous zero-step
        # VOF reconstruction can enter review rather than fail the entire archive.
        if (
            not lee_audit.supported(info)
            or not lee_audit.supported(result_info)
            or saved["time_s"] != last["final"]["time_s"]
        ):
            raise
        boundary_change = phase_audit.review_boundary_change(
            setup, folder, result_info, last["records"][-1], exc.report, exc.exceeded
        )
        if not boundary_change:
            raise
        report = exc.report
    errors = fields.compare(setup, folder, result_info)
    readback = {"solver": solver, "saved": saved, "report": report, "maximum_absolute_error": errors}
    if plan.get("pseudo_time"):
        readback["pseudo_time"] = result_info["pseudo_time"]
    if "mass_transfer_raw" in errors:
        bounds = last["fields"]["ranges"]["mass_transfer_raw"]
        peak = max(abs(bounds["min"]), abs(bounds["max"]))
        tolerance = max(1e-10, peak * 5e-8)
        if errors["mass_transfer_raw"] > tolerance:
            # A source reconstructed from the stored solution is not a
            # transported primary variable. Preserve its discrepancy and
            # require review instead of discarding primary-field evidence.
            readback.update(
                review="reconstructed_phase_source", source_tolerance=tolerance, source_peak=peak
            )
    if boundary_change:
        readback["boundary_reconstruction"] = boundary_change
        readback.setdefault("review", "reconstructed_boundary_flux")
    return readback


def _tracked(root, folder, names):
    return {f"{folder}/{name}": signature(bound(root, f"{folder}/{name}")) for name in names}


def _logs():
    return ["run.jou", "fluent.trn", "console.log", "execution.json", "resources.jsonl"]


def _outputs(first, legacy):
    names = ["final.cas.h5", "final.dat.h5"]
    if first:
        names.extend(["initial.cas.h5", "initial.dat.h5"])
        if legacy:
            names.append("baseline.cas.h5")
    return names


def _issue(req, plan, result):
    if not req.adaptive:
        return None
    if rule := plan.get("pseudo_time"):
        cause = model.reason(req, plan, result["rows"])
        scale = result["controls"]["pseudo_scale"]
        return cause if cause and pseudo.change(rule, scale, cause) != scale else None
    phase = result["fields"].get("phases", {})
    if phase.get("alpha_jump_max", 0) > req.max_alpha_jump:
        return "phase_jump"
    reason = model.reason(req, plan, result["records"])
    if (
        not reason
        and result["controls"]["subdivisions"] > 1
        and len(result["records"]) >= 3
        and all(r["residual_max_ratio"] <= 0.25 for r in result["records"][-3:])
    ):
        return "stable_window"
    return reason


def _review(req, result, previous):
    if result.get("native_early_stop"):
        if req.stop_on_target and _steady_targets(req, result):
            return None
        return "native_early_stop"
    if not req.boiling:
        return None
    start = (previous["fields"] if previous else result["initial_fields"])["phases"]
    for phase in (start, result["fields"]["phases"]):
        if "phase_mass_discrepancy_kg" in phase:
            scale = max(abs(phase["mixture_mass_kg"]), abs(phase["total_mass_kg"]))
            if abs(phase["phase_mass_discrepancy_kg"]) > req.storage_limit * scale:
                return "mixture_phase_mass_mismatch"
    balance = boiling_balance(start, result["fields"]["phases"], result["records"])
    if balance and (balance["normalized_difference"] or 0) > req.storage_limit:
        return "phase_storage_mismatch"
    return None


def _retry_plan(req, plan, info, control, done, used, retries, result, previous):
    """Retry an under-resolved physical step before admitting its fields to history."""
    if (
        not req.adaptive
        or plan["mode"] != "transient"
        or retries >= req.retries
        or _review(req, result, previous)
    ):
        return None
    cause = _issue(req, plan, result)
    if cause not in ("inner_target_missed", "global_courant", "phase_jump"):
        return None
    changed = model.adjust(plan, info, control, cause)
    effective = model.segment(req, plan, changed, done, used)[1]
    if effective == control:
        return None
    return cause, effective


def _duration_check(plan, source, done, clock):
    if plan["mode"] == "transient":
        start = source["restart"]["time_s"] if source["restart"] else 0.0
        duration = model.elapsed(plan, done)
        target = start + duration
        if target <= start or not math.isclose(
            clock["time_s"], target, abs_tol=max(32 * math.ulp(target), 1e-9 * duration), rel_tol=0
        ):
            raise ValueError("Saved physical time differs from the requested advancement")


def _steady_targets(req, last):
    return len(last["records"]) >= 3 and all(
        r["residual_max_ratio"] <= 1
        and r["net_fraction"] is not None
        and r["net_fraction"] <= req.mass_limit
        for r in last["records"][-3:]
    )


def _summary(req, plan, summary, readback):
    records = [r for part in summary for r in part["records"]]
    final = records[-1]
    steady = plan["mode"] == "steady"
    extra = {"continuation": req.continuation.model_dump()} if req.continuation else {}
    if rule := plan.get("pseudo_time"):
        extra["pseudo_time"] = {**rule, "last_scale": summary[-1]["controls"]["pseudo_scale"]}
    if schedule := plan.get("auto_time"):
        reached = sum(part["completed"] for part in summary) == plan["total"]
        extra["auto_time"] = {
            **schedule,
            "window_reached": reached,
            "native_goal_reached": (reached and schedule["purpose"] == "inherited")
            if schedule["purpose"] in ("limited", "inherited")
            else None,
        }
    return {
        **extra,
        "completed": sum(part["completed"] for part in summary),
        "saved_iterations": sum(len(part["rows"]) for part in summary),
        "final": summary[-1]["final"],
        "reopened": readback is not None,
        "residual_target_last": final["residual_max_ratio"] <= 1,
        "residual_target_all_steps": all(r["residual_max_ratio"] <= 1 for r in records)
        if not steady
        else None,
        "mass_target_last": final["net_fraction"] <= req.mass_limit
        if steady and final["net_fraction"] is not None
        else None,
        "mass_net_kg_s": final["mass_kg_s"]["Net"],
        "phase_inventory": summary[-1]["fields"].get("phases"),
        "engineering_acceptance": None,
        "experimental": req.experimental,
    }


def _check_sources(inputs, hashes):
    for name, original in inputs.items():
        signature(original, hashes[name])


def _copy_udf(udf, src, folder):
    for name, expected in udf.items():
        snapshot(src / name, folder / name, expected)


def _local_restart(source, checkpoint: str):
    """Return archive source -> per-session names for UDF auto-compilation."""
    if not source["case"]["udf"]:
        return {}
    if checkpoint == _initial_source(source):
        return {"input/" + n: n.replace("source.", "restart.", 1) for n in source["files"]}
    if not re.fullmatch(r"\.\./part-\d{4}/final\.cas\.h5", checkpoint):
        raise ValueError("Invalid checkpoint")
    return {checkpoint[3:].replace(".cas.", f".{ext}."): f"restart.{ext}.h5" for ext in ("cas", "dat")}


def assess(
    case, *, data=None, req=None, udf_dir=None, sha256_case=None, sha256_data=None, expected_udf=None
):
    """Resolve input identity and numerical controls once, without staging or launching."""
    req = req or Request()
    source = caseio.inspect(
        case,
        data,
        sha256_case=sha256_case,
        sha256_data=sha256_data,
        allow_renamed=req.allow_renamed_pair,
        clock_details=req.auto_time,
    )
    info = source["case"]
    plan = model.resolve(req, info, has_data=bool(data), restart=source["restart"])
    if plan["mode"] == "transient":
        start = source["restart"]["time_s"] if source["restart"] else 0.0
        if min(plan["dt"], plan.get("tail_s") or plan["dt"]) <= math.ulp(
            start + model.elapsed(plan, plan["total"])
        ):
            raise ValueError("Requested time step is too small for the restart clock")
    udf = udf_hashes(info, udf_dir)
    if expected_udf is not None and udf != expected_udf:
        raise ValueError("UDF sources changed since verification of the paused calculation")
    if set(udf) & source["files"].keys():
        raise ValueError("UDF and restart names collide")
    inputs = _inputs(case, data, source, udf_dir)
    bundle = {"schema": SCHEMA, "request": req.record(), "plan": plan, "source": source, "udf": udf}
    bundle["clock_format"] = journal.CLOCK_FORMAT
    return bundle, inputs


def plan_digest(bundle, journal_sha256, expected=None):
    digest = identity({"schema": "case-plan/v1", "bundle": bundle, "journal_sha256": journal_sha256})
    if expected is not None and (
        not isinstance(expected, str)
        or not re.fullmatch(r"[a-fA-F0-9]{64}", expected)
        or digest != expected.lower()
    ):
        raise ValueError(
            "Reviewed plan SHA-256 mismatch. Recheck the Case, Data, UDF and numerical controls"
        )
    return digest


def first_journal(bundle, *, expected=None):
    """Return a path-independent fingerprint for the reviewed inputs, settings and first journal."""
    source, plan = bundle["source"], bundle["plan"]
    control = Control(**plan["initial_control"])
    effective, control, count = model.segment(Request(**bundle["request"]), plan, control, 0, 0)
    text = journal.solve(source["case"], effective, control, source=_initial_source(source), count=count)
    digest = sha256(text.encode("ascii")).hexdigest()
    plan_id = plan_digest(bundle, digest, expected)
    return text, {
        "plan_sha256": plan_id,
        "journal_sha256": digest,
        "journal_lines": text.count("\n"),
        "first_segment": {
            "nominal_intervals": count,
            "physical_steps": count * control.subdivisions if plan["mode"] == "transient" else None,
            "dt_s": effective["dt"] / control.subdivisions if plan["mode"] == "transient" else None,
        },
    }


def _stage(output, bundle, inputs):
    digests = {**bundle["source"]["files"], **bundle["udf"]}
    root = fresh(output)
    staging = root / "input"
    staging.mkdir()
    for k, p in inputs.items():
        snapshot(p, staging / k, digests[k])
    document(root / "case-request.json", bundle)
    return root


def prepare(case, output, *, plan_sha256=None, **kwargs):
    bundle, inputs = assess(case, **kwargs)
    if plan_sha256 is not None:
        first_journal(bundle, expected=plan_sha256)
    return _stage(output, bundle, inputs), bundle, inputs


def preview(case, output=None, *, dry_run=False, show_journal=False, **kwargs):
    if dry_run == (output is not None):
        raise ValueError("Select either --dry-run or a new --output directory")
    bundle, inputs = assess(case, **kwargs)
    text, detail = first_journal(bundle)
    path = None
    if not dry_run:
        root = _stage(output, bundle, inputs)
        folder = root / "preview"
        folder.mkdir()
        _copy_udf(bundle["udf"], root / "input", folder)
        for ref, name in _local_restart(bundle["source"], _initial_source(bundle["source"])).items():
            snapshot(root / ref, folder / name, signature(root / ref))
        path = str(_write(folder, text))
    return {
        "status": "previewed" if dry_run else "prepared",
        "journal": path,
        "plan": bundle["plan"],
        "launched": False,
        "inputs_copied": not dry_run,
        **detail,
        **({"journal_text": text} if show_journal else {}),
    }


def _poll_state(root, folder, state, *, force=False):
    if (root / "stop.req").is_file():
        raise RuntimeError("Direct stop requested")
    if (root / "pause.req").is_file() and state["phase"] == "solving":
        (folder / "pause.req").touch(exist_ok=True)
        state["status"] = "saving"
    if not force and time.monotonic() - state.get("_tick", 0) < 1.0:
        return
    telemetry.update(state, folder)
    atomic(root, {k: v for k, v in state.items() if not k.startswith("_")})
    state["_tick"] = time.monotonic()


def _retryable(folder, exc):
    if not isinstance(exc, (RuntimeError, evidence.NumericalError)):
        return False
    if any(
        x in str(exc).lower() for x in ("timeout", "resource", "cleanup", "stop requested", "interrupted")
    ):
        return False
    if not (folder / "execution.json").is_file() or not (folder / "fluent.trn").is_file():
        return False
    record = read_json(folder / "execution.json")
    if record["cleanup_verified"] is not True:
        return False
    text = (folder / "fluent.trn").read_text(encoding="utf-8", errors="replace")
    if evidence._NUMERICAL.search(text):
        return True
    # A nonfinite residual can precede Fluent's diagnostic. Both the live
    # retry and the offline replay must be justified by the same evidence.
    try:
        for begin in evidence._BEGIN.finditer(text):
            stop = evidence._FLUX.search(text, begin.end())
            evidence.residuals(text[begin.end() : stop.start() if stop else None])
    except evidence.NumericalError:
        return True
    except ValueError:
        return False
    return False


def run(
    case,
    output,
    *,
    data=None,
    req=None,
    udf_dir=None,
    sha256_case=None,
    sha256_data=None,
    exe=None,
    on_run=None,
    plan_sha256=None,
    expected_udf=None,
):
    req = req or Request()
    root, bundle, inputs = prepare(
        case,
        output,
        data=data,
        req=req,
        udf_dir=udf_dir,
        sha256_case=sha256_case,
        sha256_data=sha256_data,
        plan_sha256=plan_sha256,
        expected_udf=expected_udf,
    )
    if on_run:
        on_run(root)
    source, plan, udf = bundle["source"], bundle["plan"], bundle["udf"]
    info = source["case"]
    state = {
        "status": "running",
        "completed": 0,
        "total": plan["total"],
        "phase": "preparing",
        "mode": plan["mode"],
        "host_logical_cpus": os.cpu_count(),
        "start_iteration": (source["restart"] or {}).get("iteration", 0),
    }
    if plan["mode"] == "transient":
        start = source["restart"]["time_s"] if source["restart"] else 0.0
        state.update(
            start_time_s=start, target_time_s=start + model.elapsed(plan, plan["total"]), physical_steps=0
        )
        if plan.get("auto_time"):
            state["auto_time"] = plan["auto_time"]
    atomic(root, state)
    try:
        solver = select_fluent(exe, plan["release"])
        solver_hash = signature(solver)
        input_hashes = {**source["files"], **udf}
        staged = {k: root / "input" / k for k in inputs}
        files = {
            "case-request.json": signature(root / "case-request.json"),
            **_tracked(root, "input", input_hashes),
        }
        control = Control(**plan["initial_control"])
        before = source["restart"]
        checkpoint = _initial_source(source)
        done = 0
        attempts = []
        accepted = []
        baseline = None
        measure = None
        audit_mesh = None
        if lee_audit.supported(info):
            audit_mesh = lee_audit.inventory(root / "input" / "source.cas.h5", info)
            measure = audit_mesh["volumes"]
        elif info["phases"] and info["format"] == "cff":
            measure = fields.measures(root / "input" / "source.cas.h5", info)
        native = {
            "timeout_s": req.timeout_s,
            "startup_s": req.startup_s,
            "stall_s": req.stall_s,
            "mode": plan["solver_mode"],
            "cores": req.cores,
            "as_invoker": True,
        }

        def execute(folder, text):
            if (root / "stop.req").is_file():
                raise RuntimeError("Direct stop requested")
            signature(solver, solver_hash)
            _check_sources(staged, input_hashes)
            if done:
                for name in ("final.cas.h5", "final.dat.h5"):
                    ref = f"{last_folder.name}/{name}"
                    signature(bound(root, ref), files[ref])
            folder.mkdir()
            _copy_udf(udf, root / "input", folder)
            local = _local_restart(source, checkpoint)
            for ref, name in local.items():
                snapshot(bound(root, ref), folder / name, files[ref])
                files[f"{folder.name}/{name}"] = files[ref]
            path = _write(folder, text)
            telemetry.clear(state)
            if folder.name == "reopen":
                for key in ("effective_dt_s", "inner_limit", "retry_reason"):
                    state.pop(key, None)
            state.update(session=folder.name, phase="reopening" if folder.name == "reopen" else "solving")
            atomic(root, {k: v for k, v in state.items() if not k.startswith("_")})
            run_fluent(solver, folder, path, poll=lambda: _poll_state(root, folder, state), **native)
            signature(solver, solver_hash)
            for k, v in udf.items():
                signature(folder / k, v)
            for ref, name in local.items():
                signature(folder / name, files[ref])

        last_folder = None
        retries = 0
        status = "completed"
        review = None
        used = 0
        while done < plan["total"]:
            effective, control, count = model.segment(req, plan, control, done, used)
            if plan["mode"] == "transient":
                state.update(
                    effective_dt_s=effective["dt"] / control.subdivisions, inner_limit=control.inner
                )
            elif control.pseudo_scale is not None:
                state.update(pseudo_scale=control.pseudo_scale)
            name = f"part-{len(attempts) + 1:04d}"
            folder = root / name
            text = journal.solve(info, effective, control, source=checkpoint, count=count)
            item = {"name": name, "source": checkpoint, "count": count, "controls": control.model_dump()}
            try:
                execute(folder, text)
                paused = (folder / "pause.req").exists()
                result, baseline = _accepted(
                    folder,
                    source,
                    req,
                    effective,
                    control,
                    before,
                    count,
                    first=not done,
                    baseline=baseline,
                    measure=measure,
                    paused=paused,
                    audit_mesh=audit_mesh,
                )
            except (ValueError, RuntimeError) as exc:
                next_control = model.segment(req, plan, model.adjust(plan, info, control), done, used)[1]
                if retries >= req.retries or next_control == control or not _retryable(folder, exc):
                    raise
                retries += 1
                item.update(verdict="rollback", reason="numerical_failure")
                attempts.append(item)
                files.update(_tracked(root, name, [*_logs(), *udf]))
                control = next_control
                telemetry.clear(state)
                state.update(phase="retrying", retry_reason="numerical_failure", retries=retries)
                atomic(root, {k: v for k, v in state.items() if not k.startswith("_")})
                continue
            files.update(
                _tracked(root, name, [*_logs(), *_outputs(not done, info["format"] == "legacy"), *udf])
            )
            retry = _retry_plan(
                req, plan, info, control, done, used, retries, result, accepted[-1] if accepted else None
            )
            if retry and not paused:
                cause, control = retry
                item.update(verdict="retry", reason=cause)
                attempts.append(item)
                retries += 1
                telemetry.clear(state)
                state.update(phase="retrying", retry_reason=cause, retries=retries)
                atomic(root, {k: v for k, v in state.items() if not k.startswith("_")})
                continue
            retries = 0
            done += result["completed"]
            _duration_check(plan, source, done, result["final"])
            if plan["mode"] == "transient":
                used += len(result["records"])
                state["physical_steps"] = used
                state["last_dt_s"] = result["records"][-1]["dt"]
            last_folder = folder
            checkpoint = "../" + name + "/final.cas.h5"
            review = _review(req, result, accepted[-1] if accepted else None)
            accepted.append(result)
            before = result["final"]
            cause = review or (_issue(req, plan, result) if done < plan["total"] else None)
            if cause and not review:
                control = model.adjust(plan, info, control, cause)
            item.update(verdict="saved", reason=cause, completed=result["completed"], paused=paused)
            attempts.append(item)
            telemetry.clear(state)
            state.pop("retry_reason", None)
            state.update(
                completed=done,
                checkpoint=name,
                last_clock=before,
                phase="checkpoint",
                retries=0,
                start_iteration=accepted[0]["initial"]["iteration"],
            )
            if "phase_monitor" in result:
                state["phase_monitor"] = result["phase_monitor"]
            atomic(root, {k: v for k, v in state.items() if not k.startswith("_")})
            if review:
                status = "review_required"
                break
            if done < plan["total"] and (root / "pause.req").is_file():
                status = "paused"
                break
            if req.stop_on_target and _steady_targets(req, result) and done < plan["total"]:
                status = "target_reached"
                break
        readback = None
        if status != "paused":
            folder = root / "reopen"
            execute(folder, journal.reopen(info, checkpoint))
            readback = _readback(folder, source, req, plan, baseline, accepted[-1], last_folder)
            files.update(_tracked(root, "reopen", [*_logs(), "readback.cas.h5", "readback.dat.h5", *udf]))
            if readback.get("review"):
                review = review or readback["review"]
                status = "review_required"
        _check_sources(inputs, input_hashes)
        _check_sources(staged, input_hashes)
        metrics = _summary(req, plan, accepted, readback)
        manifest = {
            "schema": SCHEMA,
            "status": status,
            "files": files,
            "attempts": attempts,
            "summary": metrics,
            "solver_sha256": solver_hash,
            "checkpoint": last_folder.name,
            "readback": readback,
            "geometry_sha256": (baseline or info)["geometry_sha256"],
            "boundary_sha256": info["boundary_sha256"],
            "physics_sha256": info["physics_sha256"],
        }
        document(root / "case-manifest.json", manifest)
        result = {
            "status": status,
            "phase": "finished",
            **{
                k: state[k]
                for k in (
                    "mode",
                    "total",
                    "start_iteration",
                    "host_logical_cpus",
                    "start_time_s",
                    "last_dt_s",
                )
                if k in state
            },
            "checkpoint": last_folder.name,
            **metrics,
            "manifest_sha256": signature(root / "case-manifest.json"),
            **({"plan_sha256": plan_sha256.lower()} if plan_sha256 is not None else {}),
        }
        if plan["mode"] == "transient":
            result.update(target_time_s=state["target_time_s"], physical_steps=used)
        if "phase_monitor" in state:
            result["phase_monitor"] = state["phase_monitor"]
        if review:
            result.update(passed=False, review=review)
        atomic(root, result)
        return {"output": str(root), **result}
    except Exception as exc:
        status = "stopped" if (root / "stop.req").exists() else "failed"
        result = {k: v for k, v in state.items() if not k.startswith("_")}
        result.update(status=status, error=str(exc), phase_at_exit=state["phase"], phase="finished")
        atomic(root, result)
        document(root / "case-failure.json", result)
        if status == "stopped" and str(exc) == "Direct stop requested":
            return {"output": str(root), "passed": False, **result}
        raise
