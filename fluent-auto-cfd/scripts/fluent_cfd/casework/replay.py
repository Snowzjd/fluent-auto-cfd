"""Deterministically replay local Case runs without launching a solver or a UDF."""

from __future__ import annotations

import re
from pathlib import Path

from . import caseio, fields, journal, model, runner
from .model import Control, Request
from .phases import udf_hashes
from .storage import SCHEMA, bound, canonical, directory, read_json, signature


def _same(left, right, label):
    if canonical(left) != canonical(right):
        raise ValueError(f"Recomputed {label} differs from the archived evidence")


def _verify_command(folder, plan, text, solver_sha, legacy_clock):
    if legacy_clock:
        text = journal.legacy_clock_text(text)
    if (folder / "run.jou").read_bytes() != text.encode("ascii"):
        raise ValueError("Journal does not match the closed numerical plan")
    receipt = read_json(folder / "execution.json")
    args = receipt["argv"]
    if (
        not args
        or not isinstance(args[0], str)
        or re.split(r"[/\\]", args[0])[-1].lower() != "fluent.exe"
        or args[1:] != [plan["solver_mode"], "-g", f"-t{plan['cores']}", "-i", "run.jou"]
        or not re.fullmatch(r"[0-9a-f]{64}", solver_sha)
    ):
        raise ValueError("Unexpected solver execution command")


def replay(path: Path, *, expected=None, plan_expected=None):
    root = directory(Path(path).resolve())
    mpath = bound(root, "case-manifest.json")
    digest = signature(mpath, expected)
    manifest = read_json(mpath)
    if manifest.get("schema") != SCHEMA or manifest["status"] not in (
        "paused",
        "completed",
        "target_reached",
        "review_required",
    ):
        raise ValueError("Expected a complete or explicitly paused existing-Case archive")
    files = manifest["files"]
    if not isinstance(files, dict) or len(files) > 100_000:
        raise ValueError("Invalid archive evidence inventory")
    for name, expected_hash in files.items():
        if not isinstance(expected_hash, str) or not re.fullmatch("[a-f0-9]{64}", expected_hash):
            raise ValueError("Missing or malformed Case evidence checksum")
        signature(bound(root, name), expected_hash)
    bundle = read_json(bound(root, "case-request.json"))
    if plan_expected is not None:
        runner.plan_digest(bundle, files["part-0001/run.jou"], plan_expected)
    legacy_clock = "clock_format" not in bundle
    if not legacy_clock and bundle["clock_format"] != journal.CLOCK_FORMAT:
        raise ValueError("Unrecognized Journal clock format")
    req = Request.model_validate(bundle["request"])
    if req.auto_time:
        _same(req.record(), bundle["request"], "automatic time controls")
    source = bundle["source"]
    if bundle.get("schema") != SCHEMA or "case-request.json" not in files:
        raise ValueError("Missing bound Case request")
    case = bound(root, "input/" + next((k for k in source["files"] if k.startswith("source.cas")), ""))
    data_name = next((k for k in source["files"] if k.startswith("source.dat")), None)
    data = bound(root, "input/" + data_name) if data_name else None
    actual = caseio.inspect(case, data, allow_renamed=True, clock_details=req.auto_time)
    # Only the isolated basename changed. The original Data reference is recorded in restart.
    if type(source.get("renamed_pair")) is not bool or (
        source["renamed_pair"] and not req.allow_renamed_pair
    ):
        raise ValueError("Missing explicit pair confirmation")
    actual["renamed_pair"] = source["renamed_pair"]
    # A v1 archive made before pseudo-time support has no such metadata.
    # Recompute its existing commands without adding a new adaptive method.
    # A new Coupled adaptive plan always needs that source evidence.
    if "pseudo_time" not in source["case"] and "pseudo_time" not in bundle["plan"]:
        actual["case"].pop("pseudo_time", None)
    _same(actual, source, "Case identity")
    info = source["case"]
    udf = udf_hashes(info, root / "input" if info["udf"] else None)
    _same(udf, bundle["udf"], "UDF sources")
    plan = model.resolve(req, info, has_data=data is not None, restart=source["restart"])
    _same(plan, bundle["plan"], "solve plan")
    expected_files = {"case-request.json", *("input/" + name for name in (*source["files"], *udf))}
    control = Control(**plan["initial_control"])
    before = source["restart"]
    checkpoint = runner._initial_source(source)
    baseline = None
    measure = fields.measures(case, info) if info["phases"] and info["format"] == "cff" else None
    parts = []
    attempts = manifest["attempts"]
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= 4000:
        raise ValueError("Invalid Case attempt list")
    done = 0
    used = 0
    review = None
    retries = 0
    for index, item in enumerate(attempts, 1):
        name = f"part-{index:04d}"
        folder = directory(root / name)
        effective, control, count = model.segment(req, plan, control, done, used)
        common = {"name": name, "source": checkpoint, "count": count, "controls": control.model_dump()}
        if count <= 0:
            raise ValueError("Extra solve session after target")
        text = journal.solve(info, effective, control, source=checkpoint, count=count)
        _verify_command(folder, plan, text, manifest["solver_sha256"], legacy_clock)
        for ref, local in runner._local_restart(source, checkpoint).items():
            signature(folder / local, files[ref])
            expected_files.add(f"{name}/{local}")
        expected_files.update(f"{name}/{k}" for k in (*runner._logs(), *udf))
        for k, v in udf.items():
            signature(folder / k, v)
        if item["verdict"] == "rollback":
            _same(item, {**common, "verdict": "rollback", "reason": "numerical_failure"}, "rollback")
            changed = model.segment(req, plan, model.adjust(plan, info, control), done, used)[1]
            if (
                retries >= req.retries
                or changed == control
                or index == len(attempts)
                or not runner._retryable(folder, RuntimeError("replay numerical evidence"))
            ):
                raise ValueError("Unverified numerical retry")
            control = changed
            retries += 1
            continue
        paused = item.get("paused", False)
        if type(paused) is not bool or (paused and index != len(attempts)):
            raise ValueError("Invalid pause provenance")
        expected_files.update(f"{name}/{k}" for k in runner._outputs(not done, info["format"] == "legacy"))
        result, baseline = runner._accepted(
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
        )
        retry = runner._retry_plan(
            req, plan, info, control, done, used, retries, result, parts[-1] if parts else None
        )
        if retry and not paused:
            cause, control = retry
            _same(item, {**common, "verdict": "retry", "reason": cause}, "physical-step retry")
            if index == len(attempts):
                raise ValueError("Missing retry session")
            retries += 1
            continue
        done += result["completed"]
        runner._duration_check(plan, source, done, result["final"])
        if plan["mode"] == "transient":
            used += len(result["records"])
        before = result["final"]
        checkpoint = "../" + name + "/final.cas.h5"
        review = runner._review(req, result, parts[-1] if parts else None)
        if review and index < len(attempts):
            raise ValueError("A segment requiring review was followed by another solver segment")
        cause = review or (runner._issue(req, plan, result) if done < plan["total"] else None)
        _same(
            item,
            {
                **common,
                "verdict": "saved",
                "reason": cause,
                "completed": result["completed"],
                "paused": paused,
            },
            "accepted solve segment",
        )
        if cause and not review:
            control = model.adjust(plan, info, control, cause)
        retries = 0
        parts.append(result)
    if not parts or manifest["checkpoint"] != name:
        raise ValueError("Missing accepted checkpoint")
    status = manifest["status"]
    if status != "review_required" and (status == "completed") != (done == plan["total"]):
        raise ValueError("Solve progress differs from the stated status")
    if status == "target_reached" and not (req.stop_on_target and runner._steady_targets(req, parts[-1])):
        raise ValueError("Unjustified early stop")
    readback = None
    if status != "paused":
        reopen = directory(root / "reopen")
        _verify_command(
            reopen, plan, journal.reopen(info, checkpoint), manifest["solver_sha256"], legacy_clock
        )
        for ref, local in runner._local_restart(source, checkpoint).items():
            signature(reopen / local, files[ref])
            expected_files.add(f"reopen/{local}")
        expected_files.update(
            f"reopen/{k}" for k in (*runner._logs(), "readback.cas.h5", "readback.dat.h5", *udf)
        )
        for k, v in udf.items():
            signature(reopen / k, v)
        readback = runner._readback(reopen, source, req, plan, baseline, parts[-1], folder)
        review = review or readback.get("review")
    if (status == "review_required") != bool(review):
        raise ValueError("Incorrect review status")
    if set(files) != expected_files:
        raise ValueError("Missing or unexpected manifest evidence")
    _same(readback, manifest["readback"], "independent reopen")
    summary = runner._summary(req, plan, parts, readback)
    _same(summary, manifest["summary"], "run metrics")
    for key in ("physics_sha256", "boundary_sha256", "geometry_sha256"):
        _same((baseline or info)[key], manifest[key], key)
    signature(mpath, digest)
    receipt = {
        "status": status,
        **summary,
        "verified": True,
        "manifest_sha256": digest,
        "integrity": "pinned" if expected else "self_consistency",
        "solver_started": False,
    }
    if plan["mode"] == "transient":
        start = source["restart"]["time_s"] if source["restart"] else 0.0
        receipt.update(physical_steps=used, target_time_s=start + model.elapsed(plan, plan["total"]))
    if plan_expected is not None:
        receipt["plan_sha256"] = plan_expected.lower()
    if review:
        receipt.update(review=review, passed=False)
    return {
        "receipt": receipt,
        "manifest": manifest,
        # Older v1 receipts predate optional duration and storage limits.
        # Supply the same validated defaults used to reconstruct the plan.
        "bundle": {**bundle, "request": req.record()},
        "parts": parts,
        "root": root,
        "next": control.model_dump(),
    }


def _continued_request(checked, change, cores):
    if checked["receipt"]["status"] != "paused":
        raise ValueError("Resume requires a verified paused calculation")
    bundle = checked["bundle"]
    if change.parent_manifest_sha256 != checked["receipt"]["manifest_sha256"]:
        raise ValueError("Continuation does not refer to this pause")
    plan = bundle["plan"]
    req = dict(bundle["request"], continuation=change)
    control = checked["next"]
    remaining = plan["total"] - checked["receipt"]["completed"]
    req.update(
        mode="inherit",
        initialize=None,
        allow_renamed_pair=False,
        pressure_relaxation=control["pressure"],
        momentum_relaxation=control["momentum"],
    )
    if cores is not None:
        req["cores"] = cores
    if plan["mode"] == "transient":
        used = checked["receipt"]["physical_steps"]
        done = checked["receipt"]["completed"]
        schedule = plan.get("auto_time")
        new_target = change.duration_s is not None or change.end_time_s is not None
        if new_target:
            # An explicit new endpoint supersedes the old native/pilot time selector.
            req.update(
                steps=None, duration_s=change.duration_s, end_time_s=change.end_time_s, time_resume=None
            )
        elif change.dt is not None:
            if schedule and schedule["fixed_physical_count"]:
                raise ValueError(
                    "The Case fixes a physical step count. To replace that target with a time, also supply --end-time or --duration"
                )
            # Retain the original physical goal even for an old manual step count.
            endpoint = req.get("end_time_s") or (
                schedule["window_end_s"] if schedule else checked["receipt"]["target_time_s"]
            )
            req.update(steps=None, duration_s=None, end_time_s=endpoint)
        elif req.get("end_time_s") is not None:
            # Resolve again from the saved physical clock, retaining the absolute goal.
            req.update(steps=None, duration_s=None)
        elif plan.get("duration_s") is not None:
            req.update(steps=None, duration_s=model.remaining_duration(plan, done))
        else:
            req.update(steps=remaining)
        if schedule and not new_target:
            req["time_resume"] = {
                "purpose": schedule["purpose"],
                "origin": schedule["origin"],
                "window_end_s": schedule["window_end_s"],
                "native_end_s": schedule["native_end_s"],
                "native_step": schedule["native_step"],
                "hint": schedule["case_step_hint"],
                "parent_manifest_sha256": checked["receipt"]["manifest_sha256"],
            }
        if change.dt is not None and req.get("max_dt") and change.dt > req["max_dt"]:
            raise ValueError("The requested continuation step exceeds the original --max-dt")
        req.update(
            max_steps=req["max_steps"] - used,
            dt=change.dt if change.dt is not None else plan["dt"],
            inner=control["inner"],
            initial_subdivisions=1 if change.dt is not None else control["subdivisions"],
        )
    else:
        if any(v is not None for v in (change.dt, change.duration_s, change.end_time_s)):
            raise ValueError("A steady pause cannot take transient controls")
        req.update(iterations=remaining)
        if rule := plan.get("pseudo_time"):
            req.update(
                pseudo_resume={
                    "reference": rule["reference"],
                    "next_scale": control["pseudo_scale"],
                    "length_option": rule["length_option"],
                    "parent_manifest_sha256": checked["receipt"]["manifest_sha256"],
                }
            )
    return Request(**req)


def resume(
    checked,
    output=None,
    *,
    exe=None,
    cores=None,
    trust_udf=False,
    dt=None,
    duration_s=None,
    end_time_s=None,
    dry_run=False,
    show_journal=False,
    plan_sha256=None,
    on_run=None,
):
    """Replan only at a saved checkpoint. All edits are included in the new plan digest."""
    if dry_run == (output is not None):
        raise ValueError("Choose --dry-run or a new --output directory")
    if show_journal and not dry_run:
        raise ValueError("--show-journal requires --dry-run")
    if dry_run and (plan_sha256 is not None or exe is not None):
        raise ValueError("--plan-sha256 and --fluent-exe apply to actual resume only")
    receipt = checked["receipt"]
    change = model.Continuation(
        parent_manifest_sha256=receipt["manifest_sha256"],
        dt=dt,
        duration_s=duration_s,
        end_time_s=end_time_s,
    )
    req = _continued_request(checked, change, cores)
    bundle = checked["bundle"]
    if bundle["udf"] and not trust_udf and not dry_run:
        raise ValueError("Review the archived sources and pass --trust-archived-udf to compile them again")
    cp = checked["manifest"]["checkpoint"]
    root = checked["root"]
    files = checked["manifest"]["files"]
    inputs = dict(
        case=root / cp / "final.cas.h5",
        data=root / cp / "final.dat.h5",
        req=req,
        udf_dir=(root / "input") if bundle["udf"] else None,
        sha256_case=files[f"{cp}/final.cas.h5"],
        sha256_data=files[f"{cp}/final.dat.h5"],
        expected_udf=bundle["udf"],
    )
    if dry_run:
        result = runner.preview(**inputs, dry_run=True, show_journal=show_journal)
        plan = result["plan"]
        result.update(
            continuation=change.model_dump(),
            requires_udf_trust=bool(bundle["udf"]),
            parent_integrity=receipt["integrity"],
        )
        if plan["mode"] == "transient":
            start = receipt["final"]["time_s"]
            duration = model.elapsed(plan, plan["total"])
            result["time_window"] = {
                "from_time_s": start,
                "previous_end_time_s": receipt["target_time_s"],
                "end_time_s": plan.get("end_time_s", start + duration),
                "duration_s": duration,
                "first_dt_s": result["first_segment"]["dt_s"],
                "previous_nominal_dt_s": bundle["plan"]["dt"],
                "previous_next_subdivisions": checked["next"]["subdivisions"],
                "remaining_step_budget": req.max_steps,
            }
        return result
    return runner.run(**inputs, output=output, exe=exe, plan_sha256=plan_sha256, on_run=on_run)


def verify_parent(checked, directory):
    """Recompute the child's source identity, requests and legal edits from the named parent."""
    child = checked["bundle"]
    change = Request(**child["request"]).continuation
    if not change:
        raise ValueError("No continuation link recorded for this archive")
    parent = replay(directory, expected=change.parent_manifest_sha256)
    request = _continued_request(parent, change, child["request"]["cores"])
    _same(child["request"], request.record(), "continuation controls")
    cp = parent["manifest"]["checkpoint"]
    files = parent["manifest"]["files"]
    expected = {f"source.{ext}.h5": files[f"{cp}/final.{ext}.h5"] for ext in ("cas", "dat")}
    _same(child["source"]["files"], expected, "continuation checkpoint files")
    _same(child["udf"], parent["bundle"]["udf"], "continuation UDF")
    return {
        **checked["receipt"],
        "parent_verified": True,
        "parent_manifest_sha256": change.parent_manifest_sha256,
        "parent_checkpoint": cp,
        "continuation": change.model_dump(),
    }
