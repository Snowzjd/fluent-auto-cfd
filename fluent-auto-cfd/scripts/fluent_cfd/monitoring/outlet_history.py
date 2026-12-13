"""Read hash-bound outlet warning history across the executed checkpoint chain."""
from __future__ import annotations

import json
from math import isclose

from ..physics.solution_plan import segments
from ..results import read, read_bound
from .checkpoint import from_reference
from .diagnosis import _FLOW_TIME, _RECENT_STEPS, _backflow_trace, backflow_summary


def _prefix_sources(run, folder, parts, reference):
    from ..verification import _require, _within

    registry = run.manifest["evidence"]
    lineage = json.loads(read_bound(_within(folder, "lineage.json"), registry["lineage.json"]))
    _require(lineage == reference, "outlet history resume provenance")
    info = json.loads(read_bound(_within(folder, "preflight.json"), registry["preflight.json"]))
    _require(info["solver_sha256"] == run.manifest["solver_sha256"], "outlet history solver identity")
    from_reference(reference, root=folder.parent, case=run.case, info=info, zones=run.zones)

    sources = {}
    while reference:
        owner = _within(folder.parent, reference["run_id"])
        receipts = _within(owner, "checkpoints")
        stop = reference["completed"]
        endpoint = _within(receipts, f"cp-{stop:08d}.json")
        record = json.loads(read_bound(endpoint, reference["receipt_sha256"]))
        reference = record.get("resumed_from")
        start = reference["completed"] if reference else 0
        for part in parts:
            if not start < part.stop <= stop:
                continue
            receipt = _within(receipts, f"cp-{part.stop:08d}.json")
            bound = record if part.stop == stop else json.loads(read(receipt))
            _require(part.stop not in sources and bound["run_id"] == owner.name
                     and bound["completed"] == part.stop and bound["input"] == part.source
                     and bound["case_sha256"] == run.case.sha256
                     and bound["mesh_sha256"] == run.case.mesh.sha256
                     and bound["solver_sha256"] == run.manifest["solver_sha256"]
                     and bound.get("resumed_from") == reference, "outlet history segment ownership")
            sources[part.stop] = owner, bound["evidence"]["fluent.trn"], f"checkpoints/{receipt.name}"
    return sources


def outlet_history(run):
    """Return the ordered transcript and proof of complete step coverage."""
    from ..verification import _within

    folder = run.folder.resolve()
    parts = segments(run.case)
    transient = run.case.control.mode == "transient"
    planned = parts[-1].stop
    expected = run.g3.get("step" if transient else "iteration")
    registry = run.manifest.get("evidence", {})
    sources, reasons = {}, []
    resume_stop = 0
    if "resumed_from" in run.manifest:
        reference = run.manifest["resumed_from"]
        resume_stop = reference.get("completed") if isinstance(reference, dict) else None
        if type(resume_stop) is not int or resume_stop not in {p.stop for p in parts[:-1]}:
            resume_stop = planned
            reasons.append("invalid_checkpoint_endpoint")
        else:
            try:
                sources = _prefix_sources(run, folder, parts, reference)
            except (OSError, ValueError, KeyError, TypeError):
                reasons.append("unverified_checkpoint_chain")

    evidence, logs = [], []
    for part in parts:
        file = f"{part.directory}/fluent.trn"
        if part.start >= resume_stop:
            owner, bound, binding = folder, registry.get(file), "run-manifest.json"
        else:
            owner, bound, binding = sources.get(part.stop, (None, None, None))
        source = {"run_id": owner.name if owner else None, "file": file, "binding": binding,
                  "first_step": part.start + 1, "last_step": part.stop,
                  "sha256": bound, "matches_recorded_hash": False, "complete_step_range": False}
        evidence.append(source)
        if not owner or not isinstance(bound, str):
            continue
        try:
            path = _within(_within(owner, part.directory), "fluent.trn")
            text = read_bound(path, bound).decode("utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        source["matches_recorded_hash"] = True
        logs.append(text)
        mode, _, steps, _, _ = _backflow_trace(text)
        observed = list(steps)
        if not transient and part.start and observed[:1] == [part.start]:
            # Fluent reprints the immediately preceding residual on reopen.
            observed = observed[1:]
        source["complete_step_range"] = (mode == run.case.control.mode
                                         and observed == list(range(part.start + 1, part.stop + 1))
                                         and (not transient or len(_FLOW_TIME.findall(text)) == len(observed)))

    transcript = "\n".join(logs)
    trace = backflow_summary(transcript)
    if not all(row["matches_recorded_hash"] for row in evidence):
        reasons.append("unavailable_bound_transcript")
    if not all(row["complete_step_range"] for row in evidence):
        reasons.append("incomplete_segment_steps")
    if (type(expected) is not int or expected != planned or trace["latest_completed_step"] != expected
            or trace["completed_steps"] != expected or trace["latest_iteration"] != run.g3.get("iteration")):
        reasons.append("incomplete_native_progress")
    if transient:
        time_range = trace["time_range_s"]
        time_s = run.g3.get("time_s")
        if not time_range or type(time_s) not in (float, int) or not isclose(time_range[-1], time_s, rel_tol=1e-9):
            reasons.append("incomplete_native_time")
    if trace["malformed_warning_lines"]:
        reasons.append("malformed_outlet_warning")
    if any(row["unassigned_warning_count"] for row in trace["outlets"].values()):
        reasons.append("unassigned_outlet_warning")

    recent_start = max(1, planned - _RECENT_STEPS + 1)
    ranges = (row["recent_ten"] for row in trace["outlets"].values())
    recent = trace["latest_completed_step"] == planned and any(row["steps_with_backflow"] for row in ranges)
    history = {"complete": not reasons, "reasons": reasons, "expected_final_step": expected,
               "recent_step_range": [recent_start, planned], "trace": trace, "evidence": evidence,
               "recent_backflow": True if recent else (None if reasons else False)}
    return transcript, history
