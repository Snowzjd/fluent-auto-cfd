"""Offline diagnostics for partial and completed V221 CHT histories."""

from __future__ import annotations

import math
import re
from statistics import median

from ..config.models import CaseConfig, SIDES
from ..monitor import _NUMBER


_WARNING = re.compile(rf"^\s*Reversed flow on (\d+) faces? \(({_NUMBER})% area\) of pressure-outlet (\d+)\.\s*$")
_RESIDUAL = re.compile(r"^\s*(\d+)\s+(?:\S+\s+){5}\d+:\d{2}:\d{2}(?:\s+\d+)?\s*$")
_FLOW_TIME = re.compile(rf"^\s*Flow time\s*=\s*({_NUMBER})s,\s*time step\s*=\s*(\d+)\s*$", re.MULTILINE)
_SOLVE = re.compile(r"^>\s*/solve/(iterate|dual-time-iterate)\b")
_FAILURE = re.compile(r"^\s*(?:Error:\s*)?(?:Divergence detected|Floating point exception|SIGSEGV|SIGFPE)\b", re.I)
_INTERRUPTION = re.compile(r"^\s*(?:Error:\s*)?(?:[\w ]*\binterrupted\b|SIGINT|License checkout failed)", re.I)
_LIMITED = re.compile(r"^\s*(?:\S+:\s*)?temperature limited to\b", re.I)
_RECENT_STEPS = 10
_PERSISTENT_STEPS = 8
_PERSISTENT_AREA_PERCENT = 1.0
_LARGE_AREA_PERCENT = 10.0


def _range(values):
    rows = [value for value in values if value is not None]
    return [min(rows), max(rows)] if rows else None


def _backflow_trace(transcript: str):
    warnings, completed = {}, {}
    mode = None
    # Native excerpts may omit the command prompts. Physical time labels still
    # prevent inner iterations from being mistaken for outer steps.
    active = "transient" if _FLOW_TIME.search(transcript) else "steady"
    pending, outer_warnings = [], []
    latest_iteration = None
    malformed = 0
    for line in transcript.splitlines():
        if line.startswith(">"):
            match = _SOLVE.match(line)
            if match:
                active = "transient" if match[1] == "dual-time-iterate" else "steady"
                mode = active
            else:
                active = None
            pending.clear()
            outer_warnings.clear()
            continue
        warning = _WARNING.fullmatch(line)
        if warning:
            faces, area, outlet = int(warning[1]), float(warning[2]), str(int(warning[3]))
            if faces < 1 or not 0 <= area <= 100 or outlet == "0":
                malformed += 1
                continue
            event = {"faces": faces, "area_percent": area, "iteration": None, "step": None, "time_s": None}
            warnings.setdefault(outlet, []).append(event)
            if active:
                pending.append(event)
        elif line.lstrip().startswith("Reversed flow on"):
            malformed += 1
        elif active and (row := _RESIDUAL.fullmatch(line)):
            iteration = int(row[1])
            if latest_iteration is not None and iteration <= latest_iteration:
                # V221 can print the previous last row at the next command.
                continue
            latest_iteration = iteration
            mode = active
            for event in pending:
                event["iteration"] = iteration
                if active == "steady":
                    event["step"] = iteration
            if active == "steady":
                completed[iteration] = None
            else:
                outer_warnings.extend(pending)
            pending.clear()
        elif active == "transient" and (flow := _FLOW_TIME.fullmatch(line)):
            step, time_s = int(flow[2]), float(flow[1])
            if step > 0 and math.isfinite(time_s) and time_s > 0:
                mode = active
                completed[step] = time_s
                for event in outer_warnings:
                    event.update(step=step, time_s=time_s)
            outer_warnings.clear()
            pending.clear()
    return mode, warnings, completed, latest_iteration, malformed


def backflow_summary(transcript: str) -> dict:
    """Attribute V221 warnings to completed iterations or transient time steps.

    The recent window uses the final ten consecutive step numbers. A warning
    without a corresponding completion remains evidence without contributing
    to the persistence count.
    """
    mode, warnings, completed, latest_iteration, malformed = _backflow_trace(transcript)
    latest_step = max(completed, default=None)
    recent = set(range(max(1, latest_step - _RECENT_STEPS + 1), latest_step + 1)) if latest_step else set()
    observed_recent = recent & completed.keys()
    outlets = {}
    for outlet, events in warnings.items():
        recent_events = [event for event in events if event["step"] in observed_recent]
        hit_steps = {event["step"] for event in recent_events}
        area_steps = {event["step"] for event in recent_events if event["area_percent"] >= _PERSISTENT_AREA_PERCENT}
        maximum = max(events, key=lambda event: (event["area_percent"], event["faces"]))
        incomplete = sum(event["step"] is None for event in events)
        mature_window = len(observed_recent) == _RECENT_STEPS and min(observed_recent) > _RECENT_STEPS
        if (len(observed_recent) == _RECENT_STEPS and latest_step > _RECENT_STEPS and not incomplete
                and all(event["step"] <= _RECENT_STEPS for event in events)):
            status = "startup_only"
        elif mature_window and len(hit_steps) >= _PERSISTENT_STEPS:
            status = "persistent"
        elif not mature_window or incomplete:
            status = "insufficient_history"
        else:
            status = "intermittent" if hit_steps else "ended"
        outlets[outlet] = {
            "status": status, "warning_count": len(events), "unassigned_warning_count": incomplete,
            "max_area_percent": maximum["area_percent"], "max_faces": max(event["faces"] for event in events),
            "maximum": maximum, "last": events[-1],
            "step_range": _range(event["step"] for event in events),
            "iteration_range": _range(event["iteration"] for event in events),
            "time_range_s": _range(event["time_s"] for event in events),
            "recent_ten": {"step_range": _range(recent), "observed_steps": len(observed_recent),
                           "steps_with_backflow": len(hit_steps), "steps_at_or_above_1_percent": len(area_steps),
                           "max_area_percent": max((event["area_percent"] for event in recent_events), default=None)},
        }
    return {"mode": mode, "outlets": outlets, "latest_completed_step": latest_step,
            "latest_iteration": latest_iteration, "completed_steps": len(completed),
            "time_range_s": _range(completed.values()), "malformed_warning_lines": malformed}


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _index(row, field):
    value = row.get(field)
    return value if type(value) is int and value > 0 else None


def _progress(residuals, samples, case, trace):
    transient = case.control.mode == "transient"
    field = "step" if transient else "iteration"
    expected = case.control.steps if transient else case.control.total
    stride = case.control.report_every
    sample_indices = [_index(sample, field) for sample in samples]
    residual_indices = [_index(row, "iteration") for row in residuals]
    last_sample = sample_indices[-1] if sample_indices else None
    last_residual = residual_indices[-1] if residual_indices else None
    sample_gaps = sum(value != stride * index for index, value in enumerate(sample_indices, start=1))
    residual_gaps = sum(value != index for index, value in enumerate(residual_indices, start=1))
    paired = bool(samples and last_residual is not None and _index(samples[-1], "iteration") == last_residual)
    time_errors, pairing_errors = 0, 0
    if transient:
        dt = case.control.time_step_s
        terminal = {}
        previous = 0
        for row in residuals:
            step = _index(row, "step")
            if step is None or step > expected or not previous <= step <= previous + 1:
                pairing_errors += 1
                continue
            terminal[step] = _index(row, "iteration")
            previous = step
        for row, step in zip(samples, sample_indices):
            elapsed, reported_dt = row.get("time_s"), row.get("dt_s")
            if (step is None or step > expected or not _finite(elapsed) or not _finite(reported_dt)
                    or not math.isclose(elapsed, step * dt, rel_tol=1e-9)
                    or not math.isclose(reported_dt, dt, rel_tol=1e-9)):
                time_errors += 1
            if step not in terminal or _index(row, "iteration") != terminal[step]:
                pairing_errors += 1
    complete = (last_sample == expected and not sample_gaps and not residual_gaps and paired
                and not time_errors and not pairing_errors
                and (transient or last_residual == expected))
    return {"mode": case.control.mode, "progress_field": field, "expected_final": expected,
            "last_sample": last_sample, "last_residual_iteration": last_residual,
            "last_transcript_step": trace["latest_completed_step"], "paired_final_reports": paired,
            "unexpected_sample_indices": sample_gaps, "unexpected_residual_indices": residual_gaps,
            "transient_clock_errors": time_errors, "transient_pairing_errors": pairing_errors,
            "complete": complete}


def _residual_window(residuals, case):
    final_rows = residuals
    if case.control.mode == "transient":
        terminal = {_index(row, "step"): row for row in residuals if _index(row, "step") is not None}
        final_rows = list(terminal.values())
    else:
        final_rows = [row for row in residuals if (_index(row, "iteration") or 0) > case.control.first_order_iterations]
    return final_rows[-case.criteria.residual_window:]


def _residual_findings(residuals, case, add):
    limits = case.criteria.residuals.model_dump()
    invalid = []
    for row in residuals:
        for name in limits:
            if name in row and (not _finite(row[name]) or row[name] < 0):
                invalid.append({"iteration": _index(row, "iteration"), "field": name, "value": repr(row[name])})
    if invalid:
        add("nonphysical_residual", "error", {"count": len(invalid), "examples": invalid[-5:]},
            "原生残差含负值或非有限值。")

    recent = _residual_window(residuals, case)
    peaks, rising, stalled = {}, {}, {}
    for name, limit in limits.items():
        values = [row.get(name) for row in recent]
        if not values or not all(_finite(value) and value >= 0 for value in values):
            continue
        peaks[name] = max(values)
        if len(values) < 6:
            continue
        count = len(values) // 3
        early, middle, late = median(values[:count]), median(values[count:-count]), median(values[-count:])
        if late >= 10 * max(early, limit) and early <= middle <= late and values[-1] >= late / 2:
            rising[name] = {"first_median": early, "middle_median": middle, "last_median": late, "limit": limit}
        elif min(values) > limit and max(values) <= 1.25 * min(values):
            stalled[name] = {"min": min(values), "max": max(values), "limit": limit}
    evidence = {"samples": len(recent), "iteration_range": _range(_index(row, "iteration") for row in recent)}
    if rising:
        add("divergence", "warning", {**evidence, "fields": rising}, "末段残差持续上升并显著超出配置限值。")
    if stalled:
        add("residual_stagnation", "warning", {**evidence, "fields": stalled}, "末段残差在配置限值以上停滞。")
    above = {name: {"max": value, "limit": limits[name]} for name, value in peaks.items()
             if value > limits[name] and name not in rising and name not in stalled}
    if above:
        add("residual_limit_exceeded", "warning", {**evidence, "fields": above}, "末段残差超过配置限值。")
    sufficient = len(recent) == case.criteria.residual_window and peaks.keys() == limits.keys()
    return sufficient and all(peaks[name] <= limits[name] for name in peaks), sufficient, peaks


def _physical_findings(samples, case, add):
    invalid, direction = [], {}
    for row in samples:
        for key, value in row.items():
            if not key.startswith(("hot_", "cold_", "solid_t_")):
                continue
            nonphysical = (not _finite(value) or ("_t_" in key and value <= 0)
                           or ("_p_" in key and value + case.physics.operating_pressure_pa <= 0))
            if nonphysical:
                invalid.append({"iteration": _index(row, "iteration"), "field": key, "value": repr(value)})
    if invalid:
        add("nonphysical_monitor", "error", {"count": len(invalid), "examples": invalid[-5:]},
            "监控量出现非有限值、非正绝对温度或非正绝对压力。")
    if samples:
        for side in SIDES:
            inlet, outlet = samples[-1].get(side + "_m_in"), samples[-1].get(side + "_m_out")
            if _finite(inlet) and _finite(outlet) and not inlet > 0 > outlet:
                direction[side] = {"inlet_kg_s": inlet, "outlet_kg_s": outlet}
    if direction:
        add("net_flow_direction", "warning", {"iteration": _index(samples[-1], "iteration"), "sides": direction},
            "末次面积积分净流量的符号与指定进出口不一致。")


def _trends(samples, case, low_residual, add):
    if case.control.mode == "steady":
        samples = [row for row in samples if (_index(row, "iteration") or 0) > case.control.first_order_iterations]
    window = samples[-case.criteria.stability_samples:]
    if len(window) < case.criteria.stability_samples:
        return False
    index_field = "step" if case.control.mode == "transient" else "iteration"
    indices = [_index(row, index_field) for row in window]
    if any(left is None or right is None or right - left != case.control.report_every
           for left, right in zip(indices, indices[1:])):
        return False
    series = {}
    for side in SIDES:
        for key in ("t_out", "q_wall", "m_in", "m_out"):
            series[f"{side}_{key}"] = [row.get(f"{side}_{key}") for row in window]
        pressure = [(row.get(f"{side}_p_in"), row.get(f"{side}_p_out")) for row in window]
        series[f"{side}_dp"] = [left - right if _finite(left) and _finite(right) else None for left, right in pressure]
    adequate = all(all(_finite(value) for value in values) for values in series.values())
    drift, oscillation = {}, {}
    for name, values in series.items():
        if not all(_finite(value) for value in values):
            continue
        limit = (case.criteria.temperature_range_k if name.endswith("_t_out")
                 else case.criteria.relative_range * max(map(abs, values)))
        spread = max(values) - min(values)
        increments = [right - left for left, right in zip(values, values[1:])]
        if spread <= limit or not all(math.isfinite(value) for value in [spread, *increments]):
            continue
        significant = [delta for delta in increments if abs(delta) > limit / 4]
        turns = sum((left > 0) != (right > 0) for left, right in zip(significant, significant[1:]))
        travel = sum(map(abs, increments))
        net = values[-1] - values[0]
        evidence = {"first": values[0], "last": values[-1], "range": spread, "limit": limit}
        if turns >= 3:
            oscillation[name] = {**evidence, "direction_changes": turns}
        elif case.control.mode == "steady" and abs(net) > limit and travel and abs(net) / travel >= 0.8:
            drift[name] = evidence
    extent = {"sample_count": len(window), "iteration_range": _range(_index(row, "iteration") for row in window)}
    if oscillation:
        transient = case.control.mode == "transient"
        add("transient_oscillation" if transient else "monitor_oscillation", "info" if transient else "warning",
            {**extent, "fields": oscillation}, "末段监控量反复变化。")
    if drift:
        add("low_residual_drift" if low_residual else "monitor_drift", "warning", {**extent, "fields": drift},
            "残差满足配置限值，工程监控量仍在漂移。" if low_residual else "末段工程监控量出现持续漂移。")
    return adequate


def diagnose(residuals: list[dict], samples: list[dict], case: CaseConfig, *, transcript: str = "",
             verdict: dict | None = None) -> dict:
    """Return evidence-backed diagnostic findings alongside, independently of, G3."""
    findings = []

    def add(code, severity, evidence, message):
        findings.append({"code": code, "severity": severity, "evidence": evidence, "message": message})

    trace = backflow_summary(transcript)
    progress = _progress(residuals, samples, case, trace)
    for outlet, evidence in trace["outlets"].items():
        recent = evidence["recent_ten"]
        status = evidence["status"]
        prominent = (evidence["max_area_percent"] >= _LARGE_AREA_PERCENT
                     or (status == "persistent" and recent["steps_at_or_above_1_percent"] >= _PERSISTENT_STEPS))
        message = {"persistent": "压力出口在末段持续回流。", "startup_only": "压力出口仅在启动阶段记录到回流。",
                   "intermittent": "压力出口在末段间歇回流。", "ended": "此前有压力出口回流，最近十步无回流提示。"}
        add("outlet_backflow", "warning" if prominent else "info", {"outlet_id": outlet, **evidence},
            message.get(status, "记录到压力出口回流，现有完成步不足以判断持续性。"))
    if trace["malformed_warning_lines"]:
        add("backflow_readback_incomplete", "info", {"malformed_lines": trace["malformed_warning_lines"]},
            "有回流提示不完整，无法提取其面数或面积。")
    low_residual, have_residual_window, peaks = _residual_findings(residuals, case, add)
    _physical_findings(samples, case, add)
    aligned_residuals = progress["paired_final_reports"] and not progress["unexpected_residual_indices"]
    have_monitor_window = _trends(samples, case, low_residual and aligned_residuals, add)

    for pattern, code, severity, message in (
        (_FAILURE, "native_solver_failure", "error", "Fluent 输出发散或浮点异常。"),
        (_LIMITED, "native_temperature_clipping", "warning", "Fluent 对温度执行了限幅。"),
        (_INTERRUPTION, "native_interruption", "warning", "Fluent 输出中断信息。"),
    ):
        matches = [line.strip() for line in transcript.splitlines() if pattern.search(line)]
        if matches:
            add(code, severity, {"count": len(matches), "last_lines": matches[-3:]}, message)
    if not progress["complete"]:
        add("incomplete_steps", "warning", progress, "残差和工程报告未覆盖完整的计划步数或索引不连续。")
    complete = progress["complete"] and have_residual_window and have_monitor_window
    if not have_residual_window or not have_monitor_window:
        add("insufficient_diagnostics", "info", {"residual_count": len(residuals), "sample_count": len(samples),
            "residual_window_available": have_residual_window, "monitor_window_available": have_monitor_window},
            "可用的末段数据不足以评估全部诊断项。")

    checks = (verdict or {}).get("checks", {})
    return {"findings": findings, "summary": {
        "status": "insufficient_data" if not complete else ("findings" if findings else "no_anomaly_observed"),
        "progress": progress, "backflow": trace, "residual_max": peaks,
        "g3_passed": verdict.get("passed") if verdict and type(verdict.get("passed")) is bool else None,
        "g3_failed_checks": sorted(name for name, check in checks.items() if check is False) if isinstance(checks, dict) else [],
    }}
