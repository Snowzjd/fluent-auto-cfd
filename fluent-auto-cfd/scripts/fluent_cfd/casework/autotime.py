"""Opt-in physical-time planning for existing transient Cases.

A stored run length is not proof of the duration of the physical phenomenon.
Only the active V221 duration selector may supply an inherited target. A short
trial is labelled explicitly and will never silently extend itself.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal

# V221 stores the duration selector in two variables. The other values can
# remain present with plausible-looking defaults even when inactive.
KEYS = (
    "time/adaptive/dt-timestep-based?",
    "time/duration-option",
    "time/adaptive/dt-method",
    "number-of-time-steps",
    "time/total-timesteps",
    "time-end",
    "time/incremental-time",
)
_MODES = {
    ("#t", "0"): "incremental_steps",
    ("#t", "1"): "total_steps",
    ("#f", "0"): "total_time",
    ("#f", "1"): "incremental_time",
}


def number(raw):
    if not isinstance(raw, str) or not re.fullmatch(
        r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", raw
    ):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _integer(raw):
    return int(raw) if isinstance(raw, str) and re.fullmatch("[0-9]{1,16}", raw) else None


def settings(values):
    by_step, option, method, count, total, end, span = (values.get(k) for k in KEYS)
    return {
        "duration_mode": _MODES.get((by_step, option), "unknown"),
        "dt_method": _integer(method),
        "incremental_steps": _integer(count),
        "total_steps": _integer(total),
        "end_time_s": number(end),
        "incremental_time_s": number(span),
    }


def _usable(n):
    return type(n) in (float, int) and 0 < n <= 1e9 and math.isfinite(n)


def _positive(n, label):
    if type(n) not in (float, int) or not math.isfinite(n) or n <= 0:
        raise ValueError(f"Invalid active {label}. Specify --duration or --steps explicitly")
    return n


def _delta(end, start):
    if end <= start or end - start <= 4 * math.ulp(end):
        raise ValueError(
            "The saved Data clock has already reached the Case end time. "
            "Specify --duration or --steps to request a new interval"
        )
    return float(Decimal(str(end)) - Decimal(str(start)))


def requested_interval(end, start):
    """Subtract printed decimal clocks. An explicit absolute goal never falls back to a trial."""
    if type(start) not in (int, float) or not math.isfinite(start) or start < 0:
        raise ValueError("Invalid restart time for --end-time")
    if end <= start or end - start <= 4 * math.ulp(end):
        raise ValueError("--end-time must be measurably later than the saved flow time")
    return float(Decimal(str(end)) - Decimal(str(start)))


def _partition(duration, req):
    count = min(100, req.max_steps)
    if req.min_dt:
        count = (
            min(count, int(Decimal(str(duration)) // Decimal(str(req.min_dt))))
            if duration < req.min_dt * count
            else count
        )
    if count < 1:
        raise ValueError("The duration is shorter than --min-dt")
    return float(Decimal(str(duration)) / count)


def _step(req, info, restart, duration):
    if req.dt is not None:
        return req.dt, "specified"
    if info["mode"] == "transient":
        case_dt = info.get("dt")
        data_dt = (restart or {}).get("saved_dt_s")
        if _usable(case_dt):
            if _usable(data_dt) and not math.isclose(case_dt, data_dt, rel_tol=1e-9):
                raise ValueError(
                    "Case and Data disagree on physical step size. Confirm the pair and specify --dt"
                )
            return case_dt, "case"
        if _usable(data_dt):
            return data_dt, "data"
    if duration:
        return _partition(duration, req), "duration_partition"
    raise ValueError("No reliable time scale. Supply an explicit --duration or --dt")


def select(req, info, *, has_data, restart, release):
    """Return a numerical request copy and an evidence record for later replay."""
    if has_data != (restart is not None):
        raise ValueError("Automatic planning needs the matched Data clock")
    start = restart["time_s"] if restart else 0.0
    step = restart["step"] if restart else 0
    if not math.isfinite(start) or start < 0 or type(step) is not int or step < 0:
        raise ValueError("Invalid restart time or step")
    raw = info.get("time_controls", {})
    source_mode = raw.get("duration_mode", "unknown")
    supported = (
        info["mode"] == "transient"
        and info.get("format") == "cff"
        and release == info.get("release") == "V221"
        and info.get("build") == 10213
        and not req.experimental
        and raw.get("dt_method") == 0
    )
    if info["mode"] == "transient" and raw.get("dt_method") not in (None, 0):
        raise ValueError("Automatic scheduling currently requires a fixed native time-step method")
    mode = source_mode if supported else "unknown"
    duration = req.duration_s
    steps = req.steps
    parent = req.time_resume
    purpose = "requested"
    native_end = native_step = None
    hint = None
    if parent is not None:
        if not has_data or not req.dt or (duration is None and steps is None):
            raise ValueError("Incomplete paused physical-time schedule")
        purpose, origin = parent.purpose, parent.origin
        native_end, native_step = parent.native_end_s, parent.native_step
        hint = parent.hint
    elif req.end_time_s is not None:
        origin = "specified_end_time"
    elif duration is not None:
        origin = "specified_duration"
    elif steps is not None:
        origin = "specified_steps"
    elif mode == "total_time":
        native_end = _positive(raw.get("end_time_s"), "Case total time")
        duration = _delta(native_end, start)
        purpose, origin = "inherited", "case_end_time"
    elif mode == "total_steps":
        native_step = _positive(raw.get("total_steps"), "Case total steps")
        if type(native_step) is not int or native_step <= step:
            raise ValueError(
                "The Data step already reached the Case total. Specify --duration or --steps to continue"
            )
        steps = native_step - step
        purpose, origin = "inherited", "case_total_steps"
    elif mode == "incremental_time":
        duration = _positive(raw.get("incremental_time_s"), "Case incremental time")
        native_end = float(Decimal(str(start)) + Decimal(str(duration)))
        purpose, origin = "inherited", "case_incremental_time"
    elif mode == "incremental_steps" and (raw.get("incremental_steps") or 0) > 1:
        # Treat this as a run interval. It supplies no physical end condition
        # for the problem, even when every requested iteration converges.
        steps = hint = raw["incremental_steps"]
        native_step = step + steps
        purpose, origin = "inherited", "case_incremental_steps"
    else:
        # A one-step native journal can overwrite the stored count with 1.
        # A solitary step therefore has only the status of a short trial.
        hint = raw.get("incremental_steps") if mode == "incremental_steps" else None
        if not isinstance(hint, int) or hint < 1:
            hint = None
        pilot = 4 if req.boiling else 10
        steps = min(req.max_steps, pilot, hint or pilot)
        purpose = "trial"
        origin = "case_step_hint" if hint else "bounded_trial"
    dt, basis = _step(req, info, restart, duration)
    capped = bool(req.max_dt and dt > req.max_dt)
    if capped:
        dt = req.max_dt
    if not _usable(dt) or (req.min_dt and dt < req.min_dt):
        raise ValueError(
            "Automatic time step violates the numerical bounds. Review --min-dt or specify --dt"
        )
    if not parent and purpose == "inherited":
        budget = min(100_000, req.max_steps)
        span = budget * dt
        tolerance = max(4 * math.ulp(span), min(dt * 1e-8, 32 * math.ulp(start + span)))
        if (steps and steps > budget) or (duration and duration > span + tolerance):
            # Preserve the supplied physical step instead of enlarging it
            # to consume an inherited run in too few steps.
            steps, duration = budget, None
            purpose = "limited"
    decision = {
        "purpose": purpose,
        "origin": origin,
        "from_time_s": start,
        "from_step": step,
        "dt_source": basis,
        "dt_capped": capped,
        "case_step_hint": hint,
        "native_end_s": native_end,
        "native_step": native_step,
        "source_mode": source_mode,
        "selector_used": bool(mode != "unknown" and not parent and not req.duration_s and not req.steps),
        "max_steps": req.max_steps,
        "retries": req.retries,
        "adaptive": True,
        "parent_manifest_sha256": parent.parent_manifest_sha256
        if parent
        else (req.continuation.parent_manifest_sha256 if req.continuation else None),
    }
    return req.model_copy(update={"dt": dt, "duration_s": duration, "steps": steps}), decision


def finalize(decision, req, total, dt, tail):
    start = decision["from_time_s"]
    duration = req.duration_s if req.duration_s is not None else total * dt
    end = start + duration
    if not math.isfinite(end) or end <= start or min(dt, tail or dt) <= math.ulp(end):
        raise ValueError("Requested automatic step cannot be represented on the restart clock")
    if req.end_time_s is not None:
        if not math.isclose(end, req.end_time_s, rel_tol=0, abs_tol=4 * math.ulp(req.end_time_s)):
            raise ValueError("Schedule would change the requested absolute end time")
        end = req.end_time_s
    if req.time_resume and not math.isclose(
        end, req.time_resume.window_end_s, abs_tol=max(32 * math.ulp(end), 1e-9 * duration), rel_tol=0
    ):
        raise ValueError("Paused time plan would change the original target")
    if decision["native_step"] is not None:
        nominal_end = decision["from_step"] + total
        if nominal_end > decision["native_step"] or (
            decision["purpose"] == "inherited" and nominal_end != decision["native_step"]
        ):
            raise ValueError("Automatic step count no longer matches the native target")
    if (
        decision["native_end_s"] is not None
        and decision["purpose"] == "inherited"
        and not math.isclose(
            end, decision["native_end_s"], abs_tol=max(32 * math.ulp(end), 1e-9 * duration), rel_tol=0
        )
    ):
        raise ValueError("Automatic schedule no longer matches the native time target")
    return {
        **decision,
        "nominal_dt_s": dt,
        "nominal_intervals": total,
        "duration_s": duration,
        "window_end_s": end,
        "tail_s": tail,
        "fixed_physical_count": decision["native_step"] is not None,
        "nonuniform_boiling_tail": bool(req.boiling and tail),
    }
