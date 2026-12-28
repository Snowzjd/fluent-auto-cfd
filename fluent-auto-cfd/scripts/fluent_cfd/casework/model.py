"""Validated numerical controls for an existing Fluent Case.

No setting here can supply a boundary condition, mesh edit, arbitrary TUI
fragment, executable, or UDF. A change of time formulation is explicit.
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from . import autotime, pseudo


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


class PseudoResume(Strict):
    """Continuation metadata taken only from a replayed pause."""

    reference: float = Field(ge=pseudo.MIN_SCALE, le=pseudo.MAX_SCALE)
    next_scale: float = Field(ge=pseudo.MIN_SCALE, le=pseudo.MAX_SCALE)
    length_option: Literal[0, 1]
    parent_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TimeResume(Strict):
    """Retain the endpoint and its provenance across a verified pause."""

    purpose: Literal["requested", "inherited", "trial", "limited"]
    origin: Literal[
        "specified_duration",
        "specified_end_time",
        "specified_steps",
        "case_end_time",
        "case_total_steps",
        "case_incremental_time",
        "case_incremental_steps",
        "case_step_hint",
        "bounded_trial",
    ]
    window_end_s: float = Field(gt=0)
    native_end_s: float | None = Field(None, gt=0)
    native_step: int | None = Field(None, ge=1)
    hint: int | None = Field(None, ge=1)
    parent_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Continuation(Strict):
    """A replayable link to a specific pause and the explicitly requested numerical edits."""

    parent_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dt: float | None = Field(None, gt=0, le=1e9)
    duration_s: float | None = Field(None, gt=0, le=1e14)
    end_time_s: float | None = Field(None, gt=0, le=1e14)

    @model_validator(mode="after")
    def exclusive(self):
        if self.duration_s is not None and self.end_time_s is not None:
            raise ValueError("Choose --duration or --end-time on resume")
        return self


class Request(Strict):
    mode: Literal["inherit", "steady", "transient"] = "inherit"
    iterations: int | None = Field(None, ge=1, le=1_000_000)
    steps: int | None = Field(None, ge=1, le=100_000)
    dt: float | None = Field(None, gt=0, le=1e9)
    duration_s: float | None = Field(None, gt=0, le=1e14)
    end_time_s: float | None = Field(None, gt=0, le=1e14)
    min_dt: float | None = Field(None, gt=0, le=1e9)
    max_dt: float | None = Field(None, gt=0, le=1e9)
    max_steps: int = Field(800_000, ge=1, le=800_000)
    storage_limit: float = Field(0.05, gt=0, le=1.0)
    max_courant: float | None = Field(None, gt=0)
    inner: int | None = Field(None, ge=1, le=10_000)
    every: int | None = Field(None, ge=1, le=100_000)
    checkpoint: int | None = Field(None, ge=1, le=100_000)
    adaptive: bool = False
    auto_time: bool = False
    time_resume: TimeResume | None = None
    continuation: Continuation | None = None
    # Restored by resume only. Keep the old nominal dt and the new physical
    # subdivision state separate, including when the step cap is nearly spent.
    initial_subdivisions: Literal[1, 2, 4, 8] = 1
    pseudo_resume: PseudoResume | None = None
    retries: int = Field(0, ge=0, le=3)
    pressure_relaxation: float | None = Field(None, gt=0, le=1)
    momentum_relaxation: float | None = Field(None, gt=0, le=1)
    residual_limit: float = Field(1e-3, gt=0, le=0.1)
    energy_limit: float = Field(1e-6, gt=0, le=0.1)
    mass_limit: float = Field(1e-3, gt=0, le=0.1)
    stop_on_target: bool = False
    initialize: Literal["hybrid", "standard"] | None = None
    cores: int = Field(1, ge=1, le=1024)
    timeout_s: float = Field(3600.0, gt=0, le=604800)
    startup_s: float = Field(180.0, gt=0, le=86400)
    stall_s: float = Field(600.0, gt=0, le=86400)
    allow_renamed_pair: bool = False
    boiling: bool = False
    max_alpha_jump: float = Field(0.25, gt=0, le=1)
    release: str = Field("auto", pattern=r"^(auto|V[0-9]{3})$")
    experimental: bool = False

    def record(self):
        excluded = {
            name
            for name in ("pseudo_resume", "time_resume", "auto_time", "end_time_s", "continuation")
            if not getattr(self, name)
        }
        return self.model_dump(exclude=excluded)

    @model_validator(mode="before")
    @classmethod
    def clock_defaults(cls, data):
        if isinstance(data, dict) and data.get("auto_time") is True:
            data = {**data, "adaptive": True}
            data.setdefault("retries", 1)
        return data

    @model_validator(mode="after")
    def check(self):
        link = self.continuation
        if link:
            if self.mode != "inherit" or self.initialize is not None or self.allow_renamed_pair:
                raise ValueError("A verified continuation must inherit the saved mode and Data")
            for parent in (self.time_resume, self.pseudo_resume):
                if parent and parent.parent_manifest_sha256 != link.parent_manifest_sha256:
                    raise ValueError("Inconsistent pause provenance")
            if link.dt is not None and (link.dt != self.dt or self.initial_subdivisions != 1):
                raise ValueError("Inconsistent continuation time step")
            if link.duration_s is not None and link.duration_s != self.duration_s:
                raise ValueError("Inconsistent continuation duration")
            if link.end_time_s is not None and link.end_time_s != self.end_time_s:
                raise ValueError("Inconsistent continuation end time")
        if self.time_resume is not None and not self.auto_time:
            raise ValueError("A resumed automatic time window requires --auto-time")
        if self.auto_time and (self.mode == "steady" or self.iterations is not None or self.stop_on_target):
            raise ValueError("--auto-time requires transient controls")
        if self.initial_subdivisions != 1 and not self.adaptive:
            raise ValueError("Resuming an adjusted time step requires adaptive stepping")
        if self.retries and not self.adaptive:
            raise ValueError("Retries require --adaptive")
        if self.max_courant is not None and not self.adaptive:
            raise ValueError("A Courant adjustment trigger requires --adaptive")
        if self.iterations is not None and any(
            x is not None
            for x in (self.steps, self.dt, self.inner, self.duration_s, self.min_dt, self.max_dt)
        ):
            raise ValueError("Choose steady iterations or transient controls")
        if self.end_time_s is not None:
            if self.mode == "steady" or self.iterations is not None or self.stop_on_target:
                raise ValueError("--end-time requires a transient calculation")
            if self.duration_s is not None or self.steps is not None:
                raise ValueError("Choose only one of --duration, --steps and --end-time")
        if self.duration_s is not None and self.steps is not None:
            raise ValueError("Choose --duration or --steps, with optional --max-steps")
        if self.min_dt and self.max_dt and self.max_dt < self.min_dt:
            raise ValueError("Minimum time step exceeds maximum time step")
        return self


class Control(Strict):
    pressure: float | None = Field(None, gt=0, le=1)
    momentum: float | None = Field(None, gt=0, le=1)
    inner: int = Field(1, ge=1, le=10_000)
    subdivisions: Literal[1, 2, 4, 8] = 1
    pseudo_scale: float | None = Field(None, ge=pseudo.MIN_SCALE, le=pseudo.MAX_SCALE)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # Evidence v1 compares exact control records, including the existing
        # pressure/momentum nulls. Preserve their shape for every other run.
        record = handler(self)
        if self.pseudo_scale is None:
            record.pop("pseudo_scale", None)
        return record


def _duration(req, dt, *, start_s=0.0):
    duration = Decimal(str(req.duration_s))
    nominal = Decimal(str(dt))
    # A quotient chosen automatically (e.g. 1 s / 3 steps) can land a
    # fraction of an ulp below the nominal duration. Do not charge an extra
    # step or max-step failure for that representation error.
    intervals = duration / nominal
    if intervals <= 100001:
        nearest = int(intervals.to_integral_value())
        tolerance = 4 * math.ulp(req.duration_s)
        if req.auto_time or req.end_time_s is not None:
            # Data clocks accumulate round-off. For an inherited absolute
            # target, subtracting a stored 0.03200000000000003 from 0.048
            # must not manufacture an extra nearly-full tail session.
            tolerance = max(tolerance, min(1e-8 * dt, 32 * math.ulp(start_s + req.duration_s)))
        if 1 <= nearest <= 100000 and abs(nearest * dt - req.duration_s) <= tolerance:
            return nearest, dt, 0.0
    if duration / nominal > 100_000:
        raise ValueError("Duration exceeds 100000 nominal intervals; increase --dt")
    whole, remainder = divmod(duration, nominal)
    total = int(whole) + int(bool(remainder))
    if total > req.max_steps:
        raise ValueError("The target duration cannot fit within --max-steps")
    if remainder and (
        remainder < nominal / 100 or (req.min_dt is not None and remainder < Decimal(str(req.min_dt)))
    ):
        # Avoid constructing a near-zero final step due to decimal input
        # rounding. Equal shorter intervals preserve duration and the dt cap.
        dt = float(duration / total)
        remainder = Decimal(0)
    if req.min_dt and dt < req.min_dt:
        raise ValueError("Target duration cannot respect both time-step bounds")
    return total, dt, float(remainder)


def elapsed(plan, done):
    if plan["mode"] != "transient":
        return 0.0
    if not 0 <= done <= plan["total"]:
        raise ValueError("Invalid progress interval")
    if done == plan["total"] and "duration_s" in plan:
        return plan["duration_s"]
    return done * plan["dt"]


def remaining_duration(plan, done):
    """Preserve an explicit duration across a pause without subtractive cancellation."""
    if not 0 <= done < plan["total"] or plan["mode"] != "transient":
        raise ValueError("No uncompleted transient intervals")
    if not plan.get("tail_s"):
        return float(Decimal(str(plan["dt"])) * (plan["total"] - done))
    return float(Decimal(str(plan["duration_s"])) - Decimal(str(plan["dt"])) * done)


def segment(req: Request, plan, control: Control, done: int, used: int):
    """Select the effective dt without exceeding the physical step budget."""
    remaining = plan["total"] - done
    if remaining <= 0:
        raise ValueError("No remaining solve intervals")
    count = min(plan["checkpoint"], remaining)
    if plan["mode"] != "transient":
        return plan, control, count
    dt = plan["dt"]
    if plan.get("tail_s"):
        if remaining == 1:
            dt = plan["tail_s"]
        else:
            count = min(count, remaining - 1)
    reserve = remaining - count
    allowance = (req.max_steps - used - reserve) // count
    if plan.get("auto_time", {}).get("fixed_physical_count"):
        # A Case with an explicit absolute physical step target cannot
        # consume more indices by subdividing an interval.
        allowance = min(1, allowance)
    options = [
        n
        for n in (1, 2, 4, 8)
        if n <= control.subdivisions
        and n <= allowance
        and dt / n > 0
        and (req.min_dt is None or dt / n >= req.min_dt)
    ]
    if not options:
        raise ValueError("Target duration cannot fit within physical step or dt limits")
    applied = control.model_copy(update={"subdivisions": max(options)})
    return {**plan, "dt": dt}, applied, count


def resolve(req: Request, info: dict, *, has_data: bool, restart=None) -> dict:
    if req.continuation and (not has_data or restart is None):
        raise ValueError("A continuation requires a saved Data checkpoint")
    if info["blocked"]:
        raise ValueError("Unsupported imported Case: " + ", ".join(info["blocked"]))
    release = info["release"] if req.release == "auto" else req.release
    if release < info["release"]:
        raise ValueError("Cannot open a newer Case with an older solver")
    if not req.experimental and (release != "V221" or info["build"] != 10213 or info["release"] != "V221"):
        raise ValueError("Use --experimental for an unverified release or build")
    if req.boiling != bool(info["phases"]):
        raise ValueError("Use --boiling exactly for an existing two-phase boiling Case")
    if req.boiling and not has_data and req.initialize != "standard":
        raise ValueError(
            "Boiling requires a matched Data restart or explicit --initialize standard "
            "with the Case's original initial conditions"
        )
    if req.initialize and has_data:
        raise ValueError("A supplied Data file must not be reinitialized")
    original = info["mode"]
    mode = original if req.mode == "inherit" else req.mode
    if original == "transient" and mode == "steady":
        raise ValueError("A transient Case cannot be silently downgraded to steady")
    transient = mode == "transient"
    decision = None
    absolute_start = None
    if req.end_time_s is not None:
        if not transient:
            raise ValueError("--end-time requires a transient Case or explicit --mode transient")
        if has_data != (restart is not None):
            raise ValueError("--end-time requires the matched Data clock")
        absolute_start = restart["time_s"] if restart else 0.0
        duration = autotime.requested_interval(req.end_time_s, absolute_start)
        # Only the resolved numerical copy holds both duration and endpoint.
        # The saved Request retains exactly the user's choice.
        req = req.model_copy(update={"duration_s": duration})
    if req.auto_time:
        if not transient:
            raise ValueError("Steady Case conversion needs --mode transient and either --duration or --dt")
        req, decision = autotime.select(req, info, has_data=has_data, restart=restart, release=release)
    if transient:
        if req.iterations is not None or req.stop_on_target:
            raise ValueError("Transient uses --steps and a fixed target time, no steady early stop")
        dt = req.dt if req.dt is not None else (info["dt"] if original == "transient" else None)
        if dt is None and req.duration_s:
            dt = req.duration_s / min(req.max_steps, 100)
        if req.max_dt and dt is not None:
            dt = min(dt, req.max_dt)
        if dt is None or not 0 < dt <= 1e9 or not math.isfinite(dt):
            raise ValueError("Specify a positive --dt in seconds for the transient calculation")
        if req.min_dt and dt < req.min_dt:
            raise ValueError("dt is below the configured minimum")
        inner = req.inner or min(max(info["inner"], 1), 10_000)
        total = req.steps or 10
        if req.duration_s:
            total, dt, tail = _duration(
                req, dt, start_s=decision["from_time_s"] if decision else (absolute_start or 0.0)
            )
        if total > req.max_steps:
            raise ValueError("Nominal steps exceed --max-steps")
        every = req.every or 1
        if every != 1:
            raise ValueError("Transient reports are required after each physical step (--every 1)")
    else:
        if req.initial_subdivisions != 1:
            raise ValueError("Only transient runs can resume with time-step subdivisions")
        if any(
            x is not None
            for x in (req.steps, req.dt, req.inner, req.min_dt, req.max_dt, req.duration_s, req.max_courant)
        ):
            raise ValueError("Use --mode transient for time-step controls on a steady Case")
        dt = None
        inner = 1
        total = req.iterations or 100
        every = req.every or min(total, 5)
    default_checkpoint = (
        max(1, min(100, math.ceil(total / 20)))
        if req.boiling
        else (10 if transient else 50)
        if req.adaptive
        else total
    )
    if decision:
        # Check the first few boiling intervals individually. Keep longer
        # jobs within the same session and journal size limits as manual runs.
        preferred = min(20, math.ceil(total / 20)) if req.boiling else min(100, math.ceil(total / 4))
        default_checkpoint = max(math.ceil(total / 999), preferred)
    checkpoint = req.checkpoint or default_checkpoint
    checkpoint = min(total, checkpoint)
    tail_session = bool(req.duration_s and tail and total > 1)
    if math.ceil((total - int(tail_session)) / checkpoint) + int(tail_session) > 1000:
        raise ValueError("Choose a larger --checkpoint (maximum 1000 sessions)")
    if math.ceil(checkpoint / every) * (8 if transient and req.adaptive else 1) > 5000:
        raise ValueError("Increase --every or reduce --checkpoint for a bounded journal")
    simple = info["scheme"] == 20
    if not simple and (req.pressure_relaxation or req.momentum_relaxation):
        raise ValueError("Explicit pressure/momentum relaxation is restricted to SIMPLE")
    use_pseudo = not transient and req.adaptive and not simple
    if req.pseudo_resume is not None and not use_pseudo:
        raise ValueError("Resuming automatic pseudo-time requires an adaptive steady Coupled plan")
    if not transient and simple and info.get("pseudo_time", {}).get("active") and req.adaptive:
        raise ValueError("SIMPLE with active pseudo-time does not support automatic relaxation")
    extra = {}
    if absolute_start is not None:
        if min(dt, tail or dt) <= math.ulp(req.end_time_s):
            raise ValueError("Requested time step is too small for the restart clock")
        extra.update(start_time_s=absolute_start, end_time_s=req.end_time_s)
    if decision:
        extra["auto_time"] = autotime.finalize(decision, req, total, dt, tail if req.duration_s else 0.0)
    pseudo_scale = None
    if use_pseudo:
        extra["pseudo_time"], pseudo_scale = pseudo.configure(info, req, release, has_data)
    controls = Control(
        pressure=req.pressure_relaxation,
        momentum=req.momentum_relaxation,
        inner=inner,
        subdivisions=req.initial_subdivisions,
        pseudo_scale=pseudo_scale,
    )
    clock = {"duration_s": req.duration_s, "tail_s": tail} if req.duration_s else {}
    return {
        "mode": mode,
        "release": release,
        "convert": mode != original,
        "dt": dt,
        "total": total,
        "every": every,
        **clock,
        "checkpoint": checkpoint,
        "simple": simple,
        **extra,
        "initial_control": controls.model_dump(),
        "initialize": None if has_data else req.initialize or "hybrid",
        "solver_mode": f"{info['dimension']}ddp",
        "cores": req.cores,
    }


def target_ratio(req: Request, residuals: dict) -> float:
    if not residuals or not any(k.startswith("continuity") for k in residuals):
        raise ValueError("No continuity residual")
    return max(
        v / (req.energy_limit if k.startswith("energy") else req.residual_limit)
        for k, v in residuals.items()
    )


def adjust(plan: dict, info: dict, control: Control, cause="numerical_failure") -> Control:
    """Bounded numerical changes only. Transient subdivisions preserve the horizon."""
    if rule := plan.get("pseudo_time"):
        pseudo.validate(info, plan, control)
        scale = pseudo.change(rule, control.pseudo_scale, cause)
        return Control(pseudo_scale=scale)
    p = control.pressure
    u = control.momentum
    if plan["simple"]:

        def damp(v, floor):
            return min(v, max(floor, round(0.75 * v, 8)))

        p = damp(p or info["pressure_relaxation"], 0.08)
        u = damp(u or info["momentum_relaxation"], 0.25)
    multiple = control.subdivisions
    inner = control.inner
    if plan["mode"] == "transient":
        if cause == "stable_window":
            return control.model_copy(update={"subdivisions": max(1, multiple // 2)})
        if (
            cause == "inner_target_missed"
            and info.get("phases")
            and inner < min(200, 4 * plan["initial_control"]["inner"])
        ):
            return control.model_copy(update={"inner": min(200, max(inner + 4, math.ceil(inner * 1.5)))})
        multiple = min(multiple * 2, 8)
        inner = min(10_000, max(inner + 2, math.ceil(1.25 * inner)))
    return Control(pressure=p, momentum=u, inner=inner, subdivisions=multiple)


def reason(req: Request, plan: dict, records: list[dict]) -> str | None:
    if not req.adaptive or not records:
        return None
    ratios = [target_ratio(req, row["residuals"]) for row in records]
    if plan.get("pseudo_time"):
        return pseudo.reason(ratios)
    if plan["mode"] == "transient":
        # Count failed completed steps only. Inner iteration transients are not a trend.
        if req.max_courant and any((r.get("courant_max") or 0) > req.max_courant for r in records):
            return "global_courant"
        return "inner_target_missed" if any(v > 1 for v in ratios) else None
    if ratios[-1] <= 1:
        return None
    if len(ratios) > 1 and ratios[-1] >= 1.5 * max(ratios[0], 1):
        return "growth"
    if len(ratios) >= 3 and min(ratios[-2:]) > 0.9 * ratios[0]:
        return "plateau"
    return None
