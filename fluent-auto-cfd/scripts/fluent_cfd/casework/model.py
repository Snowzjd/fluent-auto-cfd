"""Validated numerical controls for an existing Fluent Case.

No setting here can supply a boundary condition, mesh edit, arbitrary TUI
fragment, executable, or UDF. A change of time formulation is explicit.
"""
from __future__ import annotations

from typing import Literal
import math

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


class Request(Strict):
    mode: Literal["inherit", "steady", "transient"] = "inherit"
    iterations: int | None = Field(None, ge=1, le=1_000_000)
    steps: int | None = Field(None, ge=1, le=100_000)
    dt: float | None = Field(None, gt=0, le=1e9)
    inner: int | None = Field(None, ge=1, le=10_000)
    every: int | None = Field(None, ge=1, le=100_000)
    checkpoint: int | None = Field(None, ge=1, le=100_000)
    adaptive: bool = False
    retries: int = Field(0, ge=0, le=3)
    pressure_relaxation: float | None = Field(None, gt=0, le=1)
    momentum_relaxation: float | None = Field(None, gt=0, le=1)
    residual_limit: float = Field(1e-3, gt=0, le=0.1)
    energy_limit: float = Field(1e-6, gt=0, le=0.1)
    mass_limit: float = Field(1e-3, gt=0, le=0.1)
    stop_on_target: bool = False
    initialize: Literal["hybrid", "standard"] | None = None
    cores: int = Field(1, ge=1, le=1024)
    timeout_s: float = Field(3600., gt=0, le=604800)
    startup_s: float = Field(180., gt=0, le=86400)
    stall_s: float = Field(600., gt=0, le=86400)
    allow_renamed_pair: bool = False
    boiling: bool = False
    max_alpha_jump: float = Field(.25, gt=0, le=1)
    release: str = Field("auto", pattern=r"^(auto|V[0-9]{3})$")
    experimental: bool = False

    @model_validator(mode="after")
    def check(self):
        if self.retries and not self.adaptive:
            raise ValueError("Retries require --adaptive")
        if self.iterations is not None and any(x is not None for x in (self.steps,self.dt,self.inner)):
            raise ValueError("Choose steady iterations or transient controls")
        return self


class Control(Strict):
    pressure: float | None = Field(None, gt=0, le=1)
    momentum: float | None = Field(None, gt=0, le=1)
    inner: int = Field(1, ge=1, le=10_000)
    subdivisions: Literal[1, 2, 4, 8] = 1


def resolve(req: Request, info: dict, *, has_data: bool) -> dict:
    if info["blocked"]:
        raise ValueError("Unsupported imported Case: " + ", ".join(info["blocked"]))
    release=info["release"] if req.release=="auto" else req.release
    if release<info["release"]:
        raise ValueError("Cannot open a newer Case with an older solver")
    if not req.experimental and (release!="V221" or info["build"]!=10213 or info["release"]!="V221"):
        raise ValueError("Use --experimental for an unverified release or build")
    if req.boiling != bool(info["phases"]):
        raise ValueError("Use --boiling exactly for an existing two-phase boiling Case")
    if req.boiling and not has_data:
        raise ValueError("Boiling requires a matched Data restart with the prepared phase distribution")
    if req.initialize and has_data:
        raise ValueError("A supplied Data file must not be reinitialized")
    original=info["mode"]
    mode=original if req.mode=="inherit" else req.mode
    if original=="transient" and mode=="steady":
        raise ValueError("A transient Case cannot be silently downgraded to steady")
    transient=mode=="transient"
    if transient:
        if req.iterations is not None or req.stop_on_target:
            raise ValueError("Transient uses --steps and a fixed target time, no steady early stop")
        dt=req.dt if req.dt is not None else (info["dt"] if original=="transient" else None)
        if dt is None or not 0 < dt <= 1e9 or not math.isfinite(dt):
            raise ValueError("Specify a positive --dt in seconds for the transient calculation")
        inner=req.inner or min(max(info["inner"],1),10_000)
        total=req.steps or 10
        every=req.every or 1
        if every != 1:
            raise ValueError("Transient reports are required after each physical step (--every 1)")
    else:
        if any(x is not None for x in (req.steps,req.dt,req.inner)):
            raise ValueError("Use --mode transient for time-step controls on a steady Case")
        dt=None
        inner=1
        total=req.iterations or 100
        every=req.every or min(total,5)
    default_checkpoint=1 if req.boiling else (10 if transient else 50) if req.adaptive else total
    checkpoint=req.checkpoint or default_checkpoint
    checkpoint=min(total,checkpoint)
    if math.ceil(total/checkpoint)>1000:
        raise ValueError("Choose a larger --checkpoint (maximum 1000 sessions)")
    if math.ceil(checkpoint/every)*(8 if transient and req.adaptive else 1)>5000:
        raise ValueError("Increase --every or reduce --checkpoint for a bounded journal")
    simple=info["scheme"]==20
    if not simple and (req.pressure_relaxation or req.momentum_relaxation):
        raise ValueError("Explicit pressure/momentum relaxation is restricted to SIMPLE")
    if not transient and req.adaptive and not simple:
        raise ValueError("Steady automatic relaxation requires SIMPLE. Omit --adaptive to retain this scheme")
    controls=Control(pressure=req.pressure_relaxation,momentum=req.momentum_relaxation,inner=inner)
    return {"mode":mode,"release":release,"convert":mode!=original,"dt":dt,"total":total,"every":every,
            "checkpoint":checkpoint,"simple":simple,"initial_control":controls.model_dump(),
            "initialize":None if has_data else req.initialize or "hybrid",
            "solver_mode":f"{info['dimension']}ddp","cores":req.cores}


def target_ratio(req: Request, residuals: dict) -> float:
    if not residuals or not any(k.startswith("continuity") for k in residuals):
        raise ValueError("No continuity residual")
    return max(v/(req.energy_limit if k.startswith("energy") else req.residual_limit) for k,v in residuals.items())


def adjust(plan: dict, info: dict, control: Control) -> Control:
    """A bounded, monotone fallback. Transient subdivisions preserve requested end time."""
    p=control.pressure
    u=control.momentum
    if plan["simple"]:
        def damp(v, floor):
            return min(v, max(floor, round(.75*v,8)))
        p=damp(p or info["pressure_relaxation"],.08)
        u=damp(u or info["momentum_relaxation"],.25)
    multiple=control.subdivisions
    inner=control.inner
    if plan["mode"]=="transient":
        multiple=min(multiple*2,8)
        inner=min(10_000,max(inner+2,math.ceil(1.25*inner)))
    return Control(pressure=p,momentum=u,inner=inner,subdivisions=multiple)


def reason(req: Request, plan: dict, records: list[dict]) -> str | None:
    if not req.adaptive or not records:
        return None
    ratios=[target_ratio(req,row["residuals"]) for row in records]
    if plan["mode"]=="transient":
        # Count failed completed steps only. Inner iteration transients are not a trend.
        return "inner_target_missed" if any(v>1 for v in ratios) else None
    if ratios[-1] <= 1:
        return None
    if len(ratios)>1 and ratios[-1] >= 1.5*max(ratios[0],1):
        return "growth"
    if len(ratios)>=3 and min(ratios[-2:])>0.9*ratios[0]:
        return "plateau"
    return None
