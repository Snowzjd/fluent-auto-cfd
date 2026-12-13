"""The v2 configuration contract. All dimensions are SI and temperature is absolute."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from ..physics.material_library import Material
from ..physics.zone_mapping import ZoneMap

VERSION = "fluent-auto-cfd/cht-v2"
SIDES = ("hot", "cold")
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Fraction = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
Count = Annotated[int, Field(gt=0, le=10_000_000)]
SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]


def _array(value):
    return tuple(value) if isinstance(value, list) else value


Interval = Annotated[tuple[float, float], BeforeValidator(_array)]
Vector = Annotated[tuple[float, float, float], BeforeValidator(_array)]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False,
                              validate_default=True, revalidate_instances="always")


class Extents(Contract):
    x: Interval
    y: Interval
    z: Interval

    @model_validator(mode="after")
    def ordered(self) -> Self:
        for axis in "xyz":
            lo, hi = getattr(self, axis)
            if not (lo < hi and math.isfinite(hi-lo)):
                raise ValueError(f"{axis} extent must have positive finite length")
        return self


class MeshSpec(Contract):
    sha256: SHA256
    # The length unit here applies to Solver readback, not raw HDF5 storage.
    solver_length_unit: Literal["m"]
    cell_count: Count
    extents_m: Extents
    min_orthogonal_quality: Fraction
    max_equivolume_skew: Fraction | None = None
    max_aspect_ratio: Annotated[float, Field(ge=1)] | None = None
    periodic_translation_m: Vector | None = None


class MaterialPair(Contract):
    fluid: Material
    solid: Material


class Boundary(Contract):
    axis: Axis
    inlet_velocity_m_s: Positive
    inlet_temperature_k: Positive
    outlet_gauge_pressure_pa: float
    backflow_temperature_k: Positive
    initial_temperature_k: Positive
    # A measured reference is optional. Never use the nominal area as a
    # substitute for a missing native integral on a new grid.
    inlet_area_m2: Positive | None = None
    hydraulic_diameter_m: Positive | None = None
    flow_length_m: Positive | None = None


class Turbulence(Contract):
    intensity_fraction: Fraction
    length_scale_m: Positive


class Physics(Contract):
    model: Literal["conjugate-heat-transfer"]
    formulation: Literal["pressure-based"]
    energy: bool
    viscous: Literal["laminar", "sst-k-omega"]
    turbulence: Turbulence | None = None
    arrangement: Literal["co-current", "counter-current", "cross-flow"]
    operating_pressure_pa: Positive
    gravity: bool
    solid_initial_temperature_k: Positive
    exterior_heat_flux_w_m2: float


class Numerics(Contract):
    coupling: Literal["SIMPLE"]
    pressure: Literal["second-order", "standard"]
    momentum: Literal["second-order-upwind"]
    energy: Literal["second-order-upwind"]
    initial_gauge_pressure_pa: float
    initial_velocity_m_s: float
    inlet_pressure_extrapolation: bool = True
    pressure_relaxation: Annotated[float, Field(ge=0.1, le=0.3)] = 0.3
    momentum_relaxation: Annotated[float, Field(ge=0.2, le=0.7)] = 0.7


class SteadyControl(Contract):
    mode: Literal["steady"]
    first_order_iterations: Annotated[int, Field(ge=0, le=1_000_000)]
    second_order_iterations: Count
    report_every: Count
    checkpoint_every: Count | None = None

    @property
    def total(self):
        return self.first_order_iterations + self.second_order_iterations

    @model_validator(mode="after")
    def aligned(self) -> Self:
        if self.first_order_iterations % self.report_every or self.second_order_iterations % self.report_every:
            raise ValueError("both iteration budgets must be divisible by report_every")
        if self.checkpoint_every and (self.checkpoint_every % self.report_every or self.checkpoint_every > self.total):
            raise ValueError("checkpoint_every must align to a report within the run")
        if self.total // self.report_every > 20_000:
            raise ValueError("too many report blocks for the local Journal adapter")
        return self


class TransientControl(Contract):
    mode: Literal["transient"]
    scheme: Literal["first-order-implicit"]
    time_step_s: Positive
    steps: Annotated[int, Field(gt=0, le=20_000)]
    inner_iterations: Annotated[int, Field(gt=0, le=10_000)]
    # Optional redundant native unit readback. Physics, user inputs and calculation stay SI.
    bulk_temperature_readback: Literal["kelvin", "kelvin-celsius"] = "kelvin"
    # Every time step must be observable for a storage balance.
    report_every: Annotated[int, Field(ge=1, le=1)] = 1
    checkpoint_every: Count | None = None

    @property
    def duration_s(self):
        return self.time_step_s * self.steps

    @model_validator(mode="after")
    def valid_time(self) -> Self:
        if not math.isfinite(self.duration_s):
            raise ValueError("nonfinite transient duration")
        if self.checkpoint_every and self.checkpoint_every > self.steps:
            raise ValueError("checkpoint interval exceeds transient budget")
        return self


class ResidualLimits(Contract):
    continuity: Fraction
    x_velocity: Fraction
    y_velocity: Fraction
    z_velocity: Fraction
    energy: Fraction


class Criteria(Contract):
    residuals: ResidualLimits
    residual_window: Count
    stability_samples: Annotated[int, Field(ge=3, le=20_000)]
    mass_imbalance: Fraction
    energy_imbalance: Fraction
    relative_range: Fraction
    temperature_range_k: Positive
    # Through-plane heat conduction may differ appreciably between meshes.
    wall_duty_mismatch: Fraction
    require_positive_pressure_drop: bool = True
    advective_check: Literal["required", "diagnostic"] = "required"


class CaseConfig(Contract):
    schema_version: Literal["fluent-auto-cfd/cht-v2"]
    name: Annotated[str, Field(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
    units: Literal["SI"]
    purpose: Literal["regression", "engineering", "time-advance-check"]
    mesh: MeshSpec
    materials: MaterialPair
    zones: ZoneMap
    hot: Boundary
    cold: Boundary
    physics: Physics
    numerics: Numerics
    control: SteadyControl | TransientControl = Field(discriminator="mode")
    criteria: Criteria

    def canonical(self) -> bytes:
        doc = self.model_dump(mode="json")
        if doc["control"].get("bulk_temperature_readback") == "kelvin":
            del doc["control"]["bulk_temperature_readback"]
        # The original v2 snapshots used the native SIMPLE defaults implicitly.
        # Preserve those identities when the optional relaxation controls are unchanged.
        for key, default in (("pressure_relaxation", 0.3), ("momentum_relaxation", 0.7),
                             ("inlet_pressure_extrapolation", True)):
            if doc["numerics"][key] == default:
                del doc["numerics"][key]
        return json.dumps(doc, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()
