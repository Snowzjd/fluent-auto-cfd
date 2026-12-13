"""Offline model consistency and separate, narrower V221 execution eligibility."""
from __future__ import annotations

import math

from .models import CaseConfig, SIDES, SteadyControl
from ..physics.material_library import builtin_materials


def validate_physics(case: CaseConfig) -> None:
    p = case.physics
    if not p.energy:
        raise ValueError("Conjugate heat transfer requires the energy equation")
    if (p.viscous == "laminar") != (p.turbulence is None):
        raise ValueError("Only a turbulent model may specify and must specify turbulence inputs")
    if case.materials.fluid.kind != "fluid" or case.materials.solid.kind != "solid":
        raise ValueError("Wrong material kind for a CHT domain")
    if case.materials.fluid.fluent_name == case.materials.solid.fluent_name:
        raise ValueError("Fluid and solid must be distinct materials")
    if not case.hot.inlet_temperature_k > case.cold.inlet_temperature_k:
        raise ValueError("The hot inlet must be strictly warmer than the cold inlet")
    temps = [p.solid_initial_temperature_k]
    for side in SIDES:
        stream = getattr(case, side)
        temps.extend((stream.inlet_temperature_k, stream.initial_temperature_k, stream.backflow_temperature_k))
        for gauge in (stream.outlet_gauge_pressure_pa, case.numerics.initial_gauge_pressure_pa):
            absolute = p.operating_pressure_pa + gauge
            if not math.isfinite(absolute) or absolute <= 0:
                raise ValueError(f"{side}: invalid absolute pressure")
    # A passive CHT solution can span the initial and imposed temperature envelope.
    for material in (case.materials.fluid, case.materials.solid):
        for t in (min(temps), max(temps)):
            material.at(t)
    hot, cold = case.hot.axis, case.cold.axis
    actual = ("co-current" if hot == cold else
              "counter-current" if hot[1] == cold[1] else "cross-flow")
    if p.arrangement != actual:
        raise ValueError("Inconsistent flow axes and arrangement")
    z = case.zones
    roles = [*z.hot.__dict__.values(), *z.cold.__dict__.values(), z.solid, *z.insulated, *z.periodic]
    names = [v.casefold() for v in roles if isinstance(v, str)]
    if len(set(names)) != len(names):
        raise ValueError("An explicit zone cannot be assigned to two different roles")
    if p.exterior_heat_flux_w_m2 != 0 and z.insulated:
        raise ValueError("An insulated exterior cannot specify a nonzero heat flux")
    periodic = case.mesh.periodic_translation_m
    if bool(z.periodic) != (periodic is not None) or len(z.periodic) > 1:
        raise ValueError("Provide one explicit periodic translation per supported primary pair")
    if periodic is not None and not any(periodic):
        raise ValueError("A translational periodic pair needs nonzero translation")
    ctrl, limits = case.control, case.criteria
    if isinstance(ctrl, SteadyControl):
        if case.purpose == "time-advance-check":
            raise ValueError("A time-advance-check requires transient control")
        if (ctrl.second_order_iterations < limits.residual_window or
                ctrl.second_order_iterations // ctrl.report_every < limits.stability_samples):
            raise ValueError("Insufficient second-order samples for the requested steady windows")
    elif limits.relative_range >= 1:
        raise ValueError("Transient window relative_range must be strictly less than 1")
    elif ctrl.inner_iterations < limits.residual_window:
        raise ValueError("Transient inner_iterations must allow the full residual window in each step")


def validate_v221(case: CaseConfig) -> None:
    """Never silently substitute available Fluent options for requested physics."""
    validate_physics(case)
    if case.physics.viscous != "laminar" or case.physics.gravity:
        raise ValueError("V221 CHT supports laminar flow with gravity off")
    if case.physics.exterior_heat_flux_w_m2 != 0:
        raise ValueError("V221 CHT requires adiabatic exterior walls")
    if case.numerics.initial_velocity_m_s != 0 or case.numerics.initial_gauge_pressure_pa != 0:
        raise ValueError("V221 CHT only supports zero initial velocity and gauge pressure")
    from ..physics.nitrogen import is_nitrogen, validate_nitrogen
    if is_nitrogen(case):
        validate_nitrogen(case)
        return
    db = builtin_materials()
    for material, key in ((case.materials.fluid, "water"), (case.materials.solid, "aluminum")):
        if material.fluent_name != db[key].fluent_name or material.constants() != db[key].constants():
            raise ValueError(f"V221 CHT requires the qualified constant-property {key} definition")
    if case.mesh.periodic_translation_m:
        vector = case.mesh.periodic_translation_m
        if any(vector["xyz".index(getattr(case, side).axis[1])] for side in SIDES):
            raise ValueError("Only transverse periodicity without axial forcing is supported")
