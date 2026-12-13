"""Engineering measures from accepted native steady SCN2 scalar reports."""

from __future__ import annotations

from math import isclose

from ..config.models import SIDES, CaseConfig
from ..monitoring.conservation import _rounding
from ..monitoring.quantities import _number
from .hydraulic import hydraulic_metrics
from .thermal import log_mean


OWNER_ENTHALPY_BASIS = "native_flow_rate_owner_cell_enthalpy"
EFFECTIVENESS_UNAVAILABLE = "qualified_face_enthalpy_unavailable"
CONDUCTIVITY = "thermal_conductivity_w_m_k"
SPECIFIC_HEAT = "specific_heat_j_kg_k"

DEFINITIONS = {
    "reference": "Tref = (Tin + Tout)/2 from mass-weighted native port temperatures. "
                 "Hydraulic properties are evaluated separately at each inlet.",
    "power": "Qwall is signed into the fluid. s=-1 hot, +1 cold. Duty=s*Qwall. "
             "Qadv preserves the signed-duty native Flow Rate Enthalpy difference using owner cells.",
    "advective_basis": OWNER_ENTHALPY_BASIS,
    "wall_duty_mismatch": "abs(Duty-Qadv)/max(Duty,abs(Qadv)). Qports is signed inlet plus outlet total heat flow.",
    "velocity": "u=m_in/(rho(Tin)*Ain). Ain is the native inlet area. Dh and L are explicit case scales.",
    "dimensionless": "Re=rho(Tin)*u*Dh/mu(Tin). Pr=cp(Tin)*mu(Tin)/k(Tin). Nu_eff=h_eff*Dh/k(Tref).",
    "darcy_apparent": "2*dp*Dh/(rho(Tin)*u^2*L) includes local losses and flow development.",
    "capacity": "Local inlet capacity rates C_i=m_i*cp(Tin_i) and their ratio describe inlet states. "
                "For the shared fixed-pressure table, Qmax=min(m_hot,m_cold)*integral(cp(T),Tc,in,Th,in).",
    "effectiveness": "Native owner-cell enthalpy rates are diagnostic. Qualified port-face enthalpy is required "
                     "for port effectiveness. Hot wall duty divided by the isobaric Qmax is reported separately.",
    "imbalance": "Wall duty and native advective imbalance use abs(hot-cold)/max(abs(hot),abs(cold)).",
}


def _thermal(side, fluid, metrics, *, mass, area, diameter, tin, tout, twall, cp, limits):
    sign = -1 if side == "hot" else 1
    wall = _number(metrics, side + "_q_wall_w")
    duty = _number(metrics, side + "_duty_w")
    ports = _number(metrics, side + "_q_ports_w")
    advective = _number(metrics, side + "_q_adv_w")
    if min(area, duty, -sign * ports) <= 0 or not isclose(duty, sign * wall, rel_tol=1e-10):
        raise ValueError(f"{side}: inconsistent native wall duty, port heat or wall area")
    port_wall_error = abs(ports + wall) / max(abs(ports), abs(wall))
    if port_wall_error > limits.energy_imbalance:
        raise ValueError(f"{side}: inconsistent native port and wall heat")
    mismatch = abs(duty - advective) / max(duty, abs(advective))
    reference = (tin + tout) / 2
    conductivity = fluid.at(reference)[CONDUCTIVITY]
    drive = sign * (twall - reference)
    bound = _rounding(twall) + (_rounding(tin) + _rounding(tout)) / 2
    unavailable = {}
    h = nu = None
    if drive <= bound:
        reason = "nonpositive_or_unresolved_mean_driving_temperature"
        unavailable.update(h_effective_w_m2_k=reason, nu_effective=reason)
    else:
        h = duty / (area * drive)
        if diameter is None:
            unavailable["nu_effective"] = "missing_hydraulic_diameter"
        else:
            nu = h * diameter / conductivity
    return {
        "t_in_k": tin, "t_out_k": tout, "t_wall_k": twall, "t_reference_k": reference,
        "wall_area_m2": area, "wall_driving_difference_k": drive,
        "q_wall_w": wall, "q_ports_w": ports, "duty_w": duty, "q_adv_w": advective,
        "capacity_rate_w_k": mass * cp, "wall_duty_mismatch": mismatch,
        "within_wall_duty_limit": mismatch <= limits.wall_duty_mismatch,
        "h_effective_w_m2_k": h, "nu_effective": nu,
        "nu_conductivity_temperature_k": reference, "nu_conductivity_w_m_k": conductivity,
        "port_wall_error": port_wall_error, "unavailable": unavailable,
    }


def _side(case, metrics, geometry, side):
    boundary = getattr(case, side)
    limits = case.criteria
    mass_in, mass_out = (_number(metrics, f"{side}_m_{role}_kg_s") for role in ("in", "out"))
    if not mass_in > 0 > mass_out:
        raise ValueError(f"{side}: wrong port mass direction")
    mass_error = abs(mass_in + mass_out) / max(mass_in, -mass_out)
    if mass_error > limits.mass_imbalance:
        raise ValueError(f"{side}: mass imbalance exceeds the configured limit")
    dp = _number(metrics, side + "_dp_pa")
    if limits.require_positive_pressure_drop and dp <= 0:
        raise ValueError(f"{side}: nonpositive pressure drop")

    tin, tout, twall = (_number(metrics, f"{side}_t_{role}_k") for role in ("in", "out", "wall"))
    if not isclose(tin, boundary.inlet_temperature_k, abs_tol=1e-5, rel_tol=0):
        raise ValueError(f"{side}: wrong inlet temperature")
    fluid = case.materials.fluid
    props = fluid.at(tin)
    fluid.at(tout)
    fluid.at(twall)
    case.materials.solid.at(twall)
    cp = props[SPECIFIC_HEAT]
    hydraulic = hydraulic_metrics(
        mass_kg_s=mass_in, inlet_area_m2=_number(geometry["inlet_area_m2"], side), dp_pa=dp,
        density=props["density_kg_m3"], viscosity=props["dynamic_viscosity_pa_s"],
        cp=cp, conductivity=props[CONDUCTIVITY],
        diameter_m=boundary.hydraulic_diameter_m, length_m=boundary.flow_length_m,
    )
    if not isclose(hydraulic["velocity_m_s"], boundary.inlet_velocity_m_s, rel_tol=limits.mass_imbalance):
        raise ValueError(f"{side}: measured inlet area, mass and prescribed velocity disagree")
    thermal = _thermal(
        side, fluid, metrics, mass=mass_in, area=_number(geometry["wall_area_m2"], side),
        diameter=boundary.hydraulic_diameter_m, tin=tin, tout=tout, twall=twall, cp=cp, limits=limits,
    )
    return {**hydraulic, **thermal, "m_in_kg_s": mass_in, "m_out_kg_s": mass_out,
            "mass_error": mass_error, "inlet_property_temperature_k": tin, "inlet_properties": props,
            "unavailable": {**hydraulic["unavailable"], **thermal["unavailable"]}}


def _exchanger(case, hot, cold):
    hi, ho = hot["t_in_k"], hot["t_out_k"]
    ci, co = cold["t_in_k"], cold["t_out_k"]
    if hi - ci <= _rounding(hi) + _rounding(ci):
        raise ValueError("Hot inlet must be measurably warmer than the cold inlet")
    enthalpy_span = case.materials.fluid.enthalpy_delta(ci, hi)
    qmax = min(hot["m_in_kg_s"], cold["m_in_kg_s"]) * enthalpy_span
    cmin, cmax = sorted((hot["capacity_rate_w_k"], cold["capacity_rate_w_k"]))

    unavailable = dict.fromkeys(("effectiveness", "cold_port_effectiveness"), EFFECTIVENESS_UNAVAILABLE)
    # validate_nitrogen has already restricted this branch to counter-current.
    ends = ((hi, co), (ho, ci))
    differences = [a - b for a, b in ends]
    lmtd = ua = None
    if any(a - b <= _rounding(a) + _rounding(b) for a, b in ends):
        unavailable["lmtd_k"] = unavailable["ua_w_k"] = "nonpositive_or_unresolved_terminal_difference"
    else:
        lmtd = log_mean(*differences)
        ua = hot["duty_w"] / lmtd

    hot_adv, cold_adv = hot["q_adv_w"], cold["q_adv_w"]
    scale = max(abs(hot_adv), abs(cold_adv))
    advective_imbalance = abs(hot_adv - cold_adv) / scale if scale else None
    if advective_imbalance is None:
        unavailable["advective_imbalance"] = "zero_native_owner_enthalpy_difference"
    wall_imbalance = abs(hot["duty_w"] - cold["duty_w"]) / max(hot["duty_w"], cold["duty_w"])
    if wall_imbalance > case.criteria.energy_imbalance:
        raise ValueError("Hot and cold wall duties disagree")

    return {
        "arrangement": case.physics.arrangement, "terminal_differences_k": differences, "lmtd_k": lmtd,
        "ua_w_k": ua, "c_min_w_k": cmin, "c_max_w_k": cmax, "capacity_ratio": cmin / cmax,
        "q_max_w": qmax, "inlet_enthalpy_span_j_kg": enthalpy_span,
        "effectiveness": None, "cold_port_effectiveness": None,
        "wall_duty_over_q_max": hot["duty_w"] / qmax, "wall_imbalance": wall_imbalance,
        "advective_imbalance": advective_imbalance, "unavailable": unavailable,
    }


def nitrogen_metrics(case: CaseConfig, metrics: dict, geometry: dict) -> dict:
    """Use accepted native scalars only. Face-field qualification is a separate consumer."""
    from ..physics.nitrogen import validate_nitrogen

    validate_nitrogen(case)
    sides = {side: _side(case, metrics, geometry, side) for side in SIDES}
    exchanger = _exchanger(case, sides["hot"], sides["cold"])
    limits, fluid = case.criteria, case.materials.fluid
    limitations = [
        "Requires accepted steady G3 and G4 evidence for release. Scalar metrics do not verify convergence.",
        "The fluid property table is isobaric. The apparent Darcy factor includes local losses "
        "and flow development in the short passage.",
        "Effective h and Nu use the area-averaged fluid-side wall temperature and the mean of "
        "mass-weighted inlet and outlet temperatures. Apparent UA uses the terminal bulk temperatures.",
        "Native Flow Rate Enthalpy uses adjacent owner-cell enthalpy. The reported difference is "
        "diagnostic and can differ from port-face enthalpy or wall duty.",
        "Port effectiveness is unavailable from these native scalar reports. The wall-duty/Qmax "
        "ratio uses a separate fixed-pressure enthalpy-span reference.",
    ]
    if any(not row["within_wall_duty_limit"] for row in sides.values()):
        limitations.append("At least one native owner-cell enthalpy difference and wall duty diverge "
                           "beyond the configured diagnostic threshold.")
    return {
        **sides, "exchanger": exchanger, "case_sha256": case.sha256,
        "applicability": {"mode": "steady", "properties": "temperature_dependent",
                          "advective_check": limits.advective_check,
                          "wall_duty_mismatch_limit": limits.wall_duty_mismatch,
                          "energy_imbalance_limit": limits.energy_imbalance},
        "fluid": {"name": fluid.fluent_name, "source": fluid.source,
                  "property_reference_pressure_pa": case.physics.operating_pressure_pa,
                  "valid_temperature_k": fluid.valid_temperature_k},
        "limitations": limitations,
    }

