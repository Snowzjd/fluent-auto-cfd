"""Postprocess an accepted steady G3 snapshot without field interpolation.

The caller binds the accepted run, configuration and initialization audit.
Scalar reports alone do not certify convergence or replace the G3 audit.
"""
from __future__ import annotations

import json
from math import isclose

from ..config.models import CaseConfig, SIDES
from ..monitoring.quantities import _number
from .hydraulic import hydraulic_metrics
from .nitrogen_metrics import DEFINITIONS as _NITROGEN_DEFINITIONS, OWNER_ENTHALPY_BASIS, nitrogen_metrics
from .thermal import exchanger_heat, side_heat


_UNITS = {
    "temperature": "K", "temperature_difference": "K", "pressure_drop": "Pa",
    "area": "m^2", "length": "m", "mass_flow": "kg/s", "velocity": "m/s",
    "heat_rate": "W", "capacity_rate": "W/K", "ua": "W/K", "h_effective": "W/(m^2 K)",
    "re": "1", "pr": "1", "nu_effective": "1", "darcy_apparent": "1",
    "effectiveness": "1", "ratios_and_mismatches": "1",
}
_DEFINITIONS = {
    "inputs": "G3 quantities and measured audit_initialization inlet_area_m2, wall_area_m2 by side.",
    "ports": "Mass-weighted static temperatures. Area-weighted static dp = pin - pout.",
    "reference": "Tref = (Tin + Tout)/2. Properties are constant. No volume-average substitution.",
    "wall": "Area-weighted fluid-side wall temperature and its own wetted area. No shadow area.",
    "power": "Qwall is signed into the fluid. s=-1 hot, +1 cold. Duty=s*Qwall. Qadv=s*m_in*cp*(Tout-Tin).",
    "wall_duty_mismatch": "abs(Duty-Qadv)/max(Duty,Qadv). Qports = signed Ein + Eout.",
    "port_wall_error": "abs(Qports+Qwall)/max(abs(Qports),abs(Qwall)) for an adiabatic steady side.",
    "velocity": "u=m_in/(rho*Ain). Dh and L are explicitly supplied case scales.",
    "dimensionless": "Re=rho*u*Dh/mu. Pr=cp*mu/k. Nu_eff=h_eff*Dh/k.",
    "darcy_apparent": "2*dp*Dh/(rho*u^2*L), referenced to the inlet bulk speed.",
    "h_effective": "Duty/(Awall*s*(Twall-Tref)). Twall is a surface average and may vary spatially.",
    "terminal_differences": "Co-current: hi-ci, ho-co. Counter-current: hi-co, ho-ci. h/c hot/cold, i/o inlet/outlet.",
    "lmtd": "(dT1-dT2)/ln(dT1/dT2), with equal positive differences giving dT1.",
    "ua": "Apparent conductance = hot wall duty/LMTD. No area-normalized overall U is inferred.",
    "capacity": "C=m_in*cp. Cr=Cmin/Cmax. Qmax=Cmin*(Th,in-Tc,in).",
    "effectiveness": "Hot port Qadv/Qmax. Cold port recovery and hot wall duty/Qmax are separate.",
    "imbalance": "abs(hot-cold)/max(hot,cold) for the indicated positive duty basis.",
}


def _side(case, metrics, geometry, side, props):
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
    area = _number(geometry["inlet_area_m2"], side)
    wall_area = _number(geometry["wall_area_m2"], side)
    diameter = boundary.hydraulic_diameter_m
    cp, k = props["specific_heat_j_kg_k"], props["thermal_conductivity_w_m_k"]
    hydraulic = hydraulic_metrics(
        mass_kg_s=mass_in, inlet_area_m2=area, dp_pa=dp, density=props["density_kg_m3"],
        viscosity=props["dynamic_viscosity_pa_s"], cp=cp, conductivity=k,
        diameter_m=diameter, length_m=boundary.flow_length_m)
    if not isclose(hydraulic["velocity_m_s"], boundary.inlet_velocity_m_s, rel_tol=limits.mass_imbalance):
        raise ValueError(f"{side}: measured inlet area, mass and prescribed velocity disagree")
    tin, tout, twall = (_number(metrics, f"{side}_t_{role}_k") for role in ("in", "out", "wall"))
    if not isclose(tin, boundary.inlet_temperature_k, abs_tol=1e-5, rel_tol=0):
        raise ValueError(f"{side}: wrong inlet temperature")
    for t in (tin, tout, twall):
        case.materials.fluid.at(t)
    case.materials.solid.at(twall)
    thermal = side_heat(
        side=side, mass=mass_in, cp=cp, conductivity=k, diameter=diameter, area=wall_area,
        tin=tin, tout=tout, twall=twall, wall=_number(metrics, side + "_q_wall_w"),
        ports=_number(metrics, side + "_q_ports_w"), mismatch_limit=limits.wall_duty_mismatch)
    port_rate, wall_rate = thermal["q_ports_w"], thermal["q_wall_w"]
    thermal["port_wall_error"] = abs(port_rate + wall_rate) / max(abs(port_rate), abs(wall_rate))
    if thermal["port_wall_error"] > limits.energy_imbalance:
        raise ValueError(f"{side}: inconsistent native port and wall heat")
    for key in ("q_adv_w", "duty_w"):
        if not isclose(thermal[key], _number(metrics, side + "_" + key), rel_tol=1e-10):
            raise ValueError(f"{side}: inconsistent G3 {key}")
    if not thermal["within_wall_duty_limit"] and limits.advective_check == "required":
        raise ValueError(f"{side}: wall versus advective heat exceeds the configured limit")
    unavailable = {**hydraulic["unavailable"], **thermal["unavailable"]}
    return {**hydraulic, **thermal, "m_in_kg_s": mass_in, "m_out_kg_s": mass_out,
            "mass_error": mass_error, "unavailable": unavailable}


def engineering_metrics(case: CaseConfig, metrics: dict, geometry: dict) -> dict:
    """Compute SI metrics for a supported steady, adiabatic snapshot."""
    from ..physics.nitrogen import is_nitrogen

    if case.control.mode != "steady":
        raise ValueError("Engineering snapshot requires steady G3 acceptance")
    if not case.physics.energy or case.physics.exterior_heat_flux_w_m2 != 0:
        raise ValueError("Requires energy and an adiabatic exterior")
    if (not isinstance(metrics, dict) or not isinstance(geometry, dict)
            or geometry.get("passed", True) is not True
            or any(not isinstance(geometry.get(k), dict) for k in ("inlet_area_m2", "wall_area_m2"))):
        raise ValueError("Missing accepted native area reports or G3 metrics")
    if case.materials.fluid.kind != "fluid" or case.materials.solid.kind != "solid":
        raise ValueError("Expected separate fluid and solid material assignments")
    if is_nitrogen(case):
        result = nitrogen_metrics(case, metrics, geometry)
        result["definitions"] = {**_DEFINITIONS, **_NITROGEN_DEFINITIONS}
        result["units"] = {**_UNITS, "inlet_enthalpy_span": "J/kg", "thermal_conductivity": "W/(m K)",
                           "property_reference_pressure": "Pa"}
        json.dumps(result, allow_nan=False)
        return result
    props = case.materials.fluid.constants()
    case.materials.solid.constants()
    sides = {s: _side(case, metrics, geometry, s, props) for s in SIDES}
    exchanger = exchanger_heat(sides["hot"], sides["cold"], case.physics.arrangement)
    limits = case.criteria
    if exchanger["wall_imbalance"] > limits.energy_imbalance:
        raise ValueError("Hot and cold wall duties disagree")
    if limits.advective_check == "required" and exchanger["advective_imbalance"] > limits.energy_imbalance:
        raise ValueError("Hot and cold advective duties disagree")
    limitations = [
        "Requires an accepted steady G3 report. Scalar postprocessing does not verify convergence.",
        "Static pressure drop includes entrance, exit, developing-flow and geometric effects. "
        "The apparent Darcy factor is not a fully developed friction correlation.",
        "Effective h and Nu use representative mean temperatures, not a uniform-wall boundary condition.",
        "Apparent UA uses terminal bulk temperatures. No local coefficient or cross-flow correction is assumed.",
        "Short-channel port conduction can separate wall duty from sensible port recovery. "
        "Their difference alone does not isolate thermal conduction.",
    ]
    if any(not row["within_wall_duty_limit"] for row in sides.values()):
        limitations.append("Wall and advective duty differ beyond the configured diagnostic threshold. "
                           "Treat hot and cold recovery and wall-based conductance as distinct measures.")
    result = {
        **sides, "exchanger": exchanger, "case_sha256": case.sha256,
        "applicability": {"mode": "steady", "properties": "constant", "advective_check": limits.advective_check,
                          "wall_duty_mismatch_limit": limits.wall_duty_mismatch,
                          "energy_imbalance_limit": limits.energy_imbalance},
        "fluid": {"name": case.materials.fluid.fluent_name, "source": case.materials.fluid.source, **props},
        "definitions": dict(_DEFINITIONS), "limitations": limitations, "units": dict(_UNITS),
    }
    json.dumps(result, allow_nan=False)
    return result


def released_metrics(run) -> dict:
    """Apply G3/G4 publication rules after native replay, before every data export.

    Do not change the G3 snapshot or the original Fluent verdict. Small temperature
    changes can switch the sign or resolvability of a denominator, even for two
    temperature readings that agree to within the native reopen tolerance.
    """
    from ..monitoring.conservation import sensible_qualified

    if run.g3.get("passed") is not True or run.g4.get("passed") is not True:
        raise ValueError("Engineering release requires accepted G3 and G4")
    measured = run.setup["geometry"]
    result = engineering_metrics(run.case, run.g3["metrics"], measured)
    reopened = engineering_metrics(run.case, run.g4["metrics"], measured)
    for section, names in (("hot", ("h_effective_w_m2_k", "nu_effective")),
                           ("cold", ("h_effective_w_m2_k", "nu_effective")),
                           ("exchanger", ("lmtd_k", "ua_w_k"))):
        for key in names:
            if reopened[section][key] is None and result[section][key] is not None:
                result[section][key] = None
                reason = reopened[section]["unavailable"][key]
                result[section]["unavailable"][key] = "reopen_" + reason
                result["limitations"].append(f"{section}.{key} unavailable after independent readback: {reason}.")
    if (result["definitions"].get("advective_basis") != OWNER_ENTHALPY_BASIS
            and not sensible_qualified(run.g3, run.g4)):
        exchange = result["exchanger"]
        for key in ("effectiveness", "cold_port_effectiveness"):
            exchange[key] = None
            exchange["unavailable"][key] = "sensible_heat_not_qualified_by_g3_and_g4"
        result["limitations"].append(
            "Port effectiveness withheld. Both the complete G3 window and the G4 reread must pass sensible heat checks.")
    return result
