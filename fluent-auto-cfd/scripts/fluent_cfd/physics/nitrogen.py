"""Qualified steady, fixed-pressure nitrogen configuration. This is not a general gas EOS."""
from __future__ import annotations

from hashlib import sha256
import json
from math import isfinite

from ..config.models import CaseConfig, SIDES, SteadyControl

MATERIAL_SHA256 = "43974c918141ea9ba09ac71573423da7809db0e7084aa70464bf66112df46daa"
PRESSURE_PA = 5_000_000.
MAX_GAUGE_PA = 1_000.
TEMPERATURE_K = (150., 220.)
MOLECULAR_WEIGHT = 28.01348


def is_nitrogen(case: CaseConfig) -> bool:
    return case.materials.fluid.fluent_name == "scn2"


def validate_nitrogen(case: CaseConfig) -> None:
    """Limit execution to the tested laminar, single-phase two-stream CHT family."""
    snapshot = json.dumps(case.materials.model_dump(mode="json"), sort_keys=True, allow_nan=False,
                          separators=(",",":")).encode("utf8")
    if sha256(snapshot).hexdigest() != MATERIAL_SHA256:
        raise ValueError("SCN2 requires the qualified 5 MPa NITROGEN.FLD and NIST ss316 property tables")
    if not isinstance(case.control, SteadyControl) or case.physics.viscous != "laminar" or case.physics.gravity:
        raise ValueError("SCN2 is qualified for steady laminar flow without gravity only")
    if (case.physics.operating_pressure_pa != PRESSURE_PA or case.physics.arrangement != "counter-current"
            or case.physics.exterior_heat_flux_w_m2 != 0 or not case.physics.energy
            or case.numerics.initial_gauge_pressure_pa != 0 or case.numerics.initial_velocity_m_s != 0):
        raise ValueError("SCN2 requires a passive 5 MPa counter-current CHT case starting from rest")
    if case.zones.periodic:
        raise ValueError("This SCN2 route requires two closed channels without periodic boundaries")
    if case.criteria.advective_check != "diagnostic":
        raise ValueError("V221 flow-rate enthalpy uses adjacent cell values. Use diagnostic and check CFF face enthalpy")
    if not (case.criteria.require_positive_pressure_drop and case.criteria.mass_imbalance <= 1e-4
            and case.criteria.energy_imbalance <= .01 and case.criteria.wall_duty_mismatch <= .01):
        raise ValueError("SCN2 requires positive drops, mass <= 1e-4 and heat balance limits <= 1%")
    temps = [case.physics.solid_initial_temperature_k]
    fluid = case.materials.fluid
    mu_floor = min(fluid.dynamic_viscosity_pa_s.values)
    for side in SIDES:
        boundary = getattr(case, side)
        temps.extend((boundary.inlet_temperature_k, boundary.initial_temperature_k, boundary.backflow_temperature_k))
        if boundary.outlet_gauge_pressure_pa != 0:
            raise ValueError("SCN2 outlets require 0 Pa gauge at the tabulated absolute pressure")
        if not all((boundary.hydraulic_diameter_m, boundary.inlet_area_m2, boundary.flow_length_m)):
            raise ValueError("SCN2 requires channel Dh, inlet area and length")
        density = fluid.at(boundary.inlet_temperature_k)["density_kg_m3"]
        bound = density * boundary.inlet_velocity_m_s * boundary.hydraulic_diameter_m / mu_floor
        if not (0 < bound <= 1700):
            raise ValueError(f"{side} SCN2 exceeds the conservative laminar regression Re bound")
    if min(temps) < 155 or max(temps) > 210:
        raise ValueError("SCN2 prescribed temperatures must lie in 155–210 K, inside the property audit interval")


def envelope_checks(sample, case):
    """Report-time extrema guard the fixed-pressure approximation in both fluid volumes."""
    checks = {}
    for side in SIDES:
        for field, lo, hi in (("t", *TEMPERATURE_K), ("p", -MAX_GAUGE_PA, MAX_GAUGE_PA)):
            low, high = (sample.get(f"{side}_{field}_{suffix}") for suffix in ("min","max"))
            checks[f"{side}_{field}_envelope"] = (
                all(type(v) in (float,int) and isfinite(v) for v in (low,high))
                and lo <= low <= high <= hi)
        for end in ("in","out"):
            gauge = sample.get(f"{side}_p_{end}")
            temp = sample.get(f"{side}_t_{end}")
            checks[f"{side}_{end}_envelope"] = (
                all(type(v) in (float,int) and isfinite(v) for v in (gauge,temp))
                and abs(gauge) <= MAX_GAUGE_PA and TEMPERATURE_K[0] <= temp <= TEMPERATURE_K[1])
    return checks
