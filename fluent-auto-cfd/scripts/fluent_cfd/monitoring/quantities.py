"""Engineering quantities derived from one native CHT report in SI units."""

from __future__ import annotations

from math import isfinite

from ..config.models import CaseConfig, SIDES
from ..physics.nitrogen import is_nitrogen


def _number(sample: dict, key: str) -> float:
    value = sample.get(key)
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(number):
                return number
    raise ValueError(f"Missing or invalid finite native value for {key}")


def _temperature(sample: dict, key: str) -> float:
    temperature = _number(sample, key)
    if temperature <= 0:
        raise ValueError(f"{key} must be a positive absolute temperature in K")
    return temperature


def pressure_drop(sample: dict, case: CaseConfig, side: str) -> float:
    """A plausible difference cannot rescue a nonpositive absolute pressure."""
    inlet, outlet = (_number(sample, f"{side}_p_{end}") for end in ("in", "out"))
    drop = inlet - outlet
    if not isfinite(drop):
        raise ValueError(f"Nonfinite derived value for {side}_dp_pa")
    for end, gauge in (("in", inlet), ("out", outlet)):
        absolute = gauge + case.physics.operating_pressure_pa
        if not isfinite(absolute) or absolute <= 0:
            raise ValueError(f"{side}_p_{end} must represent positive finite absolute pressure in Pa")
    return drop


def quantities(sample: dict, case: CaseConfig) -> dict[str, float | None]:
    """Return signed pressure, flow and heat metrics from a collector report.

    Wall duty and advection are positive for hot-side heat loss and cold-side
    heat gain. Advection uses the configured fluid's enthalpy difference and
    is unavailable at a nonpositive inlet flow. Native port and wall signs
    are retained for flux balances.
    """
    if not isinstance(sample, dict):
        raise ValueError("Expected a native monitor report dictionary")
    output: dict[str, float | None] = {"solid_t_bulk_k": _temperature(sample, "solid_t_bulk")}
    for side in SIDES:
        mass_in = _number(sample, f"{side}_m_in")
        mass_out = _number(sample, f"{side}_m_out")
        mass_scale = max(abs(mass_in), abs(mass_out))
        if mass_scale == 0:
            raise ValueError(f"{side} inlet and outlet mass rates are both zero")
        temp_in = _temperature(sample, f"{side}_t_in")
        temp_out = _temperature(sample, f"{side}_t_out")
        wall_heat = _number(sample, f"{side}_q_wall")
        sign = -1.0 if side == "hot" else 1.0
        advection = None
        if mass_in > 0:
            if is_nitrogen(case):
                # V221 surface Flow Rate Enthalpy uses adjacent cell h. This is
                # diagnostic only. The independent face audit integrates SV_H.
                # Flow Rate has the positive-inward port convention. A hot
                # stream loses energy to its wall and has positive net inflow.
                advection = -sign * (_number(sample, f"{side}_h_in") + _number(sample, f"{side}_h_out"))
            else:
                advection = sign * mass_in * case.materials.fluid.enthalpy_delta(temp_in, temp_out)

        measures = {
            "dp_pa": pressure_drop(sample, case, side),
            "m_in_kg_s": mass_in,
            "m_out_kg_s": mass_out,
            "mass_error": abs(mass_in / mass_scale + mass_out / mass_scale),
            "t_in_k": temp_in,
            "t_out_k": temp_out,
            "t_wall_k": _temperature(sample, f"{side}_t_wall"),
            "t_bulk_k": _temperature(sample, f"{side}_t_bulk"),
            "q_wall_w": wall_heat,
            "duty_w": sign * wall_heat,
            "q_adv_w": advection,
            "q_ports_w": _number(sample, f"{side}_e_in") + _number(sample, f"{side}_e_out"),
        }
        for name, value in measures.items():
            key = f"{side}_{name}"
            if value is not None and not isfinite(value):
                raise ValueError(f"Nonfinite derived value for {key}")
            output[key] = value
    return output
