"""Constant-property sensible heat, finite-area coefficients and terminal differences."""
from __future__ import annotations

from math import isfinite, log, log1p

from ..monitoring.conservation import _rounding


def log_mean(first: float, second: float) -> float:
    """Logarithmic mean of two positive temperature differences, including equality."""
    if not all(isfinite(t) and t > 0 for t in (first, second)):
        raise ValueError("Log mean requires two positive terminal differences")
    high, low = max(first, second), min(first, second)
    if high == low:
        return high
    if high - low < low:
        return (high - low) / log1p((high - low) / low)
    return (high - low) / (log(high) - log(low))


def side_heat(*, side: str, mass: float, cp: float, conductivity: float,
              diameter: float | None, area: float, tin: float, tout: float,
              twall: float, wall: float, ports: float, mismatch_limit: float) -> dict:
    """Positive duty denotes heat lost on the hot side or gained on the cold side."""
    sign = -1 if side == "hot" else 1
    duty = sign * wall
    capacity = mass * cp
    advection = sign * capacity * (tout - tin)
    if min(tin, tout, twall, area, duty, capacity, advection, -sign * ports) <= 0:
        raise ValueError(f"{side}: invalid temperatures, area, flow or heat direction")
    if abs(tout - tin) <= _rounding(tin) + _rounding(tout):
        raise ValueError(f"{side}: advective temperature difference below report resolution")
    mismatch = abs(duty - advection) / max(duty, advection)
    reference = (tin + tout) / 2
    drive = sign * (twall - reference)
    bound = _rounding(twall) + (_rounding(tin) + _rounding(tout)) / 2
    h = nu = None
    unavailable = {}
    if drive <= bound:
        unavailable["h_effective_w_m2_k"] = unavailable["nu_effective"] = (
            "nonpositive_or_unresolved_mean_driving_temperature")
    else:
        h = duty / (area * drive)
        if diameter is None:
            unavailable["nu_effective"] = "missing_hydraulic_diameter"
        else:
            nu = h * diameter / conductivity
    return {"t_in_k": tin, "t_out_k": tout, "t_wall_k": twall, "t_reference_k": reference,
            "wall_area_m2": area, "wall_driving_difference_k": drive,
            "q_wall_w": wall, "q_ports_w": ports, "duty_w": duty, "q_adv_w": advection,
            "capacity_rate_w_k": capacity, "wall_duty_mismatch": mismatch,
            "within_wall_duty_limit": mismatch <= mismatch_limit,
            "h_effective_w_m2_k": h, "nu_effective": nu, "unavailable": unavailable}


def exchanger_heat(hot: dict, cold: dict, arrangement: str) -> dict:
    """Report separate hot-port, cold-port and wall bases when they differ."""
    hi, ho = hot["t_in_k"], hot["t_out_k"]
    ci, co = cold["t_in_k"], cold["t_out_k"]
    cmin, cmax = sorted((hot["capacity_rate_w_k"], cold["capacity_rate_w_k"]))
    if hi - ci <= _rounding(hi) + _rounding(ci):
        raise ValueError("Hot inlet must be measurably warmer than the cold inlet")
    qmax = cmin * (hi - ci)
    eps = hot["q_adv_w"] / qmax
    eps_cold = cold["q_adv_w"] / qmax
    if max(eps, eps_cold) > 1:
        raise ValueError("Port heat recovery exceeds the sensible heat capacity limit")
    unavailable = {}
    differences = lmtd = ua = None
    if arrangement == "co-current":
        ends = ((hi, ci), (ho, co))
    elif arrangement == "counter-current":
        ends = ((hi, co), (ho, ci))
    elif arrangement == "cross-flow":
        ends = None
    else:
        raise ValueError("Unsupported exchanger arrangement")
    if ends is None:
        unavailable["lmtd_k"] = unavailable["ua_w_k"] = "cross_flow_requires_validated_correction"
    else:
        differences = [a - b for a, b in ends]
        if any(a - b <= _rounding(a) + _rounding(b) for a, b in ends):
            unavailable["lmtd_k"] = unavailable["ua_w_k"] = "nonpositive_or_unresolved_terminal_difference"
        else:
            lmtd = log_mean(*differences)
            ua = hot["duty_w"] / lmtd
    return {"arrangement": arrangement, "terminal_differences_k": differences, "lmtd_k": lmtd,
            "ua_w_k": ua, "c_min_w_k": cmin, "c_max_w_k": cmax, "capacity_ratio": cmin / cmax,
            "q_max_w": qmax, "effectiveness": eps, "cold_port_effectiveness": eps_cold,
            "wall_duty_over_q_max": hot["duty_w"] / qmax,
            "wall_imbalance": abs(hot["duty_w"] - cold["duty_w"]) / max(hot["duty_w"], cold["duty_w"]),
            "advective_imbalance": abs(hot["q_adv_w"] - cold["q_adv_w"]) / max(hot["q_adv_w"], cold["q_adv_w"]),
            "unavailable": unavailable}
