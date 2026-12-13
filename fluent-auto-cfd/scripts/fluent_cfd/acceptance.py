"""Deterministic V1.2 gates for the steady, co-current double-pipe CHT case.

All port, wall and shadow fluxes are signed *into* their owner domain.
Residuals are solver-scaled. Temperatures are mass-flow-weighted static K;
pressures are area-weighted static Pa. All reported imbalances are fractions.
"""
from __future__ import annotations

from math import fsum, isfinite
from statistics import fmean

SIDES = ("hot", "cold")
AREAS_M2 = {"hot": 5.01847758487e-5, "cold": 1.22325391131e-4}
RESIDUAL_LIMITS = {
    "continuity": 1e-5, "x_velocity": 1e-5, "y_velocity": 1e-5,
    "z_velocity": 1e-5, "energy": 1e-8,
}
MASS_TOL = 1e-4
ENERGY_TOL = 0.01
STABILITY_TOL = 0.005
TEMPERATURE_TOL_K = 0.01
_ENERGY_CHECKS = (
    "energy_imbalance", "hot_energy_imbalance", "cold_energy_imbalance",
    "hot_pair_imbalance", "cold_pair_imbalance", "solid_energy_imbalance",
    "adiabatic_imbalance", "hot_wall_duty_mismatch", "cold_wall_duty_mismatch",
)
_MONITOR_FIELDS = tuple(
    f"{side}_{name}" for side in SIDES
    for name in ("m_in", "m_out", "t_in", "t_out", "p_in", "p_out",
                 "q_wall", "q_shadow", "e_in", "e_out")
) + ("q_exterior", "q_ends")


def _number(row, key):
    x = row.get(key)
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError(f"Missing or nonfinite {key} at iteration {row.get('iteration')}")
    return float(x)


def _series(rows, fields, stride, label):
    if not rows:
        raise ValueError(f"Missing {label} series")
    previous = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid {label} record")
        n = _number(row, "iteration")
        if not n.is_integer() or n < 0 or (previous is not None and n != previous + stride):
            raise ValueError(f"Invalid or discontinuous {label} iteration {n} after {previous}")
        for field in fields:
            if _number(row, field) < 0 and label == "residual":
                raise ValueError(f"Negative residual {field} at iteration {n}")
        previous = n
    return int(previous)


def _ratio(error, scale, name):
    if scale == 0:
        raise ValueError(f"Undefined {name}: zero reference magnitude")
    result = abs(error / scale)
    if not isfinite(result):
        raise ValueError(f"Nonfinite {name}")
    return result


def sample_metrics(row: dict, *, cp=4182.0) -> dict[str, float]:
    """Compute one native report, also used for independent case/data reopen."""
    if not isinstance(row, dict) or not isfinite(cp) or cp <= 0:
        raise ValueError("Expected a monitor record and a positive specific heat")
    data = {key: _number(row, key) for key in _MONITOR_FIELDS}
    out = {}
    for side in SIDES:
        flow, exit_flow = data[f"{side}_m_in"], data[f"{side}_m_out"]
        tin, tout = data[f"{side}_t_in"], data[f"{side}_t_out"]
        sign = 1 if side == "hot" else -1
        out[f"{side}_m_in_kg_s"] = flow
        out[f"{side}_m_out_kg_s"] = exit_flow
        out[f"{side}_mass_imbalance"] = _ratio(flow + exit_flow, flow, f"{side} mass")
        out[f"{side}_t_in_k"] = tin
        out[f"{side}_t_out_k"] = tout
        out[f"{side}_dp_pa"] = data[f"{side}_p_in"] - data[f"{side}_p_out"]
        out[f"{side}_q_w"] = sign * abs(flow) * cp * (tin - tout)
        wall, shadow = data[f"{side}_q_wall"], data[f"{side}_q_shadow"]
        out[f"{side}_q_wall_w"] = wall
        out[f"{side}_q_shadow_w"] = shadow
        # Use exchanged heat, not gross enthalpy (which depends on the reference).
        duty = abs(out[f"{side}_q_w"])
        scale = max(abs(wall), duty)
        # Port conduction can make |m cp ΔT| differ from the signed wall duty.
        # The 1% agreement gate is specific to this double-pipe regression.
        out[f"{side}_wall_duty_mismatch"] = _ratio(
            duty + sign * wall, scale, f"{side} wall vs temperature duty")
        # The sleeve is a boundary of the annulus, the ends belong to the solid.
        sleeve = data["q_exterior"] if side == "cold" else 0.0
        net = fsum((data[f"{side}_e_in"], data[f"{side}_e_out"], wall, sleeve))
        out[f"{side}_energy_imbalance"] = _ratio(net, scale, f"{side} energy")
        out[f"{side}_pair_imbalance"] = _ratio(wall + shadow, scale, f"{side} pair")

    hot, cold = out["hot_q_w"], out["cold_q_w"]
    duty = max(abs(hot), abs(cold))
    out["energy_imbalance"] = _ratio(hot - cold, duty, "hot/cold balance")
    out["q_exterior_w"], out["q_ends_w"] = data["q_exterior"], data["q_ends"]
    solid = fsum((data["hot_q_shadow"], data["cold_q_shadow"], data["q_ends"]))
    out["solid_energy_imbalance"] = _ratio(
        solid, max(abs(data["hot_q_shadow"]), abs(data["cold_q_shadow"]), duty),
        "solid energy")
    out["adiabatic_imbalance"] = _ratio(
        abs(data["q_exterior"]) + abs(data["q_ends"]), duty, "insulated walls")
    if not all(isfinite(x) for x in out.values()):
        raise ValueError("Nonfinite derived engineering quantity")
    return out


def _physical_checks(metrics, expected_temperatures, expected_flows):
    checks = {}
    for side in SIDES:
        flow = metrics[f"{side}_m_in_kg_s"]
        checks[f"{side}_flow_direction"] = flow > 0 > metrics[f"{side}_m_out_kg_s"]
        checks[f"{side}_inlet_flow"] = (
            _ratio(flow - expected_flows[side], expected_flows[side], "inlet flow") <= MASS_TOL
        )
        checks[f"{side}_inlet_temperature"] = (
            abs(metrics[f"{side}_t_in_k"] - expected_temperatures[side]) <= TEMPERATURE_TOL_K
        )
        checks[f"{side}_mass_balance"] = metrics[f"{side}_mass_imbalance"] <= MASS_TOL
        checks[f"{side}_pressure_drop"] = metrics[f"{side}_dp_pa"] > 0
        checks[f"{side}_heat_direction"] = (
            metrics[f"{side}_q_w"] > 0
            and (1 if side == "hot" else -1) * metrics[f"{side}_q_wall_w"] < 0
        )
    checks["cocurrent_temperatures"] = (
        metrics["cold_t_in_k"] < metrics["cold_t_out_k"]
        <= metrics["hot_t_out_k"] < metrics["hot_t_in_k"]
    )
    for key in _ENERGY_CHECKS:
        checks[key] = metrics[key] <= ENERGY_TOL
    return checks


def evaluate(residuals: list[dict], monitors: list[dict], *, warmup=100,
             cp=4182.0, density=998.2, hot_velocity=0.05, cold_velocity=0.05,
             hot_inlet_k=313.15, cold_inlet_k=293.15) -> dict:
    """Evaluate G3 at the final actual iteration. Never interpolate missing data."""
    if type(warmup) is not int or warmup < 0:
        raise ValueError("Invalid warmup iteration count")
    if not all(isfinite(x) and x > 0 for x in
               (cp, density, hot_velocity, cold_velocity, hot_inlet_k, cold_inlet_k)):
        raise ValueError("Invalid double-pipe reference values")
    if hot_inlet_k <= cold_inlet_k:
        raise ValueError("Expected hot inlet temperature above cold inlet")
    end = _series(residuals, RESIDUAL_LIMITS, 1, "residual")
    monitor_end = _series(monitors, _MONITOR_FIELDS, 10, "monitor")
    if (len(residuals) < 10 or len(monitors) < 6 or monitor_end != end
            or end - 50 <= warmup or (end - warmup) % 10):
        raise ValueError("Insufficient or unsynchronized final second-order window")
    window = monitors[-6:]
    expected_flows = {"hot": density * hot_velocity * AREAS_M2["hot"],
                      "cold": density * cold_velocity * AREAS_M2["cold"]}
    temperatures = {"hot": hot_inlet_k, "cold": cold_inlet_k}
    samples = [sample_metrics(row, cp=cp) for row in window]
    peak = {name: max(float(row[name]) for row in residuals[-10:])
            for name in RESIDUAL_LIMITS}
    checks = {f"residual_{key}": value <= RESIDUAL_LIMITS[key] for key, value in peak.items()}
    physical = [_physical_checks(s, temperatures, expected_flows) for s in samples]
    checks.update({key: all(p[key] for p in physical) for key in physical[0]})
    stability = {}
    for side in SIDES:
        for name in ("dp_pa", "q_w", "t_out_k"):
            key = f"{side}_{name}"
            values = [sample[key] for sample in samples]
            spread = max(values) - min(values)
            if name == "t_out_k":
                stability[key] = spread
                checks[f"stable_{key}"] = spread <= TEMPERATURE_TOL_K
            else:
                stability[key] = _ratio(spread, fmean(values), f"{key} fluctuation")
                checks[f"stable_{key}"] = stability[key] <= STABILITY_TOL
    return {
        "passed": all(checks.values()), "checks": checks, "metrics": samples[-1],
        "iteration": end, "warmup": warmup, "residual_max_last_10": peak,
        "residual_limits": dict(RESIDUAL_LIMITS), "window_iterations": list(range(end-50, end+1, 10)),
        "window": [{"iteration": int(row["iteration"]), "metrics": sample,
                    "failed_checks": [k for k, ok in verdict.items() if not ok]}
                   for row, sample, verdict in zip(window, samples, physical)],
        "stability": stability, "expected_inlet_kg_s": expected_flows,
        "limits": {"mass_imbalance": MASS_TOL, "energy_imbalance": ENERGY_TOL,
                   "wall_duty_mismatch": ENERGY_TOL,
                   "relative_range": STABILITY_TOL, "absolute_temperature_range_k": TEMPERATURE_TOL_K},
    }


def compare_metrics(before: dict, after: dict, *, relative=0.001) -> dict:
    """Compare G4 (0.1%) or G5 (0.5%) against pre-save nonzero engineering values."""
    if not isfinite(relative) or relative <= 0:
        raise ValueError("Expected a positive comparison tolerance")
    checks, errors = {}, {}
    for side in SIDES:
        for name in ("dp_pa", "q_w", "m_in_kg_s", "m_out_kg_s", "q_wall_w", "q_shadow_w"):
            key = f"{side}_{name}"
            a, b = _number(before, key), _number(after, key)
            errors[key] = _ratio(b - a, a, key)
            checks[key] = errors[key] <= relative
        for name in ("t_in_k", "t_out_k"):
            key = f"{side}_{name}"
            errors[key] = abs(_number(after, key) - _number(before, key))
            checks[key] = errors[key] <= TEMPERATURE_TOL_K
    # Relative errors on nearly zero imbalance fractions have no physical meaning.
    for key in ("hot_mass_imbalance", "cold_mass_imbalance", *_ENERGY_CHECKS):
        tol = MASS_TOL if key.endswith("mass_imbalance") else ENERGY_TOL
        checks[key] = all(0 <= _number(m, key) <= tol for m in (before, after))
    return {"passed": all(checks.values()), "checks": checks, "errors": errors,
            "relative_tolerance": relative, "absolute_temperature_tolerance_k": TEMPERATURE_TOL_K}
