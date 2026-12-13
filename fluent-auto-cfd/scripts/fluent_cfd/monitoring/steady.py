"""Steady CHT acceptance. Evaluate every sample in the final second-order window."""
from __future__ import annotations

from math import isclose, isfinite
from statistics import fmean

from ..config.models import CaseConfig, SteadyControl, SIDES
from .conservation import audit_balance
from .quantities import quantities, pressure_drop, _number


def _maxima(rows, limits):
    peaks = {}
    for field in limits:
        values = [_number(row, field) for row in rows]
        if min(values) < 0:
            raise ValueError(f"Negative scaled residual: {field}")
        peaks[field] = max(values)
    return peaks


def _series(rows, count, stride):
    return (len(rows) == count and all(type(row.get("iteration")) is int and row["iteration"] == i * stride
                                       for i, row in enumerate(rows, 1)))


def _physical(case, q, expected):
    checks = {}
    for side in SIDES:
        b = getattr(case, side)
        val = lambda name: q[f"{side}_{name}"]
        checks[f"{side}_inlet_mass"] = isclose(val("m_in_kg_s"), expected[side],
                                                rel_tol=case.criteria.mass_imbalance)
        checks[f"{side}_inlet_temperature"] = isclose(val("t_in_k"), b.inlet_temperature_k,
                                                       rel_tol=0, abs_tol=1e-5)
        checks[f"{side}_temperature_direction"] = (val("t_in_k") > val("t_out_k") if side == "hot"
                                                    else val("t_in_k") < val("t_out_k"))
        if case.criteria.require_positive_pressure_drop:
            checks[f"{side}_drop"] = val("dp_pa") > 0
        checks[f"{side}_positive_advection"] = val("q_adv_w") is not None and val("q_adv_w") > 0
    if case.physics.arrangement == "co-current":
        checks["co_current_no_bulk_cross"] = q["cold_t_out_k"] <= q["hot_t_out_k"]
    checks["temperature_envelope"] = all(
        case.cold.inlet_temperature_k - 1e-5 <= value <= case.hot.inlet_temperature_k + 1e-5
        for name, value in q.items() if name.endswith("_k"))
    return checks


def evaluate(residuals: list[dict], samples: list[dict], case: CaseConfig, zones: dict,
             *, owners: dict, geometry: dict) -> dict:
    c, limits = case.control, case.criteria
    if not isinstance(c, SteadyControl):
        raise ValueError("Steady acceptance requires a steady case")
    if (not _series(residuals, c.total, 1)
            or not _series(samples, c.total // c.report_every, c.report_every)
            or limits.residual_window > c.second_order_iterations
            or limits.stability_samples * c.report_every > c.second_order_iterations):
        raise ValueError("Missing, reordered or insufficient second-order observations")
    rlimits = limits.residuals.model_dump()
    _maxima(residuals, rlimits)  # invalid evidence cannot be hidden by a good tail
    peaks = _maxima(residuals[-limits.residual_window:], rlimits)
    checks = {f"residual_{name}": peaks[name] <= limit for name, limit in rlimits.items()}
    from ..physics.nitrogen import envelope_checks, is_nitrogen
    if is_nitrogen(case):
        for row in samples:
            for key, ok in envelope_checks(row,case).items():
                checks[key] = checks.get(key,True) and ok
        expected = {s: case.materials.fluid.at(getattr(case,s).inlet_temperature_k)["density_kg_m3"]
                    * getattr(case,s).inlet_velocity_m_s * geometry["inlet_area_m2"][s] for s in SIDES}
    else:
        rho = case.materials.fluid.constants()["density_kg_m3"]
        expected = {s: rho * getattr(case, s).inlet_velocity_m_s * geometry["inlet_area_m2"][s] for s in SIDES}
    if not all(isfinite(v) and v > 0 for v in expected.values()):
        raise ValueError("Invalid reference mass flow")
    for row in samples[:-limits.stability_samples]:
        for side in SIDES:
            pressure_drop(row, case, side)
    window = []
    for row in samples[-limits.stability_samples:]:
        q = quantities(row, case)
        balance = audit_balance(row, case, zones, owners=owners, volumes_m3=geometry["volumes_m3"])
        physical = _physical(case, q, expected)
        physical.update(balance["checks"])
        for name, ok in physical.items():
            checks[name] = checks.get(name, True) and ok
        window.append({"iteration": row["iteration"], "metrics": q, "balance": balance,
                       "failed_checks": [name for name, ok in physical.items() if not ok]})

    spreads = {}
    series = [f"{side}_{field}" for side in SIDES
              for field in ("dp_pa", "duty_w", "q_adv_w", "t_out_k", "t_wall_k", "t_bulk_k")]
    for key in [*series, "solid_t_bulk_k"]:
        values = [sample["metrics"][key] for sample in window]
        spread = None
        if all(v is not None for v in values):
            delta = max(values) - min(values)
            if key.endswith("_k"):
                spread = delta
            elif fmean(values) != 0:
                spread = delta / abs(fmean(values))
            elif not delta and key.endswith("_dp_pa") and not limits.require_positive_pressure_drop:
                spread = 0.0
        spreads[key] = spread
        limit = limits.temperature_range_k if key.endswith("_k") else limits.relative_range
        checks["stable_" + key] = spread is not None and spread <= limit
    passed = all(checks.values())
    return {"passed": passed, "status": "steady_converged" if passed else "acceptance_failed",
            "iteration": c.total, "checks": checks, "metrics": window[-1]["metrics"],
            "balance": window[-1]["balance"], "residual_peaks": peaks, "residual_limits": rlimits,
            "expected_inlet_kg_s": expected, "stability": spreads, "window": window,
            "window_iterations": [row["iteration"] for row in window]}
