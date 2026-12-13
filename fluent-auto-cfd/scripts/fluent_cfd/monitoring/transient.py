"""Time-resolved acceptance for fixed-step, first-order, constant-property CHT."""
from __future__ import annotations

from decimal import Decimal
from math import fsum, isclose, isfinite
from statistics import fmean, pstdev

from ..config.models import CaseConfig, SIDES, TransientControl
from .conservation import _bounded, _rounding, audit_balance
from .quantities import _number, quantities


def _series(values, relative, absolute):
    series = list(values)
    if (any(type(v) not in (int, float) or not isfinite(v) for v in (*series, relative, absolute))
            or not 0 <= relative < 1 or absolute < 0):
        raise ValueError("Expected finite values and nonnegative tolerances, relative < 1")
    return series


def window_stability(values, *, window: int, relative_tolerance: float,
                     absolute_tolerance: float = 0.0) -> dict:
    """Bound the range over two adjacent complete windows of a uniform series.

    This is a local plateau diagnostic, not a statistical stationarity test.
    Use an absolute tolerance for temperatures and near-zero signals.
    """
    if type(window) is not int or window < 3:
        raise ValueError("Each window needs at least three samples")
    values = _series(values, relative_tolerance, absolute_tolerance)
    info = {"window": window, "available": len(values)}
    if len(values) < 2 * window:
        return {**info, "status": "insufficient_evidence"}
    tail = values[-2 * window:]
    blocks = tail[:window], tail[window:]
    span = max(tail) - min(tail)
    tol = absolute_tolerance + relative_tolerance * abs(fmean(tail))
    # The source carries decimal reports. At an exact inclusive limit, cancellation
    # in binary floating point must not classify identical one-centikelvin spans differently.
    decimal_tail = [Decimal(str(v)) for v in tail]
    decimal_limit = (Decimal(str(absolute_tolerance)) * len(tail)
                     + Decimal(str(relative_tolerance)) * abs(sum(decimal_tail)))
    stable = (max(decimal_tail) - min(decimal_tail)) * len(tail) <= decimal_limit
    return {**info, "status": "stable" if stable else "varying",
            "means": [fmean(b) for b in blocks], "stddev": [pstdev(b) for b in blocks],
            "range": span, "limit": tol}


def periodic_repeat(values, *, period_steps: int, relative_tolerance: float,
                    absolute_tolerance: float = 0.0, cycles: int = 3) -> dict:
    """Compare aligned phases for an externally specified integer period.

    An aligned repeat does not identify a fundamental period. Reject a flat
    series as evidence for oscillation. The caller provides uniform samples.
    """
    if type(period_steps) is not int or period_steps < 2 or type(cycles) is not int or cycles < 3:
        raise ValueError("Require at least two samples per period and three complete cycles")
    values = _series(values, relative_tolerance, absolute_tolerance)
    count = period_steps * cycles
    info = {"period_steps": period_steps, "cycles": cycles, "available": len(values)}
    if len(values) < count:
        return {**info, "status": "insufficient_evidence"}
    tail = values[-count:]
    blocks = [tail[i:i + period_steps] for i in range(0, count, period_steps)]
    spans = [max(row) - min(row) for row in blocks]
    limit = absolute_tolerance + relative_tolerance * max(spans)
    discrepancy = max(max(phase) - min(phase) for phase in zip(*blocks))
    if max(tail) - min(tail) <= absolute_tolerance:
        status = "flat"
    elif min(spans) <= limit or discrepancy > limit:
        status = "not_repeating"
    else:
        status = "periodic_repeat"
    return {**info, "status": status, "cycle_ranges": spans,
            "max_phase_range": discrepancy, "limit": limit}


def _blocks(residuals, samples, control, criteria):
    """Validate the exact global index sequence before slicing per-step tails."""
    if len(samples) != control.steps:
        raise ValueError("Missing or extra transient samples")
    limits = criteria.residuals.model_dump()
    previous, blocks = 0, []
    for step, row in enumerate(samples, 1):
        last = row.get("iteration")
        if (type(row.get("step")) is not int or row["step"] != step
                or not isclose(_number(row, "time_s"), step * control.time_step_s, rel_tol=1e-9)
                or not isclose(_number(row, "dt_s"), control.time_step_s, rel_tol=1e-9)):
            raise ValueError(f"Discontinuous transient clock at step {step}")
        if (type(last) is not int or not 1 <= last - previous <= control.inner_iterations
                or last > len(residuals)):
            raise ValueError(f"Missing or excess inner iterations at step {step}")
        block = residuals[previous:last]
        for i, residual in enumerate(block, previous + 1):
            if (type(residual.get("step")) is not int or residual["step"] != step
                    or type(residual.get("iteration")) is not int or residual["iteration"] != i):
                raise ValueError(f"Discontinuous residual sequence at iteration {i}")
            if any(_number(residual, key) < 0 for key in limits):
                raise ValueError(f"Negative residual at iteration {i}")
        tail = block[-criteria.residual_window:]
        maxima = {field: max(r[field] for r in tail) for field in limits}
        blocks.append({"first_iteration": previous + 1, "iteration": last,
                       "inner_iterations": len(block), "tail_size": len(tail),
                       "residual_max": maxima, "residuals_passed": (
                           len(tail) == criteria.residual_window
                           and all(maxima[k] <= threshold for k, threshold in limits.items()))})
        previous = last
    if previous != len(residuals):
        raise ValueError("Residual iterations extend past the final report")
    return blocks


def _cumulative(balances, case, volumes, final):
    """Integrate end-of-step fluxes. Use endpoint storage, not rounded differences."""
    from .thermometry import storage_reading
    dt = case.control.time_step_s
    stored, uncertainty = {}, {}
    for d in (*SIDES, "solid"):
        material = case.materials.solid if d == "solid" else case.materials.fluid
        volume = volumes[d]
        capacity = volume * material.density_kg_m3 * material.specific_heat_j_kg_k
        initial = (case.physics.solid_initial_temperature_k if d == "solid"
                   else getattr(case, d).initial_temperature_k)
        terminal, terminal_u = storage_reading(final,d,case.control)
        stored[d] = capacity * (terminal - initial)
        temp_u = capacity * terminal_u
        uncertainty[d] = temp_u + (abs(stored[d]) + temp_u) * _rounding(volume) / volume
    stored["global"] = fsum(stored.values())
    uncertainty["global"] = fsum(uncertainty.values())
    result = {}
    for d, storage in stored.items():
        incoming = fsum(b["net_in_w"][d] * dt for b in balances)
        reference = fsum(b["reference_w"][d] * dt for b in balances)
        bound = uncertainty[d] + fsum(b["flux_precision_w"][d] * dt for b in balances)
        residual = incoming - storage
        error, status = _bounded(residual, reference, bound, case.criteria.energy_imbalance)
        result[d] = {"net_in_j": incoming, "storage_j": storage, "residual_j": residual,
                     "reference_j": reference, "precision_j": bound, "energy_error": error,
                     "precision_status": status, "passed": status == "pass"}
    return result


def _diagnostics(history, criteria):
    fields = {}
    for side in SIDES:
        for name in ("t_out_k", "dp_pa", "duty_w"):
            key = side + "_" + name
            temp = name == "t_out_k"
            fields[key] = window_stability(
                [m[key] for m in history], window=criteria.stability_samples,
                relative_tolerance=0.0 if temp else criteria.relative_range,
                absolute_tolerance=criteria.temperature_range_k if temp else 0.0)
    states = {field["status"] for field in fields.values()}
    status = ("insufficient_evidence" if "insufficient_evidence" in states else
              "stable" if states == {"stable"} else "varying")
    return {"status": status, "method": "two_window_range", "required": False, "fields": fields}


def evaluate(residuals: list[dict], samples: list[dict], case: CaseConfig, zones: dict,
             *, owners: dict, geometry: dict) -> dict:
    """Accept a complete advancement only. A local plateau is never required."""
    ctrl, criteria = case.control, case.criteria
    if not isinstance(ctrl, TransientControl):
        raise ValueError("Transient control required")
    blocks = _blocks(residuals, samples, ctrl, criteria)
    volumes, areas = geometry.get("volumes_m3"), geometry.get("inlet_area_m2")
    if not isinstance(volumes, dict) or not isinstance(areas, dict):
        raise ValueError("Missing native domain volumes or inlet areas")
    fluid, solid = case.materials.fluid, case.materials.solid
    density = fluid.constants()["density_kg_m3"]
    solid.constants()
    if fluid.kind != "fluid" or solid.kind != "solid":
        raise ValueError("Incorrect fluid or solid material assignment")
    expected = {}
    temperatures = [case.physics.solid_initial_temperature_k]
    for side in SIDES:
        inlet = getattr(case, side)
        flow = density * _number(areas, side) * inlet.inlet_velocity_m_s
        if not isfinite(flow) or flow <= 0:
            raise ValueError(f"Invalid measured inlet area or expected flow for {side}")
        expected[side] = flow
        temperatures.extend((inlet.initial_temperature_k, inlet.inlet_temperature_k,
                             inlet.backflow_temperature_k))
    low, high = min(temperatures), max(temperatures)
    for material in (fluid, solid):
        material.at(low)
        material.at(high)
    details, history, balances = [], [], []
    previous = None
    for sample, block in zip(samples, blocks):
        balance = audit_balance(sample, case, zones, owners=owners, volumes_m3=volumes, previous=previous)
        metrics = quantities(sample, case)
        history.append(metrics)
        balances.append(balance)
        checks = {**balance["checks"], "inner_residuals": block["residuals_passed"],
                  "step_balance": balance["passed"]}
        observed = [sample["solid_t_bulk"]]
        solid.at(observed[0])
        for side in SIDES:
            stream = getattr(case, side)
            mass = metrics[side + "_m_in_kg_s"]
            tin = metrics[side + "_t_in_k"]
            flow_bound = _rounding(mass) + expected[side] * _rounding(areas[side]) / areas[side]
            checks[side + "_inlet_flow"] = (
                abs(mass - expected[side]) + flow_bound <= criteria.mass_imbalance * expected[side])
            checks[side + "_inlet_temperature"] = abs(tin - stream.inlet_temperature_k) <= _rounding(tin)
            if criteria.require_positive_pressure_drop:
                checks[side + "_pressure_drop"] = metrics[side + "_dp_pa"] > 0
            for role in ("in", "out", "wall", "bulk"):
                value = sample[f"{side}_t_{role}"]
                observed.append(value)
                fluid.at(value)
                if role == "wall":
                    solid.at(value)
        checks["temperature_envelope"] = all(low - _rounding(t) <= t <= high + _rounding(t)
                                             for t in observed)
        details.append({**block, "step": sample["step"], "time_s": sample["time_s"],
                        "dt_s": sample["dt_s"], "checks": checks, "passed": all(checks.values()),
                        "balance": balance, "metrics": metrics})
        previous = sample
    cumulative = _cumulative(balances, case, volumes, samples[-1])
    checks = {key: all(row["checks"][key] for row in details) for key in details[0]["checks"]}
    checks.update({d + "_cumulative_energy": value["passed"] for d, value in cumulative.items()})
    checks.update(clock=True, constant_materials=True,
                  mass=all(checks[s + "_mass"] and checks[s + "_flow_direction"] for s in SIDES),
                  step_energy=all(checks[d + "_energy"] for d in cumulative),
                  cumulative_energy=all(v["passed"] for v in cumulative.values()))
    passed = all(checks.values())
    return {
        "passed": passed, "checks": checks, "iteration": samples[-1]["iteration"],
        "step": samples[-1]["step"], "time_s": samples[-1]["time_s"],
        "metrics": history[-1], "balance": balances[-1], "cumulative": cumulative,
        "status": "physical_time_completed" if passed else "acceptance_failed",
        "physical_time_completed": True, "statistical_convergence_claimed": False,
        "statistical_stability": _diagnostics(history, criteria),
        "step_details": details, "expected_inlet_kg_s": expected,
        "temperature_envelope_k": [low, high], "residual_limits": criteria.residuals.model_dump(),
        "residual_window": criteria.residual_window,
    }
