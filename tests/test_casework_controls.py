"""Offline contracts for the protected existing Case workflow."""

import pytest
from fluent_cfd.casework.model import (
    Control,
    Request,
    adjust,
    elapsed,
    reason,
    remaining_duration,
    resolve,
    segment,
)
from pydantic import ValidationError


def source(**kwargs):
    info = {
        "release": "V221",
        "build": 10213,
        "mode": "steady",
        "energy": True,
        "dimension": 3,
        "scheme": 20,
        "phases": None,
        "blocked": [],
        "inner": 12,
        "pressure_relaxation": 0.3,
        "momentum_relaxation": 0.7,
        "dt": 0.002,
    }
    return {**info, **kwargs}


@pytest.mark.parametrize(
    "params",
    [
        {"iterations": 0},
        {"dt": float("inf")},
        {"dt": float("nan")},
        {"momentum_relaxation": 0},
        {"iterations": True},
        {"cores": True},
        {"steps": -1},
        {"cores": 0},
        {"p_inlet": 999},
        {"journal": "override.jou"},
        {"retries": 1},
        {"iterations": 1, "steps": 4},
        {"release": "22.1"},
    ],
)
def test_request_rejects_bad_numerics_and_physics(params):
    with pytest.raises(ValidationError):
        Request(**params)


def test_adaptive_preserves_horizon_and_relaxation_bounds():
    info = source(mode="transient")
    plan = resolve(Request(steps=30, adaptive=True), info, has_data=True)
    control = Control(**plan["initial_control"])
    for i in range(20):
        control = adjust(plan, info, control)
        assert 0.08 <= control.pressure <= 0.3
        assert 0.25 <= control.momentum <= 0.7
        assert control.subdivisions in (2, 4, 8)
        assert plan["dt"] / control.subdivisions * plan["total"] * control.subdivisions == pytest.approx(0.06)
    assert control.subdivisions == 8


def test_single_phase_does_not_imply_boiling():
    with pytest.raises(ValueError, match="--boiling"):
        resolve(Request(boiling=True), source(), has_data=True)
    with pytest.raises(ValueError, match="Data restart"):
        resolve(Request(boiling=True), source(phases={"model": "vof"}, mode="transient"), has_data=False)
    with pytest.raises(ValueError, match="reinitialized"):
        resolve(Request(initialize="hybrid"), source(), has_data=True)


def test_explicit_release_gate():
    with pytest.raises(ValueError, match="experimental"):
        resolve(Request(), source(release="V241", build=1234), has_data=True)
    plan = resolve(Request(experimental=True), source(release="V241", build=1234), has_data=True)
    assert plan["release"] == "V241"
    with pytest.raises(ValueError, match="newer"):
        resolve(Request(release="V221", experimental=True), source(release="V241"), has_data=True)


def test_inherited_physics_only_numerical_fallback():
    req = Request(adaptive=True)
    plan = resolve(req, source(), has_data=True)

    def rows(values):
        return [{"residuals": {"continuity": v, "energy": 1e-9}} for v in values]

    assert reason(req, plan, rows([0.01, 0.01, 0.01])) == "plateau"
    assert reason(req, plan, rows([0.01, 0.02])) == "growth"
    assert reason(req, plan, rows([0.01, 0.002, 0.0005])) is None
    with pytest.raises(ValueError, match="SIMPLE"):
        resolve(req, source(scheme=24), has_data=True)


@pytest.mark.parametrize(
    ("duration", "dt", "count", "tail"),
    [
        (0.0045, 0.002, 3, 0.0005),
        (0.01, 0.002, 5, 0),
        (0.0002, 0.002, 1, 0.0002),
        (0.0125, 0.003, 5, 0.0005),
        (0.0000101, 0.00001, 2, 0.0000001),
        (0.3, 0.1, 3, 0),
    ],
)
def test_duration_horizon_with_subdivisions(duration, dt, count, tail):
    req = Request(mode="transient", dt=dt, duration_s=duration, adaptive=True, max_steps=count + 3)
    plan = resolve(req, source(), has_data=False)
    assert plan["total"] == count and plan["tail_s"] == pytest.approx(tail)
    done = used = 0
    total = 0.0
    while done < plan["total"]:
        effective, control, n = segment(req, plan, Control(subdivisions=8), done, used)
        used += control.subdivisions * n
        total += n * effective["dt"]
        done += n
    assert used <= req.max_steps
    assert total == pytest.approx(duration)
    assert elapsed(plan, done) == duration


def test_auto_duration_repeating_decimal_does_not_exhaust_cap():
    req = Request(mode="transient", duration_s=1.0, max_steps=3)
    plan = resolve(req, source(), has_data=False)
    assert plan["total"] == 3 and plan["tail_s"] == 0 and plan["dt"] == pytest.approx(1 / 3)
    assert remaining_duration(plan, 2) == pytest.approx(1 / 3)


def test_resume_decimal_tail_and_effective_step_budget():
    info = source(mode="transient")
    for duration in (0.1, 0.095):
        original = resolve(Request(duration_s=duration, dt=0.01), info, has_data=True)
        req = Request(
            duration_s=remaining_duration(original, 9),
            dt=0.01,
            max_steps=1,
            adaptive=True,
            initial_subdivisions=4,
        )
        plan = resolve(req, info, has_data=True)
        effective, control, n = segment(req, plan, Control(**plan["initial_control"]), 0, 0)
        assert control.subdivisions == 1 and n == 1
        assert effective["dt"] == pytest.approx(duration - 0.09)


def test_transient_budget_floor_and_tiny_tail():
    req = Request(mode="transient", dt=0.001, duration_s=0.0095, min_dt=0.0006, max_steps=10)
    plan = resolve(req, source(), has_data=False)
    assert plan["dt"] == pytest.approx(0.00095)
    assert plan["tail_s"] == 0
    with pytest.raises(ValueError, match="max-steps"):
        resolve(Request(mode="transient", dt=0.01, duration_s=0.31, max_steps=30), source(), has_data=False)
    with pytest.raises(ValueError, match="both time-step bounds"):
        resolve(Request(mode="transient", dt=0.01, duration_s=0.015, min_dt=0.009), source(), has_data=False)


def test_boiling_prefers_iteration_budget_before_dt_reduction():
    info = source(mode="transient", phases={"model": "vof"}, scheme=22)
    req = Request(steps=2, adaptive=True, inner=12, boiling=True)
    plan = resolve(req, info, has_data=True)
    ctrl = adjust(plan, info, Control(inner=12), "inner_target_missed")
    assert ctrl.inner == 18 and ctrl.subdivisions == 1 and ctrl.pressure is None
    assert adjust(plan, info, ctrl, "phase_jump").subdivisions == 2
    assert adjust(plan, info, Control(subdivisions=4), "stable_window").subdivisions == 2
