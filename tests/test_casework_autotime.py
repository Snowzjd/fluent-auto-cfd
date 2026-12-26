"""V221 duration selectors, bounded trials, and absolute clocks without a solver."""

import math

import pytest
from fluent_cfd.casework import analysis, autotime, model
from fluent_cfd.casework.model import Control, Request
from pydantic import ValidationError

CLOCK = {"step": 32, "time_s": 0.03200000000000003, "saved_dt_s": 0.001}


def metadata(mode, **changes):
    raw = {
        "time/adaptive/dt-timestep-based?": "#t" if mode < 2 else "#f",
        "time/duration-option": str(mode % 2),
        "time/adaptive/dt-method": "0",
        "number-of-time-steps": "15",
        "time/total-timesteps": "52",
        "time-end": "0.048",
        "time/incremental-time": "0.009",
        "max-flow-time": "0.020",
        "time-step": "700",
        "flow-time": "0.45",
    }
    return autotime.settings({**raw, **changes})


def source(mode=0, **extra):
    return {
        "format": "cff",
        "release": "V221",
        "build": 10213,
        "mode": "transient",
        "scheme": 20,
        "energy": False,
        "dimension": 2,
        "dt": 0.001,
        "inner": 30,
        "pressure_relaxation": 0.3,
        "momentum_relaxation": 0.7,
        "blocked": [],
        "phases": None,
        "time_controls": metadata(mode),
        **extra,
    }


def schedule(selector=0, *, info=None, clock=CLOCK, **options):
    req = Request(auto_time=True, **options)
    plan = model.resolve(req, info or source(selector), has_data=clock is not None, restart=clock)
    return req, plan


@pytest.mark.parametrize(
    ("mode", "origin", "steps", "target"),
    [
        (0, "case_incremental_steps", 15, 0.047),
        (1, "case_total_steps", 20, 0.052),
        (2, "case_end_time", 16, 0.048),
        (3, "case_incremental_time", 9, 0.041),
    ],
)
def test_duration_selection_only_uses_active_controls(mode, origin, steps, target):
    req, plan = schedule(mode)
    clock = plan["auto_time"]
    assert req.adaptive and req.retries == 1
    assert clock["origin"] == origin and clock["purpose"] == "inherited"
    assert clock["from_step"] == 32 and clock["from_time_s"] == CLOCK["time_s"]
    assert clock["window_end_s"] == pytest.approx(target)
    assert clock["tail_s"] == 0 and plan["dt"] == 0.001 and plan["total"] == steps
    assert clock["fixed_physical_count"] == (mode < 2)
    effective, control, count = model.segment(req, plan, Control(subdivisions=4), 0, 0)
    assert control.subdivisions == (1 if mode < 2 else 4)
    assert effective["dt"] == 0.001 and count >= 1


def test_trials_ignore_dormant_time_defaults_and_do_not_claim_an_endpoint():
    info = source(time_controls=metadata(0, **{"number-of-time-steps": "1", "time-end": "1000."}))
    _, plan = schedule(info=info)
    a = plan["auto_time"]
    assert a["purpose"] == "trial" and a["case_step_hint"] == 1 and plan["total"] == 1
    assert a["native_end_s"] is None and a["native_step"] is None
    assert a["origin"] == "case_step_hint"
    for hinted in (
        {},
        metadata(0, **{"time/duration-option": "9"}),
        metadata(0, **{"number-of-time-steps": "0"}),
    ):
        _, unknown = schedule(info=source(time_controls=hinted))
        assert unknown["total"] == 10 and unknown["auto_time"]["purpose"] == "trial"
        _, boiling = schedule(info=source(time_controls=hinted, phases={"model": "vof"}), boiling=True)
        assert boiling["total"] == 4 and boiling["dt"] == 0.001 and boiling["checkpoint"] == 1
    _, capped = schedule(info=source(time_controls={}), max_steps=2)
    assert capped["total"] == 2


def test_existing_boiling_clock_and_incremental_count_win_over_inactive_total_steps():
    info = source(
        time_controls=metadata(
            0, **{"number-of-time-steps": "80", "time/total-timesteps": "10", "time-end": "1000."}
        ),
        dt=1e-5,
        phases={"model": "vof"},
    )
    req, plan = schedule(info=info, boiling=True, clock={"step": 100, "time_s": 0.001, "saved_dt_s": 1e-5})
    assert plan["dt"] == 1e-5 and plan["total"] == 80
    assert plan["auto_time"]["native_step"] == 180
    assert plan["checkpoint"] == 4
    control = Control(**plan["initial_control"])
    raised = model.adjust(plan, info, control, "inner_target_missed")
    assert raised.inner > control.inner and raised.subdivisions == 1
    assert model.segment(req, plan, Control(subdivisions=8), 0, 0)[1].subdivisions == 1


def test_explicit_duration_or_steps_take_priority_and_preserve_the_step_budget():
    req, plan = schedule(2, duration_s=0.0045, dt=0.002, retries=0, max_steps=4)
    assert req.adaptive and req.retries == 0
    assert plan["total"] == 3 and plan["tail_s"] == pytest.approx(0.0005)
    assert plan["auto_time"]["origin"] == "specified_duration"
    assert plan["auto_time"]["native_end_s"] is None
    _, window = schedule(1, steps=3)
    assert window["total"] == 3 and window["auto_time"]["origin"] == "specified_steps"
    with pytest.raises(ValueError, match="max-steps"):
        schedule(3, duration_s=0.005, max_steps=4)
    with pytest.raises(ValueError, match="max-steps"):
        schedule(3, steps=5, max_steps=4)


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_partial_native_plan_is_marked_and_budgeted(mode):
    req, plan = schedule(mode, max_steps=3)
    record = plan["auto_time"]
    assert record["purpose"] == "limited" and plan["total"] == 3
    assert record["window_end_s"] == pytest.approx(0.035)
    assert record["native_step"] is not None or record["native_end_s"] is not None
    assert model.segment(req, plan, Control(subdivisions=8), 0, 0)[1].subdivisions == 1


@pytest.mark.parametrize(
    "mode,clock", [(1, {"step": 52, "time_s": 0.052}), (2, {"step": 49, "time_s": 0.049})]
)
def test_already_reached_native_goal_does_not_spawn_a_trial(mode, clock):
    with pytest.raises(ValueError, match="reached"):
        schedule(mode, clock=clock)
    _, plan = schedule(mode, clock=clock, steps=2)
    assert plan["total"] == 2


def test_data_clock_and_step_must_be_compatible_with_the_case():
    with pytest.raises(ValueError, match="Data clock"):
        model.resolve(Request(auto_time=True), source(), has_data=True)
    with pytest.raises(ValueError, match="disagree"):
        schedule(info=source(dt=0.003))
    _, overridden = schedule(info=source(dt=0.003), dt=0.001)
    assert overridden["auto_time"]["dt_source"] == "specified"
    _, from_data = schedule(info=source(dt=0.0))
    assert from_data["auto_time"]["dt_source"] == "data"
    _, from_case_only = schedule(2, clock=None)
    assert from_case_only["total"] == 48 and from_case_only["auto_time"]["from_time_s"] == 0


def test_steady_conversion_requires_explicit_mode_and_a_real_scale():
    info = {**source(), "mode": "steady", "dt": 1.0}
    with pytest.raises(ValueError, match="mode transient"):
        schedule(info=info, duration_s=0.01)
    with pytest.raises(ValueError, match="time scale"):
        schedule(info=info, mode="transient")
    with pytest.raises(ValueError, match="time scale"):
        schedule(info=info, mode="transient", steps=12)
    _, sized = schedule(info=info, mode="transient", duration_s=0.01)
    assert sized["total"] == 100 and sized["dt"] == pytest.approx(0.0001)
    assert sized["auto_time"]["dt_source"] == "duration_partition"
    _, floored = schedule(info=info, mode="transient", duration_s=0.01, min_dt=0.002, max_steps=8)
    assert floored["total"] == 5 and floored["dt"] == pytest.approx(0.002)
    _, decimal = schedule(info=info, mode="transient", duration_s=0.3, min_dt=0.1, max_steps=3)
    assert decimal["total"] == 3 and decimal["dt"] == 0.1
    _, trial = schedule(info=info, mode="transient", dt=0.0005)
    assert trial["total"] == 10 and trial["auto_time"]["purpose"] == "trial"


def test_bounds_and_implicit_dormant_values_do_not_make_inferences_unsafe():
    with pytest.raises(ValueError, match="fixed native"):
        schedule(info=source(time_controls=metadata(0, **{"time/adaptive/dt-method": "3"})))
    with pytest.raises(ValueError, match="numerical bounds"):
        schedule(0, min_dt=0.002)
    _, small = schedule(2, max_dt=0.0005)
    assert small["total"] == 32 and small["auto_time"]["dt_capped"]
    _, alternate = schedule(2, info=source(2, release="V231"), experimental=True)
    assert alternate["total"] == 10 and alternate["auto_time"]["purpose"] == "trial"
    _, legacy = schedule(2, info=source(2, format="legacy"))
    assert legacy["auto_time"]["purpose"] == "trial"
    for raw in ("999bad", "NaN", "Infinity", "1e1000", "1/2", "", None):
        assert autotime.number(raw) is None
        with pytest.raises(ValueError, match="Invalid active"):
            schedule(info=source(time_controls=metadata(2, **{"time-end": raw})))


def test_no_opt_in_keeps_manual_semantics_and_v1_request_shape():
    req = Request()
    assert "auto_time" not in req.record() and "time_resume" not in req.record()
    assert not req.adaptive and req.retries == 0
    old = model.resolve(req, source(2), has_data=True)
    assert old["total"] == 10 and "auto_time" not in old
    with pytest.raises(ValidationError):
        Request(auto_time=True, mode="steady")
    with pytest.raises(ValidationError):
        Request(auto_time=True, iterations=2)


def test_clock_roundoff_near_a_whole_step_never_manufactures_a_tail_or_partial_budget():
    for start in (0.03200000000000003, 0.03199999999999997):
        _, plan = schedule(2, clock={"step": 32, "time_s": start}, max_steps=16)
        assert plan["auto_time"]["purpose"] == "inherited"
        assert plan["total"] == 16 and plan["tail_s"] == 0
        assert math.isclose(plan["auto_time"]["window_end_s"], 0.048, abs_tol=1e-15)


@pytest.mark.parametrize(
    ("status", "peak", "action"),
    [
        ("review_required", 0.1, "review"),
        ("paused", 1, "resume"),
        ("completed", 1.5, "check_inner_convergence"),
        ("completed", 0.5, "specify_horizon"),
    ],
)
def test_advice_is_evidence_based_and_never_auto_launches(status, peak, action):
    receipt = {"status": status, "auto_time": {"purpose": "trial", "native_end_s": None, "native_step": None}}
    records = [{"residual_max_ratio": peak, "time_s": 0.1, "step": 1}]
    advice = analysis.clock_advice(receipt, records)
    assert advice["action"] == action and not advice["automatic_continuation"]
