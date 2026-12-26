"""Eligibility and bounded adjustments for V221 pressure-based Coupled CFF inputs."""

import pytest

pytest.importorskip("h5py")
from fluent_cfd.casework import caseio, journal, model, pseudo, runner
from fluent_cfd.casework.model import Control, Request


def coupled(**changes):
    return {
        "format": "cff",
        "release": "V221",
        "build": 10213,
        "mode": "steady",
        "energy": False,
        "dimension": 2,
        "scheme": 24,
        "phases": None,
        "blocked": [],
        "inner": 12,
        "pressure_relaxation": 0.3,
        "momentum_relaxation": 0.7,
        "dt": 0.002,
        "zones": [{"kind": "fluid", "name": "duct"}],
        "udf": None,
        "pseudo_time": {"active": True, "automatic": True, "length_option": 1, "scale": 1.0},
        **changes,
    }


def automatic(**changes):
    return coupled(pseudo_time={**coupled()["pseudo_time"], **changes})


def plan_for(info=None, **kwargs):
    return model.resolve(Request(adaptive=True, **kwargs), info or coupled(), has_data=True)


def script(info, plan, control):
    return journal.solve(info, plan, control, source="../input/source.cas.h5", count=6)


@pytest.mark.parametrize("option", [0, 1])
def test_steady_coupled_automatic_scale_only(option):
    info = automatic(length_option=option, scale=0.25)
    plan = plan_for(info)
    control = Control(**plan["initial_control"])
    assert plan["pseudo_time"] == {"reference": 0.25, "minimum": 0.015625, "length_option": option}
    assert control.pseudo_scale == 0.25 and not plan["simple"]
    text = script(info, plan, control)
    cmds = [line for line in text.splitlines() if line.startswith("/solve/set/")]
    assert cmds == [f"/solve/set/pseudo-time-method/global-time-step-settings yes {option} 0.25"]
    assert all(
        x not in text
        for x in ("under-relaxation", "coupling-scheme", "/solve/initialize", "/solve/set/time-step")
    )
    assert [line for line in text.splitlines() if line.startswith("/define/")] == [
        "/define/boundary-conditions/list-zones"
    ]


def test_preserve_keeps_v1_control_shape_and_never_injects_pseudo_commands():
    keys = {"pressure": None, "momentum": None, "inner": 1, "subdivisions": 1}
    assert Control().model_dump() == keys
    assert "pseudo_resume" not in Request().record()
    info = coupled()
    fixed = model.resolve(Request(), info, has_data=True)
    assert fixed["initial_control"] == keys and "pseudo_time" not in fixed
    assert "pseudo-time" not in script(info, fixed, Control())
    with pytest.raises(ValueError, match="No automatic"):
        script(info, fixed, Control(pseudo_scale=0.25))
    transit = plan_for(info, mode="transient", dt=0.001, steps=6)
    assert transit["convert"] and "pseudo_time" not in transit
    assert "pseudo-time" not in script(info, transit, Control(**transit["initial_control"]))


@pytest.mark.parametrize(
    "info",
    [
        coupled(format="legacy"),
        coupled(scheme=21),
        coupled(scheme=22),
        coupled(scheme=20),
        coupled(zones=[{"kind": "fluid"}, {"kind": "solid"}]),
        coupled(zones=[]),
        coupled(pseudo_time=None),
        automatic(active=False),
        automatic(automatic=False),
        automatic(length_option=2),
        automatic(length_option=True),
        automatic(length_option=None),
        automatic(scale=0.0),
        automatic(scale=None),
        automatic(scale=float("nan")),
        automatic(scale=1.0001e6),
        automatic(scale=9.999e-7),
        automatic(scale=True),
    ],
)
def test_ineligible_steady_cases_do_not_gain_automatic_controls(info):
    with pytest.raises(ValueError, match="SIMPLE|automatic"):
        plan_for(info)


@pytest.mark.parametrize(
    "info,release", [(coupled(build=1234), "V221"), (coupled(release="V231"), "V231"), (coupled(), "V231")]
)
def test_experimental_never_picks_automatic_pseudo_time(info, release):
    with pytest.raises(ValueError, match="V221"):
        plan_for(info, release=release, experimental=True)


def test_only_active_single_phase_and_unique_metadata_are_eligible():
    assert not pseudo.qualified(coupled(phases={"model": "vof"}))
    assert not pseudo.qualified(coupled(blocked=["density-based"]))
    for key in pseudo.KEYS:
        with pytest.raises(ValueError, match="Duplicate controlled"):
            caseio._settings(f"({key} 0)\n({key} 1)")
    for value in ("1 blah", "nan", "-1", "0", "1e+999"):
        with pytest.raises(ValueError, match="automatic"):
            plan_for(coupled(pseudo_time=pseudo.settings(dict(zip(pseudo.KEYS, ("#t", "#t", "0", value))))))


def test_pressure_or_momentum_edits_cannot_be_combined_with_coupled():
    for key in ("pressure_relaxation", "momentum_relaxation"):
        with pytest.raises(ValueError, match="SIMPLE"):
            plan_for(**{key: 0.2})
    info = coupled()
    plan = plan_for(info)
    for control in (
        Control(pseudo_scale=0.2, pressure=0.2),
        Control(pseudo_scale=0.2, momentum=0.2),
        Control(pseudo_scale=0.02),
        Control(pseudo_scale=1.01),
        Control(),
    ):
        with pytest.raises(ValueError, match="pseudo-time"):
            script(info, plan, control)


def test_bounded_drop_recovery_floor_and_conditional_readback():
    info = coupled()
    plan = plan_for(info)
    control = Control(**plan["initial_control"])
    for expected in (0.5, 0.25, 0.125, 0.0625, 0.0625):
        control = model.adjust(plan, info, control, "pseudo_plateau")
        assert control.pseudo_scale == expected
        runner._check_controls(automatic(scale=expected), control, info, plan)
    assert model.adjust(plan, info, control) == control
    for _ in range(20):
        control = model.adjust(plan, info, control, "pseudo_recovery")
        assert 0.0625 <= control.pseudo_scale <= 1.0
    assert control.pseudo_scale == 1.0
    for changed in (
        automatic(scale=0.99),
        automatic(length_option=0),
        automatic(automatic=False),
        automatic(active=False),
        coupled(scheme=20),
        coupled(build=1234),
        coupled(momentum_relaxation=0.55),
    ):
        with pytest.raises(ValueError):
            runner._check_controls(changed, control, info, plan)
    small = automatic(scale=1e-6)
    assert model.adjust(plan_for(small), small, Control(pseudo_scale=1e-6)).pseudo_scale == 1e-6


@pytest.mark.parametrize(
    ("ratios", "scale", "result"),
    [
        ([1.5, 1.5, 1.5], 1.0, None),
        ([1.5, 1.5, 1.5, 1.5], 1.0, "pseudo_plateau"),
        ([5.0, 5.0, 5.0, 5.0], 0.0625, None),
        ([5.0, 5.0, 1.0, 1.0], 0.5, "pseudo_recovery"),
        ([5.0, 5.0, 1.0, 1.0], 1.0, None),
        ([0.2, 0.2, 0.2, 0.2], 0.5, None),
        ([9.0, 9.0, 8.0, 8.0], 0.5, None),
    ],
)
def test_pseudo_evidence_is_iteration_based_and_respects_limits(ratios, scale, result):
    rows = [{"residuals": {"continuity": x * 1e-3}} for x in ratios]
    part = {"rows": rows, "records": [rows[-1]], "controls": Control(pseudo_scale=scale).model_dump()}
    assert runner._issue(Request(adaptive=True), plan_for(), part) == result


def test_resume_cannot_ratchet_the_reference_or_cross_the_original_floor():
    req = {"reference": 1.0, "next_scale": 0.0625, "length_option": 1, "parent_manifest_sha256": "a" * 64}
    plan = plan_for(automatic(scale=0.125), pseudo_resume=req)
    assert plan["pseudo_time"]["reference"] == 1.0
    assert plan["initial_control"]["pseudo_scale"] == 0.0625
    for key, val in (("reference", 0.1), ("length_option", 0), ("next_scale", 1.01), ("next_scale", 0.03125)):
        with pytest.raises(ValueError, match="pseudo-time"):
            plan_for(automatic(scale=0.125), pseudo_resume={**req, key: val})
    with pytest.raises(ValueError, match="pseudo-time"):
        model.resolve(Request(adaptive=True, pseudo_resume=req), automatic(scale=0.125), has_data=False)
