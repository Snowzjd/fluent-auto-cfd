"""V221 readback tests with constructed fixtures and no solver dependency."""

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.physics.cht_audit import audit_cht
from test_setup_audit import _fixture as _fixed_fixture


def _fixture(*args, **kwargs):
    text, settings = _fixed_fixture(*args, **kwargs)
    return text.replace("Pressure-Velocity Coupling",
                        "Under-Relaxation Factors\nPressure 0.3\nMomentum 0.7\nEnergy 1\n"
                        "Linear Solver\nPressure-Velocity Coupling"), settings


def _with_transient(text, settings):
    text = text.replace("pbns, lam (", "pbns, lam, transient (").replace("laminar)\n", "laminar, transient)\n")
    text = text.replace("Time   Steady", "Time   Unsteady, 1st-Order Implicit")
    text = text.replace("Under-Relaxation Factors", "Unsteady Calculation Parameters\n"
                        "Number of Time Steps 1\nTime Step Size [s] 0.001\nMax Iterations/Time Step 20\n"
                        "Under-Relaxation Factors")
    text += "CFD_DT 0.001\nCFD_DT 0.001\n"
    return text, settings + "\n(physical-time-step 0.001)\n"


@pytest.fixture
def periodic_readback():
    raw = upgrade_v1().model_dump(mode="json")
    zones = raw["zones"]
    text, settings = _fixture()
    for side in ("hot", "cold"):
        old = zones[side]["wall"]
        renamed = f"if_{side}_solid:1"
        zones[side].update(wall=renamed, shadow=f"{renamed}-shadow")
        text = text.replace(old, renamed)
        settings = settings.replace(old, renamed)
    for index, cell in enumerate((zones["hot"]["cell"], zones["cold"]["cell"]), start=1):
        name = f"periodic.face:{index}"
        text = text.replace("id name type material kind\n", f"id name type material kind\n{index} {name} periodic face\n")
        text = text.replace("Setup Conditions\n", f"Setup Conditions\n{name}\nCondition Value\n----\n")
        settings = settings.replace("(0 0 (tube_wall inner_fluid annulus_fluid) ",
                                    f"(0 0 (tube_wall inner_fluid annulus_fluid) ({name} periodic {cell} {cell}) ")
        settings += f"\n(bc ({name} periodic mixture) (\n(angular? . #f)\n))"
        zones["periodic"].append(name)
    return text, settings, raw


@pytest.mark.parametrize("second_order", [False, True])
def test_steady_baseline_uses_same_native_readback(second_order):
    text, settings = _fixture(second_order=second_order, reverse=True)
    case = upgrade_v1()
    zones = case.zones.model_dump(mode="json")
    result = audit_cht(text.replace("\n", "\r\n"), settings.replace("\n", "\r\n"), case, zones,
                       second_order=second_order)
    assert result["passed"] and result["mode"] == "steady"
    assert result["owners"]["inner_tube_interface"] == ["inner_fluid", "tube_wall"]
    assert result["owners"]["inner_tube_interface-shadow"] == ["tube_wall", "inner_fluid"]
    assert result["ports"]["hot"]["inlet_temperature_k"] == pytest.approx(313.15)
    assert result["materials"]["water-liquid"]["density_kg_m3"] == pytest.approx(998.2)


def test_tpms_punctuation_and_multiple_periodic_faces(periodic_readback):
    text, settings, raw = periodic_readback
    zones = raw["zones"]
    target = CaseConfig.model_validate(raw)
    result = audit_cht(text, settings, target, zones, second_order=False)
    assert result["owners"]["periodic.face:1"] == ["inner_fluid", "inner_fluid"]
    assert result["owners"]["periodic.face:2"] == ["annulus_fluid", "annulus_fluid"]
    assert result["owners"]["if_cold_solid:1"] == ["annulus_fluid", "tube_wall"]
    assert result["owners"]["exterior:tube_wall"] == ["tube_wall"]


@pytest.mark.parametrize(("source", "before", "after", "message"), [
    ("settings", "periodic.face:1 periodic inner_fluid inner_fluid",
     "periodic.face:1 periodic inner_fluid annulus_fluid", "one cell domain"),
    ("settings", "(angular? . #f)", "(angular? . #t)", r"angular\?"),
    ("settings", "if_cold_solid:1 wall annulus_fluid tube_wall",
     "if_cold_solid:1 wall inner_fluid tube_wall", "must have owners"),
    ("settings", "if_hot_solid:1-shadow wall tube_wall inner_fluid",
     "if_hot_solid:1-shadow wall tube_wall annulus_fluid", "must have owners"),
    ("settings", "periodic.face:2 periodic annulus_fluid annulus_fluid",
     "periodic.face:2 periodic", "malformed boundary"),
    ("text", "if_cold_solid:1 wall water-liquid face", "if_cold_solid:1 wall aluminum face", "listing material"),
    ("text", "CFD_GRAV #f", "CFD_GRAV #t", "CFD_GRAV"),
    ("text", "constant    998.2", "piecewise-linear    998.2", "Density"),
    ("settings", "(q (constant . 0)", "(q (constant . 10)", "Unexpected .*q"),
    ("settings", "(p (constant . 0.))", "(p (constant . 500.))", "Unexpected .*outlet.p"),
])
def test_readback_fails_on_native_disagreement(periodic_readback, source, before, after, message):
    text, settings, raw = periodic_readback
    case = CaseConfig.model_validate(raw)
    if source == "text":
        assert before in text
        text = text.replace(before, after, 1)
    else:
        assert before in settings
        settings = settings.replace(before, after, 1)
    with pytest.raises(ValueError, match=message):
        audit_cht(text, settings, case, raw["zones"], second_order=False)


def test_rejects_mismatched_supplied_resolved_mapping():
    text, settings = _fixture()
    case = upgrade_v1()
    zones = case.zones.model_dump(mode="json")
    zones["insulated"].reverse()
    with pytest.raises(ValueError, match="differs from the supplied resolved zones"):
        audit_cht(text, settings, case, zones, second_order=False)


@pytest.fixture
def transient_readback():
    text, settings = _with_transient(*_fixture(second_order=True))
    raw = upgrade_v1().model_dump(mode="json")
    raw["control"] = {"mode": "transient", "scheme": "first-order-implicit", "time_step_s": 0.001,
                      "steps": 5, "inner_iterations": 25}
    return text, settings, CaseConfig.model_validate(raw), raw["zones"]


def test_transient_audit_checks_native_time_step_without_assuming_run_progress(transient_readback):
    text, settings, case, zones = transient_readback
    result = audit_cht(text, settings, case, zones, second_order=True)
    assert result["passed"] and result["mode"] == "transient"
    assert result["time_step_s"] == pytest.approx(0.001)
    assert result["models"]["Time"] == "Unsteady, 1st-Order Implicit"


@pytest.mark.parametrize(("before", "after", "message"), [
    ("Unsteady, 1st-Order Implicit", "Unsteady, 2nd-Order Implicit", "Time"),
    ("Time Step Size [s] 0.001", "Time Step Size [s] 0.0011", "Time Step Size"),
    ("CFD_DT 0.001\nCFD_DT 0.001", "CFD_DT 0.0011\nCFD_DT 0.001", "CFD_DT"),
    ("CFD_DT 0.001\nCFD_DT 0.001", "CFD_DT\nCFD_DT 0.001", "CFD_DT"),
])
def test_every_transient_marker_and_summary_must_match(transient_readback, before, after, message):
    text, settings, case, zones = transient_readback
    assert before in text
    with pytest.raises(ValueError, match=message):
        audit_cht(text.replace(before, after), settings, case, zones, second_order=True)


@pytest.mark.parametrize("replacement", ["", "(physical-time-step 0.002)", "(physical-time-step nan)"])
def test_transient_requires_matching_native_settings_time_step(transient_readback, replacement):
    text, settings, case, zones = transient_readback
    with pytest.raises(ValueError, match="physical-time-step"):
        audit_cht(text, settings.replace("(physical-time-step 0.001)", replacement), case, zones, second_order=True)
