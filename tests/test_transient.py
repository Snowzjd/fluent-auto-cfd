"""Offline V221 probe replay with explicitly constructed missing measurements."""
import json

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.monitoring.transient import evaluate, periodic_repeat, window_stability


@pytest.fixture
def probe():
    data = upgrade_v1().model_dump(mode="json")
    data["purpose"] = "time-advance-check"
    data["control"] = {"mode": "transient", "scheme": "first-order-implicit",
                       "steps": 2, "time_step_s": .001, "inner_iterations": 25}
    case = CaseConfig.model_validate(data)
    z = data["zones"]
    owners = {"walls_annulus_fluid": ["annulus_fluid"], "exterior:tube_wall": ["tube_wall"]}
    for side in ("hot", "cold"):
        r = z[side]
        owners.update({r["inlet"]: [r["cell"]], r["outlet"]: [r["cell"]],
                       r["wall"]: [r["cell"], z["solid"]], r["shadow"]: [z["solid"], r["cell"]]})
    # Volumes are estimates from the uniform double pipe, only for this fixture.
    geometry = {"volumes_m3": {"hot": 1.00369552e-6, "cold": 2.44650782e-6, "solid": 5.6457866e-7},
                "inlet_area_m2": {"hot": 5.0184776e-5, "cold": 1.2232539e-4}}
    # transient-api-02 native mass, heat, hot inlet p/T, terminal bulk and
    # terminal wall temperatures. Step 1 bulk is reconstructed. Other missing
    # pressure and temperature fields and a converged residual series are synthetic.
    first = {
        "step": 1, "time_s": .001, "dt_s": .001, "iteration": 25,
        "hot_m_in": .0025047222, "hot_m_out": -.0025047152,
        "cold_m_in": .0061052603, "cold_m_out": -.0061052626,
        "hot_e_in": 157.12209, "hot_e_out": -156.99053,
        "cold_e_in": -127.66207, "cold_e_out": 127.49811,
        "hot_q_wall": -62.918421, "hot_q_shadow": 62.918421,
        "cold_q_wall": 78.091488, "cold_q_shadow": -78.091488,
        "insulated:walls_annulus_fluid": 0, "insulated:exterior:tube_wall": 0,
        "hot_t_in": 313.15, "cold_t_in": 293.15, "hot_t_out": 313.14, "cold_t_out": 293.16,
        "hot_p_in": 999.17069, "hot_p_out": 0, "cold_p_in": 1000, "cold_p_out": 0,
        "hot_t_wall": 303.3, "cold_t_wall": 302.9,
        "hot_t_bulk": 313.13501, "cold_t_bulk": 293.15763, "solid_t_bulk": 303.13865,
    }
    second = dict(first, step=2, time_s=.002, iteration=50, hot_p_in=8.0056575,
                  hot_m_out=-.0025047257, cold_m_out=-.0061052654,
                  hot_e_in=157.1229, hot_e_out=-156.90496, cold_e_in=-127.66308, cold_e_out=127.38839,
                  hot_q_wall=-60.638761, hot_q_shadow=60.638761,
                  cold_q_wall=75.194816, cold_q_shadow=-75.194816,
                  hot_t_bulk=313.12059, cold_t_bulk=293.16497, solid_t_bulk=303.12777,
                  hot_t_wall=303.37075, cold_t_wall=302.90103)
    residuals = [dict(iteration=i, step=1 if i <= 25 else 2, continuity=1e-6,
                      x_velocity=1e-6, y_velocity=1e-6, z_velocity=1e-6, energy=1e-10)
                 for i in range(1, 51)]
    return {"residuals": residuals, "samples": [first, second], "case": case,
            "zones": z, "owners": owners, "geometry": geometry}


def test_two_step_balance_only_claims_advancement(probe):
    result = evaluate(**probe)
    assert result["passed"] and result["status"] == "physical_time_completed"
    assert (result["step"], result["time_s"], result["iteration"]) == (2, .002, 50)
    assert result["statistical_stability"]["status"] == "insufficient_evidence"
    assert result["statistical_convergence_claimed"] is False
    assert result["balance"]["net_in_w"]["solid"] == pytest.approx(-14.556055)
    total = result["cumulative"]["global"]
    assert total["net_in_j"] == pytest.approx(-.00008915)
    assert total["storage_j"] == pytest.approx(-6.104e-5, abs=1e-8)
    assert abs(total["residual_j"]) <= total["precision_j"]
    assert total["reference_j"] > .1
    assert result["step_details"][0]["tail_size"] == 10
    json.dumps(result, allow_nan=False)


def test_native_probe_step_end_residuals_prevent_false_convergence(probe):
    # Actual terminal vectors from iterations 25 and 50 of transient-api-02.
    probe["residuals"][24].update(continuity=1.7424e-4, x_velocity=9.1437e-7,
        y_velocity=9.3532e-7, z_velocity=3.1462e-3, energy=5.1624e-13)
    probe["residuals"][49].update(continuity=2.5025e-4, x_velocity=1.4124e-6,
        y_velocity=1.5383e-6, z_velocity=1.2840e-4, energy=1.4653e-12)
    report = evaluate(**probe)
    assert report["physical_time_completed"] and not report["passed"]
    assert all(not step["residuals_passed"] for step in report["step_details"])
    assert report["checks"]["step_balance"] and not report["checks"]["inner_residuals"]


def test_bad_first_tail_not_hidden_by_last_step_or_early_transient(probe):
    probe["residuals"][0]["continuity"] = .7
    assert evaluate(**probe)["passed"]
    probe["residuals"][15]["continuity"] = .7
    report = evaluate(**probe)
    assert not report["passed"] and report["step_details"][1]["passed"]


def test_short_tail_cannot_borrow_iterations_from_another_step(probe):
    probe["residuals"] = probe["residuals"][:34]
    probe["samples"][1]["iteration"] = 34
    assert not evaluate(**probe)["checks"]["inner_residuals"]


@pytest.mark.parametrize(("field", "value"), [
    ("dt_s", .002), ("step", 1), ("time_s", .0019), ("iteration", 49),
])
def test_clock_or_index_damage(probe, field, value):
    probe["samples"][1][field] = value
    with pytest.raises(ValueError):
        evaluate(**probe)


@pytest.mark.parametrize("key,value", [("step", 2), ("iteration", 3),
                                         ("continuity", float("nan")), ("energy", -1)])
def test_invalid_early_residual_cannot_be_ignored(probe, key, value):
    probe["residuals"][0][key] = value
    with pytest.raises(ValueError):
        evaluate(**probe)


def test_step_errors_cannot_cancel_in_cumulative_sum(probe):
    probe["samples"][0]["hot_e_in"] += 2
    probe["samples"][1]["hot_e_in"] -= 2
    report = evaluate(**probe)
    assert not report["passed"] and not report["checks"]["step_balance"]
    assert report["checks"]["cumulative_energy"]


def test_missing_solid_storage_and_low_precision_are_detected(probe):
    probe["samples"][1]["solid_t_bulk"] = 303.15
    result = evaluate(**probe)
    assert not result["cumulative"]["solid"]["passed"] and not result["passed"]
    probe["samples"][1]["solid_t_bulk"] = 303.12777
    raw = probe["case"].model_dump(mode="json")
    raw["criteria"]["energy_imbalance"] = 1e-4
    probe["case"] = CaseConfig.model_validate(raw)
    result = evaluate(**probe)
    assert not result["passed"]
    assert result["cumulative"]["global"]["precision_status"] == "unresolved"


def test_measured_area_and_not_configured_nominal_controls_flow(probe):
    probe["geometry"]["inlet_area_m2"]["hot"] *= 1.02
    result = evaluate(**probe)
    assert not result["passed"] and not result["checks"]["hot_inlet_flow"]
    assert result["checks"]["hot_mass"]
    del probe["geometry"]["inlet_area_m2"]["hot"]
    with pytest.raises(ValueError, match="hot"):
        evaluate(**probe)


def test_inlet_and_passive_temperature_envelope_use_native_resolution(probe):
    probe["samples"][0]["hot_t_in"] += .000004
    assert evaluate(**probe)["passed"]
    probe["samples"][0]["hot_t_in"] -= .00002
    report = evaluate(**probe)
    assert not report["checks"]["hot_inlet_temperature"]
    probe["samples"][0]["hot_t_wall"] = 315
    assert not evaluate(**probe)["checks"]["temperature_envelope"]


def test_material_bounds_and_missing_history(probe):
    raw = probe["case"].model_dump(mode="json")
    raw["materials"]["fluid"]["valid_temperature_k"] = [300, 320]
    probe["case"] = CaseConfig.model_validate(raw)
    with pytest.raises(ValueError, match="outside material range"):
        evaluate(**probe)
    probe["samples"].pop()
    with pytest.raises(ValueError, match="samples"):
        evaluate(**probe)


def test_optional_window_and_phase_diagnostics():
    settings = dict(window=3, relative_tolerance=.005)
    assert window_stability([2] * 5, **settings)["status"] == "insufficient_evidence"
    assert window_stability([2, 2.001, 2] * 2, **settings)["status"] == "stable"
    assert window_stability([2] * 3 + [3] * 3, **settings)["status"] == "varying"
    repeat = dict(period_steps=4, relative_tolerance=.01)
    signal = [0, 1, 0, -1]
    assert periodic_repeat(signal * 2, **repeat)["status"] == "insufficient_evidence"
    assert periodic_repeat(signal * 3, **repeat)["status"] == "periodic_repeat"
    assert periodic_repeat([0] * 12, **repeat)["status"] == "flat"
    shifted = signal * 2 + [1, 0, -1, 0]
    assert periodic_repeat(shifted, **repeat)["status"] == "not_repeating"
    with pytest.raises(ValueError):
        periodic_repeat([float("nan")], **repeat)
    with pytest.raises(ValueError):
        window_stability([1] * 3, window=1, relative_tolerance=.01)
