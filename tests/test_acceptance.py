"""Constructed balances check the equations only, never native solver acceptance."""
from copy import deepcopy
from math import isclose

import pytest

from fluent_cfd.acceptance import compare_metrics, evaluate, sample_metrics


def report(n, duty=8.0):
    """Unsigned flow rates use true polygon areas; enthalpy datum is 298.15 K."""
    row = {"iteration": n, "q_exterior": 0.0, "q_ends": 0.0}
    for side, m, tin, dp, wall in (
        ("hot", 0.002504722163, 313.15, 2.0, -duty),
        ("cold", 0.006105260271, 293.15, 3.0, duty),
    ):
        tout = tin + wall / (m * 4182)
        signed = dict(m_in=m, m_out=-m, t_in=tin, t_out=tout, p_in=dp, p_out=0.0,
                      q_wall=wall, q_shadow=-wall,
                      e_in=m*4182*(tin-298.15), e_out=-m*4182*(tout-298.15))
        row.update({f"{side}_{name}": value for name, value in signed.items()})
    return row


def series(end=200):
    residuals = [
        dict(iteration=n, continuity=1e-7, x_velocity=1e-8, y_velocity=1e-8,
             z_velocity=2e-9, energy=1e-10) for n in range(1, end+1)
    ]
    return residuals, [report(n) for n in range(10, end+1, 10)]


def test_g3_window_and_units():
    r, m = series()
    result = evaluate(r, m)
    assert result["passed"]
    assert result["window_iterations"] == [150,160,170,180,190,200]
    assert len(result["window"]) == 6
    metrics = result["metrics"]
    assert metrics["hot_q_w"] == pytest.approx(8)
    assert metrics["cold_q_w"] == pytest.approx(8)
    assert metrics["cold_dp_pa"] == 3
    assert metrics["hot_dp_pa"] == 2
    assert metrics["hot_t_out_k"] < 313.15
    assert metrics["cold_t_out_k"] > 293.15
    assert metrics["energy_imbalance"] < 1e-12
    assert metrics["hot_energy_imbalance"] < 1e-12
    assert metrics["solid_energy_imbalance"] == 0


def test_residual_last_ten_not_just_final():
    r, m = series()
    r[-11]["energy"] = 0.02
    assert evaluate(r, m)["passed"]
    r[-10]["energy"] = 1.1e-8
    g3 = evaluate(r, m)
    assert not g3["passed"] and not g3["checks"]["residual_energy"]


@pytest.mark.parametrize("name,change,gate", [
    ("hot_p_in", 0.02, "stable_hot_dp_pa"),
    ("cold_t_out", 0.011, "stable_cold_t_out_k"),
    ("hot_m_out", 1e-6, "hot_mass_balance"),
    ("hot_e_in", 0.081, "hot_energy_imbalance"),
    ("cold_e_out", -0.081, "cold_energy_imbalance"),
    ("cold_q_shadow", 0.2, "cold_pair_imbalance"),
    ("hot_q_shadow", -0.2, "solid_energy_imbalance"),
    ("q_exterior", 0.1, "cold_energy_imbalance"),
    ("q_ends", -0.1, "solid_energy_imbalance"),
])
def test_first_of_six_counts_and_failures_are_explained(name, change, gate):
    r, m = series()
    m[-6][name] += change
    result = evaluate(r, m)
    assert not result["passed"] and not result["checks"][gate]
    if not gate.startswith("stable"):
        assert gate in result["window"][0]["failed_checks"]


def test_steady_temperature_drift_fails_even_with_exact_conservation():
    r, m = series()
    m[-3] = report(180, duty=8.05)
    g3 = evaluate(r, m)
    assert g3["checks"]["energy_imbalance"]
    assert not g3["checks"]["stable_hot_q_w"]
    assert not g3["checks"]["stable_cold_q_w"]


def test_steady_but_bad_heat_rate_is_detected():
    r, m = series()
    for row in m:
        row["cold_t_out"] -= 0.05
    g3 = evaluate(r, m)
    assert not g3["checks"]["energy_imbalance"]
    assert g3["checks"]["stable_cold_q_w"]


def test_ideal_circle_instead_of_mesh_area_is_rejected():
    r, m = series()
    for row in m:
        row["hot_m_in"] *= 1.00161
        row["hot_m_out"] *= 1.00161
    g3 = evaluate(r, m)
    assert g3["checks"]["hot_mass_balance"]
    assert not g3["checks"]["hot_inlet_flow"]


def test_direction_and_cocurrent_temperatures_are_enforced():
    r, m = series()
    reverse = [report(row["iteration"], -8.0) for row in m]
    assert not evaluate(r, reverse)["checks"]["hot_heat_direction"]
    crossed = [report(row["iteration"], 155.0) for row in m]
    assert not evaluate(r, crossed)["checks"]["cocurrent_temperatures"]
    for row in m:
        row["cold_m_in"] *= -1
        row["cold_m_out"] *= -1
    assert not evaluate(r, m)["checks"]["cold_flow_direction"]


@pytest.mark.parametrize("missing", ["monitor", "residual", "duplicate", "last", "invalid", "short", "key"])
def test_no_interpolation_or_false_pass(missing):
    r, m = series()
    if missing == "monitor":
        m.pop(-2)
    elif missing == "residual":
        r.pop(-2)
    elif missing == "duplicate":
        m[-2] = deepcopy(m[-3])
    elif missing == "last":
        m.pop()
    elif missing == "invalid":
        m[0]["hot_q_wall"] = float("nan")
    elif missing == "short":
        r, m = series(150)
    elif missing == "key":
        del m[-1]["q_ends"]
    with pytest.raises(ValueError):
        evaluate(r, m)


def test_missing_flow_or_zero_duty_cannot_pass():
    row = report(200)
    row["hot_m_in"] = 0.0
    with pytest.raises(ValueError, match="zero reference"):
        sample_metrics(row)
    with pytest.raises(ValueError, match="zero reference"):
        sample_metrics(report(200, duty=0.0))


def test_g4_g5_comparison_and_near_zero_balance():
    before = sample_metrics(report(200))
    after = before | {"hot_dp_pa": 2.004, "cold_mass_imbalance": 1e-6}
    assert not compare_metrics(before, after)["passed"]
    assert compare_metrics(before, after, relative=0.005)["passed"]
    after["hot_t_out_k"] += 0.011
    assert not compare_metrics(before, after, relative=0.005)["passed"]
    with pytest.raises(ValueError):
        compare_metrics(before, before | {"cold_q_w": float("inf")})


def test_earlier_deviation_outside_final_window_does_not_change_acceptance():
    r, m = series()
    m[-7]["cold_p_in"] = 5.5
    assert evaluate(r, m)["passed"]
    m[-6]["cold_p_in"] = 3.01
    g3 = evaluate(r, m)
    assert g3["passed"]
    assert isclose(g3["stability"]["cold_dp_pa"], 0.01 / (3.0 + 0.01/6))


def _change_wall_duty(row, duty):
    """Alter native fluxes while retaining internally balanced energy reports."""
    for side, sign in (("hot", -1), ("cold", 1)):
        wall = sign * duty
        row[f"{side}_q_wall"] = wall
        row[f"{side}_q_shadow"] = -wall
        row[f"{side}_e_out"] = -row[f"{side}_e_in"] - wall


@pytest.mark.parametrize("position", range(-6, 0))
def test_each_window_sample_cross_checks_balanced_native_heat_against_temperature(position):
    residuals, monitors = series()
    _change_wall_duty(monitors[position], 80.0)  # unchanged temperatures imply 8 W
    verdict = evaluate(residuals, monitors)
    assert not verdict["passed"]
    assert verdict["checks"]["energy_imbalance"]
    sample = verdict["window"][position]
    assert set(sample["failed_checks"]) == {"hot_wall_duty_mismatch", "cold_wall_duty_mismatch"}
    for side in ("hot", "cold"):
        assert sample["metrics"][f"{side}_wall_duty_mismatch"] == pytest.approx(0.9)


@pytest.mark.parametrize("duty", [7.98, 8.02])
def test_small_port_conduction_difference_is_accepted(duty):
    residuals, monitors = series()
    _change_wall_duty(monitors[-1], duty)
    verdict = evaluate(residuals, monitors)
    assert verdict["passed"]
    for side in ("hot", "cold"):
        assert verdict["metrics"][f"{side}_wall_duty_mismatch"] == pytest.approx(
            abs(8 - duty) / max(8, duty))


def test_reopen_must_still_meet_wall_duty_limit_despite_small_relative_change():
    row = report(200)
    _change_wall_duty(row, 7.922)
    before = sample_metrics(row)
    _change_wall_duty(row, 7.918)
    after = sample_metrics(row)
    result = compare_metrics(before, after)
    assert not result["passed"]
    assert result["checks"]["hot_q_wall_w"] and result["checks"]["cold_q_wall_w"]
    assert not result["checks"]["hot_wall_duty_mismatch"]
    assert not result["checks"]["cold_wall_duty_mismatch"]
    assert not compare_metrics(after, before)["passed"]
