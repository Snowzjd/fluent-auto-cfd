from copy import deepcopy
import json
from statistics import fmean, stdev

import pytest

from fluent_cfd.batch.doe import design
from fluent_cfd.batch.parameters import Parameter, expand_cases
from fluent_cfd.batch.sensitivity import morris_analysis, morris_design
from fluent_cfd.config.migrations import upgrade_v1


VELOCITY = "hot.inlet_velocity_m_s"
PRESSURE = "cold.outlet_gauge_pressure_pa"


@pytest.fixture
def inputs():
    return [Parameter(field=VELOCITY, unit="m/s", lower=.04, upper=.06),
            Parameter(field=PRESSURE, unit="Pa", lower=0, upper=10)]


def _observations(plan, response):
    return [{"trajectory": point["trajectory"], "point": point["point"], "parameters": dict(point["parameters"]),
             "value": response(point["parameters"])} for point in plan["points"]]


def test_design_uses_exactly_one_signed_jump_per_factor_and_unique_physical_cases(inputs):
    plan = morris_design(inputs, trajectories=5, levels=8, seed=42)
    assert plan == morris_design(inputs, trajectories=5, levels=8, seed=42)
    assert plan["design_sha256"] != morris_design(inputs, trajectories=5, levels=8, seed=18)["design_sha256"]
    assert plan["delta_normalized"] == pytest.approx(4/7)
    points = plan["points"]
    for traj in range(5):
        path = [row for row in points if row["trajectory"] == traj]
        assert len(path) == 3
        moved = []
        for before, after in zip(path, path[1:]):
            jumps = {field: tick - before["grid"][field] for field, tick in after["grid"].items()
                     if tick != before["grid"][field]}
            assert len(jumps) == 1 and abs(next(iter(jumps.values()))) == 4
            moved.extend(jumps)
        assert set(moved) == {VELOCITY, PRESSURE}
    cases = expand_cases(upgrade_v1(), inputs, [row["parameters"] for row in points])
    assert len({case.sha256 for case in cases}) == len(points) == 15


def test_known_linear_response_recovers_signed_and_normalized_coefficients(inputs):
    plan = morris_design(inputs, trajectories=4, levels=8, seed=42)
    response = _observations(plan, lambda row: -200 * row[VELOCITY] + 3 * row[PRESSURE])
    result = morris_analysis(json.loads(json.dumps(plan)), response[::-1], output_unit="W")
    assert result["design_sha256"] == plan["design_sha256"]
    assert result["output_unit"] == "W"
    velocity = result["parameters"][VELOCITY]
    pressure = result["parameters"][PRESSURE]
    assert velocity["input_unit"] == "m/s"
    assert velocity["per_si_unit"] == pytest.approx({"mu": -200, "mu_star": 200, "sigma": 0}, abs=1e-10)
    assert velocity["normalized"] == pytest.approx({"mu": -4, "mu_star": 4, "sigma": 0}, abs=1e-10)
    assert pressure["per_si_unit"] == pytest.approx({"mu": 3, "mu_star": 3, "sigma": 0}, abs=1e-10)
    assert pressure["normalized"] == pytest.approx({"mu": 30, "mu_star": 30, "sigma": 0}, abs=1e-10)


def test_nonlinear_coupled_response_matches_analytic_finite_differences(inputs):
    plan = morris_design(inputs, trajectories=5, levels=8, seed=42)

    def response(row):
        u = (row[VELOCITY] - .04) / .02
        v = row[PRESSURE] / 10
        return u**2 + .5 * u * v

    result = morris_analysis(plan, _observations(plan, response), output_unit="1")
    expected = {VELOCITY: [], PRESSURE: []}
    for before, after in zip(plan["points"], plan["points"][1:]):
        if before["trajectory"] != after["trajectory"]:
            continue
        u0, u1 = before["grid"][VELOCITY] / 7, after["grid"][VELOCITY] / 7
        v0 = before["grid"][PRESSURE] / 7
        if u0 != u1:
            expected[VELOCITY].append(u0 + u1 + .5 * v0)
        else:
            expected[PRESSURE].append(.5 * u0)
    for field, effects in expected.items():
        result_field = result["parameters"][field]
        assert [effect["normalized"] for effect in result_field["elementary_effects"]] == pytest.approx(effects)
        assert result_field["normalized"]["mu"] == pytest.approx(fmean(effects))
        assert result_field["normalized"]["sigma"] == pytest.approx(stdev(effects))
        assert result_field["normalized"]["sigma"] > 0


@pytest.mark.parametrize(("trajectories", "levels", "seed"), [(1, 8, 3), (True, 8, 3), (4, 3, 3), (4, 5, 3),
                                                              (4, 66, 3), (4, 8, -1), (4096, 8, 3), (6, 4, 3)])
def test_design_rejects_invalid_level_and_trajectory_contract(inputs, trajectories, levels, seed):
    with pytest.raises(ValueError):
        morris_design(inputs, trajectories=trajectories, levels=levels, seed=seed)


@pytest.mark.parametrize("edit", ["missing", "duplicate", "mismatched_inputs", "nonfinite", "invalid_id"])
def test_missing_or_wrong_response_rows_are_rejected(inputs, edit):
    plan = morris_design(inputs, trajectories=4, levels=8, seed=42)
    response = _observations(plan, lambda row: row[PRESSURE])
    if edit == "missing":
        response.pop()
    elif edit == "duplicate":
        response[-1] = response[0]
    elif edit == "mismatched_inputs":
        response[-1]["parameters"] = response[0]["parameters"]
    elif edit == "nonfinite":
        response[-1]["value"] = float("inf")
    else:
        response[0]["trajectory"] = False
    with pytest.raises(ValueError):
        morris_analysis(plan, response, output_unit="Pa")


def test_altered_morris_points_rejected_before_reading_responses(inputs):
    plan = morris_design(inputs, trajectories=3, levels=8, seed=42)
    corrupted = deepcopy(plan)
    corrupted["points"][1]["grid"][PRESSURE] = (corrupted["points"][1]["grid"][PRESSURE] + 1) % 8
    with pytest.raises(ValueError, match="seeded OAT trajectories"):
        morris_analysis(corrupted, [], output_unit="Pa")


@pytest.mark.parametrize("method", ["lhs", "sobol"])
def test_plain_qmc_design_is_not_morris_or_variance_analysis(inputs, method):
    pytest.importorskip("scipy.stats.qmc")
    arbitrary = design(inputs, method, 8, 42)
    with pytest.raises(ValueError, match="Morris OAT design"):
        morris_analysis(arbitrary, [], output_unit="Pa")
