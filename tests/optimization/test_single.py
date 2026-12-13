"""One objective EI is a shortlist, with no implicit batch update or solver use."""
import json
from math import pi, sqrt

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from fluent_cfd.optimization import expected_improvement, recommend_single


def test_ei_known_positive_part_zero_variance_and_orientation():
    assert expected_improvement([0, -2, 2], [2, 0, 0], 0) == pytest.approx([2/sqrt(2*pi), 2, 0])
    assert expected_improvement([0, -2, 2], [2, 0, 0], 0, "max") == pytest.approx([2/sqrt(2*pi), 0, 2])
    with pytest.raises(ValueError):
        expected_improvement([1], [-.2], 2)


def test_forrester_fixed_seven_observations_one_recommendation():
    def f(x):
        return ((6*x - 2)**2 * np.sin(12*x - 4)).ravel()
    x, c = np.linspace(0, 1, 7)[:, None], np.linspace(0, 1, 501)[:, None]
    mask = np.ones(501, dtype=bool)
    result = recommend_single(x, f(x), c, [[0, 1]], feasible=mask)
    assert result["method"] == "marginal-EI"
    assert result["stop_reason"] == "budget_filled"
    assert result["observed_feasible_count"] == 3
    selected, = result["recommendations"]
    assert selected["index"] == 379 and selected["x"] == [.758]
    assert f(c[[selected["index"]]])[0] < -6.02 < min(f(x))
    assert selected["lower95"] < selected["mean"] < selected["upper95"]
    negated = recommend_single(x, -f(x), c, [[0, 1]], feasible=mask, direction="max")
    assert negated["recommendations"][0]["index"] == selected["index"]
    mask[379] = False
    filtered = recommend_single(x, f(x), c, [[0, 1]], feasible=mask, budget=3)
    indices = [r["index"] for r in filtered["recommendations"]]
    assert len(set(indices)) == 3 and all(mask[i] for i in indices)
    assert not set(indices).intersection({0, 250, 500})
    json.dumps(filtered, allow_nan=False)


def test_no_eligible_point_and_explicit_tie_breaking():
    x, y, bounds = [[0], [.5], [1]], [1, 0, 1], [[0, 1]]
    empty = recommend_single(x, y, [[1], [.3]], bounds, feasible=[True, False])
    assert empty["recommendations"] == [] and empty["stop_reason"] == "no_eligible_candidates"
    tied = recommend_single(x, y, [[.6], [.4]], bounds, feasible=[True, True], budget=3)
    assert [row["index"] for row in tied["recommendations"]] == [0, 1]
    assert tied["stop_reason"] == "pool_exhausted"


@pytest.mark.parametrize("pool,mask,budget", [
    ([[.3]], [True], 0), ([[.3]], [True], True), ([[.3]], [True], 33),
    ([[.3]], [1], 1), ([[.3]], [True, False], 1), ([[.3]], ["false"], 1),
    ([[.3], [.3]], [True, False], 1), ([[1.1]], [False], 1),
    (np.linspace(0, 1, 4097)[:, None], [True]*4097, 1),
])
def test_pool_budget_and_constraint_fail_closed(pool, mask, budget):
    with pytest.raises(ValueError):
        recommend_single([[0], [1]], [1, 0], pool, [[0, 1]], feasible=mask, budget=budget)
