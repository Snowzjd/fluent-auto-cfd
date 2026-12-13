"""Check 2D hypervolume with hand rectangles and a separate cell enumeration."""
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from fluent_cfd.optimization import (
    hypervolume_2d, hypervolume_improvement_2d, pareto_indices, recommend_multi,
)


def test_hand_areas_duplicates_dominated_ties_and_mixed_directions():
    y = [[2, 2], [4, 1], [1, 4], [2, 2], [2, 3], [3, 2], [8, 0]]
    # (8,0) belongs to the Pareto set but contributes no area to (5,5).
    assert pareto_indices(y) == [2, 0, 1, 6]
    assert hypervolume_2d(y, [5, 5]) == 1*1 + 2*3 + 1*4
    points = [[1, 1], [1.5, 3], [3, 1.5], [5, 0], [0, 0], [2, 2]]
    assert hypervolume_improvement_2d(y, points, [5, 5]) == pytest.approx([5, .5, .5, 0, 14, 0])
    mixed = np.asarray(y) * [1, -1]
    assert pareto_indices(mixed, ("min", "max")) == [2, 0, 1, 6]
    assert hypervolume_2d(mixed, [5, -5], ("min", "max")) == 11
    assert hypervolume_2d([[5, 2], [6, 3]], [5, 5]) == 0
    assert hypervolume_improvement_2d([[5, 2]], [[2, 1]], [5, 5]) == [12]


def _enumerate_area(points, ref):
    # Independent decomposition of the plane into rectangular cells.
    xs, ys = [sorted({q[j] for q in points if q[j] < ref[j]} | {ref[j]}) for j in (0, 1)]
    return sum((b-a)*(d-c) for a, b in zip(xs, xs[1:]) for c, d in zip(ys, ys[1:])
               if any(x <= a and y <= c for x, y in points))


def test_random_integer_rectangles_including_negative_and_repeated_coordinates():
    rng = np.random.default_rng(802)
    ref = [5, 6]
    for _ in range(20):
        points = rng.integers(-4, 9, (10, 2)).tolist()
        extra = rng.integers(-4, 9, (6, 2)).tolist()
        expected = _enumerate_area(points, ref)
        assert hypervolume_2d(points, ref) == expected
        assert hypervolume_improvement_2d(points, extra, ref) == [
            _enumerate_area(points + [p], ref) - expected for p in extra]


def test_schaffer_n1_greedy_budget_recomputed_by_area_enumeration():
    x, c = np.linspace(-1, 3, 9)[:, None], np.linspace(-1, 3, 81)[:, None]
    y = np.column_stack((x**2, (x-2)**2))
    ref = [10, 10]
    allowed = c.ravel() <= 1.5
    result = recommend_multi(x, y, c, [[-1, 3]], feasible=allowed, reference=ref, budget=4)
    assert result["pareto_indices"] == [2, 3, 4, 5, 6]
    assert result["hypervolume"] == 95.625
    selections = result["recommendations"]
    assert result["stop_reason"] == "budget_filled" and len(selections) == 4
    assert selections[0]["index"] == 35  # symmetric tie broken by original order
    assert len({p["index"] for p in selections}) == 4
    running = y.tolist()
    realized = y.tolist()
    volume = _enumerate_area(running, ref)
    for row in selections:
        i = row["index"]
        assert allowed[i] and row["x"] == c[i].tolist() and i % 10
        assert len(row["std"]) == 2 and min(row["std"]) > 0
        running.append(row["mean"])
        new = _enumerate_area(running, ref)
        assert row["score"] == pytest.approx(new - volume, abs=1e-11)
        volume = new
        z = c[i, 0]
        realized.append([z**2, (z-2)**2])
    assert result["predicted_hypervolume"] == pytest.approx(volume)
    assert _enumerate_area(realized, ref) > result["hypervolume"] + .7
    json.dumps(result, allow_nan=False)
    mirrored = recommend_multi(x, y * [-1, 1], c, [[-1, 3]], feasible=allowed, reference=[-10, 10],
                               directions=("max", "min"), budget=4)
    assert [r["index"] for r in mirrored["recommendations"]] == [r["index"] for r in selections]


def test_do_not_spend_budget_on_dominated_predictions_or_infeasible_points():
    x, y, ref = [[0], [.5], [1]], [[0, 0], [1, 2], [2, 4]], [3, 5]
    r = recommend_multi(x, y, [[.6]], [[0, 1]], feasible=[True], reference=ref)
    assert r["recommendations"] == [] and r["stop_reason"] == "no_positive_improvement"
    r = recommend_multi(x, y, [[.1]], [[0, 1]], feasible=[False], reference=ref)
    assert r["stop_reason"] == "no_eligible_candidates"
    assert r["predicted_hypervolume"] == r["hypervolume"]


@pytest.mark.parametrize("ref,directions", [
    ([1, 1], ("min", "min")), ([2, 2], ("min", "maximize")),
    ([3], ("min", "min")), ([3, float("inf")], ("min", "min")),
])
def test_invalid_reference_or_objective_orientation(ref, directions):
    with pytest.raises(ValueError):
        recommend_multi([[0], [1]], [[0, 1], [1, 0]], [[.5]], [[0, 1]],
                        feasible=[True], reference=ref, directions=directions)
