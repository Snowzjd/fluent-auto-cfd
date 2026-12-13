import json
from math import sqrt
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from fluent_cfd.optimization import support


def test_one_dimension_training_box_contains_endpoints_and_midpoint():
    result = support.joint_support([[4], [6], [4]], [[4], [5], [6], [2]], [[0, 10]])
    assert [row["nearest_index"] for row in result] == [0, 0, 1, 0]
    assert [row["distance"] for row in result] == pytest.approx([0, 0.1, 0, 0.2])
    assert [row["outside_box"] for row in result] == [False, False, False, True]
    assert [row["hull"] for row in result] == ["inside", "inside", "inside", "outside"]


def test_joint_support_separates_diagonal_from_the_training_rectangle():
    candidates = [[12, 80], [12, 90], [14, 100], [11, 90]]
    result = support.joint_support([[10, 60], [14, 100], [14, 100]], candidates, [[10, 14], [0, 200]])
    assert [row["hull"] for row in result] == ["inside", "outside", "inside", "outside"]
    assert not any(row["outside_box"] for row in result)
    assert [row["nearest_index"] for row in result] == [0, 1, 1, 0]
    assert result[0]["distance"] == pytest.approx(sqrt(0.5**2 + 0.1**2))
    assert candidates == [[12, 80], [12, 90], [14, 100], [11, 90]]
    json.dumps(result, allow_nan=False)


def test_triangle_edges_and_near_boundary_separation():
    result = support.joint_support([[0, 0], [1, 0], [0, 1]],
                                   [[0.25, 0.25], [0.25, 0.75], [0.75, 0.75], [0.5, 0.5 + 1e-12]],
                                   [[0, 1], [0, 1]])
    assert [row["hull"] for row in result] == ["inside", "inside", "outside", "indeterminate"]
    assert not any(row["outside_box"] for row in result)


def test_support_handles_constant_dimensions_and_a_single_unique_point():
    bounds = [[-10, 10], [-2, 2], [-2, 2]]
    train = [[3, 0, 0], [3, 1, 1], [3, 1, 1]]
    result = support.joint_support(train, [[3, 0.25, 0.25], [3, 0.25, 0.5], [3.01, 0.25, 0.25]], bounds)
    assert [item["hull"] for item in result] == ["inside", "outside", "outside"]
    assert [item["outside_box"] for item in result] == [False, False, True]
    fixed = support.joint_support([[3, 0, 0]], [[3, 0, 0], [3, 1, 1]], bounds)
    assert [item["hull"] for item in fixed] == ["inside", "outside"]
    assert fixed[0]["distance"] == 0.0


def test_twelve_dimensions_and_maximum_training_and_query_counts():
    train = [[0] * 12, *np.eye(12).tolist()]
    train += [train[-1]] * (512 - len(train))
    points = [[0.0625] * 12, [0.125] * 12] + [[0] * 12] * 510
    result = support.joint_support(train, points, [[0, 1]] * 12)
    assert len(result) == 512 and not any(row["outside_box"] for row in result)
    assert [row["hull"] for row in result[:3]] == ["inside", "outside", "inside"]


def test_declared_widths_do_not_hide_narrow_training_geometry():
    result = support.joint_support([[0, 0], [1e-12, 0], [0, 1e-12]],
                                   [[2.5e-13, 2.5e-13], [7.5e-13, 7.5e-13]], [[-1e5, 1e5]] * 2)
    assert [row["hull"] for row in result] == ["inside", "outside"]
    assert result[0]["distance"] == pytest.approx(sqrt(2) * 2.5e-13 / 2e5, rel=1e-14, abs=0)


def test_solver_status_and_unproven_certificates_do_not_claim_interpolation(monkeypatch):
    train, query, bounds = [[0, 0], [0, 1], [1, 0]], [[0.25, 0.25]], [[0, 1]] * 2
    monkeypatch.setattr(support, "linprog", lambda *a, **kw: SimpleNamespace(success=False))
    assert support.joint_support(train, query, bounds)[0]["hull"] == "indeterminate"
    monkeypatch.setattr(support, "linprog", lambda *a, **kw: SimpleNamespace(
        success=True, x=np.array([2.0, -1.0, 0.0, 0.0])))
    assert support.joint_support(train, query, bounds)[0]["hull"] == "indeterminate"
    monkeypatch.setattr(support, "linprog", lambda *a, **kw: SimpleNamespace(
        success=True, x=np.array([1.0, 0.0, 0.0, 0.0]), ineqlin=SimpleNamespace(marginals=np.zeros(4))))
    assert support.joint_support(train, query, bounds)[0]["hull"] == "indeterminate"


@pytest.mark.parametrize("x, query, bounds", [
    ([], [[0]], [[0, 1]]), ([[0]], [], [[0, 1]]), ([[0]], [[0]], []),
    ([[0]], [[0, 1]], [[0, 1]]), ([[0], [0, 1]], [[0]], [[0, 1]]),
    ([[0]] * 513, [[0]], [[0, 1]]), ([[0]], [[0]] * 513, [[0, 1]]),
    ([[0] * 13], [[0] * 13], [[0, 1]] * 13),
    ([[True]], [[0]], [[0, 1]]), ([[0]], [[np.bool_(False)]], [[0, 1]]),
    ([[0]], [[0]], [[False, 1]]), ([["0"]], [[0]], [[0, 1]]),
    ([[0]], [[float("nan")]], [[0, 1]]), ([[float("inf")]], [[0]], [[0, 1]]),
    ([[0]], [[0]], [[0, float("inf")]]), ([[0]], [[0]], [[0, 0]]),
    ([[0]], [[0]], [[1, 0]]), ([[1.01]], [[0]], [[0, 1]]),
    ([[0]], [[0]], [[-1e308, 1e308]]),
])
def test_invalid_inputs_are_rejected(x, query, bounds):
    with pytest.raises(ValueError):
        support.joint_support(x, query, bounds)
