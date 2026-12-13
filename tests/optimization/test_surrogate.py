"""Offline independent posterior and holdout checks, using synthetic functions."""
import json
from itertools import product
from math import exp, sqrt

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from fluent_cfd.optimization import fit_gp, holdout_metrics


def test_two_observation_posterior_by_diagonalizing_the_symmetric_kernel():
    gp = fit_gp([[10], [14]], [1, 3], [[10, 14]])
    result = gp.predict([[12]])
    # The midpoint vector lies along the eigenvector (1, 1). The centered
    # responses lie entirely along (1, -1), so the posterior mean is 2.
    def matern(r):
        return (1 + r + r*r / 3) * exp(-r)
    mid, end = matern(2 * sqrt(5)), matern(4 * sqrt(5))
    sd = sqrt(1 - 2 * mid**2 / (1 + 1e-8 + end))
    assert result["mean"] == pytest.approx([2])
    assert result["std"] == pytest.approx([sd])
    assert result["lower95"] == pytest.approx([2 - 1.95996398454 * sd])
    assert result["upper95"] == pytest.approx([2 + 1.95996398454 * sd])
    assert max(gp.predict([[10], [14]])["std"]) < .000101
    assert gp.describe()["response_range"] == [1, 3]


def test_forrester_deterministic_holdout_no_label_leakage():
    def forrester(x):
        return ((6*x - 2)**2 * np.sin(12*x - 4)).ravel()
    train = np.linspace(0, 1, 13)[:, None]
    test = (train[1:] + train[:-1]) / 2
    result = holdout_metrics(train, forrester(train), test, forrester(test), [[0, 1]])
    shifted = holdout_metrics(train, forrester(train), test, forrester(test) + 100, [[0, 1]])
    assert (result["n_train"], result["n_test"]) == (13, 12)
    assert result["predictions"] == shifted["predictions"]
    assert shifted["rmse"] > 99 and shifted["coverage_95"] == 0
    error = np.abs(forrester(test) - result["predictions"]["mean"])
    assert result["mae"] == pytest.approx(sum(error) / 12)
    assert result["max_abs_error"] == max(error)
    assert result["rmse"] == pytest.approx(sqrt(sum(error**2) / 12))
    assert result["rmse"] < .15
    assert result["coverage_95"] == pytest.approx(11 / 12)
    json.dumps(result, allow_nan=False)


def test_domain_and_training_extent_are_distinct():
    gp = fit_gp([[.2], [.4], [.7]], [1, 3, 2], [[0, 1]])
    assert gp.predict([[0], [.2], [.6], [1]])["outside_training_box"] == [True, False, False, True]
    with pytest.raises(ValueError, match="bounds"):
        gp.predict([[1.00001]])
    with pytest.raises(ValueError, match="overlap"):
        holdout_metrics([[0], [1]], [1, 3], [[1e-11]], [99], [[0, 1]])
    with pytest.raises(ValueError, match="duplicate"):
        holdout_metrics([[0], [1]], [1, 3], [[.5], [.5]], [2, 3], [[0, 1]])


def test_branin_two_dimensions_fixed_grid_and_input_unit_conversion():
    def branin(points):
        x, y = points.T
        return ((y - 5.1*x**2/(4*np.pi**2) + 5*x/np.pi - 6)**2
                + 10*(1 - 1/(8*np.pi))*np.cos(x) + 10)
    train = np.array(list(product(np.linspace(-5, 10, 7), np.linspace(0, 15, 7))))
    test = np.array(list(product(np.linspace(-3.75, 8.75, 6), np.linspace(1.25, 13.75, 6))))
    bounds = np.array([[-5, 10], [0, 15]])
    result = holdout_metrics(train, branin(train), test, branin(test), bounds)
    assert result["n_test"] == 36 and result["rmse"] < .04 * np.ptp(branin(test))
    assert result["max_abs_error"] > 20  # a small average error cannot bound individual losses
    scale = np.array([1000, .01])
    converted = fit_gp(train*scale, branin(train), bounds*scale[:, None]).predict(test*scale)
    for key in ("mean", "std", "lower95", "upper95"):
        assert converted[key] == pytest.approx(result["predictions"][key], abs=1e-10)


@pytest.mark.parametrize("x,y,bounds", [
    ([[0], [0]], [1, 2], [[0, 1]]), ([[0], [1]], [1, 1], [[0, 1]]),
    ([[0], [1]], [1, float("inf")], [[0, 1]]), ([[0], [True]], [1, 2], [[0, 1]]),
    ([[0], [1]], [1, "2"], [[0, 1]]), ([[0], [1]], [1, 2], [[1, 0]]),
    ([[0], [1]], [1, 2], [[0, .999]]), ([[0], [1]], [1], [[0, 1]]),
    ([[0, 1], [1, 1]], [1, 2], [[0, 1], [0, 1]]),
    ([[0]*13, [1]*13], [1, 2], [[0, 1]]*13),
    (np.arange(513)[:, None], np.arange(513), [[0, 512]]),
])
def test_reject_degenerate_ambiguous_or_oversized_designs(x, y, bounds):
    with pytest.raises(ValueError):
        fit_gp(x, y, bounds)
