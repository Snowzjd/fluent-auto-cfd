"""Small deterministic-response GP with fixed, disclosed hyperparameters.

Inputs are continuous and normalized by declared design bounds. The mean and
population deviation are estimated on training responses only. Intervals
are conditional latent-function intervals, without a noise model, parameter
uncertainty, or calibration guarantee. Cholesky fitting costs O(n³) time and
O(n²) space. Limits are explicit to keep this an offline small-design tool.
"""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


MAX_TRAIN, MAX_POINTS, MAX_DIM, MAX_BUDGET = 512, 4096, 12, 32
_LENGTH, _NUGGET, _DUPLICATE = .25, 1e-8, 1e-10
_Z95 = 1.959963984540054


def _array(data, ndim, name):
    try:
        raw = np.asarray(data, dtype=object)
        if raw.ndim != ndim or not raw.size or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in raw.flat
        ):
            raise ValueError
        values = raw.astype(float)
        if not np.isfinite(values).all():
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} requires a nonempty finite numeric array of rank {ndim}") from exc
    return values


def _points(data, bounds, name, limit=MAX_POINTS):
    points = _array(data, 2, name)
    if points.shape[1] != len(bounds) or len(points) > limit:
        raise ValueError(f"{name} requires at most {limit} rows and one column per bound")
    if np.any(points < bounds[:, 0]) or np.any(points > bounds[:, 1]):
        raise ValueError(f"{name} outside declared design bounds")
    return points, (points - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def _distinct(points, name):
    if len(points) > 1 and np.min(cKDTree(points).query(points, k=2, p=np.inf)[0][:, 1]) <= _DUPLICATE:
        raise ValueError(f"{name} contains duplicate or near-duplicate designs")


def _kernel(a, b):
    r = np.sqrt(5) * cdist(a, b) / _LENGTH
    return (1 + r + r * r / 3) * np.exp(-r)


class _GP:
    def __init__(self, x, y, bounds):
        self.bounds = _array(bounds, 2, "bounds")
        with np.errstate(over="ignore"):
            span = np.diff(self.bounds, axis=1)
        if (self.bounds.shape[1] != 2 or len(self.bounds) > MAX_DIM or
                not np.isfinite(span).all() or (span <= 0).any()):
            raise ValueError(f"Require 1–{MAX_DIM} finite, increasing design bounds")
        raw, self._train = _points(x, self.bounds, "training designs", MAX_TRAIN)
        self.y = _array(y, 1, "training responses")
        if len(self.y) != len(raw) or len(raw) < 2:
            raise ValueError("Need at least two paired training designs and responses")
        _distinct(self._train, "training")
        if (np.ptp(self._train, axis=0) <= _DUPLICATE).any():
            raise ValueError("Remove constant or unresolved training dimensions")
        self._low, self._high = raw.min(axis=0), raw.max(axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            self._mean, self._scale = self.y.mean(), self.y.std()
        if (not np.isfinite([self._mean, self._scale]).all() or
                self._scale <= 64 * np.finfo(float).eps * np.max(np.abs(self.y))):
            raise ValueError("Constant or numerically unresolved training responses")
        matrix = _kernel(self._train, self._train) + _NUGGET * np.eye(len(raw))
        self._chol = cholesky(matrix, lower=True)
        self._alpha = cho_solve((self._chol, True), (self.y - self._mean) / self._scale)

    def describe(self):
        return {
            "kernel": "Matern-5/2", "length_scale_unit_cube": _LENGTH, "nugget_variance": _NUGGET,
            "training_mean": float(self._mean), "training_std": float(self._scale),
            "n_train": len(self.y), "bounds": self.bounds.tolist(),
            "training_box": np.column_stack((self._low, self._high)).tolist(),
            "response_range": [float(self.y.min()), float(self.y.max())],
            "domain_policy": "Reject outside design bounds. Flag outside the training box. No convex-hull guarantee.",
            "interval": "Pointwise 95% latent GP interval conditional on fixed kernel and fitted response scaling.",
            "limits": {"training": MAX_TRAIN, "points": MAX_POINTS, "dimensions": MAX_DIM, "budget": MAX_BUDGET},
        }

    def predict(self, points):
        raw, scaled = _points(points, self.bounds, "prediction points")
        cross = _kernel(self._train, scaled)
        v = solve_triangular(self._chol, cross, lower=True)
        variance = 1 - np.einsum("ij,ij->j", v, v)
        if np.any(variance < -1e-9):
            raise ValueError("Unresolved GP variance")
        mean = self._mean + self._scale * (cross.T @ self._alpha)
        std = self._scale * np.sqrt(np.maximum(variance, 0))
        lower, upper = mean - _Z95 * std, mean + _Z95 * std
        if not np.isfinite([lower, upper, mean, std]).all():
            raise ValueError("Nonfinite prediction or interval")
        return {"mean": mean.tolist(), "std": std.tolist(), "lower95": lower.tolist(),
                "upper95": upper.tolist(), "outside_training_box": (
                    (raw < self._low) | (raw > self._high)).any(axis=1).tolist()}


def fit_gp(x, y, bounds):
    """Fit one scalar response. Caller supplies approved, feasible observations."""
    return _GP(x, y, bounds)


def holdout_metrics(x_train, y_train, x_test, y_test, bounds):
    """Use one explicit disjoint split. No random partition or holdout tuning."""
    gp = fit_gp(x_train, y_train, bounds)
    raw, test = _points(x_test, gp.bounds, "holdout")
    _distinct(test, "holdout")
    if np.min(cKDTree(gp._train).query(test, p=np.inf)[0]) <= _DUPLICATE:
        raise ValueError("Training and holdout overlap")
    obs = _array(y_test, 1, "holdout responses")
    if len(obs) != len(raw):
        raise ValueError("Unpaired holdout rows")
    pred = gp.predict(raw)
    errors = np.abs(obs - pred["mean"])
    peak = errors.max()
    rmse = peak * np.sqrt(np.mean((errors / peak)**2)) if peak else 0.
    if not np.isfinite([peak, rmse, errors.mean()]).all():
        raise ValueError("Nonfinite holdout errors")
    return {"n_train": len(gp.y), "n_test": len(test), "mae": float(errors.mean()),
            "rmse": float(rmse), "max_abs_error": float(peak),
            "coverage_95": float(np.mean((obs >= pred["lower95"]) & (obs <= pred["upper95"]))),
            "n_outside_training_box": sum(pred["outside_training_box"]),
            "model": gp.describe(), "predictions": pred}


def _pool(gp, candidates, feasible, budget):
    if isinstance(budget, bool) or not isinstance(budget, Integral) or not 1 <= budget <= MAX_BUDGET:
        raise ValueError(f"Require an integer recommendation budget from 1 to {MAX_BUDGET}")
    raw, scaled = _points(candidates, gp.bounds, "candidates")
    _distinct(scaled, "candidate pool")
    mask = np.asarray(feasible, dtype=object)
    if mask.shape != (len(raw),) or not all(isinstance(v, (bool, np.bool_)) for v in mask):
        raise ValueError("One explicit boolean hard-feasibility flag required per candidate")
    known = cKDTree(gp._train).query(scaled, p=np.inf)[0] <= _DUPLICATE
    eligible = np.flatnonzero(mask.astype(bool) & ~known)
    return raw[eligible], eligible, {
        "budget": int(budget), "pool_size": len(raw), "infeasible_count": int((~mask.astype(bool)).sum()),
        "observed_feasible_count": int((known & mask.astype(bool)).sum()), "eligible_count": len(eligible),
        "recommendations": [],
    }


def _sign(direction):
    if not isinstance(direction, str) or direction not in ("min", "max"):
        raise ValueError("Objective direction must be min or max")
    return 1 if direction == "min" else -1


def _best_index(scores):
    """Break numerical ties by original pool order, including symmetric designs."""
    return int(np.argmax(np.isclose(scores, np.max(scores), rtol=1e-12, atol=0)))
