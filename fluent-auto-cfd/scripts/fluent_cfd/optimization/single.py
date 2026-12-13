"""One objective, finite-pool marginal expected improvement, zero exploration offset."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .surrogate import _array, _best_index, _pool, _sign, fit_gp


def expected_improvement(mean, std, best, direction="min"):
    """E[max(best - Y, 0)] on a loss scale. Deterministic at zero variance."""
    mu = _array(mean, 1, "mean")
    sigma = _array(std, 1, "std")
    incumbent = _array([best], 1, "best")[0]
    if mu.shape != sigma.shape or np.any(sigma < 0):
        raise ValueError("Expected one nonnegative standard deviation per mean")
    with np.errstate(over="ignore", invalid="ignore"):
        delta = _sign(direction) * (incumbent - mu)
        z = np.divide(delta, sigma, out=np.zeros_like(mu), where=sigma > 0)
        ei = delta * ndtr(z) + sigma / np.sqrt(2 * np.pi) * np.exp(-.5 * z**2)
        ei = np.maximum(0, np.where(sigma > 0, ei, delta))
    if not np.isfinite(ei).all():
        raise ValueError("Nonfinite expected improvement")
    return ei.tolist()


def recommend_single(x, y, candidates, bounds, *, feasible, direction="min", budget=1):
    """Rank feasible novel points by marginal EI. No joint or fantasy update."""
    gp = fit_gp(x, y, bounds)
    pool, indices, result = _pool(gp, candidates, feasible, budget)
    best = float(gp.y.min() if _sign(direction) == 1 else gp.y.max())
    result.update(method="marginal-EI", direction=direction, best=best, model=gp.describe(),
                  stop_reason="no_eligible_candidates")
    if not len(pool):
        return result
    pred = gp.predict(pool)
    scores = np.asarray(expected_improvement(pred["mean"], pred["std"], best, direction))
    result["stop_reason"] = "pool_exhausted"
    for _ in range(min(len(pool), budget)):
        i = _best_index(scores)
        if scores[i] <= 0:
            result["stop_reason"] = "no_positive_improvement"
            break
        result["recommendations"].append({
            "index": int(indices[i]), "x": pool[i].tolist(), "score": float(scores[i]),
            **{key: values[i] for key, values in pred.items()},
        })
        scores[i] = 0
        if len(result["recommendations"]) == budget:
            result["stop_reason"] = "budget_filled"
            break
    return result
