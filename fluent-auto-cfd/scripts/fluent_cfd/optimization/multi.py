"""Two independent GPs, deterministic greedy HVI at their predicted means.

No integration over predictive uncertainty or joint batch acquisition. The
reference is on the original objective scales. Internally both axes are losses.
"""
from __future__ import annotations

import numpy as np

from .surrogate import MAX_POINTS, _array, _best_index, _pool, _sign, fit_gp


def _signs(directions):
    if not isinstance(directions, (list, tuple)) or len(directions) != 2:
        raise ValueError("Exactly two objective directions are required")
    return np.array([_sign(d) for d in directions])


def _pairs(data):
    points = _array(data, 2, "objective pairs")
    if points.shape[1] != 2 or len(points) > MAX_POINTS:
        raise ValueError(f"Require two objectives and at most {MAX_POINTS} rows")
    return points


def _reference(reference, signs):
    ref = _array(reference, 1, "reference")
    if ref.size != 2:
        raise ValueError("Reference requires two coordinates")
    return ref * signs


def _front(loss):
    order = np.lexsort((np.arange(len(loss)), loss[:, 1], loss[:, 0]))
    heights = loss[order, 1]
    return order[heights < np.minimum.accumulate(np.r_[np.inf, heights[:-1]])]


def pareto_indices(y, directions=("min", "min")):
    """Order by increasing first loss, retaining the earliest duplicate pair."""
    return _front(_pairs(y) * _signs(directions)).tolist()


def _volume(front, ref):
    valid = front[(front < ref).all(axis=1)]
    if not len(valid):
        return 0.
    widths = np.diff(np.r_[valid[:, 0], ref[0]])
    area = widths @ (ref[1] - valid[:, 1])
    if not np.isfinite(area):
        raise ValueError("Nonfinite hypervolume")
    return float(area)


def hypervolume_2d(y, reference, directions=("min", "min")):
    """Union area of rectangles to the reference. Empty rectangles add zero."""
    signs = _signs(directions)
    points = _pairs(y) * signs
    return _volume(points[_front(points)], _reference(reference, signs))


def _gains(front, points, ref):
    # Integrate uncovered area directly in disjoint x strips. Avoid subtracting
    # two nearly equal hypervolumes for a small improvement on a large front.
    active = front[(front < ref).all(axis=1)]
    left, right = np.r_[-np.inf, active[:, 0]], np.r_[active[:, 0], ref[0]]
    height = np.r_[ref[1], active[:, 1]]
    result = np.empty(len(points))
    for start in range(0, len(points), 128):
        block = points[start:start + 128]
        width = np.maximum(0, right - np.maximum(left, block[:, :1]))
        result[start:start + len(block)] = (width * np.maximum(0, height - block[:, 1:])).sum(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite hypervolume improvement")
    return result


def hypervolume_improvement_2d(y, points, reference, directions=("min", "min")):
    """Individual HVI values, each relative to the same observed front."""
    signs = _signs(directions)
    loss = _pairs(y) * signs
    return _gains(loss[_front(loss)], _pairs(points) * signs, _reference(reference, signs)).tolist()


def recommend_multi(x, y, candidates, bounds, *, feasible, reference, directions=("min", "min"), budget=1):
    """Greedy mean-HVI shortlist. Stop if the best available gain is zero."""
    signs = _signs(directions)
    objectives = _pairs(y)
    loss, ref = objectives * signs, _reference(reference, signs)
    indices = _front(loss)
    front = loss[indices]
    if np.any(front >= ref):
        raise ValueError("Reference must be strictly worse than every observed Pareto point on both axes")
    models = [fit_gp(x, column, bounds) for column in objectives.T]
    pool, original, result = _pool(models[0], candidates, feasible, budget)
    result.update(method="greedy-posterior-mean-HVI-2D", directions=list(directions),
                  reference=(ref * signs).tolist(), pareto_indices=indices.tolist(),
                  hypervolume=_volume(front, ref), models=[gp.describe() for gp in models],
                  stop_reason="no_eligible_candidates")
    result["predicted_hypervolume"] = result["hypervolume"]
    if not len(pool):
        return result
    pred = [gp.predict(pool) for gp in models]
    losses = np.column_stack([p["mean"] for p in pred]) * signs
    taken = np.zeros(len(pool), dtype=bool)
    result["stop_reason"] = "pool_exhausted"
    for _ in range(min(budget, len(pool))):
        gains = _gains(front, losses, ref)
        gains[taken] = 0
        i = _best_index(gains)
        if gains[i] <= 0:
            result["stop_reason"] = "no_positive_improvement"
            break
        taken[i] = True
        result["recommendations"].append({
            "index": int(original[i]), "x": pool[i].tolist(), "score": float(gains[i]),
            "outside_training_box": pred[0]["outside_training_box"][i],
            **{key: [p[key][i] for p in pred] for key in ("mean", "std", "lower95", "upper95")},
        })
        front = np.vstack((front, losses[i]))
        front = front[_front(front)]
    if len(result["recommendations"]) == budget:
        result["stop_reason"] = "budget_filled"
    result["predicted_hypervolume"] = _volume(front, ref)
    return result
