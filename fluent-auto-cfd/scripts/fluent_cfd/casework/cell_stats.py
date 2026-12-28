"""Measure-weighted cell statistics and profiles grouped by centroid position."""

from __future__ import annotations

import math

import numpy as np

from .distributions import distribution

TAILS = ("below", "inside", "above")


def _range(values):
    lo, hi = int(values.argmin()), int(values.argmax())
    a, b = float(values[lo]), float(values[hi])
    # Preserve small variations on a large baseline without overflowing on
    # ranges spanning both signs.
    offset = a if a >= 0 else b if b <= 0 else 0.0
    scale = max(abs(a - offset), abs(b - offset)) or 1.0
    return lo, hi, offset, scale, (values - offset) / scale


def _point(centers, idx):
    return [float(x) for x in centers[idx]]


def _tails(values, measure, bounds, total):
    low, high = bounds
    below = values < low
    above = values > high
    result = {}
    for label, mask in zip(TAILS, (below, ~(below | above), above), strict=True):
        amount = math.fsum(measure[mask])
        result[label] = {"cells": int(mask.sum()), "measure": amount, "fraction": amount / total}
    return result


def moments(values, measure):
    """All samples in this function must already have valid coverage."""
    total = math.fsum(measure)
    weights = measure / total
    lo, hi, offset, scale, z = _range(values)
    mean = math.fsum(z * weights)
    center = min(float(values[hi]), max(float(values[lo]), offset + scale * mean))
    std = scale * min(1.0, math.sqrt(math.fsum((z - mean) ** 2 * weights)))
    top = max(abs(float(values[lo])), abs(float(values[hi]))) or 1.0
    scaled = values / top
    return {
        "weighted_mean": center,
        "weighted_std": std,
        "weighted_mean_abs": top * min(1.0, math.fsum(np.abs(scaled) * weights)),
        "weighted_rms": top * min(1.0, math.sqrt(math.fsum(scaled**2 * weights))),
    }


def summarize(values, measure, centers, first, bounds=None):
    if (
        values.ndim != 1
        or not values.size
        or values.shape != measure.shape
        or len(values) != len(centers)
        or not np.isfinite(values).all()
        or not np.isfinite(measure).all()
        or np.any(measure <= 0)
    ):
        raise ValueError("Expected finite cell fields and strictly positive measures")
    lo, hi = int(np.argmin(values)), int(np.argmax(values))
    total = math.fsum(measure)
    stats = moments(values, measure)
    quantiles, x, cdf = distribution(values, measure)
    extreme = lo if abs(values[lo]) >= abs(values[hi]) else hi
    result = {
        "count": len(values),
        "measure": total,
        "min": float(values[lo]),
        "min_cell_id": first + lo,
        "min_point_m": _point(centers, lo),
        "max": float(values[hi]),
        "max_cell_id": first + hi,
        "max_point_m": _point(centers, hi),
        "max_abs": abs(float(values[extreme])),
        "max_abs_cell_id": first + extreme,
        **stats,
        **quantiles,
    }
    if bounds is not None:
        result["band"] = _tails(values, measure, bounds, total)
    return result, x, cdf


def bins(coordinates, measure, extent, count):
    """Full mesh bounds are shared by all zones, including unoccupied bins."""
    low, high = map(float, extent)
    if not 1 <= count <= 4096 or not low < high or not math.isfinite(high - low):
        raise ValueError("Invalid spatial extent or profile bin count")
    edges = np.linspace(low, high, count + 1)
    if not np.all(edges[1:] > edges[:-1]):
        raise ValueError("Bin width is too small for the coordinate resolution")
    if not np.isfinite(coordinates).all() or np.any(coordinates < low) or np.any(coordinates > high):
        raise ValueError("Cell centroid outside the coordinate range of this mesh")
    ids = np.searchsorted(edges[1:-1], coordinates, side="right")
    n = np.bincount(ids, minlength=count)
    amount = np.bincount(ids, weights=measure, minlength=count)
    return {
        "ids": ids,
        "edges": edges,
        "count": n,
        "measure": amount,
        "mid": edges[:-1] + np.diff(edges) * 0.5,
    }


def profile(values, measure, group):
    idx = group["ids"]
    amount = group["measure"]
    valid = group["count"] > 0
    length = len(valid)
    lo = np.full(length, np.inf)
    hi = np.full(length, -np.inf)
    np.minimum.at(lo, idx, values)
    np.maximum.at(hi, idx, values)
    # Translate by a local baseline in each bin. A coarse global scaling
    # can erase a small fluctuation in a nearly uniform subset.
    base = np.where(lo >= 0, lo, np.where(hi <= 0, hi, 0.0))
    base[~valid] = 0.0
    scale = np.maximum(np.abs(np.where(valid, lo, 0) - base), np.abs(np.where(valid, hi, 0) - base))
    scale[scale == 0] = 1.0
    normalized = (values - base[idx]) / scale[idx]
    weighted = np.bincount(idx, weights=normalized * (measure / amount[idx]), minlength=length)
    result = base + scale * np.clip(weighted, -1, 1)
    result = np.clip(result, lo, hi)
    for arr in (lo, hi, result):
        arr[~valid] = np.nan
    if not np.isfinite(result[valid]).all():
        raise ValueError("Invalid weighted profile")
    return {"min": lo, "weighted_mean": result, "max": hi}


def rows(group, stats):
    for i, n in enumerate(group["count"]):
        yield [
            i + 1,
            *group["edges"][i : i + 2],
            group["mid"][i],
            int(n),
            float(group["measure"][i]),
            *(v[i] if n else None for v in stats.values()),
        ]
