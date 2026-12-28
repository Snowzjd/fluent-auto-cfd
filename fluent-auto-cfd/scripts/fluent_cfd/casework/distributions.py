"""Numerical distributions for positive geometric measures, independent of plotting."""

from __future__ import annotations

import math

import numpy as np


def distribution(values, measure):
    """Empirical quantiles of native entities weighted by positive measure, no interpolation."""
    order = np.argsort(values, kind="stable")
    x = values[order]
    head = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
    levels = x[head]
    sorted_measure = np.asarray(measure[order], dtype=np.float64)
    total = math.fsum(sorted_measure)
    cdf = np.cumsum(np.add.reduceat(sorted_measure, head)) / total
    np.minimum(cdf, 1.0, out=cdf)
    cdf[-1] = 1.0
    # Cumulative addition can skip an exact boundary after thousands of
    # equal-area faces. Recheck only ambiguous prefixes by compensated sums.
    margin = (len(values) + 4) * math.ulp(1.0)
    ends = np.r_[head[1:], len(values)]
    q = {}
    for p in (5, 50, 95):
        fraction = p / 100
        lo, hi = np.searchsorted(cdf, [fraction - margin, fraction + margin])
        hi = min(hi, len(levels) - 1)
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = math.fsum(sorted_measure[: ends[mid]]) / total
            if prefix >= fraction - 2 * math.ulp(fraction):
                hi = mid
            else:
                lo = mid + 1
        q[f"p{p:02d}"] = float(levels[lo])
    return q, levels, cdf
