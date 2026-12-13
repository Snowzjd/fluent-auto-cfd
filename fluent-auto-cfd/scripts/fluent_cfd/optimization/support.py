"""Bounded joint-support diagnostics for small continuous SI designs."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .surrogate import MAX_DIM, MAX_TRAIN, _array


_TOL = 1e-9


def _exact_combination(vertices, point):
    """Certify a small LP support with exact arithmetic on the supplied floats."""
    size = len(vertices)
    if not 1 <= size <= len(point) + 1:
        return False
    matrix = [[Fraction(1)] * (size + 1)]
    matrix.extend([Fraction(float(value)) for value in (*row, target)]
                  for row, target in zip(vertices.T, point, strict=True))
    for col in range(size):
        pivot = next((index for index in range(col, len(matrix)) if matrix[index][col]), None)
        if pivot is None:
            return False
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        pivot_row = [value / matrix[col][col] for value in matrix[col]]
        matrix[col] = pivot_row
        for index, row in enumerate(matrix):
            if index != col and row[col]:
                factor = row[col]
                matrix[index] = [value - factor * item for value, item in zip(row, pivot_row, strict=True)]
    return all(row[-1] >= 0 for row in matrix[:size]) and not any(row[-1] for row in matrix[size:])


def _membership(train, point, offsets):
    # Minimize the normalized infinity-distance to a convex combination.
    count, dim = offsets.shape
    directions = np.vstack((offsets.T, -offsets.T))
    inequalities = np.column_stack((directions, -np.ones(2 * dim)))
    total_weight = np.r_[np.ones(count), 0.0][None, :]
    objective = np.r_[np.zeros(count), 1.0]
    try:
        result = linprog(objective, A_ub=inequalities, b_ub=np.zeros(2 * dim),
                         A_eq=total_weight, b_eq=[1.0], bounds=(0.0, None), method="highs",
                         options={"primal_feasibility_tolerance": _TOL, "dual_feasibility_tolerance": _TOL})
    except (RuntimeError, ValueError):
        return "indeterminate"
    if not result.success:
        return "indeterminate"

    values = np.asarray(result.x)
    if values.shape != (count + 1,) or not np.isfinite(values).all() or np.any(values < 0):
        return "indeterminate"
    weights = values[:-1]
    if (abs(weights.sum() - 1.0) > _TOL):
        return "indeterminate"
    if np.max(np.abs(weights @ offsets)) <= _TOL:
        basis = train[weights > 0]
        if _exact_combination(basis, point):
            return "inside"
        # A 2D LP can return a diagonal segment a few ulps from a point which
        # is strictly inside a rectangle. Test exact triangles on both sides.
        # A close LP result alone is never grounds for an inside label.
        if train.shape[1] == 2 and len(basis) == 2:
            for vertex in train[weights == 0]:
                if _exact_combination(np.vstack((basis,vertex)), point):
                    return "inside"

    # The LP dual proposes a separating direction. Verify its margin against
    # every training point rather than trusting a solver status or objective.
    marginal = np.asarray(getattr(getattr(result, "ineqlin", None), "marginals", None))
    if marginal.shape != (2 * dim,) or not np.isfinite(marginal).all():
        return "indeterminate"
    direction = marginal[dim:] - marginal[:dim]
    norm = np.sum(np.abs(direction))
    if np.isfinite(norm) and norm > 0 and np.min(offsets @ (direction / norm)) > _TOL:
        return "outside"
    return "indeterminate"


def joint_support(x, query, bounds):
    """Report each query's nearest training point, training box and convex hull.

    Distances use declared SI widths. Training points must obey the declared
    intervals. Query points beyond the training extrema have obvious outside
    certificates. The exact inside check uses the represented input floats.
    A numerical solution without either certificate is indeterminate.
    """
    limits = _array(bounds, 2, "bounds")
    with np.errstate(over="ignore"):
        widths = np.diff(limits, axis=1).ravel()
    if (limits.shape[1] != 2 or len(limits) > MAX_DIM
            or not np.isfinite(widths).all() or np.any(widths <= 0)):
        raise ValueError(f"Require 1–{MAX_DIM} finite, increasing design bounds")
    train = _array(x, 2, "training designs")
    candidates = _array(query, 2, "query points")
    for points, label in ((train, "training designs"), (candidates, "query points")):
        if len(points) > MAX_TRAIN or points.shape[1] != len(limits):
            raise ValueError(f"{label} requires at most {MAX_TRAIN} rows and one column per bound")
    if np.any(train < limits[:, 0]) or np.any(train > limits[:, 1]):
        raise ValueError("Training designs outside declared bounds")

    low, high = train.min(axis=0), train.max(axis=0)
    active_dims = low < high
    active_train = train[:, active_dims]
    widths_active = high[active_dims] - low[active_dims]
    results = []
    for point in candidates:
        with np.errstate(over="ignore", invalid="ignore"):
            offsets = (train - point) / widths
            if not np.isfinite(offsets).all():
                difference = train / widths - point / widths
                offsets = np.where(np.isinf(train - point), difference, offsets)
            distances = np.hypot.reduce(offsets, axis=1)
        if not np.isfinite(distances).all():
            raise ValueError("Query produces a distance outside the finite numeric range")
        nearest = int(np.argmin(distances))
        outside = bool(np.any((point < low) | (point > high)))
        if outside:
            hull = "outside"
        elif len(widths_active) <= 1 or np.any(np.all(train == point, axis=1)):
            hull = "inside"
        else:
            # The hull is invariant under scaling. Use the observed widths for
            # the LP so a wide declared interval cannot hide a thin design.
            active_offsets = (active_train - point[active_dims]) / widths_active
            hull = _membership(train, point, active_offsets)
        results.append({"nearest_index": nearest, "distance": float(distances[nearest]),
                        "outside_box": outside, "hull": hull})
    return results
