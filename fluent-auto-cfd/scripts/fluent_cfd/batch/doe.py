"""Deterministic bounded DOE rows, independent of solver execution."""

from __future__ import annotations

from itertools import product
from math import prod

from .parameters import MAX_CASES, Parameter, _parameters, _rows


def _scaled(parameter: Parameter, fraction: float) -> float:
    if fraction == 0:
        return parameter.lower
    if fraction == 1:
        return parameter.upper
    return min(parameter.upper, parameter.lower + fraction * (parameter.upper - parameter.lower))


def regular_grid(parameters: list[Parameter | dict], levels: int | dict[str, int]) -> list[dict[str, float]]:
    """A Cartesian grid with inclusive bounds, 2+ levels per field and at most 4096 rows."""
    checked = _parameters(parameters)
    fields = [parameter.field for parameter in checked]
    if type(levels) is int:
        counts = [levels] * len(fields)
    elif type(levels) is dict and levels.keys() == set(fields):
        counts = [levels[field] for field in fields]
    else:
        raise ValueError("Expected a level count or one level count per declared field")
    if any(type(count) is not int or count < 2 for count in counts):
        raise ValueError("A regular grid requires at least two integer levels per field")
    if prod(counts) > MAX_CASES:
        raise ValueError(f"A regular grid cannot contain more than {MAX_CASES} rows")
    axes = [[_scaled(parameter, index / (count - 1)) for index in range(count)]
            for parameter, count in zip(checked, counts)]
    return _rows(checked, [dict(zip(fields, point)) for point in product(*axes)])


def design(parameters: list[Parameter | dict], method: str, n: int, seed: int) -> list[dict[str, float]]:
    """Generate 1–4096 LHS or scrambled Sobol rows using a reproducible 32-bit seed.

    The same ordered parameters, seed and SciPy version give the same rows.
    Sobol requires a power-of-two sample count. Apply ``expand_cases`` to check
    physical combinations against a particular base case.
    """
    checked = _parameters(parameters)
    if type(method) is not str or method not in ("lhs", "sobol"):
        raise ValueError("DOE method must be 'lhs' or 'sobol'")
    if type(n) is not int or not 1 <= n <= MAX_CASES:
        raise ValueError(f"DOE requires an integer sample count from 1 to {MAX_CASES}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("DOE requires a 32-bit unsigned integer seed")
    if method == "sobol" and n & (n - 1):
        raise ValueError("Sobol requires a power-of-two sample count")
    try:
        from scipy.stats import qmc
    except ImportError as exc:
        raise RuntimeError("LHS and Sobol designs require SciPy with scipy.stats.qmc") from exc

    if method == "lhs":
        points = qmc.LatinHypercube(d=len(checked), seed=seed).random(n)
    else:
        points = qmc.Sobol(d=len(checked), scramble=True, seed=seed).random_base2(n.bit_length() - 1)
    return _rows(checked, [
        {parameter.field: _scaled(parameter, float(fraction)) for parameter, fraction in zip(checked, point)}
        for point in points
    ])
