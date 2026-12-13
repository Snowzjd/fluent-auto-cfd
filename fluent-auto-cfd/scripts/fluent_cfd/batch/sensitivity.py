"""Morris one-at-a-time elementary effects on a documented level grid."""

from __future__ import annotations

import hashlib
import json
import math
import random
from statistics import fmean, stdev

from .doe import _scaled
from .parameters import MAX_CASES, Parameter, _parameters, _rows


_METHOD = "morris_oat"
_MAX_LEVELS = 64
_PACKING_ATTEMPTS = 128


def _canonical(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _trajectory(dimension: int, levels: int, rng: random.Random) -> list[tuple[int, ...]]:
    jump = levels // 2
    signs = [rng.choice((-1, 1)) for _ in range(dimension)]
    point = [rng.randrange(levels - jump) + (jump if sign < 0 else 0) for sign in signs]
    path = [tuple(point)]
    order = list(range(dimension))
    rng.shuffle(order)
    for axis in order:
        point[axis] += signs[axis] * jump
        path.append(tuple(point))
    return path


def morris_design(parameters: list[Parameter], *, trajectories: int, levels: int, seed: int) -> dict:
    """Generate disjoint Morris trajectories and their physical SI input rows.

    Use an even level count p and a signed normalized step of p/(2(p-1)).
    Each trajectory changes each field once in a random order. A shared point
    would duplicate a batch case, so the completed design uses distinct points.
    """
    checked = _parameters(parameters)
    dimension = len(checked)
    if type(trajectories) is not int or trajectories < 2 or trajectories * (dimension + 1) > MAX_CASES:
        raise ValueError(f"Morris requires at least two trajectories and at most {MAX_CASES} total points")
    if type(levels) is not int or not 4 <= levels <= _MAX_LEVELS or levels % 2:
        raise ValueError(f"Morris requires an even number of levels from 4 to {_MAX_LEVELS}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Morris requires a 32-bit unsigned integer seed")
    if trajectories * (dimension + 1) > levels**dimension:
        raise ValueError("The Morris level grid has too few distinct points")

    rng = random.Random(seed)
    known, points = set(), []
    for trajectory in range(trajectories):
        for _ in range(_PACKING_ATTEMPTS):
            path = _trajectory(dimension, levels, rng)
            if known.isdisjoint(path):
                known.update(path)
                break
        else:
            raise ValueError("Could not place disjoint Morris trajectories; increase levels or reduce trajectories")
        for index, grid in enumerate(path):
            points.append({"trajectory": trajectory, "point": index,
                           "grid": {p.field: tick for p, tick in zip(checked, grid)},
                           "parameters": {p.field: _scaled(p, tick / (levels - 1)) for p, tick in zip(checked, grid)}})
    for point, row in zip(points, _rows(checked, [point["parameters"] for point in points])):
        point["parameters"] = row
    design = {"method": _METHOD, "version": 1, "levels": levels, "trajectories": trajectories, "seed": seed,
              "delta_normalized": (levels // 2) / (levels - 1), "points": points,
              "parameters": [parameter.model_dump(mode="json") for parameter in checked]}
    design["design_sha256"] = hashlib.sha256(_canonical(design)).hexdigest()
    return design


def _checked_design(design: dict) -> tuple[dict, list[Parameter]]:
    if not isinstance(design, dict) or design.get("method") != _METHOD:
        raise ValueError("Elementary effects require a Morris OAT design from morris_design")
    parameters = _parameters(design.get("parameters"))
    expected = morris_design(parameters, trajectories=design.get("trajectories"), levels=design.get("levels"),
                             seed=design.get("seed"))
    if _canonical(design) != _canonical(expected):
        raise ValueError("Morris design metadata or points differ from the seeded OAT trajectories")
    return expected, parameters


def _responses(observations: list[dict], points: list[dict], parameters: list[Parameter]) -> dict:
    if not isinstance(observations, list) or len(observations) != len(points):
        raise ValueError("Morris requires one observed response for every design point")
    expected = {(point["trajectory"], point["point"]): point["parameters"] for point in points}
    result = {}
    for row in observations:
        if not isinstance(row, dict) or row.keys() != {"trajectory", "point", "parameters", "value"}:
            raise ValueError("Each Morris observation needs trajectory, point, parameters and value")
        key = (row["trajectory"], row["point"])
        if any(type(index) is not int for index in key) or key not in expected or key in result:
            raise ValueError("Unknown, missing or repeated Morris observation point")
        values, = _rows(parameters, [row["parameters"]])
        if values != expected[key]:
            raise ValueError(f"Morris observation {key} uses parameters different from the design")
        value = row["value"]
        if type(value) not in (float, int):
            raise ValueError(f"Morris observation {key} needs a finite numeric response")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"Morris observation {key} needs a finite numeric response") from exc
        if not math.isfinite(value):
            raise ValueError(f"Morris observation {key} needs a finite numeric response")
        result[key] = value
    return result


def _statistics(values: list[float]) -> dict:
    try:
        result = {"mu": fmean(values), "mu_star": fmean(map(abs, values)), "sigma": stdev(values)}
    except OverflowError as exc:
        raise ValueError("Morris statistics exceed the finite numeric range") from exc
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Morris statistics exceed the finite numeric range")
    return result


def morris_analysis(design: dict, observations: list[dict], *, output_unit: str) -> dict:
    """Estimate signed and absolute mean effects and their sample deviation.

    Responses are matched by trajectory/point indices and exact input rows.
    Statistics are reported per unit of normalized input and per SI input unit.
    """
    if type(output_unit) is not str or not output_unit.strip() or len(output_unit) > 64:
        raise ValueError("Declare a response unit, using '1' for dimensionless responses")
    expected, parameters = _checked_design(design)
    points = expected["points"]
    responses = _responses(observations, points, parameters)
    effects = {parameter.field: [] for parameter in parameters}
    for previous, current in zip(points, points[1:]):
        trajectory = current["trajectory"]
        if previous["trajectory"] != trajectory:
            continue
        field, = [name for name, tick in current["grid"].items() if tick != previous["grid"][name]]
        delta_u = (current["grid"][field] - previous["grid"][field]) / (expected["levels"] - 1)
        delta_x = current["parameters"][field] - previous["parameters"][field]
        delta_y = responses[trajectory, current["point"]] - responses[trajectory, previous["point"]]
        normalized, physical = delta_y / delta_u, delta_y / delta_x
        if not math.isfinite(normalized) or not math.isfinite(physical):
            raise ValueError("Morris effect exceeds the finite numeric range")
        effects[field].append({"trajectory": trajectory, "from_point": previous["point"], "to_point": current["point"],
                               "normalized": normalized, "per_si_unit": physical})

    return {"method": _METHOD, "design_sha256": expected["design_sha256"], "output_unit": output_unit,
            "trajectories": expected["trajectories"], "delta_normalized": expected["delta_normalized"],
            "definitions": {"mu": "arithmetic mean of signed elementary effects",
                            "mu_star": "arithmetic mean of absolute elementary effects",
                            "sigma": "sample standard deviation of signed elementary effects",
                            "normalized": "response difference / signed normalized input step",
                            "per_si_unit": "response difference / signed physical SI input step"},
            "parameters": {p.field: {"input_unit": p.unit,
                                     "normalized": _statistics([row["normalized"] for row in effects[p.field]]),
                                     "per_si_unit": _statistics([row["per_si_unit"] for row in effects[p.field]]),
                                     "elementary_effects": effects[p.field]} for p in parameters}}
