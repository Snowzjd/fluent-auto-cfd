import math

import pytest

from fluent_cfd.batch.doe import design, regular_grid
from fluent_cfd.batch.parameters import MAX_CASES, Parameter, expand_cases
from fluent_cfd.config.migrations import upgrade_v1


VEL = "hot.inlet_velocity_m_s"
TEMP = "cold.inlet_temperature_k"


@pytest.fixture
def definitions():
    return [Parameter(field=VEL, unit="m/s", lower=0.04, upper=0.06),
            Parameter(field=TEMP, unit="K", lower=290, upper=299)]


def test_regular_grid_bounds_cardinality_order_and_expansion(definitions):
    rows = regular_grid(definitions, {TEMP: 4, VEL: 3})
    assert len(rows) == 12
    assert list(rows[0]) == [VEL, TEMP]
    assert rows[0] == {VEL: 0.04, TEMP: 290}
    assert rows[-1] == {VEL: 0.06, TEMP: 299}
    assert sorted({row[TEMP] for row in rows}) == [290, 293, 296, 299]
    cases = expand_cases(upgrade_v1(), definitions, rows)
    assert len({case.sha256 for case in cases}) == 12
    assert len(regular_grid(definitions, 2)) == 4


@pytest.mark.parametrize("levels", [True, 1, 2.5, {VEL: 3}, {VEL: 2, TEMP: True}, MAX_CASES])
def test_grid_invalid_counts_and_excessive_cartesian_product(definitions, levels):
    with pytest.raises(ValueError):
        regular_grid(definitions, levels)


@pytest.mark.parametrize("method", ["lhs", "sobol"])
def test_reproducible_qmc_samples_stay_inside_bounds_and_are_unique(definitions, method):
    pytest.importorskip("scipy.stats.qmc")
    n = 16
    rows = design(definitions, method, n, seed=42)
    assert rows == design(definitions, method, n, seed=42)
    assert rows != design(definitions, method, n, seed=43)
    assert len(rows) == len({tuple(row.values()) for row in rows}) == n
    for parameter in definitions:
        numbers = [row[parameter.field] for row in rows]
        assert all(parameter.lower <= number <= parameter.upper for number in numbers)
        if method == "lhs":
            bins = {int((number - parameter.lower) / (parameter.upper - parameter.lower) * n) for number in numbers}
            assert bins == set(range(n))
    assert len(design(definitions, method, 1, seed=0)) == 1


@pytest.mark.parametrize(("method", "n", "seed"), [
    ("random", 2, 0), ("sobol", 3, 0), ("sobol", 0, 0), ("lhs", MAX_CASES + 1, 0),
    ("lhs", 2.0, 0), ("lhs", True, 0), ("lhs", 2, -1), ("sobol", 2, True),
    ("lhs", 2, 2**32), ("sobol", 2, None),
])
def test_doe_rejects_invalid_design_requests(definitions, method, n, seed):
    with pytest.raises(ValueError):
        design(definitions, method, n, seed)


def test_float_rounding_cannot_silently_duplicate_design_rows():
    narrow = Parameter(field=VEL, unit="m/s", lower=0.05, upper=math.nextafter(0.05, math.inf))
    with pytest.raises(ValueError, match="duplicates"):
        regular_grid([narrow], 3)
    pytest.importorskip("scipy.stats.qmc")
    with pytest.raises(ValueError, match="duplicates"):
        design([narrow], "sobol", 4, seed=3)


def test_doe_leaves_coupled_constraints_to_expansion_against_base():
    cold_temperature = Parameter(field=TEMP, unit="K", lower=315, upper=320)
    rows = regular_grid([cold_temperature], 2)
    with pytest.raises(ValueError, match="hot inlet must be strictly warmer"):
        expand_cases(upgrade_v1(), [cold_temperature], rows)
