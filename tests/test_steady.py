"""The last measured window must be stable as well as numerically small."""
from copy import deepcopy

import pytest

from fluent_cfd.monitoring.steady import evaluate
from fluent_cfd.monitoring.reopen import compare
from test_conservation import base


@pytest.fixture
def series(base):
    sample, case, args = base
    r = [{"iteration": i, **dict.fromkeys(case.criteria.residuals.model_dump(), 1e-10)}
         for i in range(1, 1001)]
    m = [dict(sample, iteration=i) for i in range(10,1001,10)]
    args["geometry"] = {"inlet_area_m2": {s:getattr(case,s).inlet_area_m2 for s in ("hot","cold")},
                        "volumes_m3": args.pop("volumes_m3")}
    return r,m,case,args


def test_steady_detail(series):
    r,m,c,p = series
    report = evaluate(r,m,c,**p)
    assert report["passed"] and report["window_iterations"] == [950,960,970,980,990,1000]
    assert report["status"] == "steady_converged"
    assert report["balance"]["precision_status"]["global"] == "pass"


@pytest.mark.parametrize("key,delta,check", [
    ("hot_t_wall", .011, "stable_hot_t_wall_k"), ("cold_t_out", .1, "stable_cold_t_out_k"),
    ("cold_p_in", .5, "stable_cold_dp_pa"), ("cold_m_in", .001, "cold_mass"),
    ("hot_q_wall", 1, "stable_hot_duty_w"), ("solid_t_bulk", .5, "stable_solid_t_bulk_k"),
    ("hot_t_in", .001, "hot_inlet_temperature"), ("cold_e_out", 2, "cold_energy"),
])
def test_drift_despite_small_residuals(series, key, delta, check):
    r,m,c,p = series
    m[-6][key] += delta
    report = evaluate(r,m,c,**p)
    assert not report["passed"] and not report["checks"][check]


def test_residual_peak_and_window_edge(series):
    r,m,c,p = series
    r[-11]["energy"] = .2
    m[-7]["hot_t_wall"] += .1
    assert evaluate(r,m,c,**p)["passed"]
    r[-10]["energy"] = .2
    assert not evaluate(r,m,c,**p)["checks"]["residual_energy"]
    r[0]["x_velocity"] = float("nan")
    with pytest.raises(ValueError):
        evaluate(r,m,c,**p)


def test_gap(series):
    r,m,c,p = series
    with pytest.raises(ValueError):
        evaluate(r[:-1],m,c,**p)
    with pytest.raises(ValueError):
        evaluate(r,m[1:],c,**p)


def test_compare_uses_distinct_engineering_metrics(series):
    _,m,c,p = series
    assert compare(m[-1],deepcopy(m[-1]),c,**p)["passed"]
    for key, amount in [("hot_p_out", .01), ("cold_t_bulk", .02), ("hot_q_shadow", .1), ("hot_m_out", .0001)]:
        after = {**m[-1],key:m[-1][key]+amount}
        assert not compare(m[-1],after,c,**p)["passed"]

@pytest.mark.parametrize("position", [0, -1])
@pytest.mark.parametrize("side", ["hot", "cold"])
def test_absolute_pressure_is_checked_even_if_drop_looks_physical(series, position, side):
    residuals, samples, case, kw = series
    target = samples[position]
    target[side + "_p_in"] = -case.physics.operating_pressure_pa
    target[side + "_p_out"] = target[side + "_p_in"] - 1.5
    with pytest.raises(ValueError, match="absolute pressure"):
        evaluate(residuals, samples, case, **kw)
    with pytest.raises(ValueError, match="absolute pressure"):
        compare(target, target, case, **kw)


def test_two_opposing_wall_biases_must_not_accumulate_beyond_limit(series):
    residuals, samples, case, kw = series
    for sample in samples:
        sample.update(hot_q_wall=-8.919, cold_q_wall=8.8)
    g3 = evaluate(residuals, samples, case, **kw)
    assert not g3["passed"]
    assert {key for key, ok in g3["checks"].items() if not ok} == {"steady_wall_balance"}
    result = compare(samples[-1], samples[-1], case, **kw)
    assert not result["passed"] and not result["checks"]["conservation"]
