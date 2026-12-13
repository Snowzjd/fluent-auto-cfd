"""Guard against a terminal-only repeat and rounding-induced certification."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from fluent_cfd import verification
from fluent_cfd.diagnostics.assistant import advise
from fluent_cfd.monitoring.energy_diagnosis import _interval, energy_findings, energy_issues
from fluent_cfd.monitoring.transient import evaluate, window_stability
from fluent_cfd.monitoring.transient_repeat import compare_histories
from fluent_cfd.post.temporal import _paired
from fluent_cfd.post.transient_view import render_energy_rejection
from fluent_cfd.post.report import _table,_note,_percent
from test_transient import probe


def _verified(probe, label):
    result = evaluate(**probe)
    assert result["passed"]
    return SimpleNamespace(case=probe["case"], samples=deepcopy(probe["samples"]),
        zones=probe["zones"], setup={"geometry":probe["geometry"],"owners":probe["owners"]},
        folder=Path(label), identities=[(label,1),(label,2),(label,3)], manifest={"solver_sha256":"c"*64},
        g3=result,g4={"passed":True})


def test_full_transient_g5_has_two_individual_time_samples(probe):
    a,b=(_verified(probe,k) for k in ("a","b"))
    result=compare_histories(a,b)
    assert result["passed"] and result["steps_checked"]==2 and result["first_failure"] is None
    assert not result["terminal_only"] and not result["statistical_convergence_claimed"]
    assert result["errors"]["hot_dp_pa"]==0 and len(result["cumulative"])==4
    assert result["passed_scope"] == "native_reported_values"
    assert result["precision_status"] == "unresolved"
    assert not result["cumulative_precision_qualified"]
    assert result["cumulative_precision_status"]["global"] == "unresolved"
    tiny = result["cumulative"]["global"]["storage_j"]
    assert tiny["passed"] and tiny["absolute_difference_j"] == 0
    assert tiny["precision_j"] == 2*a.g3["cumulative"]["global"]["precision_j"]
    assert tiny["lower_difference_j"] == 0 < tiny["limit_j"] < tiny["upper_difference_j"]
    assert tiny["precision_status"] == "unresolved"
    assert result["cumulative"]["hot"]["net_in_j"]["precision_status"] == "pass"
    json.dumps(result,allow_nan=False)


def test_cumulative_qualification_is_separate_and_uses_both_runs(probe):
    a,b=(_verified(probe,k) for k in ("a","b"))
    # Construct a fully resolved comparison, then straddle and cross its limit.
    for run in (a,b):
        run.g3["cumulative"]["global"].update(net_in_j=1.,storage_j=1.)
    b.g3["cumulative"]["global"]["precision_j"] *= 2
    resolved=compare_histories(a,b)
    assert resolved["passed"] and resolved["cumulative_precision_qualified"]
    assert resolved["precision_status"] == "pass"
    assert set(resolved["cumulative_precision_status"].values()) == {"pass"}
    b.g3["cumulative"]["global"]["storage_j"]=1.00499
    marginal=compare_histories(a,b)
    row=marginal["cumulative"]["global"]["storage_j"]
    assert marginal["passed"] and not marginal["cumulative_precision_qualified"]
    assert row["precision_j"] == 3*a.g3["cumulative"]["global"]["precision_j"]
    assert row["lower_difference_j"] < row["limit_j"] < row["upper_difference_j"]
    assert row["precision_status"] == "unresolved"
    b.g3["cumulative"]["global"]["storage_j"]=1.01
    failed=compare_histories(a,b)
    assert not failed["passed"] and failed["precision_status"]=="fail"
    assert failed["cumulative_precision_status"]["global"] == "fail"


@pytest.mark.parametrize("invalid", [None, -1., float("nan"), float("inf"), True, 0.])
def test_invalid_precision_cannot_certify_g5(probe,invalid):
    a,b=(_verified(probe,k) for k in ("a","b"))
    b.g3["cumulative"]["cold"]["precision_j"]=invalid
    with pytest.raises(ValueError,match="precision"):
        compare_histories(a,b)


def test_terminal_match_cannot_hide_an_earlier_pressure_change(probe,monkeypatch):
    a=_verified(probe,"first")
    probe["samples"][0]["hot_p_in"]*=1.25
    b=_verified(probe,"second")
    assert a.samples[-1]==b.samples[-1] and a.g3["passed"] and b.g3["passed"]
    monkeypatch.setattr(verification,"verified_run",lambda path: a if path=="a" else b)
    result=verification.compare("a","b")
    assert not result["passed"] and result["gate"]=="G5"
    assert result["first_failure"]["step"]==1 and result["peak_error_steps"]["hot_dp_pa"]==1
    assert result["errors"]["hot_dp_pa"]==pytest.approx(.25)
    assert "hot_dp_pa" in result["first_failure"]["failed_checks"]


@pytest.mark.parametrize("key",["net_in_j","reference_j","storage_j"])
def test_integrated_energy_has_independent_repeat_checks(probe,key):
    a,b=(_verified(probe,k) for k in ("a","b"))
    b.g3["cumulative"]["hot"][key]*=1.25
    result=compare_histories(a,b)
    assert not result["passed"] and result["failed_step_count"]==0
    assert not result["cumulative"]["hot"][key]["passed"]


@pytest.mark.parametrize("problem",["sample","clock","geometry","cumulative","rejected","unqualified"])
def test_invalid_history_cannot_be_repeated(probe,problem):
    a,b=(_verified(probe,k) for k in ("a","b"))
    b.setup=deepcopy(b.setup)
    if problem=="sample": b.samples.pop()
    if problem=="clock": b.samples[0]["step"]=2
    if problem=="geometry": b.setup["geometry"]["volumes_m3"]["hot"]*=2
    if problem=="cumulative": b.g3["cumulative"]["cold"]["precision_status"]="unresolved"
    if problem=="rejected": b.g3["passed"]=False
    if problem=="unqualified": b.g4["passed"]=False
    with pytest.raises(ValueError): compare_histories(a,b)


@pytest.mark.parametrize("low,high",[(313.15,313.16),(310.,310.01)])
def test_two_window_range_at_inclusive_decimal_threshold(low,high):
    data=window_stability([low]*3+[high]*3,window=3,relative_tolerance=0.,absolute_tolerance=.01)
    assert data["status"]=="stable"
    assert window_stability([low]*3+[high+.00001]*3,window=3,relative_tolerance=0.,
                            absolute_tolerance=.01)["status"]=="varying"


@pytest.mark.parametrize("low,high",[(313.15,313.15001),(312.98,312.98001)])
def test_one_printed_step_does_not_separate_rounding_intervals(low,high):
    r=_paired([1,2],[1,low],[2,high],[0,5e-6],[0,5e-6],True)
    assert not r["terminal_resolved"] and r["first_squared_fraction"]>.99
    assert _paired([1],[low],[high+1e-5],[5e-6],[5e-6],True)["terminal_resolved"]


def test_energy_interval_disjoint_intersecting_and_zero_scale():
    assert _interval(.4,50,.1,.01,"pass")["upper"]==.01
    assert _interval(.41,50,.1,.01,"unresolved")["lower"]<.01
    assert _interval(.61,50,.1,.01,"fail")["lower"]>.01
    assert _interval(0,0,0,.01,"unresolved")["ratio"] is None
    with pytest.raises(ValueError): _interval(.41,50,.1,.01,"pass")
    with pytest.raises(ValueError): _interval(.41,50,-.1,.01,"pass")


def test_step_failure_and_endpoint_energy_have_separate_diagnostics(probe):
    assert energy_issues(evaluate(**probe),.01) is None
    probe["samples"][0]["hot_e_in"]+=2.
    result=evaluate(**probe)
    issues=energy_issues(result,.01)
    assert issues["counts"]["fail"]["step_ids"]==[1]
    assert "hot" in issues["counts"]["fail"]["cumulative_domains"]
    assert "transient_energy_fail" in [x["code"] for x in energy_findings(issues)]
    assert "明确超限" in render_energy_rejection(issues,_table,_note,_percent)
    tampered=deepcopy(result)
    tampered["checks"]["step_energy"]=True
    with pytest.raises(ValueError): energy_issues(tampered,.01)


def test_48_step_native_precision_rejection_and_advice():
    source=os.getenv("FLUENT_CFD_WINDOW_REJECTED")
    if not source: pytest.skip("Set the 48-step V221 precision rejection")
    folder=Path(source)
    result=verification.replay_rejection(folder)
    assert result["verified_rejection"] and not result["accepted"]
    diagnostic=result["energy_rejection"]
    assert diagnostic["steps"]==48 and not diagnostic["counts"]["fail"]["step_ids"]
    assert len(diagnostic["counts"]["unresolved"]["step_ids"])==39
    assert diagnostic["counts"]["unresolved"]["step_domain_count"]==52
    assert all(row["status"]=="pass" for row in diagnostic["cumulative_j"].values())
    assert not any(not row["residuals_passed"] for row in result["inner_windows"])
    suggestions=advise(folder)
    assert suggestions["evidence_status"]=="verified_g3_rejection"
    codes=[r["code"] for r in suggestions["recommendations"]]
    assert "transient_energy_unresolved" in codes and "transient_energy_fail" not in codes
    json.dumps(result,allow_nan=False)


def test_real_two_cold_transient_runs():
    one,two=os.getenv("FLUENT_CFD_WINDOW_RUN"),os.getenv("FLUENT_CFD_WINDOW_REPEAT")
    if not one or not two: pytest.skip("Provide two independent V221 12-step cold starts")
    result=verification.compare(Path(one),Path(two))
    assert result["passed"] and result["steps_checked"]==12 and not result["terminal_only"]
    assert result["passed_scope"]=="native_reported_values"
    assert result["precision_status"]=="unresolved" and not result["cumulative_precision_qualified"]
    values=result["cumulative"]["global"]
    assert values["storage_j"]["passed"] and values["storage_j"]["precision_status"]=="unresolved"
    assert values["storage_j"]["upper_difference_j"] > values["storage_j"]["limit_j"]
    assert values["net_in_j"]["precision_status"]==values["reference_j"]["precision_status"]=="pass"
