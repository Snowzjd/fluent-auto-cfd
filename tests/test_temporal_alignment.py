"""Common-clock comparisons. Synthetic signals and opt-in native checks."""
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

import auto_cfd
from fluent_cfd.post.temporal import _FIELDS, _aligned, _paired, _primitive_error, compare_time, render_time


def _archive(dt, steps, label, offset):
    channels = {k:[offset+i*dt for i in range(1,steps+1)] for k in _FIELDS}
    return {"record":{"steps":steps, "time_step_s":dt, "time_s":dt*steps, "run_id":label,
                    "mesh_sha256":"a"*64,"solver_sha256":"f"*64, "local_stability":"varying",
                    "integrated_wall_duty_j":{"hot":1.,"cold":2.},"inner_iterations":steps*10,
                    "cumulative":{"global":{"storage_j":.1,"energy_error":.001}}},
            "identities":[(label,seq) for seq in range(3)], "common":{"boundaries":"identical"},
            "y":channels, "bounds":{k:[.00001]*steps for k in channels}}


@pytest.fixture
def series():
    return [_archive(.001,12,"coarse",4.),_archive(.0005,24,"medium",2.),_archive(.00025,48,"fine",1.)]


def test_sorts_and_aligns_raw_physical_clocks_ignoring_unmatched_samples(series):
    series[2]["y"]["hot_dp_pa"][0]=1e15
    result=_aligned(list(reversed(series)))
    assert result["common_samples"]==12 and result["time_s"]==.012
    assert result["common_times_s"][0]==.001 and result["common_times_s"][-1]==.012
    assert [x["aligned_stride"] for x in result["runs"]]==[1,2,4]
    assert [x["run_id"] for x in result["runs"]]==["coarse","medium","fine"]
    dp=result["metrics"]["hot_dp_pa"]
    assert dp["aligned_values"][2][0]==1.001
    assert [x["terminal_signed_difference"] for x in dp["adjacent"]]==pytest.approx([-2.,-1.])
    assert dp["coarsest_to_finest"]["rms_difference"]==pytest.approx(3.)
    assert dp["coarsest_to_finest"]["terminal_relative_difference"]==pytest.approx(3/1.012)
    assert result["metrics"]["solid_t_bulk_k"]["adjacent"][0]["terminal_relative_difference"] is None
    assert not result["temporal_independence_claimed"] and not result["statistical_convergence_claimed"]
    assert not result["solver_started"] and result["diagnostic_only"] and not result["verdict_changed"]
    html=render_time(result)
    assert "峰值时刻" in html and "无插值" in html and html.count("<polyline")==6


@pytest.mark.parametrize("fault",["count","extra","different","duration","same_dt","nonnested","process",
                                 "duplicate","truncated","nan","terminal","same_name"])
def test_misleading_cross_archive_comparisons_refused(series,fault):
    if fault=="count": series.pop(); series.pop()
    if fault=="extra": series.append(_archive(.000125,96,"extra",0))
    if fault=="different": series[1]["common"]["boundaries"]="other"
    if fault=="duration": series[2]["record"]["time_step_s"]=.00024
    if fault=="same_dt": series[1]=_archive(.001,12,"mid",0)
    if fault=="nonnested": series[1]=_archive(.0008,15,"mid",0)
    if fault=="process": series[1]["identities"][1]=series[0]["identities"][2]
    if fault=="duplicate": series[1]["identities"][0]=series[1]["identities"][2]
    if fault=="truncated": series[1]["y"]["hot_dp_pa"].pop()
    if fault=="nan": series[1]["y"]["hot_dp_pa"][-1]=float("nan")
    if fault=="terminal": series[1]["record"]["time_s"]+=.0001
    if fault=="same_name": series[1]["record"]["run_id"]="fine"
    with pytest.raises(ValueError):
        _aligned(series)


def test_print_resolution_and_zero_denominator():
    check=_paired([1.,2.],[.2,.000001],[0.,0.],[1e-5]*2,[1e-5]*2,False)
    assert not check["terminal_resolved"] and check["terminal_relative_difference"] is None
    assert check["peak_time_s"]==1 and check["peak_absolute_difference"]==.2
    assert _primitive_error("hot_dp_pa",{"hot_p_in":100000.001,"hot_p_out":100000.},.001)==pytest.approx(.01)


def test_shape_and_escape_on_a_single_comparison(series):
    runs=deepcopy(series[:2])
    runs[0]["record"]["run_id"]="<script>notTrusted()</script>"
    html=render_time(_aligned(runs))
    assert "notTrusted" in html and "<script>" not in html and html.count("<polyline")==4


def test_cli_rejects_output_in_any_archive(tmp_path):
    folders=[tmp_path/str(i) for i in range(3)]
    for p in folders:
        p.mkdir()
        assert not (p/"analysis.json").exists()
    for p in folders:
        assert auto_cfd.main(["time-compare",*map(str,folders),"--output",str(p/"analysis.json")])==1
        assert not (p/"analysis.json").exists()


def test_real_clocks_and_replay(tmp_path):
    names=["FLUENT_CFD_WINDOW_RUN","FLUENT_CFD_WINDOW_MID"]
    if not all(os.getenv(k) for k in names):
        pytest.skip("Set two V221 time-advance directories")
    runs = [Path(os.environ[k]) for k in names]
    if os.getenv("FLUENT_CFD_WINDOW_FINE"):
        runs.append(Path(os.environ["FLUENT_CFD_WINDOW_FINE"]))
    out,html=tmp_path/"time.json",tmp_path/"time.html"
    assert auto_cfd.main(["time-compare",*map(str,runs),"--output",str(out),"--html",str(html)])==0
    saved=json.loads(out.read_bytes())
    assert saved==compare_time(reversed(runs))
    assert len(saved["common_times_s"])==12 and saved["time_s"]==.012
    for row in saved["runs"]:
        assert row["verified_gates"][-1]=="G4" and row["cumulative"]["global"]["passed"]
    assert not saved["statistical_convergence_claimed"]
    assert render_time(saved)==html.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        compare_time([runs[0],runs[0]])
    if os.getenv("FLUENT_CFD_TR_RUN"):
        with pytest.raises(ValueError):
            compare_time([runs[0],Path(os.environ["FLUENT_CFD_TR_RUN"])])


def test_pairwise_clocks_retain_a_startup_sample_omitted_from_three_way_plot(series):
    series[2]["y"]["hot_dp_pa"][1]+=150
    data=_aligned(series)
    channel=data["metrics"]["hot_dp_pa"]
    assert channel["aligned_values"][2][0]==pytest.approx(1.001)
    pair=channel["adjacent"][1]
    assert pair["common_samples"]==24 and pair["first_time_s"]==.0005
    assert pair["first_difference"]==pytest.approx(149)
    assert pair["first_squared_fraction"]>.99
    assert pair["peak_time_s"]==.0005


def test_real_three_g4_resolutions_and_one_rejected():
    keys=["FLUENT_CFD_WINDOW_"+name for name in ("COARSE","RUN","MID","REJECTED")]
    if not all(os.getenv(k) for k in keys):
        pytest.skip("Provide three native G4 clocks and the precision-limited G3 rejection")
    a,b,c,rejected=[Path(os.environ[k]) for k in keys]
    data=compare_time([c,a,b])
    assert data["common_samples"]==6 and [r["steps"] for r in data["runs"]]==[6,12,24]
    for side in ("hot","cold"):
        first,second=data["metrics"][side+"_dp_pa"]["adjacent"]
        assert first["common_samples"]==6 and second["common_samples"]==12
        assert second["first_squared_fraction"]>.99999 and second["first_time_s"]==.001
    with pytest.raises(ValueError):
        compare_time([b,c,rejected])

def test_dual_native_clocks_are_comparable_only_with_the_same_readback():
    keys=["FLUENT_CFD_PAIRED_"+s for s in ("12","24","48")]
    keys.append("FLUENT_CFD_WINDOW_RUN")
    if not all(os.getenv(k) for k in keys):
        pytest.skip("Provide the three paired clocks and the original Kelvin reference")
    a,b,c,legacy=[Path(os.environ[k]) for k in keys]
    data=compare_time([c,a,b])
    assert [r["steps"] for r in data["runs"]]==[12,24,48]
    assert data["common_samples"]==12 and data["time_s"]==.012
    assert not data["temporal_independence_claimed"] and not data["statistical_convergence_claimed"]
    assert all(r["local_stability"]=="varying" for r in data["runs"])
    assert all(pair["first_squared_fraction"]>.99999 for pair in data["metrics"]["hot_dp_pa"]["adjacent"])
    with pytest.raises(ValueError):
        compare_time([legacy,b,c])
