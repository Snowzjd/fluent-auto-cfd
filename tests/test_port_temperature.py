"""CFF surface thermometry and read-only port report identity."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import auto_cfd
from fluent_cfd.post import port_temperature as p
from fluent_cfd.post import cell_reference as ref


@pytest.fixture
def native(tmp_path, monkeypatch):
    data = {s: {role: {"zone": s+"_"+role, "area_m2": .002, "temperature_area_k": 310.,
                      "t_abs_k": 311., "uniformity_area": .992, "temperature_facet_std_k": (0. if role=="inlet" else 1.4)}
                for role in ("inlet", "outlet")} for s in ("hot","cold")}
    monkeypatch.setattr(ref, "_identity", lambda *args, **kw: {"source_status":"failed","verdict_changed":False})
    request = p._request(tmp_path, data)
    lines = ["> "+ref._READ, "Reading results.", "Done."]
    for row in request["reports"]:
        lines.extend(["> "+row["command"], "", row["caption"], row["heading"],
                      "------ -----", row["zone"]+"   "+format(row["offline"], ".8g")])
    lines.append("> /exit Transcript Stop Time: 01:02")
    return "\r\n".join(lines), request


def test_surface_rows_are_strict_and_do_not_promote_rejection(native):
    text, request = native
    result = p._parse(text, request)
    assert len(result)==20 and all(row["passed"] for row in result)
    for row in result:
        assert text.splitlines()[row["native_line"]-1].strip().split()==[row["zone"], row["raw"]]
    report=ref._report(request,result,{})
    assert report["passed"] and report["source_status"]=="failed" and not report["verdict_changed"]
    assert report["schema"]=="fluent-auto-cfd/port-temperature-reference-v1"
    assert report["native_iterations"]==0


@pytest.mark.parametrize("token,change",[
    ("[m^2]", "[mm^2]"),("Static Temperature [K]", "Static Temperature [C]"),
    ("Standard Deviation","Area-Weighted Average"), ("Uniformity Index Area-Wt.", "Area-Weighted Average"),
    ("hot_inlet   0.002", "cold_inlet   0.002"), ("cold_inlet   0.002","cold_inlet   -0.002"),
    ("hot_outlet   1.4", "hot_outlet   nan"), ("hot_outlet   0.992","hot_outlet   1.01"),
    ("Done.", "Done.\n> /solve/iterate 1"), ("Done.", "iter     continuity  x-velocity"),
    ("---- -----","---- -----\n hot_inlet  9"),("temperature no","pressure no"),
    ("> /exit","> /file/write-case-data hi\n> /exit"),
])
def test_no_mislabeled_metric_commands_or_inserted_iterations(native,token,change):
    text, request = native
    assert token in text
    with pytest.raises(ValueError):
        p._parse(text.replace(token,change,1),request)


def test_discrepancy_does_not_silently_pass(native):
    text,request=native
    result=p._parse(text.replace("hot_outlet   1.4","hot_outlet   1.401",1),request)
    assert [r["metric"] for r in result if not r["passed"]]==["temperature_facet_std_k"]
    assert not ref._report(request,result,{})["passed"]


def test_zero_dispersion_numerical_floor(native):
    text,request=native
    observed=text.replace("hot_inlet   0\r\n","hot_inlet   3e-12\r\n")
    assert observed!=text and all(r["passed"] for r in p._parse(observed,request))


def test_cli_refuses_output_inside_evidence_and_collision(tmp_path):
    for name in ("run","ref"):
        (tmp_path/name).mkdir()
    args=["port-temperature",str(tmp_path/"run"),"--comparison",str(tmp_path/"ref")]
    for name in ("run","ref"):
        assert auto_cfd.main([*args,"--output",str(tmp_path/name/"a.json")])==1
    assert auto_cfd.main([*args,"--html",str(tmp_path/"a"),"--output",str(tmp_path/"a")])==1
    assert not (tmp_path/"a").exists()


@pytest.mark.parametrize("key,passed", [("DP_RUN",True), ("MC_RUN",True), ("TPMS_STD",False), ("TPMS_RUN",False)])
def test_actual_face_statistics_do_not_change_gate(key, passed):
    source=os.getenv("FLUENT_CFD_"+key)
    if not source:
        pytest.skip("Set V221 archive for steady face replay")
    data,ref_data=p.temperature_report(Path(source))
    assert ref_data is None and data["diagnostic_only"] and not data["verdict_changed"]
    assert (data["source_status"]=="passed")==passed
    assert (not data["failed_checks"])==passed
    for side in ("hot","cold"):
        assert data[side]["inlet"]["temperature_facet_std_k"]==0
        outlet=data[side]["outlet"]
        assert 0 < outlet["uniformity_area"] <= 1 and outlet["temperature_area_std_k"]>0
        assert abs(outlet["native"]["t_abs_k"]["value"] - outlet["t_abs_k"])<5.01e-6
        if key.startswith("TPMS"):
            assert 0 < outlet["reverse_mass_fraction"] < outlet["reverse_area_fraction"] < 1
    json.dumps(data,allow_nan=False)
