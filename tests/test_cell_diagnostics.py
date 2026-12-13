"""Known V221 readings and explicitly constructed invariants for the diagnostic-only path."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
from fluent_cfd.post import cell_audit as audit
from fluent_cfd.post import field_reader
from fluent_cfd.post.cell_view import render_cells
from fluent_cfd.post.report import _table, _note
from fluent_cfd.results import digest


def _folder(key):
    source = os.getenv("FLUENT_CFD_" + key)
    if not source or sys.platform != "win32":
        pytest.skip("Requires retained V221 Case/Data and the qualified Windows HDF5 library")
    return Path(source)


@pytest.fixture(scope="module")
def microchannel():
    from fluent_cfd.post.cff_arrays import read_cff_arrays
    from fluent_cfd.post.cell_geometry import integrate_cells
    folder = _folder("MC_RUN")
    _, case, mesh, zones, setup, g3, _ = audit._archive(folder)
    arrays = read_cff_arrays(folder / "results", files=g3["files"])
    geo = integrate_cells(arrays)
    return arrays,geo,mesh,zones,case,setup,g3


def test_volume_binning_partial_zero_and_counterflow():
    centers = np.array([[0.,0.,0.],[.1,0.,0.],[1.,0.,0.]])
    bins = audit._profile(centers, np.array([290.,310.,300.]), np.array([1.,3.,5.]),
                          np.array([False,True,False]),axis=0,limits=(0.,1.),count=4)
    assert [item["count"] for item in bins] == [2,0,0,1]
    assert bins[0]["reverse_volume_fraction"] == .75 and bins[0]["t_volume_k"] == 305
    assert bins[1]["t_volume_k"] is bins[1]["reverse_volume_fraction"] is None
    assert sum(b["volume_m3"] for b in bins) == 9
    assert audit._subsets(np.array([False,False,False]),np.ones(3),centers)["volume_mean_position_m"] is None


def test_real_four_layer_diagnostic_preserves_excursion_and_raw_limits(microchannel):
    report = audit._summarize(*microchannel)
    assert report["cell_count"] == 6320 and report["profile_count"] == 4
    assert report["flags"] == {"thermal_excursion":True,"nonpositive_absolute_pressure":False}
    assert report["max_relative_volume_error"] < 2e-6
    assert report["max_mean_error_k"] < 1e-5
    hot = report["domains"]["hot"]
    assert hot["above_envelope"]["count"] == 30
    assert hot["over_k"] == pytest.approx(.0406103018384)
    assert hot["reverse_axial"]["volume_fraction"] == 0
    for domain in report["domains"].values():
        assert sum(s["count"] for s in domain["profile"]) == domain["count"]
        assert sum(s["volume_m3"] for s in domain["profile"]) == pytest.approx(domain["volume_m3"])
        assert domain["cell_ids"][0] <= domain["max_k"]["cell_id"] <= domain["cell_ids"][1]
    rendered = render_cells({**report,"source_status":"passed"},_table,_note)
    assert "定位极值单元" in rendered and "原始温度未裁剪" in rendered and "<script" not in rendered


@pytest.mark.parametrize("change", ["cell_id","owner","paired_wall","overlap","field_length","solid_speed",
                                     "fluid_pressure","temperature","density","volume","center","extent","mean"])
def test_join_mismatch_never_publishes_stats(microchannel,change):
    arrays, geo, mesh, zones, case, setup, g3 = copy.deepcopy(microchannel)
    hot = arrays["cell_zones"][zones["hot"]["cell"]]
    solid = arrays["cell_zones"][zones["solid"]]
    wall = arrays["face_zones"][zones["hot"]["wall"]]
    if change == "cell_id":
        hot["id"] += 1
    elif change == "owner":
        wall["c0"] = 0
    elif change == "paired_wall":
        wall["shadowZoneId"] = 0
    elif change == "overlap":
        hot["minId"] -= 1
        hot["maxId"] -= 1
    elif change == "field_length":
        arrays["u"] = arrays["u"][:-1]
    elif change == "solid_speed":
        arrays["v"][solid["minId"]-1] = .5
    elif change == "fluid_pressure":
        arrays["gauge_pa"][hot["minId"]-1] = np.nan
    elif change == "temperature":
        arrays["temperature_k"][0] = -1
    elif change == "density":
        arrays["density"][0] = 42
    elif change == "volume":
        geo["volumes_m3"][1] *= 1e4
    elif change == "center":
        geo["centers_m"][0,1] = 8
    elif change == "extent":
        arrays["xyz"][0,1] = 10
    elif change == "mean":
        g3["metrics"]["hot_t_bulk_k"] += .011
    with pytest.raises(ValueError):
        audit._summarize(arrays,geo,mesh,zones,case,setup,g3)


def test_polyhedra_are_stopped_before_unqualified_vtk_decode(monkeypatch):
    from fluent_cfd.post import cff_arrays
    from importlib import metadata
    monkeypatch.setattr(sys,"platform","win32")
    monkeypatch.setattr(metadata,"version", lambda _: "9.7.2")
    monkeypatch.setattr(cff_arrays,"read_cell_zones",lambda *a,**kw:{"hot":{"cellType":7}})
    with pytest.raises(ValueError,match="cell-audit"):
        field_reader._validate_reader_topology(Path("unused"),{})


@pytest.mark.parametrize(("key","status","cells"),[("DP_RUN","passed",47360),("TPMS_STD","failed",228718)])
def test_verified_native_cell_result_is_diagnostic_only(key,status,cells):
    path = _folder(key)
    before = {name:digest(path/"results"/name) for name in ("final.cas.h5","final.dat.h5")}
    data = audit.cell_audit(path)
    assert data["source_status"] == status and data["native_files"] == before
    assert data["diagnostic_only"] is True and not data["verdict_changed"]
    assert data["cell_count"] == cells and data["max_mean_error_k"] < 1e-5
    assert data["relative_closure_max"] < 1e-10 and data["max_relative_volume_error"] < 2e-6
    assert all(digest(path/"results"/k) == v for k,v in before.items())
    html = render_cells(data, _table, _note)
    assert str(path) not in json.dumps(data,ensure_ascii=False)
    if status == "failed":
        assert set(data["failed_checks"]) == {"hot_wall_duty","cold_wall_duty","advective_balance"}
        assert "被拒绝" in html and data["flags"]["thermal_excursion"]
        assert data["domains"]["cold"]["min_k"]["value"] == pytest.approx(293.143315676)
        assert data["domains"]["hot"]["reverse_axial"]["volume_fraction"] == pytest.approx(.23794718)
    else:
        assert not data["flags"]["thermal_excursion"]
        assert data["domains"]["hot"]["reverse_axial"]["volume_fraction"] == 0


def test_resumed_cell_diagnosis_replays_the_inherited_setup():
    child = _folder("RESUMED_RUN")
    source = _folder("MC_RUN")
    assert not (child/"setup/setup-readback.json").exists()
    audit_data = audit.cell_audit(child)
    other = audit.cell_audit(source)
    assert audit_data["source_status"] == "passed"
    assert audit_data["evidence_sha256"]["lineage.json"] == digest(child/"lineage.json")
    assert "setup/setup-readback.json" not in audit_data["evidence_sha256"]
    # Changing the checkpoint cadence changes the case identity, not the mesh.
    lineage = json.loads((child/"lineage.json").read_text(encoding="utf8"))
    assert audit_data["case_sha256"] == lineage["case_sha256"]
    assert audit_data["mesh_sha256"] == other["mesh_sha256"]
    for role in ("hot","cold","solid"):
        a, b = audit_data["domains"][role], other["domains"][role]
        assert a["mean_k"] == pytest.approx(b["mean_k"], rel=0, abs=1e-7)
        assert a["above_envelope"]["count"] == b["above_envelope"]["count"]
