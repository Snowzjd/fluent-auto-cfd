from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.diagnostics.spatial import locate_regions
from fluent_cfd.post.field_reader import field_summary, read_fields
from fluent_cfd.verification import Verified, verified_run


def _verified_fields(fields, folder):
    summary = field_summary(fields)
    extents = {axis: [min(row["bounds_m"][axis][0] for row in summary.values()),
                      max(row["bounds_m"][axis][1] for row in summary.values())] for axis in "xyz"}
    raw = upgrade_v1().model_dump(mode="json")
    raw["mesh"].update(cell_count=sum(row["count"] for row in summary.values()), extents_m=extents)
    case = CaseConfig.model_validate(raw)
    zones = case.zones.model_dump(mode="json")
    names = {"hot": zones["hot"]["cell"], "cold": zones["cold"]["cell"], "solid": zones["solid"]}
    mesh = {"cell_count": case.mesh.cell_count, "extents_m": extents,
            "zones": {name: {"kind": "cell", "type": "solid" if role == "solid" else "fluid",
                             "count": summary[role]["count"]} for role, name in names.items()}}
    g3 = {"passed": True, "files": {"final.cas.h5": "a" * 64, "final.dat.h5": "b" * 64},
          "metrics": {role + "_t_bulk_k": row["t_bulk_k"] for role, row in summary.items()}}
    setup = {"geometry": {"volumes_m3": {role: row["volume_m3"] for role, row in summary.items()}}}
    manifest = {"case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256}
    return Verified(folder, manifest, case, mesh, zones, setup, [], [], g3, {"passed": True}, [])


@pytest.fixture
def grids(tmp_path):
    pv = pytest.importorskip("pyvista")
    hot = pv.RectilinearGrid([0, 1, 3, 4, 5, 6], [0, 1], [0, 1]).cast_to_unstructured_grid()
    hot.cell_data["temperature_k"] = [350., 360., 300., 345., 346.]
    hot.cell_data["volume_m3"] = [1., 2., 1., 1., 1.]
    hot.cell_data["velocity_m_s"] = [[0, 0, value] for value in (-.04, .001, .05, -.005, 0)]
    hot.cell_data["pressure_pa"] = [0.] * hot.n_cells
    cold = pv.ImageData(dimensions=(2, 2, 2), origin=(0, 2, 0)).cast_to_unstructured_grid()
    cold.cell_data["temperature_k"] = [290.]
    cold.cell_data["volume_m3"] = [1.]
    cold.cell_data["velocity_m_s"] = [[0., 0., .05]]
    cold.cell_data["pressure_pa"] = [0.]
    solid = pv.ImageData(dimensions=(2, 2, 2), origin=(0, 4, 0)).cast_to_unstructured_grid()
    solid.cell_data["temperature_k"] = [340.]
    solid.cell_data["volume_m3"] = [1.]
    fields = {"hot": hot, "cold": cold, "solid": solid}
    return _verified_fields(fields, tmp_path), fields


def test_hotspots_low_speed_and_reverse_find_distinct_face_connected_regions(grids):
    run, fields = grids
    result = locate_regions(run, fields, hotspot_k=340, low_speed_m_s=.006, reverse_speed_m_s=.01)
    hot = result["domains"]["hot"]["detections"]
    assert hot["hotspot"]["selected_cell_count"] == 4
    assert hot["hotspot"]["selected_volume_m3"] == 5
    assert hot["hotspot"]["component_count"] == 2
    first, second = hot["hotspot"]["regions"]
    assert first["volume_m3"] == 3 and first["center_m"] == pytest.approx([1.5, .5, .5])
    assert first["extreme_value"] == 360 and first["extreme_cell_index"] == 1
    assert first["bounds_m"]["x"] == [0, 3] and second["bounds_m"]["x"] == [4, 6]
    low_speed = hot["low_speed"]["regions"]
    assert [row["volume_m3"] for row in low_speed] == [2, 2]
    assert [row["cell_count"] for row in low_speed] == [1, 2]
    assert hot["reverse_axial"]["regions"][0]["extreme_value"] == -.04
    assert hot["reverse_axial"]["selected_volume_m3"] == 1
    assert result["domains"]["solid"]["detections"].keys() == {"hotspot"}
    assert result["domains"]["solid"]["detections"]["hotspot"]["selected_cell_count"] == 1
    json.dumps(result, allow_nan=False)


def test_edge_touch_does_not_join_components_and_cap_retains_counts(grids, tmp_path):
    pv = pytest.importorskip("pyvista")
    _, fields = grids
    diagonal = pv.ImageData(dimensions=(3, 3, 2)).cast_to_unstructured_grid()
    diagonal.cell_data["temperature_k"] = [350., 300., 300., 350.]
    diagonal.cell_data["volume_m3"] = [1.] * 4
    diagonal.cell_data["velocity_m_s"] = [[0., 0., .05]] * 4
    diagonal.cell_data["pressure_pa"] = [0.] * 4
    fields["hot"] = diagonal
    run = _verified_fields(fields, tmp_path)
    result = locate_regions(run, fields, hotspot_k=340, max_regions=1)["domains"]["hot"]["detections"]["hotspot"]
    assert result["component_count"] == result["components_meeting_min_cells"] == 2
    assert result["components_omitted_by_limit"] == 1 and len(result["regions"]) == 1
    filtered = locate_regions(run, fields, hotspot_k=340, min_cells=2)["domains"]["hot"]["detections"]["hotspot"]
    assert filtered["component_count"] == 2 and not filtered["regions"]


def test_reverse_axial_projection_uses_the_configured_axis_sign(grids):
    run, fields = grids
    raw = run.case.model_dump(mode="json")
    raw["hot"]["axis"] = raw["cold"]["axis"] = "-z"
    case = CaseConfig.model_validate(raw)
    other = replace(run, case=case, manifest={**run.manifest, "case_sha256": case.sha256})
    result = locate_regions(other, fields, reverse_speed_m_s=.01)["domains"]["hot"]
    assert result["axis"] == "-z"
    assert result["detections"]["reverse_axial"]["regions"][0]["extreme_cell_index"] == 2


@pytest.mark.parametrize(("mutation", "error"), [("mean", "mean temperature"), ("volume", "G2 volume"),
                                                    ("extent", "bounds"), ("census", "cell census"),
                                                    ("rejected", "accepted G3")])
def test_field_identity_and_acceptance_are_checked(grids, mutation, error):
    run, fields = grids
    if mutation == "mean":
        fields["hot"].cell_data["temperature_k"] += 3
    elif mutation == "volume":
        fields["hot"].cell_data["volume_m3"] *= 2
    elif mutation == "extent":
        fields["hot"].points[:, 0] += 1
    elif mutation == "census":
        fields["hot"] = fields["hot"].extract_cells([0])
    else:
        run = replace(run, g4={"passed": False})
    with pytest.raises(ValueError, match=error):
        locate_regions(run, fields, hotspot_k=340)


@pytest.mark.parametrize("variables", [{}, {"hotspot_k": 0}, {"low_speed_m_s": -1},
                                        {"reverse_speed_m_s": float("nan")}, {"hotspot_k": True},
                                        {"hotspot_k": 340, "max_regions": 0}])
def test_explicit_finite_spatial_thresholds_are_required(grids, variables):
    with pytest.raises(ValueError):
        locate_regions(*grids, **variables)


@pytest.mark.parametrize("variable", ["FLUENT_CFD_DP_RUN", "FLUENT_CFD_MC_RUN"])
def test_real_v221_cff_fields_localize_an_inlet_hot_region(variable):
    source = os.getenv(variable)
    if not source:
        pytest.skip(f"Set {variable} to an accepted local v2 run")
    pytest.importorskip("pyvista")
    pytest.importorskip("vtkmodules.vtkIOFLUENTCFF")
    run = verified_run(Path(source))
    fields = read_fields(run.folder / "results", files=run.g3["files"], mesh=run.mesh, zones=run.zones,
                         reference=run.g3["metrics"])
    result = locate_regions(run, fields, hotspot_k=313.1, max_regions=2)
    hot = result["domains"]["hot"]["detections"]["hotspot"]
    assert 0 < hot["selected_cell_count"] < result["domains"]["hot"]["domain_cell_count"]
    assert 0 < hot["selected_volume_m3"] < result["domains"]["hot"]["domain_volume_m3"]
    assert len(hot["regions"]) <= 2
    assert result["domains"]["cold"]["detections"]["hotspot"]["selected_cell_count"] == 0
