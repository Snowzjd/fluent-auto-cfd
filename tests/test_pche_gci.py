"""Constructed PCHE fixtures exercise contracts; physical evidence is archived separately."""

from dataclasses import replace
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
from math import fsum, prod
from pathlib import Path
from types import SimpleNamespace

import pytest

from fluent_cfd import verification
from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.integrations.gci import export_gci, verify_gci
from fluent_cfd.integrations.refinement import (
    _BOXES, _DOMAINS, _FACES, _GRID_ARTIFACTS, _INTERFACES, _PLANES, read_uniform_triad,
)

_SPEC = spec_from_file_location("pche_gci", Path(__file__).resolve().parents[1] / "tools" / "pche_gci.py")
_TOOL = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)
_LEVELS = ("fine", "medium", "coarse")


def _hash(data):
    return sha256(data).hexdigest()


def _write_json(path, value):
    raw = json.dumps(value, allow_nan=False).encode()
    path.write_bytes(raw)
    return _hash(raw)


def _write(path, raw):
    path.write_bytes(raw)
    return _hash(raw)


def _write_test_cad(folder):
    folder.mkdir()
    source = folder / "icad-native"
    native = source / "native"
    native.mkdir(parents=True)
    model = _write(native / "model.scdoc", b"TEST FIXTURE: no native CAD")
    build = {"stage": "build", "pid": 1}
    reopen = {"stage": "reopen", "pid": 2, "loaded_sha256": model, "bodies": []}
    volumes = {name: 0.0 for name in _DOMAINS}
    for name, bounds in _BOXES.items():
        measured = prod(b - a for a, b in zip(bounds[:3], bounds[3:]))
        volumes[name if name in _DOMAINS else "solid_wall"] += measured
        reopen["bodies"].append({"id": name, "closed": True, "pieces": 1, "faces": 6,
                                 "bounds_mm": [value * 1e3 for value in bounds], "volume_mm3": measured * 1e9,
                                 "kernel_volume_mm3": measured * 1e9})
    files = {
        "native/model.scdoc": model,
        "native/build.json": _write_json(native / "build.json", build),
        "native/reopen.json": _write_json(native / "reopen.json", reopen),
        "native/reopen.stderr": _write(native / "reopen.stderr", b""),
        "observation.json": _write_json(source / "observation.json", {
            "native": "model.scdoc", "sha256": model, "build": build, "reopen": reopen,
        }),
    }
    accepted = {"status": "PASSED", "live": True, "prototype": True, "cad": "spaceclaim",
                "attempt": "constructed-test", "native_sha256": model, "evidence": files}
    _write_json(source / "acceptance.json", accepted)
    verify_sha = _write_json(folder / "icad-verify.json", accepted)
    return model, verify_sha, volumes


def _write_test_mesh(folder, level, ix, iy, iz, icad, volumes):
    folder.mkdir()
    counts = {"x": [ix], "y": [iy] * 3, "z": [iz] * 5}
    extents, axes, spacing = {}, [], {}
    for axis, cuts in _PLANES.items():
        extents[axis] = [cuts[0], cuts[-1]]
        positions, rows = [], []
        for lo, hi, number in zip(cuts, cuts[1:], counts[axis]):
            step = (hi - lo) / number
            positions.extend(lo + i * step for i in range(number))
            rows.append({"interval_m": [lo, hi], "divisions": number, "first_m": step, "last_m": step})
        axes.append(positions + [cuts[-1]])
        spacing[axis] = rows
    n = prod(map(len, axes))
    c = prod(len(axis) - 1 for axis in axes)
    coords = "\n".join(" ".join(map(str, point)) for point in product(*axes))
    msh = f'(0 "CONSTRUCTED TEST")\n(2 3)\n(10 (0 1 {n:x} 0 3))\n(10 (1 1 {n:x} 1 3)(\n{coords}\n))\n(12 (0 1 {c:x} 0))\n'
    mesh_sha = _write(folder / "fluent-bridge.msh", msh.encode())
    gmsh_sha = _write(folder / "mesh.msh", f"TEST FIXTURE: {level} no Gmsh mesh".encode())
    plan_sha = _write_json(folder / "bridge-plan.json", {"constructed": True, "level": level})
    prod_sha = _write_json(folder / "producer-manifest.json", {
        "schema": "pche-external-mesh-producer/v1", "status": "pass", "level": level,
        "gmsh_mesh_sha256": gmsh_sha, "bridge_plan_sha256": plan_sha,
        "native_geometry": "icad-native/native/model.scdoc", "icad_geometry_from_reopen": True,
        "icad_attempt": "constructed-test", "icad_independent_reopen_pid": 2, "icad_sha256": icad,
        "producer_pid": 3, "expected_cells": c, "divisions_by_axis_interval": counts,
        "icad_domain_volumes_m3": volumes,
    })
    zones = {}
    for zone_id, (name, kind) in enumerate(_DOMAINS.items(), 2):
        count = c - 2 * ix * iy * iz if kind == "solid" else ix * iy * iz
        zones[name] = {"zone_id": zone_id, "kind": kind, "cell_count": count, "cell_families": {"hex8": count},
                       "source_volume_m3": volumes[name], "target_volume_m3": volumes[name]}
    faces = {name: {"type": kind, "face_count": ix, "zone_id": idx}
             for idx, (name, kind) in enumerate(_FACES.items(), 5)}
    interfaces = {name: {"fluid_domain": fluid, "solid_domain": "solid_wall", "face_count": ix,
                         "zone_id": faces[name]["zone_id"], "encoding": "two_owner_wall"}
                  for name, fluid in _INTERFACES.items()}
    vol = fsum(volumes.values())
    topo = {"status": "pass", "mesh_sha256": mesh_sha, "node_count": n, "cell_count": c,
            "face_count": ix * len(faces), "domain_zones": zones, "face_zones": faces, "interfaces": interfaces,
            "periodic_pairs": {}, "source_volume_m3": vol, "target_volume_m3": vol}
    bridge_sha = _write_json(folder / "bridge-manifest.json", {
        **topo, "schema": "am12-cht-bridge-conversion/v1", "source_file": "mesh.msh", "fluent_file": "fluent-bridge.msh",
        "source_sha256": gmsh_sha, "fluent_sha256": mesh_sha, "coordinate_unit": "m",
        "source_gmsh_volumes_m3": volumes, "topology_audit": topo,
    })
    first = {fluid: {**{f"y_{side}": .001 / iy for side in ("minus", "plus")},
                     **{f"z_{side}": .001 / iz for side in ("minus", "plus")}}
             for fluid in _INTERFACES.values()}
    inspection_sha = _write_json(folder / "inspection.json", {
        "schema": "pche-external-mesh-inspection/v1", "status": "pass",
        "cell_type": "Hex8", "coordinate_unit": "m", "fluent_status": "offline_ascii_topology_audited",
        "fluent_mesh": "fluent-bridge.msh", "fluent_mesh_sha256": mesh_sha, "gmsh_mesh_sha256": gmsh_sha,
        "icad_sha256": icad, "reader_pid": 4, "producer_pid": 3, "cells": c, "nodes": n,
        "faces": topo["face_count"], "extents_m": extents, "total_volume_m3": vol, "volumes_m3": volumes,
        "quality": {key: {"status": "pass", "threshold": .2, "evaluated_cells": c, "min": .5}
                    for key in ("minSJ", "minSICN")},
        "min_jacobian_m3": 1e-12, "min_volume_m3": .03 / ix * .0004 / iy * .0004 / iz,
        "first_hex_wall_normal_thickness_m": first, "native_spacing": spacing,
        "wall_to_first_centroid_m": {name: {side: value / 2 for side, value in wall.items()}
                                      for name, wall in first.items()},
        "volume_equivalent_h_m": (vol / c)**(1 / 3),
        **{key: topo[key] for key in ("domain_zones", "face_zones", "interfaces", "periodic_pairs")},
    })
    return dict(zip(_GRID_ARTIFACTS, (inspection_sha, prod_sha, bridge_sha, plan_sha, mesh_sha, gmsh_sha)))


def _test_run(folder, row):
    folder.mkdir()
    model = upgrade_v1().model_dump(mode="json")
    model["name"] = "fixture-" + row["level"]
    for side in ("hot", "cold"):
        model["materials"]["fluid" if side == "hot" else "solid"].update(
            fluent_name="scn2" if side == "hot" else "ss316",
            specific_heat_j_kg_k={"temperature_k": [140.0, 350.0], "values": [950.0, 1100.0]},
        )
    zones = {side: {"cell": f"{side}_fluid", "inlet": f"{side}_fluid_inlet",
                    "outlet": f"{side}_fluid_outlet", "wall": f"{side}_fluid_interface",
                    "shadow": f"{side}_fluid_interface-shadow"} for side in ("hot", "cold")}
    zones.update(solid="solid_wall", insulated=["exterior:solid_wall"], periodic=[])
    model["zones"] = zones
    model["mesh"].update(cell_count=row["cell_count"], sha256=row["mesh_sha256"], extents_m=row["extents_m"],
                         max_aspect_ratio=6.0)
    model["hot"]["axis"], model["cold"]["axis"] = "+x", "-x"
    model["physics"]["arrangement"] = "counter-current"
    case = CaseConfig.model_validate(model)
    mesh = {key: row[key] for key in ("cell_count", "node_count", "face_count", "extents_m")}
    mesh.update(total_volume_m3=row["domain_volume_m3"], minimum_volume_m3=row["minimum_volume_m3"],
                min_orthogonal_quality=1.0,
                zones={**{name: {"kind": "cell", "type": kind, "count": row["cells_by_domain"][name]}
                          for name, kind in _DOMAINS.items()},
                       **{name: {"kind": "face", "type": kind, "count": row["faces_by_zone"][name]}
                          for name, kind in _FACES.items()}})
    named = {"hot": "hot_fluid", "cold": "cold_fluid", "solid": "solid_wall"}
    low = row["native_spacing"]["x"][0]["first_m"] / 2
    high = .03 - row["native_spacing"]["x"][0]["last_m"] / 2
    setup = {"geometry": {
        "volumes_m3": {side: row["domain_volumes_m3"][domain] for side, domain in named.items()},
        "inlet_area_m2": {"hot": 1e-6, "cold": 1e-6}, "wall_area_m2": {"hot": 1.2e-4, "cold": 1.2e-4},
        "port_coordinates_m": {"hot": {"inlet": low, "outlet": high}, "cold": {"inlet": high, "outlet": low}},
        "max_equivolume_skew": 0.0, "max_equivolume_skew_by_domain": dict.fromkeys(named, 0.0),
        "max_aspect_ratio": 4.0,
    }}
    metrics = {"hot_dp_pa": 2.0 + 1e8 * row["h_m"]**2}
    iteration = 1000
    window = [{"metrics": dict(metrics), "iteration": k}
              for k in range(iteration - case.criteria.stability_samples + 1, iteration + 1)]
    sample = {"hot_p_in": metrics["hot_dp_pa"], "hot_p_out": 0.0}
    manifest = {"run_id": folder.name, "case_sha256": case.sha256, "mesh_sha256": row["mesh_sha256"],
                "solver_sha256": "a" * 64, "version": "V221", "evidence": {
                    name: _hash((folder.name + name).encode())
                    for name in ("results/g3.json", "results/g4.json", "results/final.cas.h5", "results/final.dat.h5",
                                 "mesh-audit.json", "setup/setup-readback.json")}}
    _write_json(folder / "run-manifest.json", manifest)
    return verification.Verified(
        folder, manifest, case, mesh, zones, setup, [], [sample],
        {"status": "steady_converged", "passed": True, "metrics": dict(metrics), "iteration": iteration, "window": window},
        {"passed": True, "metrics": dict(metrics), "sample": sample}, [(row["cell_count"], 2)],
    )


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    source = tmp_path / "source"
    model, accepted, volumes = _write_test_cad(source)
    file = source / "uniform-triad.json"
    grids = {level: _write_test_mesh(source / level, level, *division, model, volumes)
             for level, division in zip(_LEVELS, ((12, 6, 8), (7, 4, 5), (4, 2, 3)))}
    data = {"schema": "pche-uniform-triad/v1", "dimension": 3, "icad_model_sha256": model,
            "icad_acceptance_sha256": accepted, "grids": grids}
    _write_json(file, data)
    measured, confirm = read_uniform_triad(file)
    confirm()
    records = {level: _test_run(tmp_path / level, row) for level, row in measured["grids"].items()}
    monkeypatch.setattr(verification, "verified_run", lambda folder: records[folder.name])
    return SimpleNamespace(triad=file, data=data, measured=measured, records=records, output=tmp_path / "handoff",
                           runs={level: record.folder for level, record in records.items()})


def _export(bundle):
    return export_gci(bundle.triad, bundle.runs, bundle.output, metrics=["hot_dp_pa"])


def test_pche_report_binds_real_artifact_contract_in_constructed_fixture(bundle, tmp_path):
    exported = _export(bundle)
    signature = exported["observations_sha256"]
    checked = verify_gci(bundle.triad, bundle.runs, bundle.output, expected_sha256=signature)
    assert checked["verified"] is True
    assert json.loads((bundle.output / "observations.json").read_bytes())["schema"] == "pche-uniform-observations/v1"
    report = _TOOL.report(bundle.triad, bundle.runs, bundle.output, signature)
    assert report["source"]["icad"]["native_sha256"] == bundle.data["icad_model_sha256"]
    assert report["source"]["configuration"]["materials"]["fluid"]["fluent_name"] == "scn2"
    assert report["method"]["r21"] != pytest.approx(report["method"]["r32"])
    assert report["grids"]["fine"]["h_m"] < report["grids"]["medium"]["h_m"] < report["grids"]["coarse"]["h_m"]
    assert report["metrics"]["hot_dp_pa"]["apparent_order_p"] == pytest.approx(2.0)
    assert report["metrics"]["hot_dp_pa"]["richardson_extrapolated"] == pytest.approx(2.0)
    assert report["mesh_independence_claimed"] is False
    assert "网格敏感性" in _TOOL.render_html(report)

    run_args = [part for name, path in bundle.runs.items() for part in ("--" + name, str(path))]
    output = tmp_path / "report"
    shared = ["--triad", str(bundle.triad), *run_args, "--handoff", str(bundle.output),
              "--observations-sha256", signature]
    assert _TOOL.main(["analyze", *shared, "--output", str(output)]) == 0
    report_pin = _hash((output / "analysis.json").read_bytes())
    verify_args = ["verify", *shared, "--report", str(output), "--report-sha256", report_pin]
    assert _TOOL.main(verify_args) == 0
    (output / "report.html").write_text("resigned local HTML", encoding="utf-8")
    assert _TOOL.main(verify_args) == 1


@pytest.mark.parametrize(("kind", "match"), [
    ("mesh_change", "bytes disagree"), ("cad_change", "bytes disagree"), ("resigned_spacing", "spacing differs"),
    ("resigned_layer", "near-wall measurements differ"), ("mismatch_grid", "solver mesh identity differs"),
    ("physics_change", "incompatible geometry"), ("failed_g4", "accepted G4"), ("resumed", "independently initialized"),
    ("material_change", "scn2 and ss316"), ("native_quality", "orthogonal quality fails"),
])
def test_pche_contract_refuses_substitution(bundle, kind, match):
    fine = bundle.triad.parent / "fine"
    run = bundle.records["fine"]
    if kind == "mesh_change":
        (fine / "fluent-bridge.msh").write_bytes(b"changed")
    elif kind == "cad_change":
        (bundle.triad.parent / "icad-native/native/model.scdoc").write_bytes(b"changed")
    elif kind in ("resigned_spacing", "resigned_layer"):
        path = fine / "inspection.json"
        evidence = json.loads(path.read_bytes())
        if kind == "resigned_spacing":
            evidence["native_spacing"]["z"][0]["first_m"] *= .8
        else:
            evidence["first_hex_wall_normal_thickness_m"]["hot_fluid"]["z_minus"] *= 1.5
        bundle.data["grids"]["fine"]["inspection_sha256"] = _write_json(path, evidence)
        _write_json(bundle.triad, bundle.data)
    elif kind == "mismatch_grid":
        bundle.runs["fine"] = bundle.runs["coarse"]
    elif kind in ("physics_change", "material_change"):
        raw = run.case.model_dump(mode="json")
        if kind == "physics_change":
            raw["physics"]["operating_pressure_pa"] += 1e4
        else:
            raw["materials"]["fluid"]["fluent_name"] = "foreign"
        bundle.records["fine"] = replace(run, case=CaseConfig.model_validate(raw))
    elif kind == "failed_g4":
        run.g4["passed"] = False
    elif kind == "resumed":
        run.manifest["resumed_from"] = {"not": "cold"}
    else:
        run.mesh["min_orthogonal_quality"] = .05
    with pytest.raises(ValueError, match=match):
        _export(bundle)
    assert not bundle.output.exists()


def test_full_solver_replay_is_mandatory(bundle, monkeypatch):
    monkeypatch.undo()
    with pytest.raises((ValueError, KeyError)):
        _export(bundle)
    assert not bundle.output.exists()


@pytest.mark.parametrize("metric", ["hot_q_adv_w", "cold_q_ports_w", "hot_t_wall_k"])
def test_pche_exports_only_qualified_observables(bundle, metric):
    with pytest.raises(ValueError, match="pressure drop, wall heat, and outlet temperature"):
        export_gci(bundle.triad, bundle.runs, bundle.output, metrics=[metric])
    assert not bundle.output.exists()


@pytest.mark.parametrize(("values", "rounding", "variation", "g4", "state"), [
    ((1., 1., 1.), 0., 0., 0., "exact_zero_grid_difference"),
    ((1., 1.0000001, 1.1), 1e-6, 0., 0., "near_zero_grid_difference"),
    ((1., 1.00001, 1.1), 0., 0., 1e-5, "near_zero_grid_difference"),
    ((1., 1.001, 1.02), 0., .0001, 0., "iterative_variation_unresolved"),
    ((1., 1.1, .9), 0., 0., 0., "oscillatory"),
    ((1., 2., 2.1), 0., 0., 0., "no_positive_order"),
    ((0., 1., 3.), 0., 0., 0., "near_zero_reference"),
    ((-1e308, 1e308, 1.1e308), 0., 0., 0., "numerical_anomaly"),
])
def test_refinement_metric_classifications(values, rounding, variation, g4, state):
    resolution = dict.fromkeys(_LEVELS, {"display_rounding_abs": rounding,
                                         "tail_variation_from_final_abs": variation, "g4_difference_abs": g4})
    result = _TOOL.sensitivity(dict(zip(_LEVELS, values)), resolution, 1.51, 1.48)
    assert result["classification"] == state
    assert result["gci_fine_21_fraction"] is None


@pytest.mark.parametrize("r21,r32", [(1.5, 1.5), (1.504, 1.5), (1.43, 1.76)])
@pytest.mark.parametrize("coefficient", [3.75, -3.75])
def test_generalized_celik_recovers_signed_manufactured_solution(r21, r32, coefficient):
    p = 2.36
    values = {level: 10 + coefficient * h**p for level, h in zip(_LEVELS, (1., r21, r21 * r32))}
    resolution = dict.fromkeys(_LEVELS, {"display_rounding_abs": 0.0,
                                         "tail_variation_from_final_abs": 0.0, "g4_difference_abs": 0.0})
    result = _TOOL.sensitivity(values, resolution, r21, r32)
    assert result["classification"] == "computed"
    assert result["apparent_order_p"] == pytest.approx(p, abs=1e-12)
    assert result["richardson_extrapolated"] == pytest.approx(10.0, abs=1e-12)
    assert result["fine_absolute_extrapolation_error"] == pytest.approx(abs(coefficient), abs=1e-12)
    assert result["gci_fine_21_fraction"] == pytest.approx(1.25 * abs(coefficient) / abs(values["fine"]))

