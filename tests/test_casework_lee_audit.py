"""Native-independent 3D CFF tests for the VOF/Lee diagnostics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from auto_cfd_case import main, parser
from fluent_cfd.casework import lee_audit, phase_audit, report
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.storage import signature


def _text(g, name, text):
    g.create_dataset(name, data=np.array([text.encode("ascii")]))


def _span(g, key, entries, start=1):
    ds = g.create_dataset(key, data=entries)
    ds.attrs["minId"] = [start]
    ds.attrs["maxId"] = [start + len(entries) - 1]
    return ds


def _pair(
    folder,
    stem,
    *,
    iteration=3,
    step=1,
    edge=1.0,
    pressure=5,
    temperature=110.0,
    raw=1.5,
    omega=1.0,
    sat="constant",
):
    """One tetrahedron. Deliberately store vapor as phase 2 and liquid as phase 3."""
    case = folder / (stem + ".cas.h5")
    data = folder / (stem + ".dat.h5")
    with h5py.File(case, "w") as f:
        settings = f.create_group("settings")
        _text(settings, "Origin", "ANSYS_FLUENT 22.1 Build 10213")
        _text(
            settings,
            "Rampant Variables",
            f"""(37 (
(case-config ((rp-seg? . #t) (rp-3d? . #t) (rp-unsteady? . #t) (rf-energy? . #t) (sg-mphase? . vof)))
(pressure/relax 0.3)
(mom/relax 0.7)
(physical-time-step 0.001)
(max-iterations-per-step 4)
(flow/scheme 22)
(residuals/print? #t)
(monitor/commands ())
(udf/libname ())
(udf/compile/files ())
(materials ((gas fluid) (liq fluid)))
(operating-pressure 250000)
(gravity? #f)
(domains (((4 interaction-domain interaction) (mass-transfer (3 2 (evaporation-condensation (evap-cond-model-option (evap-cond-lee . #f)) (lee-evap-freq (constant . 2.)) (lee-cond-freq (constant . 3.)) (sat-temperature ({sat} . 100.)))))) ((2 phase-domain gas) (material . gas)) ((3 phase-domain liq) (material . liq))))
))""",
        )
        _text(settings, "Domain Variables", "(64 ())")
        _text(
            settings,
            "Thread Variables",
            f"""(39 (1 fluid duct 1)(
 (material . air)
))
(39 (2 mass-flow-inlet entry 1)(
 (speed (constant . 1.0))
))
(39 (3 pressure-outlet exit 1)(
 (pressure (constant . {pressure}))
))
(39 (4 wall wall 1)(
 (material . steel)
))""",
        )
        mesh = f.create_group("meshes/1")
        for key, n in {"cellCount": 1, "faceCount": 4, "nodeCount": 4, "dimension": 3}.items():
            mesh.attrs[key] = [n]
        _span(mesh, "nodes/coords/1", [[0.0, 0.0, 0.0], [edge, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        for k in ("id", "minId", "maxId"):
            mesh["cells/zoneTopology/" + k] = [1]
        mesh["faces/zoneTopology/id"] = [3, 2, 4]
        mesh["faces/zoneTopology/minId"] = [2, 1, 4]
        mesh["faces/zoneTopology/maxId"] = [3, 1, 4]
        _span(mesh, "faces/c0/1", [1] * 4)
        mesh["faces/nodes/1/nnodes"] = [3] * 4
        mesh["faces/nodes/1/nodes"] = [1, 2, 3, 1, 3, 4, 2, 4, 3, 1, 4, 2]
    with h5py.File(data, "w") as f:
        settings = f.create_group("settings")
        _text(settings, "Origin", "ANSYS_FLUENT 22.1 Build 10213")
        _text(settings, "Case File", case.name)
        _text(
            settings,
            "Data Variables",
            f"""(37 (
(flow-time {step * 0.001})
(time-step {step})
(autosave/solution-points (({iteration} (unsteady? . #t) (flow-time . {step * 0.001}) (time-step . {step}) (case-file . "{stem}") (data-file . "{data.name}") (crank-angle . 0.))))
))""",
        )
        values = {"SV_P": 4.0, "SV_T": temperature, "SV_U": 2.0, "SV_V": 1.0, "SV_W": 0.0, "SV_O": omega}
        if raw is not None:
            values["SV_MASS_TRANSFER"] = raw
        for phase, attrs in [
            (1, values),
            (2, {"SV_VOF": 0.25, "SV_DENSITY": 1.0}),
            (3, {"SV_VOF": 0.75, "SV_DENSITY": 10.0}),
        ]:
            root = f.create_group(f"results/1/phase-{phase}")
            for k, v in attrs.items():
                _span(root, "cells/" + k + "/1", [float(v)])
            flux = np.array([-3.0, -1.0, 4.0]) if stem != "saved" else np.array([-3.0, -0.5, 3.5])
            variables = {"SV_FLUX": flux if phase != 3 else np.zeros(3)}
            if phase == 1:
                variables.update(SV_VFLUX=[-1.5, -0.5, 2.0], SV_DENSITY=[2.0, 2.0, 2.0])
            else:
                variables.update(SV_VOF=([1.0] if phase == 2 else [0.0]) * 3)
            for k, v in variables.items():
                _span(root, "faces/" + k + "/a", v[2:], 3)
                _span(root, "faces/" + k + "/b", v[:2])
    prefix = "--" if stem == "saved" else "--readback-"
    return [prefix + "case", str(case), prefix + "data", str(data)]


def _call(args, cmd="phase-audit"):
    return invoke(parser().parse_args(["case", cmd, *args]))


def test_readback_reports_native_and_reconstructed_results_without_erasing_exceedances(tmp_path):
    files = _pair(tmp_path, "saved", raw=1.500001) + _pair(tmp_path, "readback")
    output = tmp_path / "报告 01"
    values = _call([*files, "--strict", "--output", str(output)])
    assert values["solver_started"] is False and values["verified_solver_session"] is False
    assert values["passed"] is False and values["status"] == "review_required"
    assert values["engineering_acceptance"] is None
    assert values["reverse_flow_observed"] is True
    s, r = values["frames"]
    assert s["lee"]["delta"]["exceed_count"] == 1
    assert s["lee"]["formula"]["evaporation_kg_s"] == pytest.approx(0.25)
    assert s["lee"]["native"]["evaporation_kg_s"] > 0.25
    assert r["lee"]["status"] == "within_tolerance"
    port = s["ports"]["exit"]
    assert port["reverse_faces"] == 1 and port["faces"] == 2 and port["reverse_kg_s"] == 0.5
    assert port["net_outward_kg_s"] == 3.0 and port["outward_kg_s"] == 3.5
    assert port["reverse_area_fraction"] == pytest.approx(1 / (1 + 3**0.5))
    assert port["reverse_to_inlet"] == pytest.approx(0.5 / 3.0)
    stats = values["outlet_history"]["exit"]
    assert stats["saved"] == 1 and stats["mixed"] == 1
    assert stats["peak_reverse_kg_s"] == 0.5  # Exclude the readback's larger value.
    assert s["ports"]["entry"]["reverse_faces"] == 0
    pair = values["comparison"]
    assert pair["consistent_with_lee_rebuild"] and not pair["changed_cell_fields"]
    assert pair["ports"]["exit"]["status"] == "exact_face_product"
    assert pair["ports"]["exit"]["matches_product_faces"] == 2
    assert "readback:raw_source_changed" in values["review_reasons"]
    assert signature(output / "phase-audit.json") == values["audit_sha256"]
    assert len(values["table_sha256"]) == 4
    with (output / "port-faces.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        assert [int(x["native_face_id"]) for x in rows] == [1, 2, 3] * 2
        assert float(rows[1]["outward_mass_kg_s"]) == -0.5
    with (output / "lee-exceptions.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 1 and int(rows[0]["native_cell_id"]) == 1
    assert "lee" in report._phase_html(values)
    phase_audit.tables(output, values, values["table_sha256"])
    with pytest.raises(ValueError, match="Recomputed table"):
        phase_audit.tables(output, values, {**values["table_sha256"], "lee-sources.csv": "1" * 64})
    with pytest.raises(ValueError, match="new output"):
        _call([*files, "--output", str(output)])


def test_condensation_uses_vapor_density_and_active_frequency_and_ignores_solid_cells(tmp_path):
    args = _pair(tmp_path, "saved", temperature=90.0, raw=-0.075)
    result = _call([*args, "--fields"], cmd="inspect")
    assert result["fields"]["fluid_cells"] == 1
    s = result["phase_audit"]["frames"][0]
    assert s["lee"]["formula"]["condensation_kg_s"] == pytest.approx(0.075 / 6)
    assert s["lee"]["formula"]["net_evaporation_kg_s"] < 0
    out = tmp_path / "all"
    result = _call([*args, "--strict", "--output", str(out), "--cell-csv"])
    assert result["passed"] and "lee-cells.csv" in result["table_sha256"]
    assert result["reverse_flow_observed"]  # Flow reversal is a measured state, not a failed formula check.
    assert not (out / "lee-exceptions.csv").exists()
    v = {
        "temperature_k": np.array([100.0, 500.0]),
        "liquid_fraction": np.array([1.0, 0.5]),
        "liquid_density_kg_m3": np.array([10.0, np.nan]),
        "vapor_fraction": np.array([0.0, 0.5]),
        "vapor_density_kg_m3": np.array([1.0, np.nan]),
        "mass_transfer_raw": np.array([0.0, np.nan]),
    }
    stat, r = lee_audit.rates(result["phase_model"], v, np.array([True, False]), np.array([2.0, 3.0]))
    assert stat["delta"]["tested_cells"] == 1 and r.tolist() == [0.0]


@pytest.mark.parametrize(
    ("option", "reason"),
    [
        ({"edge": 1.001}, "geometry_sha256"),
        ({"pressure": 6}, "boundary_sha256"),
        ({"iteration": 4}, "same physical clock"),
    ],
)
def test_refuse_changed_grid_boundary_or_clock(tmp_path, option, reason):
    with pytest.raises(ValueError, match=reason):
        _call(_pair(tmp_path, "saved") + _pair(tmp_path, "readback", **option))


def test_never_attribute_turbulence_change_to_lee_reconstruction(tmp_path):
    out = _call(_pair(tmp_path, "saved") + _pair(tmp_path, "readback", omega=1.0000000000000002))
    assert out["comparison"]["changed_cell_fields"] == ["SV_O"]
    assert not out["comparison"]["consistent_with_lee_rebuild"]
    assert out["status"] == "review_required"


@pytest.mark.parametrize(
    ("args", "why"),
    [
        ({"raw": None}, "missing_native_source"),
        ({"sat": "user-defined"}, "nonconstant_or_unavailable_parameters"),
    ],
)
def test_incomplete_formula_is_not_zero(tmp_path, args, why):
    result = _call(_pair(tmp_path, "saved", **args))
    lee = result["frames"][0]["lee"]
    assert lee["status"] == why and "delta" not in lee
    assert result["status"] == "review_required"


def test_ambiguous_coefficients_and_tiny_fraction_overshoots_never_create_a_rate(tmp_path):
    from fluent_cfd.casework.phases import _named_setting

    key = "lee-evap-freq"
    assert _named_setting("(lee-evap-freq (constant . 0.1)) (lee-evap-freq (udf . hook))", key) is None
    files = _pair(tmp_path, "saved")
    with h5py.File(files[-1], "r+") as f:
        f["results/1/phase-2/cells/SV_VOF/1"][0] = 0.0
        f["results/1/phase-3/cells/SV_VOF/1"][0] = 1 + 1e-9
    result = _call(files)
    assert result["frames"][0]["lee"] == {"status": "phase_fraction_out_of_bounds"}
    assert result["status"] == "review_required"
    with h5py.File(files[-1], "r+") as f:
        f["results/1/phase-2/cells/SV_VOF/1"][0] = -1e-9
    with pytest.raises(ValueError, match="Invalid integrated phase mass"):
        _call(files)


@pytest.mark.parametrize(
    "mode", ["overlap", "gap", "nan", "invalid_product", "mixed", "phase_mismatch", "density_change"]
)
def test_reject_overlapping_spans_and_false_reconstruction(tmp_path, mode):
    left = _pair(tmp_path, "saved")
    right = _pair(tmp_path, "readback")
    with h5py.File(right[-1], "r+") as f:
        root = f["results/1/phase-1/faces"]
        if mode == "overlap":
            _span(root, "SV_FLUX/partial", [0.0], 2)
        if mode == "gap":
            del root["SV_FLUX/a"]
        if mode == "nan":
            root["SV_FLUX/b"][1] = np.nan
        if mode == "density_change":
            root["SV_DENSITY/b"][1] = 2.001
        if mode == "invalid_product":
            root["SV_FLUX/b"][1] = -1.005
            f["results/1/phase-2/faces/SV_FLUX/b"][1] = -1.005
        if mode == "mixed":
            f["results/1/phase-2/faces/SV_VOF/b"][1] = 0.5
            f["results/1/phase-3/faces/SV_VOF/b"][1] = 0.5
        if mode == "phase_mismatch":
            f["results/1/phase-3/faces/SV_FLUX/b"][1] = 0.001
    if mode in ("overlap", "nan"):
        with pytest.raises(ValueError, match="boundary field"):
            _call(left + right)
    else:
        result = _call(left + right)
        assert result["status"] == "review_required"
        assert result["comparison"]["ports"]["exit"]["status"] == (
            "missing_native_flux" if mode == "gap" else "unexplained_change"
        )
        if mode == "gap":
            r = _call(["--case", right[1], "--data", right[3]])
            assert r["reverse_flow_observed"] is None


def test_cli_strict_json_and_pinned_input(tmp_path, capsys):
    files = _pair(tmp_path, "saved", raw=1.52)
    assert main(["case", "phase-audit", *files, "--strict"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "review_required"
    assert main(["case", "phase-audit", *files]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "review_required"
    with pytest.raises(ValueError, match="SHA-256"):
        _call([*files, "--data-sha256", "f" * 64])
    with pytest.raises(ValueError, match="together"):
        _call([*files, "--readback-data", "x"])
    with pytest.raises(ValueError, match="--output"):
        _call([*files, "--cell-csv"])
    with pytest.raises(ValueError, match="Identical file pairs"):
        _call([*files, "--readback-case", files[1], "--readback-data", files[3]])


def test_tui_crosscheck_requires_original_sign_and_all_phase_reports():
    p = {"area": np.array([1.0, 1.0]), "zone_id": 2, "kind": "pressure-outlet"}
    v = {"flux": np.array([-1.0, 3.0]), "vapor_flux": np.array([-1.0, 3.0]), "liquid_flux": np.zeros(2)}
    native = {"mass_kg_s": -2.0, "liquid_kg_s": 0.0, "vapor_kg_s": -2.0}
    assert lee_audit.boundary(p, v, native)["status"] == "measured"
    for n in ({**native, "mass_kg_s": 2.0}, {**native, "vapor_kg_s": -2.01}, {}):
        assert lee_audit.boundary(p, v, n)["status"] == "report_check_required"


def _native_report(outward, *, heat=20.0, shifted_wall=0.0):
    def flow(phase, amount):
        return f"""
{phase}
Mass Flow Rate [kg/s]
entry {3 * amount}
exit {-outward * amount}
wall {shifted_wall * amount}
Net {(3 - outward + shifted_wall) * amount}
"""

    return (
        flow("mixture", 1)
        + flow("liq", 0)
        + flow("gas", 1)
        + f"""
Total Heat Transfer Rate [W]
entry 10
exit -10
wall {heat}
Net {heat}
"""
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "explained",
        "wrong_native",
        "heat_change",
        "wall_change",
        "turbulence_change",
        "damaged_factor",
        "wrong_source",
        "time_advanced",
        "missing_mixture",
    ],
)
def test_boundary_mismatch_never_becomes_success(monkeypatch, tmp_path, scenario):
    import shutil

    from fluent_cfd.casework import caseio, evidence, runner
    from fluent_cfd.casework.model import Request

    a = _pair(tmp_path, "saved")
    _pair(
        tmp_path,
        "readback",
        omega=1.000000000001 if scenario == "turbulence_change" else 1.0,
        raw=1.5000000001 if scenario == "wrong_source" else 1.5,
    )
    with h5py.File(a[-1], "r+") as f:
        for phase in (1, 2):
            f[f"results/1/phase-{phase}/faces/SV_FLUX/a"][0] = 3.25
        if scenario == "damaged_factor":
            f["results/1/phase-1/faces/SV_DENSITY/b"][1] = 2.001
        if scenario == "missing_mixture":
            del f["results/1/phase-1/faces/SV_FLUX/a"]
    for path, ext in zip((a[1], a[3]), (".cas.h5", ".dat.h5"), strict=True):
        shutil.copyfile(path, tmp_path / ("final" + ext))
    info = caseio.case_info(Path(a[1]))
    clock = caseio.data_info(Path(a[3]), info)
    last = {
        "records": [evidence.flux(_native_report(2.7 if scenario == "wrong_native" else 2.75), info)],
        "fields": {"ranges": {"mass_transfer_raw": {"min": 1.5, "max": 1.5}}},
        "final": clock,
    }
    text = (
        "CFDW_START 0.001 1 0.001\nCFDW_FLUX\n"
        + _native_report(
            3.0,
            heat=19.9 if scenario == "heat_change" else 20.0,
            shifted_wall=0.01 if scenario == "wall_change" else 0.0,
        )
        + "CFDW_END 0.001 1 0.001\nCFDW_SAVED 0.001 1 0.001\n"
    )
    if scenario == "time_advanced":
        text = text.replace("CFDW_END 0.001", "CFDW_END 0.002")
    monkeypatch.setattr(evidence, "session", lambda *args, **kwargs: (text, {}))
    args = (
        tmp_path,
        {"case": info},
        Request(boiling=True),
        {"release": "V221", "mode": "transient"},
        None,
        last,
        tmp_path,
    )
    if scenario == "explained":
        result = runner._readback(*args)
        assert result["review"] == "reconstructed_boundary_flux"
        proof = result["boundary_reconstruction"]
        assert proof["exceeded"]["vapor_kg_s"] == ["Net", "exit"]
        assert proof["comparison"]["ports"]["exit"]["matches_product_faces"] == 2
        assert result["report"]["reconstructed_fluxes"]["mass_kg_s"]["absolute_deltas_kg_s"]["exit"] == 0.25
    else:
        with pytest.raises(ValueError, match="reopen"):
            runner._readback(*args)


@pytest.mark.parametrize("changed", [False, True])
def test_accepted_snapshot_replay_and_authenticated_tables(tmp_path, monkeypatch, changed):
    from fluent_cfd.casework import runner
    from fluent_cfd.casework.replay import replay
    from fluent_cfd.casework.storage import read_json

    saved = _pair(tmp_path, "saved")
    fake_exe = tmp_path / "fluent.exe"
    fake_exe.write_text("inert mock launch receipt")

    def simulated(exe, folder, path, **options):
        job = {"pid": 42, "creation_time_100ns": 123}
        receipt = {
            "argv": [str(exe), "3ddp", "-g", "-t1", "-i", "run.jou"],
            "returncode": 0,
            "error": None,
            "cleanup_verified": True,
            "root_identity": job,
            "observed_processes": [job],
        }
        (folder / "execution.json").write_text(json.dumps(receipt), "ascii")
        (folder / "console.log").write_text("Welcome to ANSYS Fluent 2022 R1", "ascii")
        (folder / "resources.jsonl").write_text('{"phase":"exit","processes":[],"elapsed_s":1}\n', "ascii")
        text = "Build Id: 10213\nCortex Process ID: 42\n"
        outward = 3.0
        if folder.name == "reopen":
            _pair(folder, "readback", step=2, iteration=4)
            text += "CFDW_START 0.002 2 0.001\n"
        else:
            _pair(folder, "initial")
            _pair(folder, "final", step=2, iteration=4)
            if changed:
                outward = 2.9999
                with h5py.File(folder / "final.dat.h5", "r+") as f:
                    for phase in (1, 2):
                        f[f"results/1/phase-{phase}/faces/SV_FLUX/a"][0] = outward + 1
            text += """> /mesh/check
 minimum volume (m3): 0.1666666
 minimum face area (m2): 0.5
Minimum Orthogonal Quality = 0.3
Maximum Aspect Ratio = 2
CFDW_START 0.001 1 0.001
CFDW_BEGIN 0 1 1
  iter continuity x-velocity y-velocity z-velocity energy time/iter
     4     1e-4       2e-5      1e-6  1e-6 1e-7  0:00:00 0
"""
        text += "CFDW_FLUX\n" + _native_report(outward)
        text += "CFDW_END 0.002 2 0.001\nCFDW_SAVED 0.002 2 0.001\n> /exit Transcript Stop Time: mock\n"
        (folder / "fluent.trn").write_text(text, "ascii")
        options["poll"]()

    monkeypatch.setattr(runner, "select_fluent", lambda *a: fake_exe)
    monkeypatch.setattr(runner, "run_fluent", simulated)
    root = tmp_path / "run"
    result = _call([*saved, "--boiling", "--inner", "1", "--steps", "1", "--output", str(root)], "solve")
    assert result["phase_monitor"]["step"] == 2
    assert result["phase_monitor"]["ports"]["exit"]["reverse_faces"] == 1
    assert result["phase_monitor"] == read_json(root / "case-status.json")["phase_monitor"]
    checked = replay(root)
    assert (
        result["status"] == checked["receipt"]["status"] == ("review_required" if changed else "completed")
    )
    if changed:
        assert checked["receipt"]["passed"] is False
        assert checked["receipt"]["review"] == "reconstructed_boundary_flux"
    out = tmp_path / "report"
    report.export(checked, out)
    assert report.verify_report(out, archive=root)["tables_recomputed"]
    data = read_json(out / "analysis.json")
    assert len(data["phase_audit"]["frames"]) == 3
    assert data["phase_audit"]["status"] == ("review_required" if changed else "checked")
    assert data["phase_audit"]["outlet_history"]["exit"]["saved"] == 2
    assert "VOF 回流与 Lee" in (out / "index.html").read_text("utf-8")
    m = read_json(out / "report-manifest.json")
    name = "port-directions.csv"
    path = out / name
    path.write_bytes(path.read_bytes() + b"wrong")
    m["files"][name] = signature(path)
    (out / "report-manifest.json").write_text(json.dumps(m), "ascii")
    with pytest.raises(ValueError, match="Recomputed table"):
        report.verify_report(out, archive=root)
