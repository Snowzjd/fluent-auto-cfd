"""Small synthetic CFF fixtures. This module never opens a real solver."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from auto_cfd import parser
from fluent_cfd.casework import caseio, fields, runner
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.model import Request
from fluent_cfd.casework.replay import replay
from fluent_cfd.casework.storage import signature


def _string(group, key, text):
    group.create_dataset(key, data=np.array([text.encode("ascii")]))


def _vector(group, path, values):
    v = group.create_dataset(path, data=values)
    v.attrs["minId"] = [1]
    v.attrs["maxId"] = [len(values)]
    return v


def cas(folder, stem="source", *, variant="", release="22.1 Build 10213"):
    p = folder / (stem + ".cas.h5")
    with h5py.File(p, "w") as f:
        settings = f.create_group("settings")
        _string(settings, "Origin", "ANSYS_FLUENT " + release)
        _string(
            settings,
            "Rampant Variables",
            """(37 (
(rp-seg? #f)
(rp-unsteady? #t)
(rf-energy? #t)
(sg-mphase? #f)
(case-config ((rp-seg? . #t) (rp-3d? . #f) (rp-unsteady? . #f) (rf-energy? . #f) (sg-mphase? . #f)))
(pressure/relax 0.3)
(mom/relax 0.7)
(physical-time-step 1.)
(max-iterations-per-step 20)
(flow/scheme 20)
(residuals/print? #t)
(monitor/commands ())
(udf/libname ())
(udf/compile/files ())
(materials ((air fluid)))
(operating-pressure 101325)
(gravity? #f)
(domains (((1 geom-domain mixture) (material . air))))
"""
            + variant
            + "\n))",
        )
        _string(settings, "Domain Variables", "(64 ())")
        _string(
            settings,
            "Thread Variables",
            """(39 (1 fluid duct 1)(
 (material . air)
))
(39 (2 velocity-inlet inlet 1)(
 (speed (constant . 1.0))
))
(39 (3 pressure-outlet outlet 1)(
 (pressure (constant . 0))
))
(39 (4 wall walls 1)(
 (material . aluminum)
))""",
        )
        mesh = f.create_group("meshes/1")
        for key, n in {"cellCount": 1, "faceCount": 4, "nodeCount": 4, "dimension": 2}.items():
            mesh.attrs[key] = [n]
        _vector(mesh, "nodes/coords/1", np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
        for k in ("id", "minId", "maxId"):
            mesh.create_dataset("cells/zoneTopology/" + k, data=[1])
        mesh.create_dataset("cells/partition/1", data=[1])
        mesh.create_dataset("faces/zoneTopology/id", data=[2, 3, 4])
        _vector(mesh, "faces/c0/1", [1] * 4)
        mesh.create_dataset("faces/nodes/1/nnodes", data=[2] * 4)
        mesh.create_dataset("faces/nodes/1/nodes", data=[1, 2, 2, 3, 3, 4, 4, 1])
    return p


def dat(folder, stem="source", *, iteration=0, old=""):
    p = folder / (stem + ".dat.h5")
    with h5py.File(p, "w") as f:
        settings = f.create_group("settings")
        _string(settings, "Origin", "ANSYS_FLUENT 22.1 Build 10213")
        _string(settings, "Case File", stem + ".cas.h5")
        _string(
            settings,
            "Data Variables",
            f"""(37 (
(flow-time 0)
(time-step 0)
(autosave/solution-points ({old}({iteration} (unsteady? . #f) (flow-time . 0) (time-step . 0) (case-file . "{stem}") (data-file . "{stem}.dat.h5") (crank-angle . 0.))))
))""",
        )
        cells = f.create_group("results/1/phase-1/cells")
        for k, v in {"SV_P": 12.0, "SV_U": 1.0, "SV_V": 0.0}.items():
            _vector(cells, k + "/1", [v])
    return p


@pytest.mark.parametrize("duration", [None, 0.00095])
def test_resume_reserves_nominal_steps_after_adaptive_pause(monkeypatch, tmp_path, duration):
    from fluent_cfd.casework import model
    from fluent_cfd.casework.replay import resume

    info = {**caseio.case_info(cas(tmp_path)), "mode": "transient"}
    req = Request(
        steps=10 if duration is None else None,
        adaptive=True,
        dt=0.0001,
        max_steps=15,
        duration_s=duration,
        checkpoint=1,
    )
    plan = model.resolve(req, info, has_data=True)
    checked = {
        "root": tmp_path,
        "receipt": {"status": "paused", "completed": 7, "physical_steps": 10, "manifest_sha256": "c" * 64},
        "bundle": {"request": req.model_dump(), "udf": None, "plan": plan},
        "manifest": {
            "checkpoint": "part-0007",
            "files": {"part-0007/final.cas.h5": "a" * 64, "part-0007/final.dat.h5": "b" * 64},
        },
        "next": model.Control(subdivisions=4, inner=20).model_dump(),
    }
    monkeypatch.setattr(runner, "run", lambda *a, **k: k["req"])
    continuation = resume(checked, tmp_path / "resumed")
    restored = model.resolve(continuation, info, has_data=True, restart={"time_s": 0.0007})
    assert restored["total"] == 3 and continuation.max_steps == 5
    assert restored["initial_control"]["subdivisions"] == 4
    _, applied, count = model.segment(
        continuation, restored, model.Control(**restored["initial_control"]), 0, 0
    )
    assert count == 1 and applied.subdivisions == 2
    assert model.elapsed(restored, 3) == pytest.approx(0.0003 if duration is None else 0.00025)


def test_compact_case_and_data_inventory(tmp_path):
    p = cas(tmp_path)
    d = dat(tmp_path)
    item = caseio.inspect(p, d)
    info = item["case"]
    assert info["dimension"] == 2 and not info["energy"] and info["mode"] == "steady"
    assert not info["blocked"]
    assert fields.measures(p, info) == pytest.approx([1.0])
    assert fields.audit(p, d, info)["ranges"]["pressure_pa"]["min"] == 12.0
    assert caseio.open_ports(info) == ["inlet", "outlet"]
    with pytest.raises(ValueError, match="SHA-256"):
        caseio.inspect(p, d, sha256_case="0" * 64)


def test_pair_uses_internal_data_identity_before_external_basename(tmp_path):
    p = cas(tmp_path, "original")
    old = (
        '(5 (unsteady? . #f) (flow-time . 0) (time-step . 0) (case-file . "input.cas") '
        '(data-file . "input.dat.h5") (data-imported? . #t)) '
    )
    d = dat(tmp_path, "original", iteration=160, old=old)
    renamed = d.rename(tmp_path / "input.dat.h5")
    assert caseio.inspect(p, renamed)["restart"]["iteration"] == 160
    p = p.rename(tmp_path / "input.cas.h5")
    with pytest.raises(ValueError, match="another Case name"):
        caseio.inspect(p, renamed)
    assert caseio.inspect(p, renamed, allow_renamed=True)["renamed_pair"]


@pytest.mark.parametrize("change", ["nodes", "faces", "boundary", "material", "gravity"])
def test_locked_case_guard_rejects_mutation(change, tmp_path):
    p = cas(tmp_path)
    before = caseio.case_info(p)
    with h5py.File(p, "r+") as f:
        if change == "nodes":
            f["meshes/1/nodes/coords/1"][0, 0] = 0.1
        elif change == "faces":
            f["meshes/1/faces/nodes/1/nodes"][0] = 3
        else:
            key = "settings/" + ("Thread" if change == "boundary" else "Rampant") + " Variables"
            old, new = {
                "boundary": (b". 1.0", b". 2.0"),
                "material": (b"air fluid", b"oil fluid"),
                "gravity": (b"gravity? #f", b"gravity? #t"),
            }[change]
            f[key][0] = f[key][0].replace(old, new)
    with pytest.raises(ValueError, match="Protected Case changed"):
        caseio.guard(before, caseio.case_info(p), mode="steady")


def test_retained_partition_not_part_of_geometry(tmp_path):
    p = cas(tmp_path)
    before = caseio.case_info(p)
    with h5py.File(p, "r+") as f:
        f["meshes/1/cells/partition/1"][0] = 4
    caseio.guard(before, caseio.case_info(p), mode="steady")


@pytest.mark.parametrize("option", ["(sg-dynmesh? #t)", "(adapt/dynamic? #t)", "(autosave/frequency/data 1)"])
def test_unsupported_cases_never_start(tmp_path, option):
    p = cas(tmp_path, variant=option)
    assert caseio.case_info(p)["blocked"]
    with pytest.raises(ValueError, match="Unsupported"):
        runner.preview(p, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_no_external_hdf_link(tmp_path):
    p = cas(tmp_path)
    with h5py.File(p, "r+") as f:
        f["meshes/1/shortcut"] = h5py.ExternalLink("missing.h5", "/")
    with pytest.raises(ValueError, match="nonlocal"):
        caseio.case_info(p)


def test_nonfinite_cell_values_rejected(tmp_path):
    p = cas(tmp_path)
    d = dat(tmp_path)
    with h5py.File(d, "r+") as f:
        f["results/1/phase-1/cells/SV_U/1"][0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        fields.audit(p, d, caseio.case_info(p))


_FLUX = """
CFDW_FLUX
 Mass Flow Rate [kg/s]
--------- ---------
inlet 1.0
outlet -1.0
walls 0
----- -----
Net 0
Area-Weighted Average
Static Pressure [Pa]
-------- ------
inlet 10.2
Area-Weighted Average
Static Pressure [Pa]
-------- ------
outlet 0
CFDW_END 0 0 1
CFDW_SAVED 0 0 1
> /exit Transcript Stop Time: synthetic
"""


def _fake_solver(exe, folder, path, **options):
    # Fixture preserves native headers to test the replay parser, never runs the journal.
    assert path.name == "run.jou"
    job = {"pid": 42, "creation_time_100ns": 123}
    receipt = {
        "argv": [str(exe), "2ddp", "-g", "-t1", "-i", "run.jou"],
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
    if folder.name == "reopen":
        cas(folder, "readback")
        dat(folder, "readback", iteration=2)
        text += "CFDW_START 0 0 1\n"
    else:
        cas(folder, "initial")
        dat(folder, "initial")
        cas(folder, "final")
        dat(folder, "final", iteration=2)
        text += """> /mesh/check
 minimum volume (m3): 1
 minimum face area (m2): 1
Minimum Orthogonal Quality = 1
Maximum Aspect Ratio = 1
CFDW_START 0 0 1
CFDW_BEGIN 0 2 1
  iter continuity x-velocity y-velocity time/iter
     1     1e-2       2e-3      1e-5    0:00:01 1
     2     1e-3       2e-4      1e-6    0:00:00 0
"""
    (folder / "fluent.trn").write_text(text + _FLUX, "ascii")
    options["poll"]()


def fixture_run(tmp_path, monkeypatch):
    exe = tmp_path / "fluent.exe"
    exe.write_text("fixture marker only")
    raw = tmp_path / "原始 case"
    raw.mkdir()
    case = cas(raw)
    before = case.read_bytes()
    monkeypatch.setattr(runner, "select_fluent", lambda exe_path, version: exe)
    monkeypatch.setattr(runner, "run_fluent", _fake_solver)
    root = tmp_path / "run"
    result = runner.run(case, root, req=Request(iterations=2))
    assert case.read_bytes() == before
    assert result["status"] == "completed" and result["reopened"]
    monkeypatch.setattr(
        runner, "run_fluent", lambda *a, **kw: pytest.fail("offline action launched a solver")
    )
    return root, result


@pytest.mark.parametrize("changed", [False, True])
def test_loaded_data_is_bound_to_the_original_primary_fields(tmp_path, monkeypatch, changed):
    exe = tmp_path / "fluent.exe"
    exe.write_text("fixture marker only")
    monkeypatch.setattr(runner, "select_fluent", lambda exe_path, version: exe)
    monkeypatch.setattr(runner, "run_fluent", _fake_solver)
    case = cas(tmp_path)
    data = dat(tmp_path)
    root = tmp_path / "run"
    if changed:
        with h5py.File(data, "r+") as f:
            f["results/1/phase-1/cells/SV_P/1"][0] += 1.0
        with pytest.raises(ValueError, match="pressure_pa"):
            runner.run(case, root, data=data, req=Request(iterations=2))
        assert not (root / "case-manifest.json").exists()
    else:
        runner.run(case, root, data=data, req=Request(iterations=2))
        assert replay(root)["parts"][0]["import_field_error"]["pressure_pa"] == 0.0


def test_portable_replay_report_and_tamper(tmp_path, monkeypatch):
    root, result = fixture_run(tmp_path, monkeypatch)
    moved = tmp_path / "migrated"
    shutil.copytree(root, moved)
    checked = replay(moved, expected=result["manifest_sha256"])
    assert checked["receipt"]["integrity"] == "pinned"
    assert checked["receipt"]["verified"] and not checked["receipt"]["solver_started"]
    out = tmp_path / "report"
    args = parser().parse_args(["case", "report", str(moved), "--output", str(out), "--cell-csv"])
    assert invoke(args)["status"] == "exported"
    assert (out / "cells.csv").is_file() and "稳态计算" in (out / "index.html").read_text("utf-8")
    path = moved / "part-0001/run.jou"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        replay(moved)
    manifest = json.loads((moved / "case-manifest.json").read_text("utf-8"))
    manifest["files"]["part-0001/run.jou"] = signature(path)
    (moved / "case-manifest.json").write_text(json.dumps(manifest), "ascii")
    with pytest.raises(ValueError, match="Journal"):
        replay(moved)


@pytest.mark.parametrize("name", ["monitors.csv", "cells.csv", "index.html", "analysis.json"])
def test_report_authentication_and_source_bound_replay(tmp_path, monkeypatch, name):
    root, result = fixture_run(tmp_path, monkeypatch)
    out = tmp_path / "report"

    def cli(*args):
        return invoke(parser().parse_args(["case", *map(str, args)]))

    exported = cli("report", root, "--output", out, "--cell-csv")
    digest = exported["report_sha256"]
    assert cli("verify-report", out, "--report-sha256", digest)["report_integrity"] == "pinned"
    audit = cli("verify-report", out, "--archive", root, "--manifest-sha256", result["manifest_sha256"])
    assert audit["tables_recomputed"] and audit["archive_replayed"] and not audit["solver_started"]
    with pytest.raises(ValueError, match="another Case"):
        cli("verify-report", out, "--manifest-sha256", "0" * 64)
    target = out / name
    if name == "analysis.json":
        obj = json.loads(target.read_text("utf-8"))
        obj["iterations"] += 1
        target.write_text(json.dumps(obj), "ascii")
    else:
        target.write_bytes(target.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="SHA-256"):
        cli("verify-report", out)
    manifest = out / "report-manifest.json"
    m = json.loads(manifest.read_text("utf-8"))
    m["files"][name] = signature(target)
    manifest.write_text(json.dumps(m), "ascii")
    with pytest.raises(ValueError, match="SHA-256"):
        cli("verify-report", out, "--report-sha256", digest)
    with pytest.raises(ValueError, match="differs|differ"):
        cli("verify-report", out, "--archive", root)


def test_report_plots_and_unexpected_file(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    root, _ = fixture_run(tmp_path, monkeypatch)
    out = tmp_path / "report"
    result = invoke(parser().parse_args(["case", "report", str(root), "--output", str(out), "--plots"]))
    assert "residuals.png" in result["images"]
    args = parser().parse_args(["case", "verify-report", str(out), "--archive", str(root)])
    assert invoke(args)["image_check"] == "hashes_only"
    (out / "extra.html").write_text("extra")
    with pytest.raises(ValueError, match="unexpected"):
        invoke(args)


def test_no_optional_missing_hash_in_manifest(tmp_path, monkeypatch):
    root, _ = fixture_run(tmp_path, monkeypatch)
    p = root / "case-manifest.json"
    m = json.loads(p.read_text("utf-8"))
    m["files"]["part-0001/console.log"] = None
    p.write_text(json.dumps(m), "ascii")
    with pytest.raises(ValueError, match="checksum"):
        replay(root)


def test_precise_clock_marker_is_bound_to_journals_and_v1_replay(tmp_path, monkeypatch):
    root, _ = fixture_run(tmp_path, monkeypatch)
    request = root / "case-request.json"
    index = root / "case-manifest.json"
    bundle = json.loads(request.read_text(encoding="utf-8"))
    manifest = json.loads(index.read_text(encoding="utf-8"))
    assert bundle["clock_format"] == "scheme-readable"

    def rewrite_bundle():
        request.write_text(json.dumps(bundle), encoding="utf-8")
        manifest["files"][request.name] = signature(request)
        index.write_text(json.dumps(manifest), encoding="utf-8")

    for name in ("part-0001/run.jou", "reopen/run.jou"):
        assert b"CFDW_START ~s ~a ~s~%" in (root / name).read_bytes()

    bundle["clock_format"] = "unsafe"
    rewrite_bundle()
    with pytest.raises(ValueError, match="Journal clock"):
        replay(root)
    del bundle["clock_format"]
    rewrite_bundle()
    with pytest.raises(ValueError, match="Journal"):
        replay(root)
    # Earlier v1 archives used display precision for all three markers.
    for name in ("part-0001/run.jou", "reopen/run.jou"):
        file = root / name
        file.write_bytes(file.read_bytes().replace(b"~s ~a ~s~%", b"~a ~a ~a~%"))
        manifest["files"][name] = signature(file)
    rewrite_bundle()
    assert replay(root)["receipt"]["verified"]


def test_no_manifest_traversal(tmp_path, monkeypatch):
    root, _ = fixture_run(tmp_path, monkeypatch)
    p = root / "case-manifest.json"
    m = json.loads(p.read_text("utf-8"))
    m["files"]["../fluent.exe"] = "0" * 64
    p.write_text(json.dumps(m), "ascii")
    with pytest.raises(ValueError, match="Unsafe"):
        replay(root)


def test_steady_snapshot_renders_without_fluid_leak(tmp_path, monkeypatch):
    from fluent_cfd.casework.report import export

    root, _ = fixture_run(tmp_path, monkeypatch)
    result = export(replay(root), tmp_path / "plots", plots=True)
    assert "pressure_pa.png" in result["images"] and "streamlines.png" in result["images"]
    assert not result["plot_warnings"]
    assert "data:image/png;base64," in (tmp_path / "plots" / "index.html").read_text("utf-8")


def test_initial_explicit_v221_coupled_conversion_only(tmp_path):
    original = dict(caseio.case_info(cas(tmp_path)), scheme=24)
    converted = dict(original, mode="transient", scheme=20)
    plan = {"convert": True, "mode": "transient"}
    runner._guard_pair(original, converted, plan, "initial")
    assert original["scheme"] == 24
    runner._guard_pair(converted, converted, plan, "final")
    runner._guard_pair(converted, converted, plan, "readback")
    with pytest.raises(ValueError, match="scheme"):
        caseio.guard(original, converted, mode="transient")
    for stage in ("final", "readback"):
        with pytest.raises(ValueError, match="scheme"):
            runner._guard_pair(original, converted, plan, stage)
        with pytest.raises(ValueError, match="scheme"):
            runner._guard_pair(converted, dict(converted, scheme=24), plan, stage)
    with pytest.raises(ValueError, match="scheme"):
        runner._guard_pair(original, converted, dict(plan, convert=False), "initial")
    for change in (
        {"mode": "transient"},
        {"scheme": 22},
        {"release": "V231"},
        {"build": 10212},
        {"phases": {"model": "vof"}},
        {"format": "legacy"},
    ):
        with pytest.raises(ValueError, match="scheme"):
            runner._guard_pair(dict(original, **change), converted, plan, "initial")
    for change in (
        {"mode": "steady"},
        {"scheme": 21},
        {"build": 99},
        {"energy": True},
        {"blocked": ["unsupported"]},
        {"zones": []},
        {"geometry_sha256": "changed"},
        {"physics_sha256": "changed"},
        {"boundary_sha256": "changed"},
    ):
        with pytest.raises(ValueError, match="Protected Case"):
            runner._guard_pair(original, dict(converted, **change), plan, "initial")


def _coupled_fixture(path, scale=1.0):
    with h5py.File(path, "r+") as f:
        settings = f["settings"]
        text = settings["Rampant Variables"][0].decode("ascii").replace("(rp-seg? #f)", "(rp-seg? #t)")
        text = text.replace(
            "(flow/scheme 20)",
            "(flow/scheme 24)\n(pseudo-transient-formulation? #t)\n(pseudo-auto-time-step? #t)\n"
            f"(pseudo/autotime-lscale-option 1)\n(pseudo-auto-time-step-scale-factor {scale})",
        )
        del settings["Rampant Variables"]
        _string(settings, "Rampant Variables", text)
    return path


def _coupled_run(tmp_path, monkeypatch, *, pause=False, corrupt=None, adaptive=True):
    """Four actual iteration rows per native segment, one flux report."""
    exe = tmp_path / "fluent.exe"
    exe.write_text("fixture only")
    case = _coupled_fixture(cas(tmp_path))
    data = dat(tmp_path)
    scales = []

    def simulated(exe, folder, path, **options):
        if pause and not scales:
            (folder.parent / "pause.req").write_text("pause", "ascii")
        _fake_solver(exe, folder, path, **options)
        if folder.name == "reopen":
            _coupled_fixture(folder / "readback.cas.h5", 0.3 if corrupt == "readback" else scales[-1])
            dat(folder, "readback", iteration=4 * len(scales))
            return
        commands = path.read_text("ascii").splitlines()
        values = [line.split()[-1] for line in commands if line.startswith("/solve/set/pseudo-time-")]
        assert len(values) == int(adaptive)
        scale = float(values[0]) if adaptive else 1.0
        offset = 4 * len(scales)
        scales.append(scale)
        _coupled_fixture(folder / "initial.cas.h5", 0.3 if corrupt == "initial" else scale)
        _coupled_fixture(folder / "final.cas.h5", 0.3 if corrupt == "final" else scale)
        dat(folder, "initial", iteration=offset)
        dat(folder, "final", iteration=offset + 4)
        trn = folder / "fluent.trn"
        text = trn.read_text("ascii").split("CFDW_BEGIN")[0]
        text += "CFDW_BEGIN 0 4 1\n  iter continuity x-velocity y-velocity time/iter\n"
        for i in range(1, 5):
            text += f"     {offset + i} 1e-2 2e-3 1e-5 0:00:01 {4 - i}\n"
        trn.write_text(text + _FLUX, "ascii")

    monkeypatch.setattr(runner, "select_fluent", lambda exe_path, version: exe)
    monkeypatch.setattr(runner, "run_fluent", simulated)
    root = tmp_path / "coupled"
    req = Request(iterations=12, every=4, checkpoint=4, adaptive=adaptive)
    before = signature(case), signature(data)
    result = runner.run(case, root, data=data, req=req)
    assert (signature(case), signature(data)) == before
    return root, result, scales


@pytest.mark.parametrize("stage", ["initial", "final", "readback"])
def test_pseudo_scale_must_match_at_every_save(tmp_path, monkeypatch, stage):
    with pytest.raises(ValueError, match="Saved pseudo-time scale"):
        _coupled_run(tmp_path, monkeypatch, corrupt=stage)
    assert not (tmp_path / "coupled" / "case-manifest.json").exists()


def test_coupled_auto_replay_tables_and_tamper(tmp_path, monkeypatch):
    import csv

    from fluent_cfd.casework.report import export, verify_report

    root, result, scales = _coupled_run(tmp_path, monkeypatch)
    assert scales == [1.0, 0.5, 0.25] and result["reopened"]
    assert result["pseudo_time"]["last_scale"] == 0.25 and not result["residual_target_last"]
    checked = replay(root, expected=result["manifest_sha256"])
    assert checked["manifest"]["readback"]["pseudo_time"]["scale"] == 0.25
    assert checked["receipt"]["final"]["time_s"] == 0
    assert checked["receipt"]["saved_iterations"] == 12
    out = tmp_path / "review"
    exported = export(checked, out, plots=True)
    assert "pseudo-time.png" in exported["images"] and "time-step.png" not in exported["images"]
    with (out / "monitors.csv").open(encoding="utf-8-sig", newline="") as f:
        monitors = list(csv.DictReader(f))
    assert all(row["dt"] == "" for row in monitors)
    assert [float(row["pseudo_scale"]) for row in monitors] == scales
    assert "pseudo_scale" in (out / "controls.csv").read_text("utf-8-sig")
    assert "pseudo_length_option" in (out / "checkpoints.csv").read_text("utf-8-sig")
    assert "稳态耦合" in (out / "index.html").read_text("utf-8")
    assert verify_report(out, archive=root)["tables_recomputed"]
    manifest = checked["manifest"]
    manifest["attempts"][1]["controls"]["pseudo_scale"] = 0.75
    (root / "case-manifest.json").write_text(json.dumps(manifest), "ascii")
    with pytest.raises(ValueError, match="accepted solve segment"):
        replay(root)


def test_coupled_pause_preserves_next_scale_and_original_lower_bound(tmp_path, monkeypatch):
    from fluent_cfd.casework.replay import resume

    root, result, scales = _coupled_run(tmp_path, monkeypatch, pause=True)
    assert result["status"] == "paused" and scales == [1.0]
    paused = replay(root)
    assert paused["next"]["pseudo_scale"] == 0.5
    with pytest.raises(ValueError, match="steady pause"):
        resume(paused, dry_run=True, dt=0.1)
    preview = resume(paused, dry_run=True)
    assert "time_window" not in preview
    assert preview["plan"]["initial_control"]["pseudo_scale"] == 0.5
    second = tmp_path / "continued"
    resumed = resume(paused, second, plan_sha256=preview["plan_sha256"])
    assert scales == [1.0, 0.5, 0.25]
    assert resumed["final"]["iteration"] == 12 and resumed["pseudo_time"]["minimum"] == 0.0625
    checked = replay(second)
    from fluent_cfd.casework.replay import verify_parent
    assert verify_parent(checked, root)["parent_verified"]
    link = checked["bundle"]["request"]["pseudo_resume"]
    assert link["parent_manifest_sha256"] == paused["receipt"]["manifest_sha256"]


def test_coupled_fixed_v1_without_pseudo_fields_still_replays(tmp_path, monkeypatch):
    root, _, scales = _coupled_run(tmp_path, monkeypatch, adaptive=False)
    assert scales == [1.0, 1.0, 1.0]
    request = root / "case-request.json"
    old = json.loads(request.read_text("utf-8"))
    old["source"]["case"].pop("pseudo_time")
    request.write_text(json.dumps(old), "ascii")
    path = root / "case-manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["files"][request.name] = signature(request)
    path.write_text(json.dumps(manifest), "ascii")
    checked = replay(root)
    assert checked["receipt"]["verified"] and "pseudo_scale" not in checked["next"]


def _transient_pair(folder, stem, clock, *, total_mode=False):
    method = "#f" if total_mode else "#t"
    extra = (
        f"(time/adaptive/dt-timestep-based? {method})\n(time/duration-option 0)\n"
        "(time/adaptive/dt-method 0)\n(time-end 0.0345)\n(time/total-timesteps 999)\n"
        "(time/incremental-time 1000.)\n(max-flow-time 0.01)\n(number-of-time-steps 1)"
    )
    case = cas(folder, stem, variant=extra)
    with h5py.File(case, "r+") as f:
        settings = f["settings"]
        raw = settings["Rampant Variables"][0].decode("ascii")
        del settings["Rampant Variables"]
        raw = raw.replace("(rp-unsteady? . #f)", "(rp-unsteady? . #t)")
        raw = raw.replace("(physical-time-step 1.)", f"(physical-time-step {clock['dt']})")
        _string(settings, "Rampant Variables", raw)
    data = dat(folder, stem, iteration=clock["iteration"])
    with h5py.File(data, "r+") as f:
        settings = f["settings"]
        raw = settings["Data Variables"][0].decode("ascii")
        del settings["Data Variables"]
        raw = raw.replace("(unsteady? . #f)", "(unsteady? . #t)")
        raw = raw.replace("(time-step 0)", f"(time-step {clock['step']})\n(physical-time-step {clock['dt']})")
        raw = raw.replace("(time-step . 0)", f"(time-step . {clock['step']})")
        raw = raw.replace("(flow-time 0)", f"(flow-time {clock['time']})")
        raw = raw.replace("(flow-time . 0)", f"(flow-time . {clock['time']})")
        _string(settings, "Data Variables", raw)
    return case, data


def _install_clock_solver(tmp_path,monkeypatch, *, total_mode, pause):

    clock = {"time": 0.032, "step": 32, "iteration": 1020, "dt": 0.001}
    case, data = _transient_pair(tmp_path, "source", clock, total_mode=total_mode)
    exe = tmp_path / "fluent.exe"
    exe.write_text("fixture only")

    def fake(exe, folder, path, **options):
        if pause and clock["step"] == 32:
            (folder.parent / "pause.req").write_text("pause", "ascii")
        _fake_solver(exe, folder, path, **options)
        trn = folder / "fluent.trn"
        transcript = trn.read_text("ascii").split("CFDW_START")[0]

        def marker(label):
            return f"CFDW_{label} {clock['time']} {clock['step']} {clock['dt']}\n"

        if folder.name == "reopen":
            _transient_pair(folder, "readback", clock)
            transcript += marker("START") + _FLUX.split("CFDW_END")[0] + marker("END")
        else:
            commands = path.read_text("ascii").splitlines()
            clock["dt"] = float(
                next(line for line in commands if line.startswith("/solve/set/time-step ")).split()[-1]
            )
            _transient_pair(folder, "initial", clock)
            transcript += marker("START")
            count = sum("/solve/dual-time-iterate 1 1" in line for line in commands)
            assert count >= 1
            for i in range(count):
                transcript += f"CFDW_BEGIN {i} 1 1\n  iter continuity x-velocity y-velocity time/iter\n"
                clock["iteration"] += 1
                clock["time"] += clock["dt"]
                clock["step"] += 1
                transcript += f"     {clock['iteration']} 1e-5 2e-5 3e-5 0:00:01 0\n"
                transcript += _FLUX.split("CFDW_END")[0] + marker("END")
            _transient_pair(folder, "final", clock)
        trn.write_text(transcript + marker("SAVED") + "> /exit Transcript Stop Time: synthetic\n", "ascii")

    monkeypatch.setattr(runner, "select_fluent", lambda exe_path, version: exe)
    monkeypatch.setattr(runner, "run_fluent", fake)
    return case, data, clock


@pytest.mark.parametrize(
    "total_mode,pause,explicit",
    [(True, False, False), (True, True, False), (False, False, False),
     (True, False, True), (True, True, True)],
)
def test_auto_time_source_controls_pause_replay_and_report(tmp_path, monkeypatch, total_mode, pause, explicit):
    from fluent_cfd.casework.replay import resume
    from fluent_cfd.casework.report import export, verify_report

    case,data,clock=_install_clock_solver(tmp_path, monkeypatch, total_mode=total_mode,pause=pause)
    root = tmp_path / "run"
    opts = ["--case", str(case), "--data", str(data), "--auto-time", "--inner", "1", "--checkpoint", "2"]
    if explicit:
        opts += ["--end-time", "0.0345"]
    preview = invoke(parser().parse_args(["case", "plan", *opts, "--output", str(tmp_path / "preview")]))
    assert preview["plan"]["auto_time"]["retries"] == 1
    pin = preview["plan_sha256"]
    result = invoke(parser().parse_args(["case", "solve", *opts, "--plan-sha256", pin, "--output", str(root)]))
    checked = replay(root, expected=result["manifest_sha256"], plan_expected=pin)
    assert checked["receipt"]["plan_sha256"] == pin == result["plan_sha256"]
    assert checked["receipt"]["verified"]
    if pause:
        assert result["status"] == "paused" and not result["auto_time"]["window_reached"]
        root = tmp_path / "continued"
        result = resume(checked, root)
        checked = replay(root, expected=result["manifest_sha256"])
        assert checked["bundle"]["source"]["case"]["time_controls"]["duration_mode"] == "incremental_steps"
        assert checked["bundle"]["plan"]["auto_time"]["origin"] == ("specified_end_time" if explicit else "case_end_time")
        assert result["final"]["step"] == 35 and clock["dt"] == pytest.approx(0.0005)
    assert result["status"] == "completed" and result["auto_time"]["window_reached"]
    assert result["final"]["time_s"] == pytest.approx(0.0345 if total_mode else 0.033)
    assert result["auto_time"]["native_goal_reached"] is (True if total_mode and not explicit else None)
    out = tmp_path / "report"
    export(checked, out)
    assert verify_report(out, archive=root)["tables_recomputed"]
    text = (out / "index.html").read_text("utf-8")
    assert "自动时间计划" in text
    if not total_mode:
        assert "已完成短试算" in text
    bundle = root / "case-request.json"
    raw = json.loads(bundle.read_text("utf-8"))
    raw["plan"]["auto_time"]["window_end_s"] += 1
    bundle.write_text(json.dumps(raw), "ascii")
    mp = root / "case-manifest.json"
    m = json.loads(mp.read_text("utf-8"))
    m["files"][bundle.name] = signature(bundle)
    mp.write_text(json.dumps(m), "ascii")
    with pytest.raises(ValueError, match="solve plan"):
        replay(root)
