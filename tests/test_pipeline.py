import json
from pathlib import Path, PurePosixPath
import shlex
from types import SimpleNamespace

import pytest

import auto_cfd
from fluent_cfd import checks, environment, pipeline, results, runtime
from fluent_cfd.adapters import v221
from fluent_cfd.physics.case import load_case

from test_mesh_check import transcript as double_pipe_mesh_transcript


_GIB = 1024**3
_MESH_REPORT = '''> /file/read-case "../input.msh"
Reading "../input.msh"...
 8 nodes.
 1 hex cells, zone 1.
 6 wall faces, zone 2.
Done.
> /mesh/check
 x-coordinate: min (m) = 0, max (m) = 1
 y-coordinate: min (m) = 0, max (m) = 1
 z-coordinate: min (m) = 0, max (m) = 1
 minimum volume (m3): 1
 total volume (m3): 1
Done.
> /mesh/quality
Minimum Orthogonal Quality = 0.5
> /define/boundary-conditions/list-zones
1 flow fluid air cell
2 boundary wall air face
> /exit yes
'''


def _capacity(physical=8, commit=8, disk=20):
    return dict(available_physical_bytes=int(physical * _GIB),
                available_commit_bytes=int(commit * _GIB), free_disk_bytes=int(disk * _GIB))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _unexpected_native(*args, **kwargs):
    pytest.fail("An offline pipeline test unexpectedly attempted to launch Fluent")


@pytest.fixture
def local_inputs(tmp_path, monkeypatch):
    launcher = tmp_path / "Fluent dummy" / "fluent.exe"
    launcher.parent.mkdir()
    launcher.write_bytes(b"test launcher identity")
    source = tmp_path / "mesh with spaces.msh"
    source.write_bytes(b'(0 "Fluent fixture")\n(2 3)\n(10 (0 1 8 0 3))\n')
    monkeypatch.setattr(pipeline, "select_fluent", lambda *args: launcher)
    monkeypatch.setattr(runtime, "_resource_snapshot", lambda directory: _capacity())
    monkeypatch.setattr(results, "run_fluent", _unexpected_native)
    return SimpleNamespace(mesh=source, root=tmp_path / "new run root", launcher=launcher)


def _stub_fluent(monkeypatch, reports):
    stages = []

    def simulate(exe, directory, journal, **limits):
        stage = directory.name
        if stage not in reports:
            pytest.fail(f"Unexpected pipeline launch for {stage}")
        stages.append(stage)
        report = reports[stage]
        identity = {"pid": 100 + len(stages), "creation_time_100ns": 200 + len(stages)}
        (directory / "console.log").write_text("Welcome to ANSYS Fluent 2022 R1\n", encoding="utf-8")
        (directory / "fluent.trn").write_text(
            "Build Id: 10213\nCortex Process ID: 100\n" + report + "Transcript Stop Time: fixture\n",
            encoding="utf-8",
        )
        (directory / "resources.jsonl").write_text("{}\n", encoding="utf-8")
        results.document(directory / "execution.json", {
            "returncode": 0,
            "error": None,
            "cleanup_verified": True,
            "root_identity": identity,
            "observed_processes": [identity, {"pid":100,"creation_time_100ns":201}],
        })

    monkeypatch.setattr(results, "run_fluent", simulate)
    return stages


def _command(inputs, action):
    return [action, "--mesh", str(inputs.mesh), "--out-root", str(inputs.root)]


def test_discover_and_preflight_are_offline(local_inputs, monkeypatch, capsys):
    installation = {"executable": str(local_inputs.launcher), "version": "V221"}
    monkeypatch.setattr(environment, "discover", lambda: [installation])
    assert auto_cfd.main(["discover"]) == 0
    assert json.loads(capsys.readouterr().out) == {"installations": [installation]}

    checksum = results.digest(local_inputs.mesh)
    assert auto_cfd.main(_command(local_inputs, "preflight") + ["--sha256", checksum]) == 0
    observed = json.loads(capsys.readouterr().out)
    assert observed["mesh"]["sha256"] == checksum
    assert observed["solver_sha256"] == results.digest(local_inputs.launcher)
    assert observed["license"] == "not_checked_offline"
    assert observed["case"] is None
    assert observed["resources"]["minimum_bytes"]["available_physical_bytes"] == 6 * _GIB
    assert not local_inputs.root.exists()


@pytest.mark.parametrize(("options", "message"), [
    (["--version", "V251"], "Only the V221"),
    (["--sha256", "f" * 64], "expected value"),
])
def test_preflight_checks_pinned_inputs(local_inputs, capsys, options, message):
    assert auto_cfd.main(_command(local_inputs, "preflight") + options) == 1
    assert message in json.loads(capsys.readouterr().err)["error"]
    assert not local_inputs.root.exists()


def test_cli_rejects_nonfinite_timeout_before_allocating_run(local_inputs, capsys):
    assert auto_cfd.main(_command(local_inputs, "run") + ["--timeout", "nan"]) == 1
    assert "positive finite" in json.loads(capsys.readouterr().err)["error"]
    assert not local_inputs.root.exists()


def test_cli_validate_mesh_reuses_verified_cache(local_inputs, monkeypatch, capsys):
    stages = _stub_fluent(monkeypatch, {"mesh": _MESH_REPORT})
    assert auto_cfd.main(_command(local_inputs, "validate-mesh")) == 0
    fresh = json.loads(capsys.readouterr().out)
    assert fresh["mesh_reused"] is False
    assert fresh["license"] == "solver_execution_observed"
    assert auto_cfd.main(_command(local_inputs, "validate-mesh")) == 0
    cached = json.loads(capsys.readouterr().out)
    assert cached["run_id"] != fresh["run_id"]
    assert cached["mesh_reused"] is True
    assert cached["mesh_evidence"] == fresh["run_id"]
    assert cached["license"] == "not_checked_offline"
    assert cached["inspection"]["cell_count"] == 1
    assert not (Path(cached["directory"]) / "mesh").exists()
    assert stages == ["mesh"]


@pytest.mark.parametrize("change", ["force", "mesh", "launcher", "missing_file", "tampered_file", "rehash_warning"])
def test_cache_is_not_reused_after_relevant_change(local_inputs, monkeypatch, change):
    stages = _stub_fluent(monkeypatch, {"mesh": _MESH_REPORT})
    first = pipeline.run(local_inputs.mesh, local_inputs.root, validate_only=True)
    assert first["status"] == "passed"
    mesh_stage = Path(first["directory"]) / "mesh"
    if change == "mesh":
        local_inputs.mesh.write_bytes(local_inputs.mesh.read_bytes() + b'(0 "changed")\n')
    elif change == "launcher":
        local_inputs.launcher.write_bytes(b"different launcher bytes")
    elif change == "missing_file":
        (mesh_stage / "resources.jsonl").unlink()
    elif change in ("tampered_file", "rehash_warning"):
        transcript = mesh_stage / "fluent.trn"
        transcript.write_text(transcript.read_text(encoding="utf-8") + "\nWarning: invalid mesh evidence\n",
                              encoding="utf-8")
        if change == "rehash_warning":
            audit_path = mesh_stage / "audit.json"
            audit = _json(audit_path)
            audit["evidence"]["fluent.trn"] = results.digest(transcript)
            audit_path.write_text(json.dumps(audit), encoding="utf-8")

    after = pipeline.run(local_inputs.mesh, local_inputs.root, validate_only=True, force=change == "force")
    assert after["status"] == "passed"
    assert after["mesh_reused"] is False
    assert after["mesh_evidence"] == after["run_id"]
    assert stages == ["mesh", "mesh"]


@pytest.mark.parametrize("bad_case", [False, True], ids=["unbound_mesh", "invalid_case"])
def test_run_rejects_wrong_inputs_before_any_native_stage(local_inputs, tmp_path, capsys, bad_case):
    command = _command(local_inputs, "run")
    if bad_case:
        override = tmp_path / "invalid.json"
        override.write_text('{"name":"unsupported"}', encoding="utf-8")
        command += ["--case", str(override)]
    assert auto_cfd.main(command) == 1
    run = json.loads(capsys.readouterr().out)
    assert run["failed_stage"] == "G0"
    expected_error = "Invalid double-pipe case" if bad_case else "exact DOUBLE-PIPE-CHT mesh"
    assert expected_error in run["error"]
    directory = Path(run["directory"])
    assert _json(directory / "failure.json") == run == _json(directory / "run-manifest.json")
    assert not (directory / "mesh").exists()
    assert not (directory / "solve").exists()


def _pinned_fixture(monkeypatch, source):
    fixture = load_case()
    fixture["mesh_sha256"] = results.digest(source)
    monkeypatch.setattr(pipeline, "load_case", lambda path=None: fixture)
    monkeypatch.setattr(checks, "load_case", lambda path=None: fixture)
    reports = [
        f'> /report/surface-integrals/area {fixture["zones"][side]["inlet"]} () no\n'
        f'{fixture["zones"][side]["inlet"]} {fixture["geometry"]["inlet_area_m2"][side]}\n'
        for side in ("hot", "cold")
    ]
    return double_pipe_mesh_transcript().replace("> /exit yes\n", "".join(reports) + "> /exit yes\n")


@pytest.mark.parametrize("failed_stage", ["G1", "G2"])
def test_stage_failure_preserves_evidence_and_blocks_solve(local_inputs, monkeypatch, failed_stage):
    good_mesh = _pinned_fixture(monkeypatch, local_inputs.mesh)
    failure = "Warning: injected stage failure\n> /exit yes\n"
    reports = {"mesh": failure} if failed_stage == "G1" else {"mesh": good_mesh, "setup": failure}
    stages = _stub_fluent(monkeypatch, reports)
    run = pipeline.run(local_inputs.mesh, local_inputs.root)
    directory = Path(run["directory"])
    assert run["status"] == "failed"
    assert run["failed_stage"] == failed_stage
    assert "injected stage failure" in run["error"]
    assert _json(directory / "failure.json") == run == _json(directory / "run-manifest.json")
    assert (directory / "input.msh").read_bytes() == local_inputs.mesh.read_bytes()
    assert "injected stage failure" in (directory / stages[-1] / "fluent.trn").read_text(encoding="utf-8")
    assert (directory / stages[-1] / "execution.json").is_file()
    assert stages == list(reports)
    assert not (directory / "solve").exists()
    assert not (directory / "reopen").exists()


def test_compare_rejects_same_directory_without_consuming_evidence(tmp_path, capsys):
    directory = tmp_path / "same"
    directory.mkdir()
    assert auto_cfd.main(["compare", str(directory), str(directory / ".." / directory.name)]) == 1
    assert "two distinct cold runs" in json.loads(capsys.readouterr().err)["error"]


def test_compare_rejects_missing_proof_in_apparently_completed_run(tmp_path, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for path in pipeline.PROOF:
        file = first / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("proof placeholder", encoding="utf-8")
    evidence = results.hashes(first, *pipeline.PROOF)
    results.document(first / "run-manifest.json", {
        "run_id": first.name, "status": "passed", "command": "run",
        "passed_gates": ["G0", "G1", "G2", "G3", "G4"], "evidence": evidence,
    })
    (first / "solve/resources.jsonl").unlink()
    assert auto_cfd.main(["compare", str(first), str(second)]) == 1
    assert "resources.jsonl" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize(("journal", "expected"), [
    (v221.mesh_journal("fluent_msh", double_pipe=True), ["fluent.trn", "../input.msh"]),
    (v221.mesh_journal("fluent_msh_h5", double_pipe=False), ["fluent.trn", "../input.msh.h5"]),
    (v221.setup_journal(), ["fluent.trn", "../input.msh", "state.set", "setup.cas.h5", "initial.cas.h5"]),
    (v221.solve_journal(), ["fluent.trn", "../setup/initial.cas.h5", "state.set", "../results/final.cas.h5"]),
    (v221.reopen_journal(), ["fluent.trn", "../results/final.cas.h5", "state.set"]),
], ids=["mesh-ascii", "mesh-hdf", "setup", "solve", "reopen"])
def test_adapter_file_paths_are_fixed_within_run(journal, expected):
    journal.encode("ascii", errors="strict")
    commands = [shlex.split(line) for line in journal.splitlines() if line.startswith("/file/")]
    names = [args[1] for args in commands if args[0] != "/file/set-batch-options"]
    assert names == expected
    assert all(not PurePosixPath(name).is_absolute() and ":" not in name and "\\" not in name for name in names)
    assert journal.splitlines()[-1] == "/exit yes"


def test_only_solve_runs_with_single_switch_after_100_of_1000_iterations():
    for text in (v221.mesh_journal("fluent_msh", double_pipe=True), v221.setup_journal(), v221.reopen_journal()):
        assert "/solve/iterate" not in text and "/solve/dual-time-iterate" not in text
    lines = v221.solve_journal().splitlines()
    switches = [line for line in lines if line.startswith("/solve/set/discretization-scheme/")]
    assert switches == [
        "/solve/set/discretization-scheme/mom 1",
        "/solve/set/discretization-scheme/temperature 1",
    ]
    switch = lines.index(switches[0])
    assert lines[switch + 1] == switches[1]
    for block, expected in ((lines[:switch], 10), (lines[switch + 2:], 90)):
        assert [line for line in block if line.startswith("/solve/iterate")] == ["/solve/iterate 10"] * expected
    assert lines.index('/file/write-case-data "../results/final.cas.h5"') > max(
        index for index, line in enumerate(lines) if line == "/solve/iterate 10"
    )


@pytest.mark.parametrize(("pinned", "capacity", "failed"), [
    (True, _capacity(4, 6, 12), None),
    (True, _capacity(3.99, 6, 12), "available_physical_bytes"),
    (True, _capacity(4, 5.99, 12), "available_commit_bytes"),
    (True, _capacity(4, 6, 11.99), "free_disk_bytes"),
    (False, _capacity(4, 6, 12), "available_physical_bytes"),
    (False, _capacity(6, 6, 12), None),
])
def test_only_pinned_double_pipe_receives_4_gib_physical_preflight(local_inputs, monkeypatch,
                                                                 pinned, capacity, failed):
    real_binding = pipeline.bind_mesh(local_inputs.mesh)
    if pinned:
        real_binding = dict(real_binding, sha256=load_case()["mesh_sha256"])
    monkeypatch.setattr(pipeline, "bind_mesh", lambda *args, **kwargs: real_binding)
    monkeypatch.setattr(runtime, "_resource_snapshot", lambda directory: capacity)
    if failed:
        with pytest.raises(RuntimeError, match=failed):
            pipeline.preflight(local_inputs.mesh, local_inputs.root, regression=False)
    else:
        result = pipeline.preflight(local_inputs.mesh, local_inputs.root, regression=False)
        assert (result["case"] is not None) == pinned
        assert result["resources"]["minimum_bytes"] == _capacity(4 if pinned else 6, 6, 12)
