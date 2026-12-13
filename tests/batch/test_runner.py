from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fluent_cfd.batch import runner
from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.results import digest, native_files


class Crash(BaseException):
    pass


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    mesh = tmp_path / "test.msh"
    mesh.write_bytes(b'(0 "Mock V221 mesh")\n(2 3)\n')
    executable = tmp_path / "fluent.exe"
    executable.write_bytes(b"frozen mocked launcher")
    model = upgrade_v1().model_dump(mode="json")
    model["mesh"]["sha256"] = digest(mesh)
    base = CaseConfig.model_validate(model)
    monkeypatch.setattr(runner, "select_fluent", lambda *args: executable)
    monkeypatch.setattr(runner, "resource_report", lambda *args, **kwargs: {"ok": True, "failed": []})
    monkeypatch.setattr(runner, "batch_slot", nullcontext)
    folder = tmp_path / "test-batch"
    parameters = [{"field": "hot.inlet_velocity_m_s", "unit": "m/s", "lower": 0.05, "upper": 0.1}]
    rows = [{"hot.inlet_velocity_m_s": 0.05 + index * 0.001} for index in range(20)]
    result = runner.create_batch(folder, base=base, parameters=parameters, rows=rows, mesh=mesh)
    attempts = Counter()
    outcomes = {}
    errors = {
        "failed": "G3 rejected", "license": "Fluent exit 1", "interrupted-native": "Fluent execution interrupted",
        "crash-after-interrupted": "Fluent execution interrupted",
        "cleanup-native": "Fluent execution interrupted. Fluent cleanup could not be verified (still active)",
        "resource-native": "Fluent resource preflight failed: disk 11.9 GiB below 12 GiB",
    }

    def fake_simulate(staged, location, **options):
        case_path = options["case"]
        ident = case_path.parent.name
        row = int(ident.split("-")[1])
        attempts[row] += 1
        outcome = outcomes.get(row, {}).get(attempts[row], "passed")
        assert location == folder / "runs"
        assert len(list(location.iterdir())) == sum(attempts.values()) - 1
        assert digest(staged) == options["expected_sha256"]
        assert digest(executable) == options["expected_solver_sha256"]
        assert digest(case_path) == options["expected_case_sha256"]
        child = location / options["reserved_run_id"]
        child.mkdir()
        if outcome == "crash-empty":
            raise Crash()
        manifest = {
            "run_id": child.name, "command": "simulate",
            "status": "failed" if outcome in errors else "passed",
            "case_sha256": options["expected_case_sha256"], "mesh_sha256": options["expected_sha256"],
            "solver_sha256": options["expected_solver_sha256"],
        }
        if manifest["status"] == "passed":
            artifacts = child / "results"
            artifacts.mkdir()
            for name in ("final.cas.h5", "final.dat.h5"):
                (artifacts / name).write_bytes(b"\x89HDF\r\n\x1a\n" + name.encode())
            manifest["files"] = native_files(artifacts, "final.cas.h5", "final.dat.h5")
        else:
            manifest.update(error=errors[outcome], failed_stage="G3", exception="RuntimeError")
        (child / "run-manifest.json").write_text(json.dumps(manifest))
        if outcome == "license":
            (child / "solve").mkdir()
            (child / "solve/console.log").write_text("License checkout failed")
        if outcome in {"crash-after-g4", "crash-after-interrupted"}:
            raise Crash()
        return manifest

    def fake_verify(path):
        manifest = json.loads((path / "run-manifest.json").read_text())
        if manifest["status"] != "passed":
            raise ValueError("Not G4")
        return SimpleNamespace(
            folder=path, case=SimpleNamespace(sha256=manifest["case_sha256"],
                                             mesh=SimpleNamespace(sha256=manifest["mesh_sha256"])),
            manifest=manifest, g3={"files": manifest["files"]},
        )

    monkeypatch.setattr(runner, "simulate", fake_simulate)
    monkeypatch.setattr(runner, "verified_run", fake_verify)
    return folder, result, attempts, outcomes


def test_twenty_cases_pause_crash_after_g4_and_recovery(campaign):
    folder, created, attempts, outcomes = campaign
    assert created["status"] == "ready" and len(created["cases"]) == 20
    assert len({case["case_sha256"] for case in created["cases"]}) == 20
    paused = runner.run_batch(folder, max_cases=3)
    assert paused["status"] == "paused"
    assert all(row["status"] == "passed" for row in paused["cases"][:3])
    outcomes.update({4: {1: "crash-after-g4"}, 6: {1: "failed"}, 8: {1: "crash-empty"}})
    with pytest.raises(Crash):
        runner.run_batch(folder)
    assert runner.inspect_batch(folder)["status"] == "recovery_required"
    with pytest.raises(Crash):
        runner.run_batch(folder)
    recovered = runner.run_batch(folder)
    assert recovered["status"] == "failed"
    assert attempts[4] == 1 and attempts[8] == 2 and attempts[6] == 1
    assert recovered["cases"][3]["attempts"][0]["detail"]["elapsed_basis"] == "recovered_manifest_timestamp"
    assert recovered["cases"][7]["attempts"][0]["status"] == "interrupted"
    assert all(row["status"] == "passed" for row in recovered["cases"] if row["row"] != 6)
    complete = runner.run_batch(folder, retry_failed=1)
    assert complete["passed"] and attempts[6] == 2 and sum(attempts.values()) == 22
    assert complete["cases"][5]["attempts"][0]["status"] == "failed"
    for row in complete["cases"]:
        assert row["run_directory"].startswith("runs/") and len(row["run_directory"]) == 34
        assert (folder / row["run_directory"]).is_dir()
        assert set(row["attempts"][-1]["detail"]["native_files"]) == {"final.cas.h5", "final.dat.h5"}
    runner.run_batch(folder)
    assert sum(attempts.values()) == 22


def test_license_and_resources_stop_the_queue(campaign, monkeypatch):
    folder, _, attempts, outcomes = campaign
    outcomes[2] = {1: "license"}
    blocked = runner.run_batch(folder)
    assert blocked["status"] == "blocked" and blocked["reason"] == "license"
    assert attempts == {1: 1, 2: 1}
    monkeypatch.setattr(runner, "resource_report", lambda *a, **k: {"ok": False, "failed": ["free_disk_bytes"]})
    still_blocked = runner.run_batch(folder)
    assert still_blocked["status"] == "blocked" and still_blocked["reason"] == "resource"
    assert attempts == {1: 1, 2: 1}
    monkeypatch.setattr(runner, "resource_report", lambda *a, **k: {"ok": True, "failed": []})
    assert runner.run_batch(folder)["passed"]
    assert attempts[2] == 2


def test_acceptance_does_not_survive_tampered_result(campaign):
    folder, _, attempts, _ = campaign
    planned = runner.run_batch(folder, max_cases=1)
    result = folder / planned["cases"][0]["run_directory"] / "results/final.dat.h5"
    result.write_bytes(result.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="Native result SHA-256"):
        runner.inspect_batch(folder)
    with pytest.raises(ValueError, match="Native result SHA-256"):
        runner.run_batch(folder)
    assert attempts == {1: 1}


def test_batch_rejects_frozen_config_tampering(campaign):
    folder, created, attempts, _ = campaign
    config = folder / "cases" / created["cases"][0]["id"] / "case.json"
    config.write_bytes(config.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Frozen case SHA-256"):
        runner.run_batch(folder)
    assert not attempts


def test_wrapped_operator_interrupt_never_dispatches_the_next_case(campaign):
    folder, _, attempts, outcomes = campaign
    outcomes[1] = {1: "interrupted-native"}
    result = runner.run_batch(folder, retry_failed=5)
    assert result["status"] == "paused" and result["reason"] == "interrupted"
    assert result["cases"][0]["status"] == "interrupted"
    assert all(row["status"] == "pending" for row in result["cases"][1:])
    assert attempts == {1: 1}


def test_recovered_operator_cancel_pauses_with_no_new_dispatch(campaign):
    folder, _, attempts, outcomes = campaign
    outcomes[1] = {1: "crash-after-interrupted"}
    with pytest.raises(Crash):
        runner.run_batch(folder)
    stopped = runner.run_batch(folder)
    assert stopped["status"] == "paused" and stopped["reason"] == "interrupted"
    assert stopped["cases"][0]["status"] == "interrupted" and attempts == {1: 1}


def test_cleanup_unverified_is_a_hard_gate_across_run_requests(campaign):
    folder, _, attempts, outcomes = campaign
    outcomes[1] = {1: "cleanup-native"}
    for budget in (0, 5):
        result = runner.run_batch(folder, retry_failed=budget)
        assert result["status"] == "blocked" and result["reason"] == "cleanup_unverified"
        assert result["cases"][0]["attempts"][0]["detail"]["stop_reason"] == "cleanup_unverified"
        assert runner.inspect_batch(folder)["reason"] == "cleanup_unverified"
        assert attempts == {1: 1}


def test_native_resource_preflight_failure_stops_before_the_next_case(campaign):
    folder, _, attempts, outcomes = campaign
    outcomes[1] = {1: "resource-native"}
    result = runner.run_batch(folder)
    assert result["status"] == "blocked" and result["reason"] == "resource"
    assert result["cases"][0]["status"] == "blocked" and attempts == {1: 1}


@pytest.mark.parametrize("after_restart", [False, True])
def test_claimed_native_success_with_bad_replay_is_retained_and_hard_blocks(campaign, monkeypatch, after_restart):
    folder, _, attempts, outcomes = campaign
    if after_restart:
        outcomes[1] = {1: "crash-after-g4"}
        with pytest.raises(Crash):
            runner.run_batch(folder)

    def reject(_path):
        raise ValueError("Independent G4 replay rejected the native archive")

    monkeypatch.setattr(runner, "verified_run", reject)
    result = runner.run_batch(folder)
    assert result["status"] == "blocked" and result["reason"] == "evidence_invalid"
    attempt, = result["cases"][0]["attempts"]
    assert attempt["status"] == "blocked"
    detail = attempt["detail"]
    assert detail["native_claimed_status"] == "passed"
    assert "Independent G4 replay" in detail["replay_error"]
    assert digest(folder / detail["run_directory"] / "run-manifest.json") == detail["manifest_sha256"]
    assert all(row["status"] == "pending" for row in result["cases"][1:])
    assert runner.inspect_batch(folder)["status"] == "blocked"
    assert runner.run_batch(folder, retry_failed=5)["reason"] == "evidence_invalid"
    assert attempts == {1: 1}


def test_batch_inspection_uses_local_supervisor_identity_for_active_attempt(campaign, monkeypatch):
    folder, _, attempts, _ = campaign
    run = runner.simulate

    def inspect_during_dispatch(*args, **kwargs):
        observed = runner.inspect_batch(folder)
        assert observed["status"] == "running"
        assert observed["reporting"] == "unclosed_attempt"
        assert observed["supervisor_activity"] == "active"
        assert observed["active_attempt"]["number"] == 1
        return run(*args, **kwargs)

    monkeypatch.setattr(runner, "simulate", inspect_during_dispatch)
    assert runner.run_batch(folder, max_cases=1)["status"] == "paused"
    assert attempts == {1: 1}


def test_batch_inspection_reports_legacy_unclosed_attempt_with_unknown_activity(campaign):
    folder, _, _, _ = campaign
    plan, plan_sha, _ = runner._read_plan(folder)
    with runner.open_ledger(folder, plan_sha) as ledger:
        ledger.event("execution_requested", max_cases=None)
        ledger.start(plan["cases"][0]["id"], 1, inventory=runner._inventory_hash(set()))
    result = runner.inspect_batch(folder)
    assert result["status"] == "unclosed"
    assert result["reporting"] == "unclosed_attempt" and result["supervisor_activity"] == "unknown"


@pytest.mark.parametrize("change", ["removed", "new_version"])
def test_offline_inspection_uses_historical_solver_identity_but_launch_requires_current_bytes(campaign, change):
    folder, _, attempts, _ = campaign
    before = runner.run_batch(folder, max_cases=1)
    plan, _, (_, _, solver) = runner._read_plan(folder)
    if change == "removed":
        solver.rename(solver.with_name("retired-fluent.exe"))
    else:
        solver.write_bytes(b"replacement mocked launcher")
    replay = runner.inspect_batch(folder)
    assert replay["status"] == "paused" and replay["cases"][0]["status"] == "passed"
    assert replay["solver_sha256"] == before["solver_sha256"] == plan["solver"]["sha256"]
    assert replay["cases"][0]["attempts"] == before["cases"][0]["attempts"]
    with pytest.raises(ValueError, match="Frozen solver"):
        runner.run_batch(folder)
    assert attempts == {1: 1}


def test_reserved_run_rejects_unowned_directory_on_recovery(campaign):
    folder, _, attempts, outcomes = campaign
    outcomes[1] = {1:"crash-empty"}
    with pytest.raises(Crash):
        runner.run_batch(folder)
    item, = (folder / "runs").iterdir()
    item.rename(folder / "runs/20261213T204500Z-000000000001")
    with pytest.raises(ValueError,match="reserved"):
        runner.run_batch(folder)
    assert sum(attempts.values())==1


def test_operator_pause_is_transactional_scoped_and_does_not_kill(campaign,monkeypatch):
    folder, _, attempts, _ = campaign
    with pytest.raises(ValueError,match="active"):
        runner.request_pause(folder)
    original=runner.simulate
    def notify(*args,**kwargs):
        if not attempts:
            assert not runner.request_pause(folder)["already_requested"]
            again=runner.request_pause(folder)
            assert again["already_requested"] and not again["active_solver_terminated"]
        return original(*args,**kwargs)
    monkeypatch.setattr(runner,"simulate",notify)
    paused=runner.run_batch(folder)
    assert paused["status"]=="paused" and paused["reason"]=="operator_request"
    assert paused["cases"][0]["status"]=="passed" and len(attempts)==1
    assert len([x for x in paused["events"] if x["kind"]=="pause_requested"])==1
    with pytest.raises(ValueError,match="active"):
        runner.request_pause(folder)
    complete=runner.run_batch(folder)
    assert complete["passed"] and len(attempts)==20 and sum(attempts.values())==20
    for row in complete["cases"]:
        actual=row["attempts"][0]["detail"]
        assert actual["reserved_run_id"]==Path(row["run_directory"]).name
