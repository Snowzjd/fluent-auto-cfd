import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from fluent_cfd.config.loader import load_config
from fluent_cfd.config.migrations import upgrade_v1
from fluent_cfd.config.models import CaseConfig
from fluent_cfd.diagnostics import history


def _case_update(case, section, key, value, *, title=None):
    raw = case.model_dump(mode="json")
    raw[section][key] = value
    if title:
        raw["name"] = title
    return CaseConfig.model_validate(raw)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    register = {}

    def make(index, case, *, status="passed", error=None, solver="a" * 64):
        folder = tmp_path / f"20261212T1956{index:02d}Z-{index:012x}"
        folder.mkdir()
        record = {"run_id": folder.name, "command": "simulate", "status": status, "case_sha256": case.sha256,
                  "mesh_sha256": case.mesh.sha256, "solver_sha256": solver, "evidence": {}}
        if status == "failed":
            record.update(failed_stage="G1", error=error)
            (folder / "failure.json").write_text(json.dumps(record), encoding="utf-8")
        (folder / "run-manifest.json").write_text(json.dumps(record), encoding="utf-8")
        if status == "passed":
            register[folder] = SimpleNamespace(case=case, manifest=record, g3={"status": "steady_converged"})
        return folder

    monkeypatch.setattr(history, "verified_run", lambda folder: register[folder])
    return make, register


def test_ranks_only_comparable_and_links_label_only_replicates(archive):
    make, _ = archive
    query = upgrade_v1()
    near = _case_update(query, "hot", "inlet_velocity_m_s", .051)
    replica = _case_update(query, "hot", "inlet_velocity_m_s", .051, title="REPEAT")
    far = _case_update(query, "cold", "outlet_gauge_pressure_pa", 5)
    older, newer, farther = make(1, near), make(2, replica), make(3, far)
    result = history.search_history(query, [farther, older, newer, older], limit=1)
    assert result["counts"] == {"comparable": 2, "incompatible": 0, "failed": 0, "invalid": 0, "duplicates": 2}
    best, = result["comparable"]
    assert best["run_id"] == newer.name and best["replicates"][0]["run_id"] == older.name
    assert best["parameter_distance"]["hot.inlet_velocity_m_s"]["scale"] == .05
    assert best["distance"] == pytest.approx(.02 / 6**.5)
    assert len(best["manifest_sha256"]) == 64


@pytest.mark.parametrize(("section", "field", "value"), [
    ("mesh", "sha256", "b" * 64), ("physics", "operating_pressure_pa", 103325),
    ("numerics", "pressure", "standard"), ("control", "report_every", 5),
    ("criteria", "energy_imbalance", .007), ("hot", "backflow_temperature_k", 320),
])
def test_fixed_basis_differences_cannot_rank_as_similar(archive, section, field, value):
    make, _ = archive
    query = upgrade_v1()
    other = _case_update(query, section, field, value)
    result = history.search_history(query, [make(1, other)])
    assert not result["comparable"]
    assert result["incompatible"][0]["different_fields"] == [f"{section}.{field}"]


def test_failure_incomplete_and_invalid_manifest_are_distinct(archive, tmp_path):
    make, _ = archive
    query = upgrade_v1()
    failed = make(1, query, status="failed", error="constructed G1 failure")
    paused = make(2, query, status="paused")
    malformed = make(3, query)
    (malformed / "run-manifest.json").write_text('{"status":"passed"}', encoding="utf-8")
    ignored_sibling = make(4, query)
    result = history.search_history(query, [failed, paused, malformed, malformed])
    assert not result["comparable"]
    assert result["failed"][0]["evidence_status"] == "recorded_failure"
    assert result["incompatible"][0]["reason"] == "paused_incomplete"
    assert result["invalid"][0]["directory"] == str(malformed)
    assert result["duplicates"][0]["directory"] == str(malformed)
    assert ignored_sibling.name not in json.dumps(result)


def test_forged_status_and_traversing_member_are_not_replayed(archive, monkeypatch):
    make, _ = archive
    query = upgrade_v1()
    candidate = make(1, query)
    manifest = candidate / "run-manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["evidence"] = {"../other/run-manifest.json": "0" * 64}
    manifest.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(history, "verified_run", lambda _: pytest.fail("An escaping archive must fail before replay"))
    result = history.search_history(query, [candidate])
    assert result["invalid"][0]["reason"] == "archive_unverified"


def test_manifest_changed_during_replay_does_not_rank(archive, monkeypatch):
    make, registered = archive
    query = upgrade_v1()
    candidate = make(1, query)

    def changed(folder):
        with (folder / "run-manifest.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        return registered[folder]

    monkeypatch.setattr(history, "verified_run", changed)
    result = history.search_history(query, [candidate])
    assert not result["comparable"]
    assert result["invalid"][0]["reason"] == "archive_unverified"


def test_zero_pressure_replicates_and_different_solver_identity(archive):
    make, _ = archive
    query = upgrade_v1()
    other_zero = _case_update(query, "hot", "outlet_gauge_pressure_pa", -0.0)
    plain, duplicate, other_solver = make(1, query), make(2, other_zero), make(3, other_zero, solver="b" * 64)
    result = history.search_history(query, [plain, duplicate, other_solver])
    assert len(result["comparable"]) == 2
    assert len(result["duplicates"]) == 1 and result["duplicates"][0]["run_id"] == plain.name


@pytest.mark.parametrize("limit", [False, 0, 101, 1.5])
def test_search_bounds_declared_directories_and_results(tmp_path, limit):
    with pytest.raises(ValueError, match="limit"):
        history.search_history(upgrade_v1(), [tmp_path], limit=limit)
    with pytest.raises(ValueError, match="explicit directories"):
        history.search_history(upgrade_v1(), [tmp_path] * 129)


def test_existing_v221_archive_groups():
    settings = ("FLUENT_CFD_DP_RUN", "FLUENT_CFD_MC_RUN", "FLUENT_CFD_TR_RUN", "FLUENT_CFD_TR_FAIL")
    if any(not os.getenv(key) for key in settings):
        pytest.skip("Provide retained DP, MC, accepted transient and rejected transient v2 run directories")
    dp, mc, transient, failed = [Path(os.environ[key]).resolve() for key in settings]
    query = load_config(dp / "resolved-case.json")
    result = history.search_history(query, [dp, mc, transient, failed])
    assert result["comparable"][0]["distance"] == 0
    assert result["comparable"][0]["run_id"] == dp.name
    assert {row["run_id"] for row in result["incompatible"]} == {mc.name, transient.name}
    assert result["failed"][0]["run_id"] == failed.name
    assert result["failed"][0]["evidence_status"] == "verified_g3_rejection"
    assert "inner_residuals" in result["failed"][0]["failed_checks"]
