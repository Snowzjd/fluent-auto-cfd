import json
import os
from pathlib import Path

import pytest

from fluent_cfd.diagnostics.assistant import advise


def _file(tmp_path, status, *, corrupt_failure=False):
    folder = tmp_path / "20261212T195600Z-123456abcdef"
    folder.mkdir()
    record = {"run_id": folder.name, "command": "simulate", "status": status,
              "failed_stage": "G1", "error": "mock raw /solve/iterate 7000"}
    (folder / "run-manifest.json").write_text(json.dumps(record), encoding="utf-8")
    if status == "failed":
        failure = dict(record, status="passed") if corrupt_failure else record
        (folder / "failure.json").write_text(json.dumps(failure), encoding="utf-8")
    return folder


def test_recorded_failure_advice_does_not_propagate_native_command_text(tmp_path):
    result = advise(_file(tmp_path, "failed"))
    assert result["status"] == "failed" and result["accepted"] is False
    assert result["evidence_status"] == "recorded_diagnostic_only"
    assert result["method"] == "rule_based" and result["model_connected"] is False
    assert result["permissions"] == {"read_only": True, "execute": False}
    advice, = result["recommendations"]
    assert advice["evidence"][0]["file"] == "run-manifest.json"
    assert advice["evidence"][0]["sha256"] == result["input"]["manifest_sha256"]
    assert "/solve/iterate" not in json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_unreplayable_failure_keeps_recorded_nonacceptance(tmp_path):
    result = advise(_file(tmp_path, "failed", corrupt_failure=True))
    assert result["status"] == "failed" and result["accepted"] is False
    assert result["replay_limited"] is True
    assert result["evidence_status"] != "verified_g3_rejection"


def test_forged_pass_with_no_artifacts_cannot_get_verified_advice(tmp_path):
    result = advise(_file(tmp_path, "passed"))
    assert result["status"] == "invalid" and result["accepted"] is False
    assert result["input"]["reported_status"] == "passed"
    assert result["recommendations"][0]["code"] == "archive_unverified"


def test_paused_archive_is_not_reported_as_a_solver_failure(tmp_path):
    result = advise(_file(tmp_path, "paused"))
    assert result["status"] == "paused" and result["accepted"] is False
    assert result["recommendations"][0]["severity"] == "info"


@pytest.mark.parametrize("key", ["FLUENT_CFD_DP_RUN", "FLUENT_CFD_MC_RUN", "FLUENT_CFD_TR_RUN", "FLUENT_CFD_TR_FAIL"])
def test_existing_archive_native_evidence_and_scope(key):
    source = os.getenv(key)
    if not source:
        pytest.skip(f"Set {key} to the retained native case archive")
    result = advise(Path(source))
    tips = {tip["code"]: tip for tip in result["recommendations"]}
    assert result["permissions"]["execute"] is False
    if key == "FLUENT_CFD_TR_FAIL":
        assert result["status"] == "failed" and result["evidence_status"] == "verified_g3_rejection"
        assert result["accepted"] is False and "inner_residuals" in result["failed_checks"]
        assert result["transient"]["physical_time_completed"] is True
        assert "time_advance_without_acceptance" in tips
        assert tips["inner_iteration_limit"]["observation"]["failed_steps"]
    else:
        assert result["status"] == "passed" and result["accepted"] is True
        assert result["evidence_status"] == "verified_g4"
    if key == "FLUENT_CFD_TR_RUN":
        assert result["outcome"] == "physical_time_completed"
        assert result["transient"]["statistical_convergence_claimed"] is False
        assert result["transient"]["statistical_stability"] == "insufficient_evidence"
        assert "transient_time_scope" in tips
    if key == "FLUENT_CFD_MC_RUN":
        assert "short_channel_context" in tips and "missing_hydraulic_diameter" in tips
    assert any(pointer["integrity"] == "matches_replay_evidence" and len(pointer["sha256"]) == 64
               for tip in tips.values() for pointer in tip["evidence"])
    json.dumps(result, allow_nan=False)

@pytest.mark.parametrize(("key", "required"), [("FLUENT_CFD_TPMS_FAIL", True), ("FLUENT_CFD_MC_RUN", False)])
def test_heat_imbalance_and_all_outlets_have_verifiable_evidence(key, required):
    folder = os.getenv(key)
    if not folder:
        pytest.skip("Requires a local V221 regression archive")
    report = advise(Path(folder))
    tips = {r["code"]:r for r in report["recommendations"]}
    heat = tips["sensible_heat_mismatch"]
    assert heat["severity"] == "warning" and heat["evidence"][0]["integrity"] == "matches_replay_evidence"
    values = heat["observation"]
    assert values["required"] is required
    assert set(values["wall_mismatch"]) == {"hot", "cold"}
    assert all(v > values["limits"]["wall_mismatch"] for v in values["wall_mismatch"].values())
    if required:
        assert sorted(values["failed_checks"]) == ["advective_balance","cold_wall_duty","hot_wall_duty"]
        assert not report["accepted"]
        outlets = tips["outlet_backflow"]["observation"]["outlets"]
        assert len(outlets) == 2 and all(v["recent_ten"]["steps_with_backflow"] == 10 for v in outlets.values())
    else:
        assert report["accepted"] and not values["failed_checks"]


def test_rejected_transient_uses_full_acceptance_windows_for_peaks():
    from fluent_cfd.verification import replay_rejection
    source = os.getenv("FLUENT_CFD_TR_FAIL")
    if not source:
        pytest.skip("Requires a local V221 transient rejection")
    root = Path(source)
    g3 = json.loads((root/"results/g3.json").read_bytes())
    result = replay_rejection(root)
    assert result["residual_window"] == g3["residual_window"]
    assert result["time_s"] == g3["time_s"] and result["step"] == len(result["inner_windows"])
    assert any(not entry["residuals_passed"] for entry in result["inner_windows"])
    for key in result["residual_limits"]:
        assert result["residual_peaks"][key] == max(x["residual_max"][key] for x in g3["step_details"])
