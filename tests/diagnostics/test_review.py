"""Bounded selection and evidence checks for local assisted review."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import pytest

from fluent_cfd.diagnostics import review


def _draft(context, *, required_only=False):
    rules = [row for row in context["rules"] if row["required"] or not required_only]
    return {"schema": context["draft_schema"], "context_sha256": context["context_sha256"],
            "selections": [{"rule_id": row["rule_id"], "evidence_ids": list(row["evidence_ids"])} for row in rules]}


@pytest.fixture
def local_advice(tmp_path, monkeypatch):
    data = {"schema": "fluent-auto-cfd/advice-v1", "method": "rule_based", "model_connected": False,
            "status": "failed", "accepted": False, "evidence_status": "verified_g3_rejection", "failed_stage": "G3",
            "failed_checks": ["energy", "periodic_mass:CONFIDENTIAL_DOMAIN"],
            "input": {"directory": str(tmp_path), "case_sha256": "c" * 64, "manifest_sha256": "a" * 64},
            "recommendations": [
                {"code": "recorded_run_outcome", "severity": "warning", "basis": "本地失败记录", "observation": "未通过",
                 "suggestion": "复核原始拒绝条件", "evidence": [
                     {"file": "run-manifest.json", "selector": "status", "sha256": "a" * 64,
                      "integrity": "matches_replay_evidence"}]},
                {"code": "mass_energy_balance", "severity": "error", "basis": "PRIVATE_TITLES",
                 "observation": {"custom_inlet_velocity_m_s": 0.125, "person": "CONFIDENTIAL_OWNER"},
                 "suggestion": "对照守恒记录", "evidence": [
                     {"file": "results/g3.json", "selector": "balance:CONFIDENTIAL_DOMAIN", "sha256": "b" * 64,
                      "integrity": "matches_replay_evidence"},
                     {"file": "solve/fluent.trn", "selector": "native", "sha256": "d" * 64,
                      "integrity": "observed_unsealed"},
                     {"file": "setup/fluent.trn", "selector": "changed", "sha256": "e" * 64,
                      "integrity": "changed_since_replay"}]},
                {"code": "missing_hydraulic_diameter", "severity": "info", "basis": "关联式口径",
                 "observation": "某项尺度缺失", "suggestion": "核对角色尺度", "evidence": [
                     {"file": "resolved-case.json", "selector": "local", "sha256": "f" * 64,
                      "integrity": "matches_replay_evidence"}]},
            ]}
    monkeypatch.setattr(review, "advise", lambda _: deepcopy(data))
    return tmp_path, data


def test_context_exposes_only_redacted_evidence_and_immutable_verdict(local_advice):
    path, _ = local_advice
    context = review.review_context(path)
    encoded = json.dumps(context, ensure_ascii=False, allow_nan=False)
    for redacted in (str(path), "CONFIDENTIAL_OWNER", "CONFIDENTIAL_DOMAIN", "PRIVATE_TITLES",
                     "custom_inlet_velocity_m_s", "g3.json", "run-manifest.json", "fluent.trn"):
        assert redacted not in encoded
    assert context["model_connected"] is False
    assert context["required_rule_ids"] == ["recorded_run_outcome", "mass_energy_balance"]
    assert context["verdict"]["status"] == "failed" and context["verdict"]["accepted"] is False
    assert context["verdict"]["failed_check_codes"] == ["energy", "periodic_mass"]
    assert context["source"]["manifest_sha256"] == "a" * 64
    assert {item["integrity"] for item in context["evidence"]} == {"matches_replay_evidence", "observed_unsealed"}
    assert context["rules"][1]["uncitable_evidence_count"] == 1


def test_selection_reorders_original_rules_and_restores_local_evidence(local_advice):
    path, source = local_advice
    context = review.review_context(path)
    draft = _draft(context, required_only=True)
    draft["selections"].reverse()
    report = review.validate_review(path, draft)
    assert report["selected_rule_ids"] == ["mass_energy_balance", "recorded_run_outcome"]
    assert report["verdict"] == context["verdict"]
    assert report["native_verdict_details"]["failed_checks"] == source["failed_checks"]
    assert report["permissions"] == {"read_only": True, "execute": False}
    assert not report["model_connected"]
    serious = report["recommendations"][0]
    assert serious["evidence"][0]["file"] == "results/g3.json"
    assert serious["evidence"][0]["selector"] == "balance:CONFIDENTIAL_DOMAIN"
    assert serious["evidence"][0]["sha256"] == "b" * 64
    assert serious["evidence"][1]["integrity"] == "observed_unsealed"
    assert serious["observation"] == source["recommendations"][1]["observation"]


@pytest.mark.parametrize(("field", "value"), [
    ("accepted", True), ("command", "/solve/iterate 2"), ("physical_parameters", {"temperature": 360}),
    ("explanation", "虚构因果"), ("run", "../other"),
])
def test_draft_rejects_new_fields_and_free_text(local_advice, field, value):
    path, _ = local_advice
    draft = _draft(review.review_context(path))
    draft[field] = value
    with pytest.raises(ValueError, match="accepts only"):
        review.validate_review(path, draft)


@pytest.mark.parametrize("edit", ["new_rule", "missing_rule", "duplicate_rule", "foreign_citation", "omitted_citation",
                                  "duplicate_citation", "new_claim", "command_as_id", "unknown_citation"])
def test_rule_and_evidence_binding_rejects_unsupported_claims(local_advice, edit):
    path, _ = local_advice
    draft = _draft(review.review_context(path))
    selections = draft["selections"]
    if edit == "new_rule":
        selections[2]["rule_id"] = "invented_cause"
    elif edit == "missing_rule":
        selections.pop(1)
    elif edit == "duplicate_rule":
        selections.append(selections[1])
    elif edit == "foreign_citation":
        selections[1]["evidence_ids"] = selections[2]["evidence_ids"]
    elif edit == "omitted_citation":
        selections[1]["evidence_ids"].pop()
    elif edit == "duplicate_citation":
        selections[1]["evidence_ids"] *= 2
    elif edit == "new_claim":
        selections[1]["observation"] = "没有守恒偏差"
    elif edit == "unknown_citation":
        selections[1]["evidence_ids"] = ["e9999"]
    else:
        selections[1]["rule_id"] = "/solve/iterate 1"
    with pytest.raises(ValueError):
        review.validate_review(path, draft)


def test_changing_local_evidence_invalidates_old_model_selection(local_advice):
    path, source = local_advice
    draft = _draft(review.review_context(path))
    source["recommendations"][1]["evidence"][0]["sha256"] = "1" * 64
    with pytest.raises(ValueError, match="current local rule advice"):
        review.validate_review(path, draft)


def test_informational_time_advance_scope_cannot_be_omitted(local_advice):
    path, source = local_advice
    source["recommendations"][2]["code"] = "transient_time_scope"
    draft = _draft(review.review_context(path))
    draft["selections"].pop()
    with pytest.raises(ValueError, match="mandatory rule or verdict qualification"):
        review.validate_review(path, draft)


def test_unidentified_archive_cannot_build_review_context(tmp_path):
    with pytest.raises(ValueError, match="archive manifest"):
        review.review_context(tmp_path)


@pytest.mark.parametrize("key", ["FLUENT_CFD_DP_RUN", "FLUENT_CFD_MC_RUN", "FLUENT_CFD_TPMS_FAIL", "FLUENT_CFD_TR_RUN"])
def test_native_archive_review_round_trip(key):
    folder = os.getenv(key)
    if not folder:
        pytest.skip(f"Set {key} to the corresponding native v2 archive")
    path = Path(folder).resolve(strict=True)
    context = review.review_context(path)
    result = review.validate_review(path, _draft(context))
    assert context["source"]["manifest_sha256"] == hashlib.sha256((path / "run-manifest.json").read_bytes()).hexdigest()
    assert result["verdict"] == context["verdict"]
    assert str(path) not in json.dumps(context, ensure_ascii=False)
    for selected in result["recommendations"]:
        for evidence in selected["evidence"]:
            assert hashlib.sha256((path / evidence["file"]).read_bytes()).hexdigest() == evidence["sha256"]
    if key == "FLUENT_CFD_TPMS_FAIL":
        assert result["verdict"]["status"] == "failed" and result["verdict"]["accepted"] is False
        assert "recorded_run_outcome" in result["required_rule_ids"]
        assert {"hot_wall_duty", "cold_wall_duty", "advective_balance"} <= set(result["native_verdict_details"]["failed_checks"])
    elif key == "FLUENT_CFD_TR_RUN":
        assert result["verdict"]["outcome"] == "physical_time_completed"
        assert "transient_time_scope" in result["required_rule_ids"]
        assert result["verdict"]["transient"]["statistical_convergence_claimed"] is False
    elif key == "FLUENT_CFD_MC_RUN":
        assert {"missing_hydraulic_diameter", "short_channel_context"} <= set(result["required_rule_ids"])
