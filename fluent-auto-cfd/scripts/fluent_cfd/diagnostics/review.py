"""Redacted, local review of rule advice through evidence-bound selections."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .assistant import advise
from .history import _member, _sha


_CONTEXT_SCHEMA = "fluent-auto-cfd/review-context-v1"
_DRAFT_SCHEMA = "fluent-auto-cfd/review-draft-v1"
_RESULT_SCHEMA = "fluent-auto-cfd/validated-review-v1"
_MAX_RULES = 64
_MAX_REFERENCES = 64
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_EVIDENCE_ID = re.compile(r"e[0-9]{4}")
_CITABLE = {"matches_replay_evidence", "observed_unsealed"}
_INTEGRITY = {*_CITABLE, "changed_since_replay", "unavailable"}
_MANDATORY = {"recorded_run_outcome", "transient_time_scope", "time_advance_without_acceptance", "archive_unverified"}
_TITLES = {
    "transient_energy_unresolved": "瞬态能量核算精度未决", "transient_energy_fail": "瞬态能量不平衡超限",
    "recorded_run_outcome": "原始验收状态", "archive_unverified": "归档证据完整性", "transient_time_scope": "短瞬态适用范围",
    "time_advance_without_acceptance": "时间推进与验收拒绝", "steady_evidence_preserved": "稳态回放证据范围",
    "wall_temperature_envelope": "壁温范围", "net_flow_direction": "净流向", "steady_heat_direction": "稳态传热方向",
    "mass_energy_balance": "质量与能量守恒", "low_order_numerics": "低阶离散方案", "missing_hydraulic_diameter": "水力直径缺失",
    "short_channel_context": "短通道适用条件", "pressure_outlet_backflow_area": "压力出口回流面积",
    "inner_iteration_limit": "瞬态步内残差", "residual_limit_exceeded": "残差超限", "residual_stagnation": "残差停滞",
    "divergence": "残差增长", "native_solver_failure": "原生求解异常", "native_interruption": "原生中断",
    "native_temperature_clipping": "温度限幅", "nonphysical_residual": "非物理残差", "nonphysical_monitor": "非物理监控量",
    "outlet_backflow": "压力出口回流面积", "incomplete_steps": "采样步数不完整", "low_residual_drift": "低残差下监控量漂移",
    "monitor_oscillation": "监控量振荡", "sensible_heat_mismatch": "壁热与端口显热一致性",
    "laminar_entrance_length": "层流入口发展长度", "gravity_omitted_scale": "未计入重力的适用范围",
}


def _identity(payload: dict) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _enum(value, allowed: tuple[str, ...]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def _flag(value) -> bool | None:
    return value if type(value) is bool else None


def _verdict(source: dict) -> dict:
    status = _enum(source.get("status"), ("passed", "failed", "paused", "invalid"))
    accepted = _flag(source.get("accepted"))
    grade = _enum(source.get("evidence_status"), ("verified_g4", "verified_g3_rejection", "recorded_diagnostic_only",
                                                "unverified_archive"))
    if (status is None or accepted is None or grade is None or accepted != (status == "passed")
            or accepted != (grade == "verified_g4") or (grade == "verified_g3_rejection" and status != "failed")):
        raise ValueError("Rule advice does not contain a consistent archive verdict")
    raw_checks = source.get("failed_checks", [])
    if not isinstance(raw_checks, list) or any(not isinstance(check, str) for check in raw_checks):
        raise ValueError("Rule advice has invalid failed-check identifiers")
    checks = [check.partition(":")[0] for check in raw_checks]
    transient = source.get("transient")
    summary = None if not isinstance(transient, dict) else {
        "physical_time_completed": _flag(transient.get("physical_time_completed")),
        "statistical_convergence_claimed": _flag(transient.get("statistical_convergence_claimed")),
        "statistical_stability": _enum(transient.get("statistical_stability"), ("stable", "varying", "insufficient_evidence")),
    }
    return {"status": status, "accepted": accepted, "evidence_status": grade,
            "outcome": _enum(source.get("outcome"), ("steady_converged", "physical_time_completed", "acceptance_failed")),
            "failed_stage": _enum(source.get("failed_stage"), ("G0", "G1", "G2", "G3", "G4")),
            "failed_check_codes": sorted({check for check in checks if _CODE.fullmatch(check)}),
            "other_failed_check_count": sum(not _CODE.fullmatch(check) for check in checks), "transient": summary}


def _pointer(folder: Path, raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Rule advice contains an invalid evidence pointer")
    name, selector = raw.get("file"), raw.get("selector")
    if not isinstance(name, str) or len(name) > 160 or not name.isprintable():
        raise ValueError("Rule advice contains an invalid evidence location")
    _member(folder, name)
    if selector is not None and (not isinstance(selector, str) or len(selector) > 160 or not selector.isprintable()):
        raise ValueError("Rule advice contains an invalid evidence selector")
    grade = raw.get("integrity")
    signature = _sha(raw.get("sha256"))
    if not isinstance(grade, str) or grade not in _INTEGRITY or (grade in _CITABLE and signature is None):
        raise ValueError("Rule advice contains unidentifiable evidence")
    return {"file": name, "selector": selector, "sha256": signature, "integrity": grade}


def _snapshot(directory: Path) -> tuple[dict, dict, dict, dict]:
    source = advise(directory)
    signature = _sha(source.get("input", {}).get("manifest_sha256"))
    if (source.get("schema") != "fluent-auto-cfd/advice-v1" or source.get("method") != "rule_based"
            or source.get("model_connected") is not False or signature is None):
        raise ValueError("Review requires local rule advice with an identifiable archive manifest")
    folder = Path(directory).resolve(strict=True)
    local_rules, local_evidence, refs = {}, {}, {}
    visible_rules, visible_evidence = [], []
    recommendations = source.get("recommendations")
    if not isinstance(recommendations, list) or not 1 <= len(recommendations) <= _MAX_RULES:
        raise ValueError("Review requires a bounded list of rule recommendations")

    for rule in recommendations:
        if not isinstance(rule, dict):
            raise ValueError("Review requires structured rule recommendations")
        code, severity = rule.get("code"), rule.get("severity")
        if not isinstance(code, str) or not _CODE.fullmatch(code) or code in local_rules or severity not in ("info", "warning", "error"):
            raise ValueError("Review requires distinct original rule identifiers and supported severities")
        pointers = rule.get("evidence")
        if not isinstance(pointers, list) or len(pointers) > _MAX_REFERENCES:
            raise ValueError("Review requires bounded evidence per rule")
        cites, unavailable = [], 0
        for raw in pointers:
            pointer = _pointer(folder, raw)
            if pointer["integrity"] not in _CITABLE:
                unavailable += 1
                continue
            key = tuple(pointer.values())
            identifier = refs.get(key)
            if identifier is None:
                identifier = f"e{len(refs) + 1:04d}"
                refs[key], local_evidence[identifier] = identifier, pointer
                visible_evidence.append({"evidence_id": identifier, "sha256": pointer["sha256"],
                                         "integrity": pointer["integrity"],
                                         "kind": "native_transcript" if pointer["file"].endswith(".trn") else "archive_record"})
            if identifier not in cites:
                cites.append(identifier)
        required = severity in {"warning", "error"} or code in _MANDATORY
        visible_rules.append({"rule_id": code, "title": _TITLES.get(code, "原始规则建议"), "severity": severity,
                              "required": required, "evidence_ids": cites, "uncitable_evidence_count": unavailable})
        local_rules[code] = rule

    context = {"schema": _CONTEXT_SCHEMA, "draft_schema": _DRAFT_SCHEMA, "method": "rule_based_context",
               "model_connected": False, "source": {"manifest_sha256": signature, "advice_sha256": _identity(source)},
               "verdict": _verdict(source), "required_rule_ids": [rule["rule_id"] for rule in visible_rules if rule["required"]],
               "rules": visible_rules, "evidence": visible_evidence}
    context["context_sha256"] = _identity(context)
    native_details = {"failed_checks": deepcopy(source.get("failed_checks", [])),
                      "transient": deepcopy(source.get("transient"))}
    return context, local_rules, local_evidence, native_details


def review_context(directory: Path) -> dict:
    """Return a redacted list of selectable rule and evidence identifiers."""
    context, _, _, _ = _snapshot(directory)
    return context


def _draft(draft: dict) -> list[dict]:
    if (type(draft) is not dict or draft.keys() != {"schema", "context_sha256", "selections"}
            or draft["schema"] != _DRAFT_SCHEMA or _sha(draft["context_sha256"]) is None):
        raise ValueError("Review draft accepts only schema, context SHA-256 and selections")
    selections = draft["selections"]
    if type(selections) is not list or not 1 <= len(selections) <= _MAX_RULES:
        raise ValueError("Review draft requires a bounded nonempty selection list")
    for item in selections:
        if (type(item) is not dict or item.keys() != {"rule_id", "evidence_ids"}
                or not isinstance(item["rule_id"], str) or not _CODE.fullmatch(item["rule_id"])):
            raise ValueError("A review selection accepts only original rule and evidence identifiers")
        evidence = item["evidence_ids"]
        if (type(evidence) is not list or len(evidence) > _MAX_REFERENCES
                or any(not isinstance(id_, str) or not _EVIDENCE_ID.fullmatch(id_) for id_ in evidence)
                or len(set(evidence)) != len(evidence)):
            raise ValueError("Review selection evidence must be a bounded list of distinct identifiers")
    return selections


def validate_review(directory: Path, draft: dict) -> dict:
    """Validate a selection and resolve it to the original local native evidence."""
    selections = _draft(draft)
    context, rules, evidence, native_details = _snapshot(directory)
    if draft["context_sha256"] != context["context_sha256"]:
        raise ValueError("Review draft does not match the current local rule advice and evidence")
    contract = {rule["rule_id"]: rule for rule in context["rules"]}
    selected = [item["rule_id"] for item in selections]
    if len(selected) != len(set(selected)) or any(code not in contract for code in selected):
        raise ValueError("Review draft contains unknown or repeated rule identifiers")
    if not set(context["required_rule_ids"]).issubset(selected):
        raise ValueError("Review draft omits a mandatory rule or verdict qualification")

    result = []
    for item in selections:
        code, cited = item["rule_id"], item["evidence_ids"]
        allowed = set(contract[code]["evidence_ids"])
        if not set(cited).issubset(allowed) or (allowed and not cited):
            raise ValueError("Review draft cites evidence outside the original rule or omits available citations")
        if contract[code]["required"] and set(cited) != allowed:
            raise ValueError("Review draft omits supporting evidence for a mandatory rule")
        original = rules[code]
        result.append({"rule_id": code, "severity": original["severity"], "basis": original["basis"],
                       "observation": deepcopy(original["observation"]), "suggestion": original["suggestion"],
                       "uncitable_evidence_count": contract[code]["uncitable_evidence_count"],
                       "evidence": [{"evidence_id": id_, **evidence[id_]} for id_ in cited]})
    return {"schema": _RESULT_SCHEMA, "method": "validated_rule_selection", "model_connected": False,
            "permissions": {"read_only": True, "execute": False}, "context_sha256": context["context_sha256"],
            "source": context["source"], "verdict": context["verdict"], "required_rule_ids": context["required_rule_ids"],
            "native_verdict_details": native_details, "selected_rule_ids": selected, "recommendations": result}
