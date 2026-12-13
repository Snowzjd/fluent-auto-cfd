"""Chinese rule-based advice from existing Fluent archives, with evidence pointers."""

from __future__ import annotations

import json
from pathlib import Path

from ..monitoring.assessment import inspect_run
from ..results import digest
from .history import (
    _ARCHIVE_ERRORS, _failure_replay, _input_record, _member, _open_archive, _planned_transcripts, _verified_archive,
)
from .rules import audit_run


_FAILURE_ADVICE = {
    "inner_iteration_limit": ("步内残差存在不满足限值的窗口。", "逐步核对残差峰值和相应限值，保留已记录的拒绝状态。"),
    "residual_limit_exceeded": ("末段残差存在超限。", "分别查看连续性、动量和能量的末段曲线与配置限值。"),
    "residual_stagnation": ("末段存在残差停滞迹象。", "结合端口、壁热和守恒曲线复核停滞发生的区间。"),
    "divergence": ("末段残差持续增长。", "先确认首次增长的步号及相邻报告，核对异常原生信息。"),
    "native_solver_failure": ("原生记录有求解异常提示。", "从首次数值异常对应的步号复核输入、网格和原生报告。"),
    "native_interruption": ("原生记录有中断提示。", "核对进程退出记录与最后一次完整输出，保留断点信息。"),
    "native_temperature_clipping": ("原生记录显示温度被限幅。", "核对触发时刻、温度边界和相应场量记录。"),
    "nonphysical_residual": ("残差记录含不符合数值定义的值。", "定位对应方程和步号，核查原生报告是否完整。"),
    "nonphysical_monitor": ("原生监控量存在非物理或非有限值迹象。", "核对单位和对应分域报告，检查出现异常的首个样本。"),
    "outlet_backflow": ("原生记录有压力出口回流面积提示。", "按出口与步号查看面积占比，并单独积分反向质量通量。"),
    "incomplete_steps": ("残差或工程报告未覆盖完整的计划步数。", "核对最后完整的步号与报告区段，再判断剩余证据是否可恢复。"),
    "low_residual_drift": ("残差较低，但末段工程量仍漂移。", "联合查看压降、温度、壁热的稳定窗口与守恒记录。"),
    "monitor_oscillation": ("末段工程监控量出现振荡。", "核对采样时序以及相邻窗口的压降、温度和壁热变化。"),
}


def _pointer(folder: Path, name: str, expected: str | None = None, *, selector: str | None = None) -> dict:
    result = {"file": name, "selector": selector, "sha256": None, "integrity": "unavailable"}
    try:
        path = _member(folder, name)
        actual = digest(path)
    except (ValueError, OSError):
        return result
    result["sha256"] = actual
    result["integrity"] = ("observed_unsealed" if expected is None else
                           "matches_replay_evidence" if expected == actual else "changed_since_replay")
    return result


def _tip(code, severity, basis, observation, suggestion, evidence):
    return {"code": code, "severity": severity, "basis": basis, "observation": observation,
            "suggestion": suggestion, "evidence": evidence}


def _audit_advice(run, evidence):
    recommendations = []
    for rule in audit_run(run)["rules"]:
        if rule["status"] != "triggered" and not (
            rule["code"] == "sensible_heat_mismatch" and rule["status"] == "insufficient_evidence"
        ):
            continue
        pointers = []
        for source in rule["evidence"]:
            if isinstance(source, str):
                name, _, selector = source.partition(":")
                pointers.append(_pointer(run.folder, name, evidence.get(name), selector=selector or None))
            elif source.get("matches_recorded_hash") is True:
                name = source["file"]
                pointers.append(_pointer(run.folder, name, evidence.get(name), selector="压力出口回流提示"))
        recommendations.append(_tip(rule["code"], rule["severity"], rule["basis"], rule["trigger"], rule["suggestion"], pointers))
    return recommendations


def _rejected_sensible_tip(folder, evidence, balance, limits, failed_checks):
    reasons = sorted(set(failed_checks) & {"hot_wall_duty", "cold_wall_duty", "advective_balance"})
    if (not reasons and balance["advective_status"] == "pass"
            and all(balance["wall_mismatch_status"][s] == "pass" for s in ("hot", "cold"))):
        return []
    observation = {"scope": "末组样本的相对误差。拒绝项按完整稳态窗口判断。",
                   "required": balance["advective_required"], "failed_checks": reasons,
                   "wall_mismatch": balance["wall_mismatch"],
                   "wall_mismatch_status": balance["wall_mismatch_status"],
                   "advective_error": balance["advective_error"],
                   "advective_status": balance["advective_status"], "limits": limits}
    suggestion = ("核对两侧带符号的面焓流、回流、端口总热和壁热。仅凭差额不能归因于导热。"
                  + ("保留 G3 拒绝，不能用残差达标替代守恒。" if reasons else
                     "该检查仅作诊断，壁热不能替代可回收显热或换热效率。"))
    return [_tip("sensible_heat_mismatch", "warning",
                 "稳态流体侧壁热与 m·cp·ΔT 的差异，以及两侧显热相对差。",
                 observation, suggestion, [_pointer(folder, "results/g3.json", evidence.get("results/g3.json"),
                                                     selector="balance.wall_mismatch,balance.advective_error,checks")])]


def _passed(folder, record, input_record):
    run = _verified_archive(folder, record, input_record["manifest_sha256"])
    evidence = run.manifest["evidence"]
    recommendations = _audit_advice(run, evidence)
    outcome = run.g3["status"]
    details = {}
    if run.case.control.mode == "transient":
        stability = run.g3["statistical_stability"]["status"]
        details = {"physical_time_completed": run.g3["physical_time_completed"],
                   "statistical_convergence_claimed": run.g3["statistical_convergence_claimed"],
                   "statistical_stability": stability, "steps": run.g3["step"], "time_s": run.g3["time_s"]}
        observation = ("物理时间已推进到规定时刻，现有样本不足以评估统计稳定性。"
                       if stability == "insufficient_evidence" else "原生回放确认了规定的物理时间推进。")
        recommendations.append(_tip("transient_time_scope", "info", "G3 时间推进、统计窗口与 G4 独立复开。", observation,
                                     "将时间推进结果用于对应时刻的分析。需要统计收敛结论时，另核采样长度和统计窗口。",
                                     [_pointer(folder, "results/g3.json", evidence.get("results/g3.json"),
                                               selector="physical_time_completed,statistical_stability")]))
    elif not recommendations:
        recommendations.append(_tip("steady_evidence_preserved", "info", "G3 末段稳态守恒及 G4 独立复开。",
                                     "独立回放确认稳态验收，已应用的体检规则未触发。",
                                     "引用结果时附上工况哈希、G3 判据与 G4 复开证据。",
                                     [_pointer(folder, name, evidence.get(name))
                                      for name in ("results/g3.json", "results/g4.json")]))
    return {"input": input_record, "status": "passed", "accepted": True, "outcome": outcome,
            "evidence_status": "verified_g4", "transient": details or None, "recommendations": recommendations}


def _diagnostic_only(folder, record, input_record):
    rejection, replay_limited = None, False
    if record["status"] == "failed":
        try:
            rejection = _failure_replay(folder, record, input_record["manifest_sha256"])
        except _ARCHIVE_ERRORS:
            replay_limited = True

    names, diagnostic = [], {}
    try:
        names = _planned_transcripts(folder)
        diagnostic = inspect_run(folder)
    except _ARCHIVE_ERRORS:
        replay_limited = True
    raw = rejection["raw_evidence_sha256"] if rejection else {}
    pointers = [_pointer(folder, "run-manifest.json", input_record["manifest_sha256"], selector="status,failed_stage")]
    for name in ("results/g3.json", *names[-3:]):
        pointer = _pointer(folder, name, raw.get(name))
        if pointer["integrity"] in ("matches_replay_evidence", "observed_unsealed"):
            pointers.append(pointer)

    status = record["status"]
    conclusion = "已独立回放并确认 G3 拒绝。" if rejection else (
        "归档记录为失败，现有证据支持的内容以原始记录为准。" if status == "failed" else "归档在检查点暂停。")
    recommendations = [_tip("recorded_run_outcome", "warning" if status == "failed" else "info",
                             "运行清单和可取得的原生证据。", conclusion,
                             "保留原始状态与报告。需要进一步判断时优先补齐被拒绝阶段或暂停后的证据。", pointers)]
    if rejection and rejection["mode"] == "steady":
        recommendations.extend(_rejected_sensible_tip(folder, raw, rejection["sensible_heat"],
                                                      rejection["sensible_limits"], rejection["failed_checks"]))
    if rejection and rejection.get("energy_rejection"):
        from ..monitoring.energy_diagnosis import energy_findings
        for issue in energy_findings(rejection["energy_rejection"]):
            suggestion = ("检查原生分域均温和热流的输出精度，逐步复核蓄热误差界。保留原判，不用累计结果替代逐步验收。"
                          if issue["code"].endswith("unresolved") else
                          "复核对应步的分域热收支、初始条件、壁面配对及步内收敛，保留原始记录。")
            recommendations.append(_tip(issue["code"], issue["severity"], "逐步和累计热收支的原生证据回放。",
                                        {"summary": issue["message"], **issue["evidence"]}, suggestion,
                                        [_pointer(folder, "results/g3.json", raw["results/g3.json"],
                                                  selector="step_details,cumulative")]))
    findings = {finding["code"]: finding for finding in diagnostic.get("findings", [])
                if isinstance(finding, dict) and finding.get("code") in _FAILURE_ADVICE}
    for code, finding in findings.items():
        observation, suggestion = _FAILURE_ADVICE[code]
        if code == "outlet_backflow":
            outlets = (rejection["outlets"] if rejection else
                       diagnostic.get("summary", {}).get("backflow", {}).get("outlets", {}))
            observation = {"summary": observation, "basis": "面积百分数，不能直接解释为反向质量比例。",
                           "outlets": {k: {key: v[key] for key in ("status", "warning_count", "recent_ten")}
                                       for k, v in outlets.items()}}
        if code == "inner_iteration_limit":
            steps = [item["step"] for item in finding.get("evidence", [])
                     if isinstance(item, dict) and type(item.get("step")) is int and item["step"] > 0]
            observation = {"summary": observation, "failed_steps": steps[:20], "failed_step_count": len(steps),
                           "residual_limits": rejection.get("residual_limits") if rejection else None}
        recommendations.append(_tip(code, "warning", "离线诊断规则与对应的原生日志或 G3 报告。",
                                    observation, suggestion, pointers[1:]))
    transient = None
    time_completed = diagnostic.get("physical_time_completed")
    if type(time_completed) is bool:
        stability = diagnostic.get("statistics", {}).get("status")
        transient = {"physical_time_completed": time_completed,
                     "statistical_stability": stability if stability in ("insufficient_evidence", "stable", "varying") else None,
                     "statistical_convergence_claimed": False}
        if time_completed:
            recommendations.append(_tip("time_advance_without_acceptance", "warning", "归档 G3 时间推进与失败记录分别检查。",
                                         "记录显示物理时间已推进，归档仍未通过验收。",
                                         "保留时间推进与拒绝证据，针对未通过的判据复核相应采样窗口。", pointers))
    # Replayed check codes are generated by the acceptance code, not echoed
    # messages from the solver or the archive author.
    return {"input": input_record, "status": status, "accepted": False,
            "evidence_status": "verified_g3_rejection" if rejection else "recorded_diagnostic_only",
            "failed_stage": record.get("failed_stage") if record.get("failed_stage") in ("G0", "G1", "G2", "G3", "G4") else None,
            "failed_checks": rejection["failed_checks"] if rejection else [],
            "replay_limited": replay_limited, "transient": transient, "recommendations": recommendations}


def advise(directory: Path) -> dict:
    """Return local rule advice, with pointers to archived evidence and its SHA-256."""
    input_record = {"directory": str(directory)}
    try:
        folder, record, signature = _open_archive(directory)
        input_record = _input_record(folder, record, signature)
        report = (_passed(folder, record, input_record) if record["status"] == "passed"
                  else _diagnostic_only(folder, record, input_record))
    except _ARCHIVE_ERRORS:
        recorded = input_record.get("reported_status")
        failure_or_pause = recorded in {"failed", "paused"}
        report = {"input": input_record, "status": recorded if failure_or_pause else "invalid", "accepted": False,
                  "evidence_status": "recorded_diagnostic_only" if failure_or_pause else "unverified_archive",
                  "recommendations": [_tip("archive_unverified", "warning", "归档身份或原生回放检查未成立。",
                                           "现有归档证据无法支持独立判断。", "核对归档位置、清单、配置和原生文件完整性。", [])]}
    result = {"schema": "fluent-auto-cfd/advice-v1", "method": "rule_based", "model_connected": False,
              "permissions": {"read_only": True, "execute": False}, **report}
    json.dumps(result, allow_nan=False)
    return result
