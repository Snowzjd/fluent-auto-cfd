"""Derived engineering diagnostics. A completed run never implies design acceptance."""

from __future__ import annotations

import math
from itertools import pairwise


def net_quality(record, info):
    """Outlet mass quality from signed through-flow, not the vapor volume fraction."""
    outlets = [
        z["name"] for z in info["zones"] if z["kind"] in ("pressure-outlet", "outflow", "mass-flow-outlet")
    ]
    if not outlets or "vapor_kg_s" not in record:
        return None
    if any(record[k][z] > 0 for z in outlets for k in ("mass_kg_s", "vapor_kg_s", "liquid_kg_s")):
        return None
    total = -math.fsum(record["mass_kg_s"][z] for z in outlets)
    vapor = -math.fsum(record["vapor_kg_s"][z] for z in outlets)
    return vapor / total if total > 0 and 0 <= vapor <= total else None


def pressure_drop(record, info):
    """Only infer a pressure difference for one unambiguous pair of ports."""
    if "pressure_pa" not in record:
        return None
    inlet = [
        z["name"]
        for z in info["zones"]
        if z["kind"] in ("velocity-inlet", "pressure-inlet", "mass-flow-inlet")
    ]
    outlet = [
        z["name"] for z in info["zones"] if z["kind"] in ("pressure-outlet", "mass-flow-outlet", "outflow")
    ]
    if len(inlet) != 1 or len(outlet) != 1 or set(inlet + outlet) != set(record["pressure_pa"]):
        return None
    return record["pressure_pa"][inlet[0]] - record["pressure_pa"][outlet[0]]


def boiling_balance(initial, final, records):
    """End-of-step quadrature. Report the storage estimate separately from solver convergence."""
    if "total_mass_kg" not in initial or "total_mass_kg" not in final:
        return None
    net = math.fsum(row["mass_kg_s"]["Net"] * row["dt"] for row in records)
    scale = math.fsum(row["mass_scale_kg_s"] * row["dt"] for row in records)
    delta = final["total_mass_kg"] - initial["total_mass_kg"]
    norm = max(abs(net), abs(delta), scale)
    return {
        "end_step_net_inflow_kg": net,
        "domain_storage_change_kg": delta,
        "storage_minus_inflow_kg": delta - net,
        "throughput_scale_kg": scale,
        "normalized_difference": abs(delta - net) / norm if norm else None,
    }


def _history(records):
    keys = sorted({k for row in records for k in row["residuals"]})
    result = {}
    for k in keys:
        y = [row["residuals"][k] for row in records if k in row["residuals"]]
        result[k] = {
            "last": y[-1],
            "first": y[0],
            "minimum": min(y),
            "maximum": max(y),
            "log10_reduction": math.log10(y[0]) - math.log10(y[-1]) if min(y[0], y[-1]) > 0 else None,
        }
    return result


def _schedule(checked, parts, records):
    if checked["bundle"]["plan"]["mode"] != "transient":
        return None
    dt = [r["dt"] for r in records]
    inner = [r["inner_iterations"] for r in records]
    attempted = checked["manifest"]["attempts"]
    return {
        "nominal_dt_s": checked["bundle"]["plan"]["dt"],
        "min_dt_s": min(dt),
        "max_dt_s": max(dt),
        "last_dt_s": dt[-1],
        "dt_changes": sum(not math.isclose(a, b, rel_tol=1e-12) for a, b in pairwise(dt)),
        "target_time_s": checked["receipt"]["target_time_s"],
        "advanced_time_s": records[-1]["time_s"] - parts[0]["initial"]["time_s"],
        "physical_step_cap": checked["bundle"]["request"]["max_steps"],
        "inner_iterations_max": max(inner),
        "inner_iterations_mean": math.fsum(inner) / len(inner),
        "rollback_attempts": sum(a["verdict"] == "rollback" for a in attempted),
        "rejected_candidates": sum(a["verdict"] == "retry" for a in attempted),
    }


def clock_advice(receipt, records):
    """Report evidence for a next decision without granting another solver run."""
    clock = receipt["auto_time"]
    tail = records[-3:]
    worst = max(row["residual_max_ratio"] for row in tail)
    if receipt["status"] == "review_required":
        action, reason = "review", "请先解释复核差异，保留原始时间轨迹，再决定是否续算。"
    elif receipt["status"] == "paused":
        action, reason = "resume", "当前暂停保留了原时间计划。恢复时只推进剩余部分。"
    elif any(row["residual_max_ratio"] > 1 for row in records):
        action, reason = (
            "check_inner_convergence",
            "有物理步的末次残差超标。复核内迭代上限和时步敏感性，再决定是否延长。",
        )
    elif clock["purpose"] == "limited":
        action, reason = (
            "remaining_target",
            "已用尽本次推进预算，原生目标仍未到达。请确认剩余物理时长或步数。",
        )
    elif clock["purpose"] == "trial":
        action, reason = (
            "specify_horizon",
            "当前只有短试算。应依据热响应、流动时间尺度或实验观测窗口确定下一段时长。",
        )
    elif len(records) < 3:
        action, reason = "inspect_history", "已记录的物理步不足三步。请先检查更长的历史，避免据此推断趋势。"
    else:
        action, reason = (
            "check_time_resolution",
            "已完成计划。建议在相同物理时刻比较不同步长下的关键场量与端口积分。",
        )
    return {
        "action": action,
        "message": reason,
        "automatic_continuation": False,
        "recent_steps": len(tail),
        "recent_peak_target_ratio": worst,
        "remaining_native_time_s": max(0.0, clock["native_end_s"] - tail[-1]["time_s"])
        if clock["native_end_s"] is not None
        else None,
        "remaining_native_steps": max(0, clock["native_step"] - tail[-1]["step"])
        if clock["native_step"] is not None
        else None,
    }


def analyze(checked):
    bundle = checked["bundle"]
    info = bundle["source"]["case"]
    transient = bundle["plan"]["mode"] == "transient"
    parts = checked["parts"]
    records = [r for part in parts for r in part["records"]]
    rows = [r for part in parts for r in part["rows"]]
    meta = parts[-1]["fields"]
    warnings = sorted({w for p in parts for w in p["solver"]["warnings"]})
    actions = []
    extra = {}
    if clock := checked["receipt"].get("auto_time"):
        advice = clock_advice(checked["receipt"], records)
        extra.update(auto_time=clock, time_advice=advice)
        actions.append(advice["message"])
        if clock["dt_source"] == "duration_partition":
            actions.append("初始步长来自目标时长均分。请核对局部流动、传热及相变时间尺度。")
        if clock["nonuniform_boiling_tail"]:
            actions.append("本次计划包含较短的沸腾尾步。需单独核查末段相分率和储量与边界流量的差异。")
    if parts[0].get("native_scheme_change") == {"before": 24, "after": 20}:
        actions.append(
            "显式转为一阶瞬态时，Fluent 在首次迭代之前把压力速度耦合从 Coupled 切换到 SIMPLE。"
            "后续各段按转换后的方法核对。请在对比试验中记录此数值设置。"
        )
    if checked["receipt"].get("review") == "native_early_stop":
        actions.append(
            "原 Case 的 Fluent 收敛判据使稳态迭代提前结束。已按 Data 核算实际迭代数，"
            "请对照最后几次报告、残差和进出口收支复核提前停止条件。"
        )
    if (checked["manifest"].get("readback") or {}).get("review") == "reconstructed_phase_source":
        actions.append(
            "独立复开时输运主变量通过逐单元核对，但重建的相变源项差异超过复核阈值。"
            "请保留原始 Data 并核查末步源项，不用复开重建值替换原始值。"
        )
    if (checked["manifest"].get("readback") or {}).get("boundary_reconstruction"):
        actions.append(
            "独立复开时边界质量流量超过原核对阈值。已逐面复现纯相出口或入口流量重建，"
            "完整差异见归档 readback.boundary_reconstruction。保留原生值与待复核状态。"
        )
    if checked["receipt"].get("review") == "phase_storage_mismatch":
        actions.append(
            "本段总质量变化与边界净流入的归一化差异超过复核阈值，后续推进已停止。"
            "核查外部源项、界面离散、续算前后的相分率和时间步变化。"
        )
    if checked["receipt"].get("review") == "mixture_phase_mass_mismatch":
        actions.append(
            "分相质量积分之和与混合物密度积分不一致，后续推进已停止。核查各相的体积分数、密度定义与单元范围。"
        )
    if "reversed-flow" in warnings:
        actions.append("出口出现局部回流。请核查出口距离、回流温度、相分率及方向，保持原边界并单独复核。")
    if "unused-dual-electric-conductivity" in warnings:
        actions.append(
            "Fluent 提示未识别双电势电导率。当前 Case 未启用该电模型，材料和边界指纹一致，仍请复核材料来源。"
        )
    if "periodic-shadow-display" in warnings:
        actions.append("Fluent 报告周期影子区域显示选项受限，已保留原始记录。")
    if checked["receipt"]["experimental"]:
        actions.append("本次运行使用试验模式。需结合目标版本进行独立对照，不能沿用其他版本的验证结论。")
    if not checked["receipt"]["reopened"]:
        actions.append("当前为暂停检查点。尚未完成独立复开。")
    missed = [r["step"] if transient else r["iteration"] for r in records if r["residual_max_ratio"] > 1]
    if missed and transient:
        actions.append(
            "部分物理步在步末仍超过残差目标。建议减小时间步、增加内迭代，并比较相同物理时刻的结果。"
        )
    if not transient and records[-1]["residual_max_ratio"] > 1:
        actions.append("末次残差未达标。检查残差趋势、质量收支和边界量是否稳定，再决定是否继续迭代。")
    if checked["receipt"]["mass_target_last"] is False:
        actions.append("稳态质量净差相对进出流量超过目标，请检查敛散趋势及各支路。")
    if transient:
        actions.append("瞬态流量净值包含域内储量变化。应结合体积分和时步敏感性判断稳定性。")
    if info["phases"]:
        actions.append("汽相体积分数与出口质量含汽率含义不同。质量流量取区域净值，回流时需要逐面复核。")
        actions.append(
            "相变热量还受焓基准、壁面沸腾项和储能变化影响。报告保留原生热量，未据此签发能量守恒结论。"
        )
        if "mass_transfer_raw" in meta["ranges"]:
            actions.append(
                "SV_MASS_TRANSFER 保留原生数值范围。请通过模型与原生报告复核正负号、单位及相间传递方向。"
            )
        if "alpha_jump_max" not in meta["phases"]:
            actions.append("Data 未提供上一时层的汽相体积分数。无法据此判断最后一步的体积分数跃变。")
    if checked["bundle"]["request"].get("max_courant") and any(r["courant_max"] is None for r in records):
        actions.append("部分物理步没有打印全局 Courant 数。这些步无法使用 Courant 数触发调整。")
    if limit := checked["bundle"]["request"].get("max_courant"):
        exceeds = sum((r.get("courant_max") or 0) > limit for r in records)
        if exceeds:
            actions.append(f"已保存的物理步中有 {exceeds} 步超过全局 Courant 数调整阈值。请复核时步敏感性。")
    if info.get("udf"):
        actions.append("本次运行含用户确认的本地 UDF。文件指纹校验不能证明任意用户代码的运行行为。")
    segment_rows = []
    prior = None
    for part in parts:
        row = {
            "iteration": part["final"]["iteration"],
            "step": part["final"]["step"],
            "time_s": part["final"]["time_s"],
            "subdivisions": part["controls"]["subdivisions"],
            "inner_limit": part["controls"]["inner"],
            "pressure_relaxation": part["controls"]["pressure"],
            "momentum_relaxation": part["controls"]["momentum"],
        }
        if "pseudo_scale" in part["controls"]:
            row["pseudo_scale"] = part["controls"]["pseudo_scale"]
            row["pseudo_length_option"] = bundle["plan"]["pseudo_time"]["length_option"]
        if "phases" in part["fields"]:
            first = prior or part["initial_fields"]["phases"]
            prior = part["fields"]["phases"]
            row.update(prior)
            balance = boiling_balance(first, prior, part["records"])
            if balance:
                row.update(balance)
        segment_rows.append(row)
    q = [r["courant_max"] for r in records if r["courant_max"] is not None]
    return {
        **extra,
        "schema": "case-diagnostics/v1",
        "status": checked["receipt"]["status"],
        "manifest_sha256": checked["receipt"]["manifest_sha256"],
        "solver": parts[0]["solver"],
        "geometry_sha256": checked["manifest"]["geometry_sha256"],
        "boundary_sha256": checked["manifest"]["boundary_sha256"],
        "physics_sha256": checked["manifest"]["physics_sha256"],
        "mode": bundle["plan"]["mode"],
        "cell_count": info["cellCount"],
        "dimension": info["dimension"],
        "mesh": parts[0]["mesh"],
        "time_start_s": parts[0]["initial"]["time_s"],
        "time_end_s": records[-1]["time_s"],
        "records": len(records),
        "physical_steps": len(records) if transient else None,
        "iterations": len(rows),
        "schedule": _schedule(checked, parts, records),
        "review": checked["receipt"].get("review"),
        "import_field_error": parts[0].get("import_field_error"),
        "residuals": _history(rows),
        "target_misses": len(missed),
        "first_miss": missed[0] if missed else None,
        "global_courant_max": max(q) if q else None,
        "final": records[-1],
        "field_ranges": meta["ranges"],
        **({"rpi_walls": meta["rpi_walls"]} if "rpi_walls" in meta else {}),
        "inlet_outlet_dp_pa": pressure_drop(records[-1], info),
        "outlet_net_vapor_mass_fraction": net_quality(records[-1], info),
        "phases": info["phases"],
        "checkpoints": segment_rows,
        "warnings": warnings,
        "next_checks": actions,
        "engineering_acceptance": None,
    }
