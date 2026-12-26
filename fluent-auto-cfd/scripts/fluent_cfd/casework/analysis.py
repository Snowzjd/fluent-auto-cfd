"""Derived engineering diagnostics. A completed run never implies design acceptance."""
from __future__ import annotations

import math


def net_quality(record,info):
    """Outlet mass quality from signed through-flow, not the vapor volume fraction."""
    outlets=[z["name"] for z in info["zones"] if z["kind"] in ("pressure-outlet","outflow","mass-flow-outlet")]
    if not outlets or "vapor_kg_s" not in record:
        return None
    if any(record[k][z]>0 for z in outlets for k in ("mass_kg_s","vapor_kg_s","liquid_kg_s")):
        return None
    total=-math.fsum(record["mass_kg_s"][z] for z in outlets)
    vapor=-math.fsum(record["vapor_kg_s"][z] for z in outlets)
    return vapor/total if total>0 and 0<=vapor<=total else None


def pressure_drop(record,info):
    """Only infer a pressure difference for one unambiguous pair of ports."""
    if "pressure_pa" not in record:
        return None
    inlet=[z["name"] for z in info["zones"] if z["kind"] in
           ("velocity-inlet","pressure-inlet","mass-flow-inlet")]
    outlet=[z["name"] for z in info["zones"] if z["kind"] in
            ("pressure-outlet","mass-flow-outlet","outflow")]
    if len(inlet)!=1 or len(outlet)!=1 or set(inlet+outlet)!=set(record["pressure_pa"]):
        return None
    return record["pressure_pa"][inlet[0]]-record["pressure_pa"][outlet[0]]


def boiling_balance(initial,final,records):
    """End-of-step quadrature. Report the storage estimate separately from solver convergence."""
    if "total_mass_kg" not in initial or "total_mass_kg" not in final:
        return None
    net=math.fsum(row["mass_kg_s"]["Net"]*row["dt"] for row in records)
    scale=math.fsum(row["mass_scale_kg_s"]*row["dt"] for row in records)
    delta=final["total_mass_kg"]-initial["total_mass_kg"]
    norm=max(abs(net),abs(delta),scale)
    return {"end_step_net_inflow_kg":net,"domain_storage_change_kg":delta,
            "storage_minus_inflow_kg":delta-net,"throughput_scale_kg":scale,
            "normalized_difference":abs(delta-net)/norm if norm else None}


def _history(records):
    keys=sorted({k for row in records for k in row["residuals"]})
    result={}
    for k in keys:
        y=[row["residuals"][k] for row in records if k in row["residuals"]]
        result[k]={"last":y[-1],"first":y[0],"minimum":min(y),"maximum":max(y),
                   "log10_reduction":math.log10(y[0])-math.log10(y[-1]) if min(y[0],y[-1])>0 else None}
    return result


def analyze(checked):
    bundle=checked["bundle"]
    info=bundle["source"]["case"]
    transient=bundle["plan"]["mode"]=="transient"
    parts=checked["parts"]
    records=[r for part in parts for r in part["records"]]
    rows=[r for part in parts for r in part["rows"]]
    meta=parts[-1]["fields"]
    warnings=sorted({w for p in parts for w in p["solver"]["warnings"]})
    actions=[]
    if "reversed-flow" in warnings:
        actions.append("出口出现局部回流。请核查出口距离、回流温度、相分率及方向，保持原边界并单独复核。")
    if "unused-dual-electric-conductivity" in warnings:
        actions.append("Fluent 提示未识别双电势电导率。当前 Case 未启用该电模型，材料和边界指纹一致，仍请复核材料来源。")
    if "periodic-shadow-display" in warnings:
        actions.append("Fluent 报告周期影子区域显示选项受限，已保留原始记录。")
    if checked["receipt"]["experimental"]:
        actions.append("本次运行使用试验模式。需结合目标版本进行独立对照，不能沿用其他版本的验证结论。")
    if not checked["receipt"]["reopened"]:
        actions.append("当前为暂停检查点。尚未完成独立复开。")
    missed=[r["step"] if transient else r["iteration"] for r in records if r["residual_max_ratio"]>1]
    if missed and transient:
        actions.append("部分物理步在步末仍超过残差目标。建议减小时间步、增加内迭代，并比较相同物理时刻的结果。")
    if not transient and records[-1]["residual_max_ratio"]>1:
        actions.append("末次残差未达标。检查残差趋势、质量收支和边界量是否稳定，再决定是否继续迭代。")
    if checked["receipt"]["mass_target_last"] is False:
        actions.append("稳态质量净差相对进出流量超过目标，请检查敛散趋势及各支路。")
    if transient:
        actions.append("瞬态流量净值包含域内储量变化。应结合体积分和时步敏感性判断稳定性。")
    if info["phases"]:
        actions.append("汽相体积分数与出口质量含汽率含义不同。质量流量取区域净值，回流时需要逐面复核。")
        actions.append("相变热量还受焓基准、壁面沸腾项和储能变化影响。报告保留原生热量，未据此签发能量守恒结论。")
        actions.append("SV_MASS_TRANSFER 保留原生数值范围。正负号及对应相对需要通过模型与原生报告复核。")
    if info.get("udf"):
        actions.append("本次运行含用户确认的本地 UDF。文件指纹校验不能证明任意用户代码的运行行为。")
    segment_rows=[]
    prior=None
    for part in parts:
        row={"iteration":part["final"]["iteration"],"step":part["final"]["step"],
             "time_s":part["final"]["time_s"],"subdivisions":part["controls"]["subdivisions"],
             "inner_limit":part["controls"]["inner"],"pressure_relaxation":part["controls"]["pressure"],
             "momentum_relaxation":part["controls"]["momentum"]}
        if "phases" in part["fields"]:
            first=prior or part["initial_fields"]["phases"]
            prior=part["fields"]["phases"]
            row.update(prior)
            balance=boiling_balance(first,prior,part["records"])
            if balance:
                row.update(balance)
        segment_rows.append(row)
    q=[r["courant_max"] for r in records if r["courant_max"] is not None]
    return {"schema":"case-diagnostics/v1","status":checked["receipt"]["status"],
            "manifest_sha256":checked["receipt"]["manifest_sha256"],
            "solver":parts[0]["solver"],"geometry_sha256":checked["manifest"]["geometry_sha256"],
            "boundary_sha256":checked["manifest"]["boundary_sha256"],
            "physics_sha256":checked["manifest"]["physics_sha256"],
            "mode":bundle["plan"]["mode"],"cell_count":info["cellCount"],"dimension":info["dimension"],
            "mesh":parts[0]["mesh"],"time_start_s":parts[0]["initial"]["time_s"],
            "time_end_s":records[-1]["time_s"],"records":len(records),
            "physical_steps":len(records) if transient else None,"iterations":len(rows),
            "residuals":_history(rows),"target_misses":len(missed),"first_miss":missed[0] if missed else None,
            "global_courant_max":max(q) if q else None,"final":records[-1],"field_ranges":meta["ranges"],
            "inlet_outlet_dp_pa":pressure_drop(records[-1],info),
            "outlet_net_vapor_mass_fraction":net_quality(records[-1],info),
            "phases":info["phases"],"checkpoints":segment_rows,"warnings":warnings,"next_checks":actions,
            "engineering_acceptance":None}
