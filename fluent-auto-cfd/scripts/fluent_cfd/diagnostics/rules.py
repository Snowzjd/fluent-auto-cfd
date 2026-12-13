"""Evidence-based physical screening of accepted native CHT reports."""

from __future__ import annotations

import json
import math

from ..config.models import SIDES
from ..monitoring.conservation import sensible_qualified
from ..monitoring.diagnosis import _finite
from ..monitoring.outlet_history import outlet_history
from ..verification import Verified


_DOMAINS = (*SIDES, "solid", "global")
_TEMPERATURE_TOL_K = 1e-5
_SHORT_RATIO = 1.0


def _verified(run: Verified) -> None:
    if not isinstance(run, Verified):
        raise ValueError("Diagnostics require a Verified run from native evidence replay")
    if (run.manifest.get("case_sha256") != run.case.sha256
            or run.manifest.get("mesh_sha256") != run.case.mesh.sha256):
        raise ValueError("Diagnostic run identity differs from its case or mesh")


def _value(payload, key):
    value = payload.get(key)
    return value if _finite(value) else None


def _rule(code, status, trigger, applicability, basis, evidence, suggestion, *, severity="warning"):
    return {"code": code, "status": status, "severity": severity if status == "triggered" else "info",
            "trigger": trigger, "applicability": applicability, "basis": basis,
            "evidence": evidence, "suggestion": suggestion}


def _screen(applicable, triggered, complete):
    if not applicable:
        return "not_applicable"
    if triggered:
        return "triggered"
    return "clear" if complete else "insufficient_evidence"


def _wall_temperature(run, metrics):
    case = run.case
    imposed = [case.physics.solid_initial_temperature_k]
    for side in SIDES:
        stream = getattr(case, side)
        imposed.extend((stream.inlet_temperature_k, stream.backflow_temperature_k, stream.initial_temperature_k))
    low, high = min(imposed), max(imposed)
    observed = {side: _value(metrics, side + "_t_wall_k") for side in SIDES}
    outside = [side for side, value in observed.items() if value is not None
               and not low - _TEMPERATURE_TOL_K <= value <= high + _TEMPERATURE_TOL_K]
    applicable = case.physics.energy and case.physics.exterior_heat_flux_w_m2 == 0
    return _rule("wall_temperature_envelope", _screen(applicable, outside, None not in observed.values()),
                 {"wall_mean_k": observed, "range_k": [low, high], "tolerance_k": _TEMPERATURE_TOL_K,
                  "outside": outside}, "被动绝热外壁 CHT，稳态或瞬态末步。",
                 "围绕入口、回流和初始温度构建参考包络，检查流体侧壁面面积加权均温。",
                 ["resolved-case.json", "results/g3.json:metrics"], "核对热源、温度边界及体场局部极值。")


def _directions(run, metrics):
    flows, energy, wrong_flow, wrong_heat = {}, {}, [], []
    coordinates = run.setup.get("geometry", {}).get("port_coordinates_m", {})
    for side in SIDES:
        inlet = _value(metrics, side + "_m_in_kg_s")
        outlet = _value(metrics, side + "_m_out_kg_s")
        points = coordinates.get(side, {})
        first, last = (_value(points, role) for role in ("inlet", "outlet"))
        axis = getattr(run.case, side).axis
        projected = (last - first) * (1 if axis[0] == "+" else -1) if first is not None and last is not None else None
        flows[side] = {"inlet_kg_s": inlet, "outlet_kg_s": outlet,
                       "axis": axis, "signed_port_displacement_m": projected}
        if ((inlet is not None and inlet <= 0) or (outlet is not None and outlet >= 0)
                or (projected is not None and projected <= 0)):
            wrong_flow.append(side)
        tin, tout = (_value(metrics, f"{side}_t_{role}_k") for role in ("in", "out"))
        duty = _value(metrics, side + "_duty_w")
        energy[side] = {"inlet_k": tin, "outlet_k": tout, "positive_duty_w": duty}
        if ((tin is not None and tout is not None and (tout >= tin if side == "hot" else tout <= tin))
                or (duty is not None and duty <= 0)):
            wrong_heat.append(side)
    flow_complete = all(None not in (row["inlet_kg_s"], row["outlet_kg_s"], row["signed_port_displacement_m"])
                        for row in flows.values())
    heat_complete = all(None not in row.values() for row in energy.values())
    steady = run.case.control.mode == "steady"
    return [
        _rule("net_flow_direction", _screen(True, wrong_flow, flow_complete), {"sides": flows, "unexpected": wrong_flow},
              "有带符号质量流量及 G2 端口坐标的稳态和瞬态末步。", "进入本域为正，出口为负，入口至出口应沿配置轴向。",
              ["setup/setup-readback.json:geometry", "results/g3.json:metrics"], "核对两侧端口与域归属，并查看出口截面的速度法向分布。"),
        _rule("steady_heat_direction", _screen(steady, wrong_heat, heat_complete),
              {"sides": energy, "unexpected": wrong_heat if steady else []}, "仅稳态冷热交换。",
              "稳态热侧降温、冷侧升温，按各侧正热负荷约定检查壁热。瞬态需计入流体与固体蓄热。",
              ["results/g3.json:metrics"], "核对冷热域及热通量符号，复核壁面与端口热收支。"),
    ]


def _conservation(run):
    limits = run.case.criteria
    balance = run.g3.get("balance", {})
    ratios = {"mass": {side: _value(balance.get("mass_error", {}), side) for side in SIDES},
              "energy": {domain: _value(balance.get("energy_error", {}), domain) for domain in _DOMAINS}}
    thresholds = {"mass": limits.mass_imbalance, "energy": limits.energy_imbalance}
    above = [f"{name}.{domain}" for name, domains in ratios.items() for domain, value in domains.items()
             if value is not None and not 0 <= value <= thresholds[name]]
    complete = all(None not in domains.values() for domains in ratios.values())
    cumulative = {}
    transient = run.case.control.mode == "transient"
    if transient:
        for domain in _DOMAINS:
            data = run.g3.get("cumulative", {}).get(domain, {})
            value = _value(data, "energy_error")
            cumulative[domain] = {"energy_error": value, "residual_j": _value(data, "residual_j"),
                                  "passed": data.get("passed") if type(data.get("passed")) is bool else None}
            if (cumulative[domain]["passed"] is False
                    or (value is not None and not 0 <= value <= limits.energy_imbalance)):
                above.append(f"cumulative_energy.{domain}")
        complete = complete and all(row["energy_error"] is not None and row["passed"] is not None
                                    for row in cumulative.values())
    complete = complete and type(balance.get("passed")) is bool
    return _rule("mass_energy_balance", _screen(True, above or balance.get("passed") is False, complete),
                 {"ratios": ratios, "limits": thresholds, "exceeded": above, "cumulative": cumulative},
                 "稳态末次守恒，或瞬态末步守恒与累积能量。",
                 "沿用原生 G3 分域通量和精度约束。瞬态的净热输入包含储能项。",
                 ["results/g3.json:balance", *(["results/g3.json:cumulative"] if transient else [])],
                 "查看超限的端口、耦合壁和储能；保留分域守恒一并判断。", severity="error")


def _schemes(run):
    case = run.case
    readback = run.g4.get("readback", {})
    pressure = readback.get("pressure_scheme")
    convection = readback.get("momentum_energy_scheme")
    time_mode = readback.get("models", {}).get("Time")
    flagged = []
    if isinstance(pressure, str) and pressure != "Second Order":
        flagged.append("pressure")
    if isinstance(convection, str) and convection != "Second Order Upwind":
        flagged.append("momentum_or_energy")
    if case.control.mode == "transient" and time_mode == "Unsteady, 1st-Order Implicit":
        flagged.append("first_order_time")
    complete = all(isinstance(item, str) for item in (pressure, convection, time_mode))
    return _rule("low_order_numerics", _screen(True, flagged, complete),
                 {"pressure": pressure, "momentum_energy": convection, "time_model": time_mode, "flagged": flagged,
                  "warmup_iterations": getattr(case.control, "first_order_iterations", 0),
                  "time_step_s": getattr(case.control, "time_step_s", None)}, "G4 终态离散方案。",
                 "低阶空间或时间离散需要用空间分辨率和时间步对照评估数值误差。稳态预迭代的阶数单独列出。",
                 ["results/g4.json:readback"], "在需要量化离散误差时对照不同网格和时间步。")


def _diameter(run):
    values = {side: getattr(run.case, side).hydraulic_diameter_m for side in SIDES}
    missing = [side for side, value in values.items() if value is None]
    return _rule("missing_hydraulic_diameter", _screen(True, missing, True), {"dh_m": values, "missing": missing},
                 "从流体侧计算 Re、Nu 与以入口速度为基准的 Darcy 因子。",
                 "三个量都需要单独定义的水力直径。Darcy 因子还需要流向特征长度。",
                 ["resolved-case.json:hot,cold"], "为各流道补充有几何依据的 Dh 和特征长度。")


def _short_channel(run):
    case = run.case
    areas = run.setup.get("geometry", {}).get("inlet_area_m2", {})
    mismatch = run.g3.get("balance", {}).get("wall_mismatch", {})
    sides, short = {}, []
    for side in SIDES:
        area = _value(areas, side)
        length = getattr(case, side).flow_length_m
        ratio = length / math.sqrt(area) if length is not None and area is not None and area > 0 else None
        if not _finite(ratio):
            ratio = None
        confirmed = _value(mismatch, side)
        sides[side] = {"length_m": length, "inlet_area_m2": area, "l_over_sqrt_area": ratio,
                       "wall_vs_advective_mismatch": confirmed}
        if ratio is not None and ratio <= _SHORT_RATIO:
            short.append(side)
    applicable = case.control.mode == "steady"
    complete = all(row["l_over_sqrt_area"] is not None for row in sides.values())
    return _rule("short_channel_context", _screen(applicable, short and applicable, complete),
                 {"sides": sides, "short_sides": short if applicable else [], "geometry_screen_limit": _SHORT_RATIO,
                  "wall_duty_mismatch_limit": case.criteria.wall_duty_mismatch,
                  "advective_check": case.criteria.advective_check}, "稳态通道，长度及入口面积已知。",
                 "L/√Ain ≤ 1 仅作几何短通道提示；壁面热负荷与端口显热回收分别由原生守恒证据给出。",
                 ["resolved-case.json:hot,cold,criteria", "setup/setup-readback.json:geometry", "results/g3.json:balance"],
                 "分别报告端口净热、显热回收和壁热。需要归因时核查端部传导与布置。")


def _sensible_snapshot(balance):
    def status(value):
        return value if value in ("pass", "fail", "unresolved") else None

    balance = balance if isinstance(balance, dict) else {}
    mismatch = balance.get("wall_mismatch")
    statuses = balance.get("wall_mismatch_status")
    required = balance.get("advective_required")
    return {"required": required if type(required) is bool else None,
            "wall_mismatch": {side: _value(mismatch, side) if isinstance(mismatch, dict) else None for side in SIDES},
            "wall_mismatch_status": {side: status(statuses.get(side)) if isinstance(statuses, dict) else None
                                     for side in SIDES},
            "advective_error": _value(balance, "advective_error"),
            "advective_status": status(balance.get("advective_status"))}


def _sensible_statuses(snapshot):
    return (snapshot["advective_status"], *snapshot["wall_mismatch_status"].values())


def _sensible_summary(qualified, g3, window, g4):
    if qualified:
        return "G3 末段窗口与 G4 独立复开均满足显热发布资格。"
    sentences = ["两侧端口效能未签发。原生 G3 和 G4 的验收判定保持不变。"]
    for stage, snapshots in (("G3 末段", (g3, *window)), ("G4 复开", (g4,))):
        states = {state for row in snapshots for state in _sensible_statuses(row)}
        if "fail" in states:
            sentences.append(f"{stage}有显热检查未通过。")
        if "unresolved" in states:
            sentences.append(f"{stage}有显热检查未决。")
        if None in states:
            sentences.append(f"{stage}缺少部分显热检查状态。")
    if not window:
        sentences.append("缺少 G3 末段窗口的显热记录。")
    return "".join(sentences)


def _sensible_release(run):
    code = "sensible_heat_mismatch"
    applicability = "稳态两侧端口效能的发布资格。"
    basis = "G3 全末段窗口和 G4 独立复开均须通过两侧壁热与端口显热的一致性检查，以及两侧显热平衡检查。"
    if run.case.control.mode != "steady":
        return _rule(code, "not_applicable", {}, applicability, basis, [], "")

    if (run.g3.get("balance") or {}).get("face_audit_required") is True:
        result = _rule(code, "insufficient_evidence",
                     {"sensible_qualified": False, "face_audit_required": True,
                      "scope": "窗口内只有邻接单元焓流。逐面静焓和比热积分需要单独复核。"},
                     applicability, "本工况 V221 的 Flow Rate Enthalpy 取邻接单元焓，不能代替端口面焓。"
                     "G3 原生分域能量按总热流与壁热核算。",
                     ["results/g3.json:balance,window", "results/g4.json:balance"],
                     "用 port-balance 复核末态逐面焓流和回流。末态合格也不能签发整个末窗的端口效能。")
        result["severity"] = "warning"
        return result

    g3 = _sensible_snapshot(run.g3.get("balance"))
    g4 = _sensible_snapshot(run.g4.get("balance"))
    raw_window = run.g3.get("window")
    window = []
    if isinstance(raw_window, (list, tuple)):
        for row in raw_window:
            row = row if isinstance(row, dict) else {}
            iteration = row.get("iteration")
            window.append({"iteration": iteration if type(iteration) is int else None,
                           **_sensible_snapshot(row.get("balance"))})

    qualified = sensible_qualified(run.g3, run.g4)
    failed = any("fail" in _sensible_statuses(row) for row in (g3, *window, g4))
    status = "clear" if qualified else "triggered" if failed else "insufficient_evidence"
    checks = run.g3.get("checks")
    criteria = run.case.criteria
    observation = {
        "scope": _sensible_summary(qualified, g3, window, g4),
        "sensible_qualified": qualified,
        **g3,
        "failed_checks": [name for name in ("advective_balance", "cold_wall_duty", "hot_wall_duty")
                          if isinstance(checks, dict) and checks.get(name) is False],
        "limits": {"advective_error": criteria.energy_imbalance, "wall_mismatch": criteria.wall_duty_mismatch},
        "g3_window": window,
        "window_iterations_requiring_review": [row["iteration"] for row in window
                                               if row["iteration"] is not None and
                                               any(value != "pass" for value in _sensible_statuses(row))],
        "g4": g4,
    }
    result = _rule(code, status, observation, applicability, basis,
                   ["results/g3.json:balance,window,checks", "results/g4.json:balance"],
                   "核对两侧带符号的面焓流、回流、端口总热和壁热。壁热单独报告，端口效能以显热资格为准。")
    if status == "insufficient_evidence":
        result["severity"] = "warning"
    return result


def _backflow(run):
    _, history = outlet_history(run)
    paths = history.pop("evidence")
    return _rule("pressure_outlet_backflow_area", _screen(True, history["trace"]["outlets"], history["complete"]),
                 {"measurement": "% area", **history}, "有可核对原始日志的压力出口。",
                 "Fluent 回流提示给出面数和面积占比。质量回流需要对反向法向质量通量积分。",
                 paths, "按出口 ID 检查时段、面法向、回流温度以及质量通量积分。")


def _nitrogen_scope(run):
    """Assess the limits of the laminar, zero-gravity regression, without changing any gate."""
    from ..physics.nitrogen import is_nitrogen, validate_nitrogen
    if not is_nitrogen(run.case):
        return []
    case = run.case
    validate_nitrogen(case)
    fluid = case.materials.fluid
    states = {side:fluid.at(getattr(case,side).inlet_temperature_k) for side in SIDES}
    delta_rho = abs(states["cold"]["density_kg_m3"]-states["hot"]["density_kg_m3"])
    gravity = 9.80665
    entrance, head, developing, sensitive = {}, {}, [], []
    for side in SIDES:
        stream = getattr(case,side)
        density = states[side]["density_kg_m3"]
        speed = stream.inlet_velocity_m_s
        length, diameter = stream.flow_length_m, stream.hydraulic_diameter_m
        re = density * speed * diameter / states[side]["dynamic_viscosity_pa_s"]
        estimate = .05 * re * diameter
        entrance[side] = {"inlet_re":re, "estimated_hydrodynamic_length_m":estimate,
                          "declared_length_m":length,"estimate_over_length":estimate/length}
        if estimate>=length:
            developing.append(side)
        dp = _value(run.g3["metrics"], side+"_dp_pa")
        vertical = density * gravity * length
        head[side] = {"hypothetical_full_vertical_head_pa":vertical,"forced_static_drop_pa":dp,
                      "head_over_forced_drop":vertical/dp if dp is not None and dp>0 else None,
                      "richardson_inlet_scale":gravity * diameter * delta_rho / density / speed**2}
        if dp is not None and 0 < dp <= vertical:
            sensitive.append(side)
    return [
        _rule("laminar_entrance_length", _screen(True,developing,True),
              {"sides":entrance,"possibly_developing":developing},
              "稳态层流直通道的入口发展量级。弯曲、变截面或入口已有速度剖面时需另核。",
              "按入口物性估计 Lh ≈ 0.05 Re Dh。若估计值不短于所给流道长度，提示检查发展段。"
              "此筛查不确定实际充分发展位置，也不判断热充分发展。",
              ["resolved-case.json:materials,hot,cold", "setup/setup-readback.json:geometry"],
              "对照多个流向截面的速度分布与温压，不把全程表观 Darcy 系数套作充分发展摩阻。"),
        _rule("gravity_omitted_scale", _screen(True,sensitive,
              all(v["head_over_forced_drop"] is not None for v in head.values())),
              {"sides":head, "pressure_scale_sensitive":sensitive,"reference_g_m_s2":gravity,
               "inlet_density_span_kg_m3":delta_rho, "actual_orientation_known":False},
              "未启用重力的变物性氮强制对流回归。安装方向未知。",
              "假设整个长度竖直，按入口密度比较 ρgL 与本次静压降。前者不小于后者时提示安装方向敏感。"
              "Ri 仅按入口间密度跨度、各侧 Dh 与速度估算，不能视为实测局部浮力作用。",
              ["resolved-case.json:physics,materials,hot,cold", "results/g3.json:metrics"],
              "用于设备时需另核高程、重力方向和变密度影响，不能由此推断真实压头或泵功。"),
    ]


def audit_run(verified: Verified) -> dict:
    """Return physical and numerical screens for an independently replayed run."""
    _verified(verified)
    metrics = verified.g3.get("metrics", {})
    rules = [_wall_temperature(verified, metrics), *_directions(verified, metrics), _conservation(verified),
             _schemes(verified), _diameter(verified), _short_channel(verified), _backflow(verified),
             _sensible_release(verified), *_nitrogen_scope(verified)]
    result = {"run_id": verified.folder.name, "case_sha256": verified.case.sha256,
              "mesh_sha256": verified.case.mesh.sha256, "mode": verified.case.control.mode,
              "accepted": {"g3": verified.g3.get("passed"), "g4": verified.g4.get("passed"),
                           "g3_outcome": verified.g3.get("status")},
              "rules": rules, "triggered": [rule["code"] for rule in rules if rule["status"] == "triggered"]}
    json.dumps(result, allow_nan=False)
    return result
