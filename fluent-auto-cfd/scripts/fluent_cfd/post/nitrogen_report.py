"""Verified steady-N2 evidence and report sections. No pressure-independent enthalpy shortcut."""
from __future__ import annotations

from html import escape
from math import fsum, isclose, isfinite, log10

from ..config.models import SIDES
from ..monitoring.quantities import quantities
from ..physics.nitrogen import MATERIAL_SHA256, MAX_GAUGE_PA, TEMPERATURE_K, validate_nitrogen


def _face_output(run, ports, engineering):
    if ports is None:
        return {"qualified": False, "state": "not_requested"}
    if (ports.get("schema") != "fluent-auto-cfd/nitrogen-ports-v1"
            or ports.get("case_sha256") != run.case.sha256
            or ports.get("mesh_sha256") != run.case.mesh.sha256 or ports.get("run_id") != run.folder.name
            or ports.get("iteration") != run.g3["iteration"]
            or ports.get("native_files") != run.g3["files"]
            or ports.get("solver_sha256") != run.manifest["solver_sha256"]):
        raise ValueError("SCN2 field and report identities disagree")
    if (ports.get("qualified") is not True or ports.get("failed_checks") != []
            or not ports.get("checks") or not all(v is True for v in ports["checks"].values())
            or not ports.get("native_reopen_comparison") or engineering is None):
        return {"qualified":False, "state":"diagnostic_only", "failed_checks":ports.get("failed_checks",[])}
    cold, hot = run.case.cold.inlet_temperature_k, run.case.hot.inlet_temperature_k
    delta_h = run.case.materials.fluid.enthalpy_delta(cold,hot)
    m = []
    for side in SIDES:
        stream = ports[side]
        value = stream["inlet"]["mass_inward_kg_s"]
        if not isclose(value, run.g3["metrics"][side+"_m_in_kg_s"], rel_tol=1e-6,abs_tol=0.):
            raise ValueError("Inconsistent nitrogen face and report mass flow")
        if (value <= 0 or any(stream[port]["reverse_mass_fraction"] != 0 for port in ("inlet","outlet"))
                or not 0 < stream["q_sensible_signed_w"] or not 0 < stream["q_adv_signed_w"]):
            return {"qualified":False,"state":"flow_not_qualified"}
        m.append(value)
    maximum = min(m)*delta_h
    if not isfinite(maximum) or maximum <= 0:
        raise ValueError("Invalid same-pressure nitrogen enthalpy span")
    ratios = {s: ports[s]["q_sensible_signed_w"]/maximum for s in SIDES}
    if not all(0 < value <= 1 for value in ratios.values()):
        return {"qualified":False, "state":"terminal_ratio_outside_physical_bounds"}
    return {"qualified":True, "state":"verified_terminal_faces", "reference_power_w":maximum,
            "inlet_enthalpy_span_j_kg":delta_h, "terminal_sensible_ratio":ratios,
            "window_effectiveness_released":False, "reference_temperature_k":ports["sensible_zero_k"],
            "basis":"Final saved face fluxes and integrated cp. Same pressure and fluid, no reverse faces. "
                    "This terminal ratio does not establish port-face effectiveness throughout the G3 window."}


def extend(analysis, run, ports):
    """Record heat, pressure and residual histories separately with their own clocks."""
    case = run.case
    validate_nitrogen(case)
    points = []
    for sample in run.samples:
        m = quantities(sample,case)
        points.append({"iteration":sample["iteration"], **{
            f"{side}_{key}": m[f"{side}_{key}"] for side in SIDES
            for key in ("dp_pa","t_out_k","duty_w","q_ports_w","q_adv_w","mass_error")}})
    extrema = {}
    for side in SIDES:
        extrema[side] = {
            "cell_min_temperature_k":min(x[side+"_t_min"] for x in run.samples),
            "cell_max_temperature_k":max(x[side+"_t_max"] for x in run.samples),
            "cell_min_pressure_pa":min(x[side+"_p_min"] for x in run.samples) + case.physics.operating_pressure_pa,
            "cell_max_pressure_pa":max(x[side+"_p_max"] for x in run.samples) + case.physics.operating_pressure_pa,
            "inlet_mass_flux_kg_m2_s":analysis["metrics"][side+"_m_in_kg_s"]/run.setup["geometry"]["inlet_area_m2"][side],
        }
    engineering = analysis.get("engineering")
    using_power = None
    if engineering is not None:
        using_power = 1.e6*fsum(engineering[s]["dp_pa"]*engineering[s]["m_in_kg_s"]/
                              engineering[s]["inlet_properties"]["density_kg_m3"] for s in SIDES)
    residual_keys = tuple(type(case.criteria.residuals).model_fields)
    analysis["nitrogen"] = {
        "material_sha256":MATERIAL_SHA256,"property_interval_k":list(TEMPERATURE_K),
        "maximum_gauge_magnitude_pa":MAX_GAUGE_PA,"fit":"REFPROP fixed absolute pressure, linear interpolation in T",
        "material_readback":run.setup["materials"],"pressure_cost_uw":using_power,
        "pressure_cost_basis":"1e6 * sum(dp_static * measured_inlet_mdot / rho_in). Not shaft power.",
        "sampling":"Native flow reports and extrema at report boundaries only. No extrema inferred between samples.",
        "residual_history":[[r["iteration"],*(r[k] for k in residual_keys)] for r in run.residuals],
        "residual_keys":list(residual_keys), "history":points, "extrema":extrema,
        "max_window_mass_error": max(max(row["balance"]["mass_error"].values()) for row in run.g3["window"]),
        "max_window_energy_error": max(max(row["balance"]["energy_error"].values()) for row in run.g3["window"]),
        "window_iterations":run.g3["window_iterations"],"native_reopen_max_temperature_difference_k":
            max(abs(run.g3["metrics"][k]-run.g4["metrics"][k]) for k in run.g3["metrics"] if k.endswith("_k")),
        "terminal":_face_output(run,ports,engineering),
    }


def extra_rows(analysis, ports):
    values = analysis["nitrogen"]
    rows = [["入口质量通量","kg/(m²·s)",*(values["extrema"][s]["inlet_mass_flux_kg_m2_s"] for s in SIDES)]]
    if ports is not None and values["terminal"]["qualified"]:
        for label, unit, key in (
                ("末态逐面静焓功率","W","q_adv_signed_w"),
                ("末态逐面比热积分功率","W","q_sensible_signed_w"),
                ("逐面静焓与壁热相对差","1","signed_wall_mismatch")):
            rows.append([label,unit,*(ports[s][key] for s in SIDES)])
        rows.extend([
            ["出口面积加权标准差","K",*(ports[s]["outlet"]["temperature_area_std_k"] for s in SIDES)],
            ["出口面积温度均匀度","1",*(ports[s]["outlet"]["uniformity_area"] for s in SIDES)],
            ["末态逐面显热与上界之比","1",*(values["terminal"]["terminal_sensible_ratio"][s] for s in SIDES)]])
    return rows


def _chart(title, unit, steps, curves, log=False):
    def number(v):
        return f"1e{int(v)}" if log else f"{v:.5g}"
    finite = [log10(y) if log else y for _,_,ys in curves for y in ys if y is not None and (not log or y>0)]
    if len(steps)<2 or not finite:
        return ""
    lo,hi=min(finite),max(finite)
    if log:
        import math
        lo,hi=math.floor(lo),math.ceil(hi)
    def pos(x,y):
        value = log10(y) if log else y
        return 78+425*(x-steps[0])/(steps[-1]-steps[0]), 91 if hi==lo else 18+146*(hi-value)/(hi-lo)
    lines = []
    for label,tone,ys in curves:
        pen,parts="M",[]
        for x,y in zip(steps,ys,strict=True):
            if y is None or (log and y<=0):
                pen="M"
                continue
            a,b=pos(x,y)
            parts.append(f"{pen}{a:.2f} {b:.2f}")
            pen="L"
        lines.append(f'<path stroke="{tone}" stroke-width="1.7" fill="none" d="{"".join(parts)}"><title>{label}</title></path>')
    ticks=[hi,lo] if hi!=lo else [hi]
    if hi!=lo and (not log or hi-lo>1):
        ticks.insert(1,round((hi+lo)/2) if log else (hi+lo)/2)
    guides=""
    for val in ticks:
        y=91 if hi==lo else 18+146*(hi-val)/(hi-lo)
        guides += f'<path d="M78 {y}H503" stroke="#d5e3eb" stroke-dasharray="3 4"/><text x="70" y="{y+5}" text-anchor="end">{number(val)}</text>'
    legend="".join(f'<span style="color:{tone}">━ {label}</span>' for label,tone,_ in curves)
    return (f'<section><b>{title} · {unit}</b><div class="leg">{legend}</div>'
            f'<svg viewBox="0 0 526 196" role="img" aria-label="{title}">{guides}{"".join(lines)}'
            f'<text x="78" y="188">{steps[0]}</text><text x="290" y="188" text-anchor="middle">迭代步</text>'
            f'<text x="503" y="188" text-anchor="end">{steps[-1]}</text></svg></section>')


def _charts(data):
    samples = data["history"]
    residuals = data["residual_history"]
    colors=["#245fbc","#c25825","#934db8","#956007","#008572"]
    label={"continuity":"连续性","x_velocity":"X","y_velocity":"Y","z_velocity":"Z","energy":"能量"}
    curves = [(label[key],colors[i],[r[i+1] for r in residuals]) for i,key in enumerate(data["residual_keys"])]
    plots=[_chart("缩放残差","对数轴",[r[0] for r in residuals],curves,True)]
    for name,key,unit in (("出口静温","t_out_k","K"),("静压降","dp_pa","Pa"),("壁热功率","duty_w","W")):
        ys=[(tag,color,[p[side+"_"+key] for p in samples]) for side,tag,color in
            (("hot","热侧","#c05426"),("cold","冷侧","#15679d"))]
        plots.append(_chart(name,unit,[p["iteration"] for p in samples],ys))
    return ('<style>.pc{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:12px}'
        '.pc section{padding:14px;background:#f5f9fc;border:1px solid #dfe8f0;border-radius:8px;min-width:0}'
        '.leg{display:flex;gap:6px 12px;flex-wrap:wrap;font-size:13px}.pc svg{width:100%;display:block;overflow:visible}'
        '.pc text{font:14px Segoe UI, Microsoft YaHei, sans-serif;fill:#375971}</style>'
        '<div class="pc">'+"".join(plots)+'</div><p>每步记录残差，工程量按报告间隔采样。零残差不参与对数作图。热、冷侧壁热接近时曲线会重合。</p>')


def _acceptance(a):
    """Expose the three independent criteria without certifying a second time."""
    from .report import _table
    criteria, data, stable = a["criteria"], a["nitrogen"], a["stability"]
    labels = {"continuity": "连续性", "x_velocity": "X 速度", "y_velocity": "Y 速度",
              "z_velocity": "Z 速度", "energy": "能量"}
    rows = [[labels[key], a["residual_peaks"][key], limit]
            for key, limit in criteria["residuals"].items()]
    n = criteria["residual_window"]
    table = _table(["缩放残差", f"末 {n} 步峰值", "上限"], rows)
    summary = [
        ["温度极差", "K", max(v for k, v in stable.items() if k.endswith("_k")), criteria["temperature_range_k"]],
        ["压降相对极差", "1", max(stable[s+"_dp_pa"] for s in SIDES), criteria["relative_range"]],
        ["壁热相对极差", "1", max(stable[s+"_duty_w"] for s in SIDES), criteria["relative_range"]],
        ["邻接单元焓流差相对极差", "1", max(stable[s+"_q_adv_w"] for s in SIDES), criteria["relative_range"]],
        ["分侧质量偏差", "1", data["max_window_mass_error"], criteria["mass_imbalance"]],
        ["分域和全域能量偏差", "1", data["max_window_energy_error"], criteria["energy_imbalance"]],
    ]
    control = a["control"]
    return (f'<p>前 {control["first_order_iterations"]} 步用一阶格式启动，再用二阶格式计算 '
            f'{control["second_order_iterations"]} 步。每 {control["report_every"]} 步记录工程量。'
            f'独立复开后，各原生温度指标与末态的最大差为 {data["native_reopen_max_temperature_difference_k"]:.6g} K。</p>'
            +table+_table(["末窗检查", "单位", "最大值", "上限"], summary)
            +'<p>相对极差取最大值减最小值，再除以均值的绝对值。温度直接用极差，取各侧及固体的最大值。'
            '零表示在原生报告的打印精度内未见变化。残差、稳定性及守恒均须满足要求。</p>')


def _field_view(data):
    from .report import _table, _percent
    names = {"hot":"热流体", "cold":"冷流体", "solid":"固体"}
    body = "<h2>三维场与流向截面</h2>"
    body += _table(["区域","单元数","密度范围 kg/m³","体积均温 K","与原生均温之差 K"],
                   [[names[k], row["count"], " – ".join(f"{v:.6g}" for v in row["density_range_kg_m3"]),
                     row["t_bulk_k"], row["bulk_temperature_error_k"]] for k,row in data["summary"].items()])
    body += _table(["各侧 95% 截面","正向质量均温 K","面积均压 Pa","温度标准差 K","全程质量流量最大相对差"],
                   [[names[s], p[-1]["t_mass_forward_k"],p[-1]["p_area_pa"],p[-1]["t_std_k"],
                     _percent(max(max(row["difference_from_native_inlet"],row["difference_from_native_outlet"])
                                  for row in p))] for s,p in data["profiles"].items()])
    body += ("<p>VTK 读取的每个域均与原生 CFF 单元数据核对。顺每侧流向从 5% 到 95% 取 17 个截面，"
             "按各单元密度积分法向质量通量。表内最大相对差对比所有截面与原生入口、出口质量流量。"
             "胞元常值重构用于分析流动发展，95% 截面仍在流道内部。守恒判据采用 Fluent 原生面报告。</p>")
    if "figures" in data:
        for key,label in (("temperature","截面温度"),("vectors","速度矢量"),
                          ("streamlines","三维流线投影"),("profiles","沿各自流向的温压与整壁均温")):
            path = escape(data["figures"][key]["file"])
            body += f'<figure><img src="figures/{path}" alt="{label}"><figcaption>{label}</figcaption></figure>'
    return body


def render(a, ports, cells):
    from .report import _table, _wrap, _cards, _note, _percent, _native_rows, _engineering_rows
    from .cell_view import render_cells
    q, bal, data = a["metrics"], a["balance"], a["nitrogen"]
    title = escape(a["name"])
    def table(rows):
        return _table(["指标","单位","热侧","冷侧"],rows)
    header = (f'<header><small>FLUENT 2022 R1　 /　 变物性氮 · 316 不锈钢　 /　 G0–G4</small>'
              f'<h1>{title}</h1>逆流共轭换热　·　{a["cell_count"]:,} 单元　·　{a["iteration"]:,} 步　·　'
              f'{a["sample_count"]} 组监控　·　已独立复开</header>')
    body = header + _cards([("热侧壁面放热",q["hot_duty_w"],"W"),("冷侧壁面吸热",q["cold_duty_w"],"W"),
        ("热侧静压降",q["hot_dp_pa"],"Pa"),("冷侧静压降",q["cold_dp_pa"],"Pa")])
    body += _note("单元级数值回归。两侧均为 5 MPa 超临界氮，重力关闭，层流，外壁绝热。不能据此认定实验吻合、网格无关、浮升力影响可忽略或整机性能。")
    body += "<h2>工况与物性范围</h2>"
    body += table([[label,unit,*(a[s][key] for s in SIDES)] for label,key,unit in (
        ("入口给定温度","inlet_temperature_k","K"),("入口速度","inlet_velocity_m_s","m/s"),
        ("出口表压","outlet_gauge_pressure_pa","Pa"))] + [
        [label,unit,*(f'{data["extrema"][s][key]:.10g}' for s in SIDES)] for label,key,unit in (
        ("入口质量通量","inlet_mass_flux_kg_m2_s","kg/(m²·s)"),
        ("监测时刻单元最低温度","cell_min_temperature_k","K"),("监测时刻单元最高温度","cell_max_temperature_k","K"),
        ("监测时刻最低绝压","cell_min_pressure_pa","Pa"),("监测时刻最高绝压","cell_max_pressure_pa","Pa"))])
    body += ("<p>氮气密度、比热、导热率、黏度取自 REFPROP 9.1，沿 5 MPa 等压线分段线性插值。"
             "实际核查区间为 150–220 K，单元表压幅值不超过 1 kPa。按监控时刻检查，不能排除采样间的变化。"
             "316 不锈钢的比热及导热率采用 NIST 低温拟合，固体标称密度 8,000 kg/m³。固体参与轴向导热。</p>")
    body += "<h2>残差、热工量与守恒</h2>"+_charts(data)
    body += ("<p>末段监测步号为 "+"、".join(map(str,data["window_iterations"]))+
             "。各侧独立核对质量、端口总热流与界面壁热，另核对固体及全域。相对能量误差按交换功率归一。</p>")
    body += _acceptance(a)
    body += "<h3>末次原生守恒核对</h3>"
    body += _table(["域","质量偏差","热量偏差","热量余项 W","判定"],
                   [[label,_percent(bal["mass_error"][key]) if key in SIDES else "—",
                     _percent(bal["energy_error"][key]),bal["residual_w"][key],
                     "通过" if bal["precision_status"][key]=="pass" else "待复核"]
                    for key,label in (("hot","热流体"),("cold","冷流体"),("solid","固体"),("global","全域"))])
    body += "<h2>原生末态与逐面复核</h2>"+table(_native_rows(a))
    body += ("<p>端口总热流按流入为正。V221 的 Flow Rate Enthalpy 在本例使用邻接单元焓。"
             "它与端口面上的静焓存在差别，仅供诊断。变物性沿面温度分布积分，不能直接将平均温度代入比焓。</p>")
    terminal = data["terminal"]
    if terminal["qualified"]:
        body += table(extra_rows(a, ports)[1:])
        body += _cards([("末态逐面静焓差异",_percent(ports["signed_advective_imbalance"]),""),
                       ("末态逐面比热积分差异",_percent(ports["sensible_imbalance"]),""),
                       ("同压换热上界",terminal["reference_power_w"],"W")])
        body += ("<p>逐面静焓采用 −Σ ṁ·h，正号表示流入。另从 150 K 积分 cₚ(T) 到每个面温，独立求和。"
                 "上界取两侧较小入口质量流量乘入口比焓跨度。表中比值只描述已保存的末态，不代替整个收敛窗口的效能验收。"
                 "温度均匀度按绝对温度归一化的面积平均绝对偏差计算，需同时查看标准差。</p>")
    elif ports is not None:
        body += _note("逐面数据未满足全部条件。保留诊断结果，不发布端口比值。请查看逐面核算文件。")
    else:
        body += _note("此报告未请求末态逐面数据。可加 --ports 输出面焓与温度均匀性。")
    if "engineering" in a:
        eng=a["engineering"]
        body += "<h2>热工水力指标</h2>"+table(_engineering_rows(eng))
        body += _cards([("端温差对数平均值",eng["exchanger"]["lmtd_k"],"K"),
                       ("表观 UA",eng["exchanger"]["ua_w_k"],"W/K"),
                       ("两侧折算静压功率",data["pressure_cost_uw"],"µW")])
        body += ("<p>Re、Pr、Darcy 按各侧入口温度取物性。有效 h 取壁热除以实测湿面积与代表温差，"
                 "代表温差是两端质量加权静温算术平均值与壁面面积均温之差的绝对值。Nu 的导热率按该流体平均温度求值。"
                 "表观摩阻包含入口、流动发展及变密度影响。静压功率是两侧 Δp 乘各自入口体积流量之和，不能代替泵功耗。</p>")
    else:
        body += _note("出口回流或流动证据不完整。本报告保留原生数据，不签发单向热工指标。")
    if "fields" in a:
        body += _field_view(a["fields"])
    body += render_cells(cells,_table,_note)
    body += ('<h2>复核入口</h2><p>运行 <code>'+escape(a["run_id"])+'</code><br>网格 SHA-256 <code>'+
             a["mesh_sha256"]+'</code><br>工况 SHA-256 <code>'+a["case_sha256"]+'</code></p>'
             '<p><a href="analysis.json">指标和曲线数据</a>　<a href="metrics.csv">指标表</a>　'
             '<a href="native-reports.json">原生数值及行号</a>　<a href="diagnosis.json">诊断记录</a>')
    if ports:
        body += '　<a href="port-balance.json">逐面核算</a>'
    if cells:
        body += '　<a href="cell-audit.json">单元审计</a>'
    return _wrap(a["name"],body+'</p>')
