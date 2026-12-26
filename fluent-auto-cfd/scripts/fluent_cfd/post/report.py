"""Portable engineering reports from verified Fluent records. No solver launch."""
# Local change (2026-12-15): verify zone identities for equal-sized CHT regions before plotting.
from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path

from ..config.models import SIDES
from ..monitoring.assessment import inspect_run
from ..monitoring.conservation import sensible_passed, sensible_qualified
from ..monitoring.diagnosis import diagnose
from ..monitoring.outlet_history import outlet_history
from ..results import digest, document, read, read_bound
from ..verification import verified_run, summary, replay_rejection
from .definitions import released_metrics
from .cell_view import render_cells
from .transient_view import render_thermometry, render_trajectory, terminal_thermometry, trajectory
from .native_reports import native_reports


def _fmt(value):
    if value is None:
        return "未定义"
    if type(value) in (float, int):
        return f"{value:.7g}"
    return escape(str(value))


def _percent(value):
    return "未判定" if value is None else f"{value * 100:.5g}%"


def _table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>' +
            "".join(f"<th>{_fmt(h)}</th>" for h in headers) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{_fmt(x)}</td>" for x in row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def _note(text):
    return '<p class="note">' + escape(text) + "</p>"


def _wrap(name, body):
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + escape(name) + """ · Fluent 工程报告</title><style>
*{box-sizing:border-box}body{background:#eff3f8;color:#16314a;margin:0;font:15px/1.65 "Segoe UI","Microsoft YaHei UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 36px;background:white}header{padding:27px 29px;background:#10314b;color:#f8fbff;border-radius:10px}
header small{color:#7be2cf;letter-spacing:1.4px}h1{font-size:32px;line-height:1.3;margin:10px 0;overflow-wrap:anywhere}h2{font-size:21px;margin:31px 0 10px}
h3{font-size:16px}p{margin:9px 0}p,code{overflow-wrap:anywhere}code{font-size:12px;color:#3c536b}
.note{background:#fff6e6;border-left:4px solid #ad6809;padding:10px 14px}.good{color:#006f5e}.bad{color:#ac331f}
table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}th,td{padding:8px 11px;text-align:right;border-bottom:1px solid #d9e3ea;white-space:nowrap}
th{color:#415974;background:#f0f5fa;font-size:13px}th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:15px;margin-top:17px}
.card{padding:16px 18px;background:#f0f6f7;border-radius:8px;color:#456277}.card b{display:block;font-size:23px;color:#123c50;font-variant-numeric:tabular-nums}
a{color:#1259aa}img{width:100%;display:block}figure{margin:18px 0;break-inside:avoid}figcaption{font-size:14px;color:#385775}
@media(max-width:680px){main{padding:14px}header{padding:19px}h1{font-size:24px}th,td{padding:7px;font-size:13px}}
@media print{main{max-width:none;padding:0}header{background:white;color:#123}h2,h3{break-after:avoid}tr,.cards{break-inside:avoid}.scroll{overflow:visible}table{font-size:11px}}
</style></head><body><main>""" + body + "</main></body></html>"


def _cards(items):
    return '<div class="cards">' + "".join(
        f'<div class="card">{escape(label)}<b>{_fmt(val)} {escape(unit)}</b></div>'
        for label,val,unit in items) + "</div>"


def _native_rows(a):
    q = a["metrics"]
    measurements = [("进流量","m_in_kg_s","kg/s"),("出流量（带符号）","m_out_kg_s","kg/s"),
                    ("入口质量加权静温","t_in_k","K"), ("出口质量加权静温","t_out_k","K"),
                    ("面积平均静压降","dp_pa","Pa"), ("流体侧壁温","t_wall_k","K"),
                    ("壁面热流（流入为正）","q_wall_w","W"),
                    ("原生端口热流之和","q_ports_w","W"),
                    ("邻接单元焓流差（诊断）" if "nitrogen" in a else "入口流量 × 比焓差","q_adv_w","W"),
                    ("体积加权静温","t_bulk_k","K")]
    return [[label,unit,*(q[s+"_"+key] for s in SIDES)] for label,key,unit in measurements]


def _engineering_rows(k):
    fields = [("有效对流换热系数","h_effective_w_m2_k","W/(m²·K)"),
              ("有效 Nu","nu_effective","1"), ("Re","re","1"), ("Pr","pr","1"),
              ("表观 Darcy 摩阻因子","darcy_apparent","1"),
              ("水力直径","hydraulic_diameter_m","m"),("流动长度","flow_length_m","m"),
              ("实测流体侧壁面积","wall_area_m2","m²")]
    return [[label,unit,*(k[s][key] for s in SIDES)] for label,key,unit in fields]


def _report_field_options(run):
    """Bind equally sized unnamed VTK blocks to the audited native CFF cell order."""
    from .field_reader import _expected_domains, cell_field_fingerprint
    domains = _expected_domains(run.mesh, run.zones)
    if len({row["count"] for row in domains.values()}) == len(domains):
        return {}

    import numpy as np
    from .cell_audit import _audited_cells
    cells = _audited_cells(run.folder)
    audit, arrays, _ = cells
    if (audit["source_status"] != "passed" or audit["case_sha256"] != run.case.sha256
            or audit["mesh_sha256"] != run.case.mesh.sha256 or audit["native_files"] != run.g3["files"]
            or audit["solver_sha256"] != run.manifest["solver_sha256"]
            or audit["iteration"] != run.g3["iteration"]):
        raise ValueError("CFF cell audit does not match the verified report input")
    fingerprints = {}
    for role, target in domains.items():
        item = audit["domains"][role]
        first, last = item["cell_ids"]
        if item["zone"] != target["name"] or last - first + 1 != target["count"]:
            raise ValueError("CFF cell range disagrees with the native zone census")
        ids = slice(first - 1, last)
        fingerprints[role] = cell_field_fingerprint(np, arrays["temperature_k"][ids], arrays["density"][ids])
    if len(set(fingerprints.values())) != len(domains):
        raise ValueError("Ambiguous native CFF temperature and density fingerprints")
    return {"cell_fingerprints": fingerprints, "audited_cells": cells}


def _field_analysis(run, dest, make_plots):
    from .field_reader import read_fields, field_summary
    from .sampling import along_path
    fields = read_fields(run.folder / "results", files=run.g3["files"], mesh=run.mesh, zones=run.zones,
                         reference=run.g3["metrics"], **_report_field_options(run))
    data = {"summary":field_summary(fields), "profiles":{}}
    geom = run.setup["geometry"]
    for name, row in data["summary"].items():
        target = geom["volumes_m3"][name]
        row["volume_error"] = abs(row["volume_m3"] - target) / target
        row["bulk_temperature_error_k"] = abs(row["t_bulk_k"] - run.g3["metrics"][name+"_t_bulk_k"])
        if row["volume_error"] > .001:
            raise ValueError("CFF volume disagrees with Fluent for " + name)
    for side in SIDES:
        grid = fields[side]
        axis = getattr(run.case,side).axis
        i = "xyz".index(axis[1])
        low, high = grid.bounds[2*i:2*i+2]
        if axis[0] == "-":
            low, high = high, low
        fractions = [.05 + .9 * j/16 for j in range(17)]
        coords = [low + f * (high-low) for f in fractions]
        rows = along_path(grid, axis=axis, coordinates_m=coords,
                          density_kg_m3=run.case.materials.fluid.constants()["density_kg_m3"])
        mass = run.g3["metrics"][side + "_m_in_kg_s"]
        for f,row in zip(fractions,rows):
            row["axial_fraction"] = f
            row["difference_from_native_inlet"] = abs(row["mass_flow_kg_s"]-mass)/mass
        data["profiles"][side] = rows
    if make_plots:
        from .plots import render
        figures = render(fields,run.case,geom,dest / "figures",metrics=run.g3["metrics"])
        data["figures"] = {k:{"file":v["file"],"sha256":v["sha256"]} for k,v in figures["figures"].items()}
    return data


def _port_detail(d):
    if not d:
        return ""
    content = "<h2>端口反流及带符号焓通量复核</h2>"
    content += _note("以下为最终保存状态的逐面诊断。反流质量占比按反向质量流量除以正反两向绝对流量之和计算。"
                     "求解日志给出回流面积占比，采样时刻也可能不同。两者不得互换。")
    content += _table(["侧别","反流面数","反流量 kg/s","反流质量占比","绝对质量均温 K","正向均温 K","带符号均温 K"],
                      [[label, r["reverse_faces"], r["reverse_mass_kg_s"], _percent(r["reverse_mass_fraction"]),
                        r["t_abs_k"],r["t_forward_k"],r["t_signed_k"]]
                       for label,r in (("热出口",d["hot"]["outlet"]),("冷出口",d["cold"]["outlet"]))])
    content += _table(["诊断量","单位","热侧","冷侧"], [
        [title,unit,*[f(d[s][key]) for s in SIDES]] for title,unit,key,f in (
            ("流体侧壁热幅值","W","duty_w",float),
            ("原口径显热","W","q_adv_report_w",float),
            ("带符号焓流差","W","q_adv_signed_w",float),
            ("带符号焓流差与壁热偏差","%","signed_wall_mismatch",_percent),
            ("端口总热流入减净焓流入","W","ports_remainder_w",float),
            ("端口与壁面总收支残差","W","residual_w",float))])
    content += ("<p>两侧带符号焓流差的不平衡率为 " + _percent(d["signed_advective_imbalance"]) +
                "。端口总热与净焓的差额包含尚未分解的分量，不能全部归因于导热。此核查不改变原始 G3 判定。</p>"
                '<p><a href="port-balance.json">逐面核算口径、分组结果与身份校验</a></p>')
    return content


def _rejected_residuals(result):
    transient = result["mode"] == "transient"
    limits = result["residual_limits"]
    window = result["residual_window"]
    content = ""
    windows = result["inner_windows"] if transient else []
    short = any(row["tail_size"] < window for row in windows)
    heading = "各外步末段窗口的最大值" if transient else "稳态末段峰值"
    if transient:
        content += (f'<p>已推进至第 {_fmt(result["step"])} 个外部时间步，物理时间 {_fmt(result["time_s"])} s。'
                    "时间推进与残差窗口验收分别判定。</p>")
        content += f"<p>各外部时间步检查末段 {window} 次内迭代。下表汇总每项残差跨外步的末段峰值。</p>"
    peaks = []
    for key, value in result["residual_peaks"].items():
        if key in limits:
            status = "超限" if value > limits[key] else ("窗口不足" if short else "通过")
            peaks.append([key, value, limits[key], status])
    content += _table(["残差项", heading, "上限", "判断"], peaks)
    if transient:
        content += _table(["外部时间步", "末段内迭代数", "要求", "残差判定"], [
            [row["step"], row["tail_size"], window,
             "窗口不足" if row["tail_size"] < window else ("通过" if row["residuals_passed"] else "超限")]
            for row in windows])
    return content


def _sensible_window(g3):
    """Keep statuses from G3. Rounded center values alone cannot settle boundary cases."""
    rows = [{
        "iteration":row["iteration"],
        "status":{**row["balance"]["wall_mismatch_status"], "pair":row["balance"]["advective_status"]},
        "error":{**row["balance"]["wall_mismatch"], "pair":row["balance"]["advective_error"]},
    } for row in g3["window"]]
    if not rows or rows[-1]["iteration"] != g3["iteration"] or [r["iteration"] for r in rows] != g3["window_iterations"]:
        raise ValueError("Inconsistent terminal sensible-heat window")
    return rows


def _sensible_checks(rows, limits, required):
    labels = {"pass":"通过", "fail":"超限", "unresolved":"精度不足或无法判定"}
    checks = []
    for side, label in (("hot","热侧显热与壁热"),("cold","冷侧显热与壁热"),("pair","两侧显热差")):
        limit = limits["advective_error" if side=="pair" else "wall_mismatch"]
        problem = [str(r["iteration"]) for r in rows if r["status"][side] != "pass"]
        last = rows[-1]
        checks.append([label,_percent(last["error"][side]),_percent(limit),labels[last["status"][side]],
                       "、".join(problem) or "无"])
    content = "<h2>显热复核 · " + ("计入稳态验收" if required else "仅作诊断") + "</h2>"
    content += _table(["核对项","末次偏差","上限","含打印精度的末次判定","窗口未通过的迭代"],checks)
    content += ("<p>各侧比较显热和该侧壁热，两侧之间比较显热。相对差以两数绝对值的较大者归一。"
                "窗口内每组分别核对。打印精度区间跨越阈值时，不能只按显示值认定通过。</p>")
    if any(r["status"][s]!="pass" for r in rows for s in ("hot","cold","pair")):
        content += _note("显热检查存在超限或未决项。壁面换热与端口显热回收需分开解释，不能据此认定换热效能。"
                         "现有报告未单独测出导热分量。")
    return content


def _face_reversal(flux):
    if flux is None:
        return None
    return any(flux[s]["outlet"]["reverse_mass_kg_s"] > 0 for s in SIDES)


def _body(a, ports=None, cells=None):
    if "nitrogen" in a:
        from .nitrogen_report import render
        return render(a, ports, cells)
    steady = a["mode"] == "steady"
    mode = "稳态联合验收通过" if steady else "规定物理时间已完成"
    q = a["metrics"]
    name = a["name"]
    body = (f'<header><small>FLUENT 2022 R1　 /　 CHT　 /　 G0–G4</small><h1>{escape(name)}</h1>'
            f'{mode}　·　{a["iteration"]:,} 次迭代　·　{a["sample_count"]} 组原生监控</header>')
    if a["purpose"] != "engineering":
        body += _note("软件回归算例。数据来自实际求解，未验证实验工况、网格无关性或设计性能。")
    if a["has_outlet_reversal"]:
        body += _note("末段检测到压力出口回流。面积占比不能当作反流质量占比。含反向流的质量加权温度不能解释为单向排出温度。仅展示原生诊断量。")
    if a.get("terminal_reverse_mass") and not a["outlet_history"]["recent_backflow"]:
        body += _note("末步逐面数据检出出口反向质量流量，日志监测未确认这一现象。已停用单向流动假设下的工程派生指标。")
    if not a["outlet_history"]["complete"]:
        body += _note("出口回流日志证据不完整，无法排除其他回流。保留原生诊断量。")
    if steady:
        body += _cards([("热侧静压降",q["hot_dp_pa"],"Pa"),("冷侧静压降",q["cold_dp_pa"],"Pa"),
                        ("热侧壁面放热",q["hot_duty_w"],"W"),("冷侧壁面吸热",q["cold_duty_w"],"W")])
    else:
        body += _cards([("物理时间",a["time_s"],"s"),("外部时间步",a["step"],"步"),
                        ("累计全域能量不平衡",_percent(a["cumulative"]["global"]["energy_error"]),"")])
        body += _note("本算例检查逐步内迭代与蓄热收支。短时推进没有证明统计稳定、周期重复或长期稳态。")
    body += "<h2>工况与输入</h2>"
    body += _table(["流体域","流向","入口速度 m/s","入口温度 K","出口表压 Pa","入口面积 m²"],
                   [[a["zones"][s]["cell"],a[s]["axis"],a[s]["inlet_velocity_m_s"],
                     a[s]["inlet_temperature_k"],a[s]["outlet_gauge_pressure_pa"],
                     a["geometry"]["inlet_area_m2"][s]] for s in SIDES])
    body += (f'<p>{escape(a["physics"]["arrangement"])} · 层流 · 常物性水与铝 · '
             f'操作压力 {_fmt(a["physics"]["operating_pressure_pa"])} Pa · {a["cell_count"]:,} 个单元</p>')
    if steady:
        body += "<h2>联合收敛判定</h2>"
        body += _table(["残差项","末段峰值","配置上限"], [[k,val,a["criteria"]["residuals"][k]]
                       for k,val in a["residual_peaks"].items()])
        body += (f'<p>末段取 {a["criteria"]["residual_window"]} 次迭代核对残差，'
                 f'每 {a["control"]["report_every"]} 步采样一次工程量，'
                 f'用最后 {a["criteria"]["stability_samples"]} 组做稳定性和守恒检查。分项结果见指标数据。</p>')
    else:
        body += render_trajectory(a, _table, _percent)
    body += "<h2>原生末次报告</h2>" + _table(["物理量","单位","热侧","冷侧"],_native_rows(a))
    body += "<p>原生端口热流按流入为正求和。焓差法以热侧放热、冷侧吸热为正。静压降按两端面积平均静压相减。</p>"
    body += render_thermometry(a.get("terminal_thermometry"), _table)
    bal = a["balance"]
    body += "<h2>守恒与独立复开</h2>"
    body += _table(["核算域","质量不平衡","能量不平衡","热流残差 W","含精度界的判定"],
                   [[title,_percent(bal["mass_error"][key]) if key in SIDES else "—",
                     _percent(bal["energy_error"][key]),bal["residual_w"][key],bal["precision_status"][key]]
                    for key,title in (("hot","热流体"),("cold","冷流体"),("solid","固体"),("global","全域"))])
    body += "<p>独立重启读取最终 Case/Data。主要非零工程量允许相对差 0.1%，温度允许绝对差 0.01 K。原生记录逐项定位见下方数据文件。</p>"
    if steady:
        body += _sensible_checks(a["sensible_window"], {"advective_error":a["criteria"]["energy_imbalance"],
                                  "wall_mismatch":a["criteria"]["wall_duty_mismatch"]}, bal["advective_required"])
        if "sensible_release" in a:
            verdict = a["sensible_release"]
            g3 = "通过" if verdict["g3_window"] else "未通过"
            g4 = "通过" if verdict["g4_readback"] else "未通过"
            body += _note(f"显热核对结果为 G3 末窗{g3}，G4 独立复开{g4}。冷热两侧效能均未签发，结构化结果保留空值与原因。")
    if not steady:
        body += _table(["计算域","累计净流入 J","累计储能 J","差值 J","打印精度界 J"],
                       [[d,row["net_in_j"],row["storage_j"],row["residual_j"],row["precision_j"]]
                        for d,row in a["cumulative"].items()])
    elif "engineering" in a:
        k = a["engineering"]
        body += "<h2>热工水力指标</h2>" + _table(["指标","单位","热侧","冷侧"],_engineering_rows(k))
        x = k["exchanger"]
        body += _cards([("端温差对数平均值",x["lmtd_k"],"K"),("表观 UA",x["ua_w_k"],"W/K"),
                        ("热侧显热效能",_percent(x["effectiveness"]) if a["sensible_heat_qualified"] else "未签发","")])
        body += ("<p>有效 h 按流体侧壁面热功率除以该侧壁面积和代表温差计算。代表温差取两端混合温度均值与整壁面积均温之差的绝对值。"
                 "Nu = hDₕ/k。表观 Darcy 摩阻按 2ΔpDₕ/(ρU²L) 计算，包含入口、发展段和局部损失。缺少水力直径或长度时保留未定义项。</p>")
        body += "<p>UA 采用热侧壁热功率与端温差。效能采用热侧显热变化与最大可交换显热之比。公式和口径见结构化数据。</p>"
    if "fields" in a:
        fields = a["fields"]
        body += "<h2>三维场与沿程采样</h2>"
        body += _table(["域","单元数","体积 m³","体积均温 K","与原生均温绝对差 K"],
                       [[k,r["count"],r["volume_m3"],r["t_bulk_k"],r["bulk_temperature_error_k"]]
                        for k,r in fields["summary"].items()])
        body += _table(["95% 截面","正向质量均温 K","温度标准差 K","均匀性","反向质量占比","全程流量最大偏差"],
                       [[name,r[-1]["t_mass_forward_k"],r[-1]["t_std_k"],r[-1]["temperature_uniformity"],
                         _percent(r[-1]["backflow_fraction"]),_percent(max(row["difference_from_native_inlet"] for row in r))]
                        for name,r in fields["profiles"].items()])
        body += _note("沿主流方向在网格范围的 5%–95% 取 17 个横截面。采用胞元常值重构，邻近截面可能取到同一层。"
                      "95% 截面不等于出口。表中最大偏差以原生入口质量流量为参照，守恒和压降仍以 Fluent 原生报告为准。"
                      "均匀性按 1−面积加权绝对偏差/(2×截面面积均温) 计算，绝对温标会使指数靠近 1，需结合标准差判断。")
        if "figures" in fields:
            for key, label in (("temperature","温度剖面"),("vectors","速度矢量"),("streamlines","三维流线投影"),
                               ("profiles","沿程温压与原生壁面均温")):
                path = fields["figures"][key]["file"]
                body += f'<figure><img src="figures/{escape(path)}" alt="{label}"><figcaption>{label}</figcaption></figure>'
    body += _port_detail(ports) + render_cells(cells, _table, _note)
    body += ("<h2>数据与复核</h2><p>运行 <code>" + escape(a["run_id"]) + "</code></p><p>网格 SHA-256　<code>"
             + a["mesh_sha256"] + "</code></p><p>配置 SHA-256　<code>" + a["case_sha256"] + "</code></p>"
             '<p><a href="analysis.json">全部指标及公式</a>　<a href="metrics.csv">指标表</a>　'
             '<a href="native-reports.json">原生报告与行号</a>　<a href="diagnosis.json">诊断证据</a></p>')
    return _wrap(name,body)


def generate(directory: Path, output: Path, *, fields=False, plots=False, ports=False, cells=False):
    """Use fresh directories. A rejected run produces diagnostics without engineering certification."""
    folder = Path(directory).resolve(strict=True)
    dest = Path(output).resolve()
    if dest.is_relative_to(folder):
        raise ValueError("Reports must not change a sealed run directory")
    if dest.exists():
        raise FileExistsError(f"Choose a new report directory: {dest}")
    record = json.loads(read(folder / "run-manifest.json"))
    if record.get("status") != "passed" and (fields or plots):
        raise ValueError("Field reporting requires successful independent G4 readback")
    cell_result = None
    if cells:
        from .cell_audit import cell_audit
        cell_result = cell_audit(folder)
    flux = None
    if ports:
        from .port_flux import port_balance
        flux = port_balance(folder)
    if record.get("status") != "passed":
        result = inspect_run(folder)
        if (record.get("outcome") == "acceptance_failed" and "resumed_from" not in record
                and not record.get("checkpoints")):
            result["rejection"] = replay_rejection(folder)
            if result["rejection"]["mode"] == "steady":
                expected = result["rejection"]["raw_evidence_sha256"]["results/g3.json"]
                result["sensible_window"] = _sensible_window(json.loads(read_bound(folder/"results/g3.json",expected)))
        dest.mkdir(parents=True,exist_ok=False)
        document(dest / "diagnosis.json",result)
        name = result.get("name",folder.name)
        status = "已暂停" if result["status"] == "paused" else "验收未通过"
        body = f'<header><small>FLUENT · 运行诊断</small><h1>{escape(name)}</h1>{status}</header>'
        body += _note("未签发工程性能指标。只保留可复查的状态和原生异常记录。")
        body += "<p>停止阶段　" + _fmt(result.get("failed_stage")) + "</p><p>" + _fmt(result.get("failure")) + "</p>"
        if "rejection" in result:
            r = result["rejection"]
            body += f'<h2>原生证据复核</h2><p>已重放 {r["iteration"]} 次迭代、{r["sample_count"]} 组报告。下列数据仅用于定位拒绝原因。</p>'
            body += _rejected_residuals(r)
            if "energy_rejection" in r:
                from .transient_view import render_energy_rejection
                body += render_energy_rejection(r["energy_rejection"], _table, _note, _percent)
            if r["outlets"]:
                body += "<h2>出口反向流动</h2>" + _table(
                    ["压力出口 ID","末段观测步数","出现回流步数","末段最大回流面积占比"],
                    [[key, row["recent_ten"]["observed_steps"], row["recent_ten"]["steps_with_backflow"],
                      _fmt(row["recent_ten"]["max_area_percent"]) + "%"] for key,row in r["outlets"].items()])
                body += _note("面积比例不代表反向质量比例。混合进出流时，出口质量均温不能直接代替单向排出温度。")
            if r["mode"] == "steady":
                body += _sensible_checks(result["sensible_window"],r["sensible_limits"],r["sensible_heat"]["advective_required"])
                body += "<p>完整 G3 未通过项　" + escape("、".join(r["failed_checks"])) + "</p>"
            elif r.get("wall_mismatch"):
                body += "<p>显热与流体侧壁热相对偏差　热侧 " + _percent(r["wall_mismatch"]["hot"]) + "　冷侧 " + _percent(r["wall_mismatch"]["cold"]) + "</p>"
                if r["mode"] == "transient":
                    body += _note("瞬态分域能量核算包含蓄热。此处的端口显热与壁热偏差仅供诊断，瞬态验收采用包含蓄热的能量守恒。")
        for message in dict.fromkeys(item["message"] for item in result.get("findings",[])):
            body += "<p>" + escape(message) + "</p>"
        body += _port_detail(flux) + render_cells(cell_result, _table, _note)
        if cell_result:
            document(dest / "cell-audit.json",cell_result)
        if flux:
            document(dest / "port-balance.json",flux)
        body += '<p><a href="diagnosis.json">查看诊断记录</a></p>'
        with (dest / "report.html").open("x",encoding="utf-8") as stream:
            stream.write(_wrap(name,body))
        document(dest / "report-manifest.json", {"report_schema":"fluent-auto-cfd/report-v1",
                 "run_id":folder.name, "accepted":False, "status":record["status"],
                 "files":{n:digest(dest/n) for n in (["diagnosis.json","report.html"] +
                         (["port-balance.json"] if flux else []) + (["cell-audit.json"] if cell_result else []))}})
        return {"report":str(dest / "report.html"), "accepted":False, "outcome":record["status"]}

    run = verified_run(folder)
    native = native_reports(run)
    if not native["passed"]:
        raise ValueError("Native G3/G4 quantities disagree")
    logs, history = outlet_history(run)
    diagnosis = diagnose(run.residuals,run.samples,run.case,transcript=logs,verdict=run.g3)
    diagnosis["outlet_history"] = history
    reversal = history["recent_backflow"]
    case = run.case
    analysis = {**summary(run),"hot":case.hot.model_dump(),"cold":case.cold.model_dump(),
                "physics":case.physics.model_dump(),"numerics":case.numerics.model_dump(),
                "materials":case.materials.model_dump(mode="json"),"control":case.control.model_dump(mode="json"),
                "criteria":case.criteria.model_dump(),"zones":run.zones,
                "geometry":run.setup["geometry"],"cell_count":run.mesh["cell_count"],
                "balance":run.g3["balance"],"has_outlet_reversal":reversal,"outlet_history":history,
                "solver_sha256":record["solver_sha256"],"raw_report_sha256":{
                    k:v for k,v in record["evidence"].items() if k.endswith((".trn",".set"))}}
    if case.control.mode == "steady":
        analysis["terminal_reverse_mass"] = _face_reversal(flux)
        analysis["sensible_window"] = _sensible_window(run.g3)
        analysis["sensible_heat_qualified"] = sensible_qualified(run.g3, run.g4)
        if not analysis["sensible_heat_qualified"]:
            analysis["sensible_release"] = {
                "g3_window": sensible_passed(run.g3), "g4_readback": sensible_passed(run.g4)}
        if reversal is False and analysis["terminal_reverse_mass"] is not True:
            analysis["engineering"] = released_metrics(run)
        analysis.update(stability=run.g3["stability"],residual_peaks=run.g3["residual_peaks"])
    else:
        # Preserve the sealed v2 representation of the original Kelvin-only path.
        if analysis["control"].get("bulk_temperature_readback") == "kelvin":
            del analysis["control"]["bulk_temperature_readback"]
        for key in ("step","time_s","cumulative","statistical_stability","statistical_convergence_claimed"):
            analysis[key] = run.g3[key]
        if readback := terminal_thermometry(run):
            analysis["terminal_thermometry"] = readback
        if details := trajectory(run.g3):
            analysis["transient_history"] = details
    from ..physics.nitrogen import is_nitrogen
    if is_nitrogen(case):
        from .nitrogen_report import extend
        extend(analysis, run, flux)
    dest.mkdir(parents=True,exist_ok=False)
    document(dest / "native-reports.json",native)
    if cell_result:
        document(dest / "cell-audit.json",cell_result)
    if flux:
        document(dest / "port-balance.json",flux)
    document(dest / "diagnosis.json",diagnosis)
    if fields or plots:
        try:
            if "nitrogen" in analysis:
                from .nitrogen_fields import analyze_nitrogen_fields
                analysis["fields"] = analyze_nitrogen_fields(run, dest, make_plots=plots)
            else:
                analysis["fields"] = _field_analysis(run,dest,plots)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            document(dest / "field-failure.json",{"case_sha256":case.sha256,"error":str(exc)})
            raise
    rows = _native_rows(analysis)
    if "nitrogen" in analysis:
        from .nitrogen_report import extra_rows
        rows.extend(extra_rows(analysis, flux))
    if "engineering" in analysis:
        rows.extend(_engineering_rows(analysis["engineering"]))
    with (dest / "metrics.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["指标","单位","热侧","冷侧"])
        writer.writerows(rows)
    document(dest / "analysis.json",analysis)
    with (dest / "report.html").open("x",encoding="utf-8") as stream:
        stream.write(_body(analysis, flux, cell_result))
    files = {p.relative_to(dest).as_posix():digest(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    manifest = {"report_schema":"fluent-auto-cfd/report-v1", "run_id":run.folder.name,
                "accepted":True,"case_sha256":case.sha256,"mesh_sha256":case.mesh.sha256,
                "status":run.g3["status"],"files":files}
    document(dest / "report-manifest.json",manifest)
    return {"report":str(dest / "report.html"),"accepted":True,"outcome":run.g3["status"],
            "steady_metrics_available":"engineering" in analysis,
            "fields":fields or plots,"plots":plots,"artifacts":len(files)}
