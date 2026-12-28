"""Self-contained, local engineering report from a verified existing-Case archive."""

from __future__ import annotations

import csv
import math
import re
from base64 import b64encode
from contextlib import contextmanager
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import numpy as np

from ..results import document
from . import lee_audit, phase_audit
from .analysis import analyze, net_quality, pressure_drop
from .caseio import case_info, open_ports
from .fields import fields
from .figure_export import ExportError, export_options, settings
from .storage import bound, canonical, directory, read_json, signature, staged_output

_MAX_ITEMS = 4096


def _atom(x):
    if x is None:
        return ""
    if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + x
    return x


class _CsvHash:
    """Hash a re-rendered UTF-8 BOM CSV incrementally, including millions of cells."""

    def __init__(self):
        self.digest = sha256(b"\xef\xbb\xbf")

    def write(self, text):
        self.digest.update(text.encode("utf-8"))
        return len(text)


@contextmanager
def _stream(root, name, verify):
    if verify is None:
        with (root / name).open("x", encoding="utf-8-sig", newline="") as out:
            yield csv.writer(out)
    else:
        sink = _CsvHash()
        yield csv.writer(sink)
        if sink.digest.hexdigest() != verify.get(name):
            raise ValueError(f"Recomputed table differs from report: {name}")


def _csv(root, name, rows, verify=None, *, headers=None):
    if headers is None:
        headers = list(dict.fromkeys(k for row in rows for k in row))
    with _stream(root, name, verify) as writer:
        writer.writerow([_atom(k) for k in headers])
        for row in rows:
            writer.writerow([_atom(row.get(k)) for k in headers])


_TIME = ("iteration", "step", "time_s")
_MONITORS = (*_TIME, "dt", "inner_iterations", "native_converged", "residual_max_ratio", "courant_max")
_PORTS = ("mass_kg_s", "heat_w", "liquid_kg_s", "vapor_kg_s", "pressure_pa", "temperature_k")
_PHASE_T = ("liquid_temperature_k", "vapor_temperature_k")


def _monitor(r, part, info, steady):
    row = {k: r[k] for k in _MONITORS}
    if "pseudo_scale" in part["controls"]:
        # A stored physical time step printed by steady Fluent is not an
        # advancement of the physical clock.
        row["dt"] = None
        row["pseudo_scale"] = part["controls"]["pseudo_scale"]
    row["net_mass_kg_s"] = r["mass_kg_s"]["Net"]
    row["steady_mass_fraction_error"] = r["net_fraction"] if steady else None
    row["net_heat_w"] = r.get("heat_w", {}).get("Net")
    row["inlet_outlet_dp_pa"] = pressure_drop(r, info)
    row["outlet_net_vapor_mass_fraction"] = net_quality(r, info)
    return row


def _fluxes(part, zones, *, columns_only=False):
    # Only final records can contain new wall diagnostics. For other records
    # each column layout depends solely on whether phase temperatures exist.
    seen = set()
    records = part["records"]
    walls = part.get("fields", {}).get("rpi_walls", {})
    for r in records:
        final = r is records[-1]
        phase_t = "liquid_temperature_k" in r
        if columns_only and not final and phase_t in seen:
            continue
        names = (*_PORTS, *_PHASE_T) if phase_t else _PORTS
        for z in zones:
            name = z["name"]
            if name not in r["mass_kg_s"]:
                continue
            yield {
                "iteration": r["iteration"],
                "step": r["step"],
                "time_s": r["time_s"],
                "zone_id": z["id"],
                "zone_type": z["kind"],
                "zone": name,
                **(walls.get(name, {}) if final else {}),
                **{k: r.get(k, {}).get(name) for k in names},
            }
            if columns_only and not final:
                seen.add(phase_t)
                break


def _tables(checked, analysis, root, verify=None):
    """Write directly from the verified records, retaining first-appearance header order."""
    if "phase_audit" in analysis:
        phase_audit.tables(root, analysis["phase_audit"], verify)
    info = checked["bundle"]["source"]["case"]
    parts = checked["parts"]
    # A large transient archive may have many more solver rows than physical
    # steps. Do not duplicate either table or materialize a row per port.
    head = dict.fromkeys(_TIME)
    for part in parts:
        for r in part["rows"]:
            head.update(dict.fromkeys(r["residuals"]))
    residuals = ({k: r[k] for k in _TIME} | r["residuals"] for p in parts for r in p["rows"])
    _csv(
        root,
        "residuals.csv",
        residuals,
        verify,
        headers=tuple(head) if any(p["rows"] for p in parts) else (),
    )
    steady = analysis["mode"] == "steady"
    samples = (_monitor(r, p, info, steady) for p in parts for r in p["records"])
    columns = dict.fromkeys(
        k for p in parts if p["records"] for k in _monitor(p["records"][0], p, info, steady)
    )
    _csv(root, "monitors.csv", samples, verify, headers=tuple(columns))
    ports = info["zones"]
    columns = dict.fromkeys(k for p in parts for row in _fluxes(p, ports, columns_only=True) for k in row)
    fluxes = (row for p in parts for row in _fluxes(p, ports))
    _csv(root, "zone-fluxes.csv", fluxes, verify, headers=tuple(columns))
    _csv(root, "checkpoints.csv", analysis["checkpoints"], verify)
    _csv(
        root,
        "field-ranges.csv",
        [{"field": name, **stats} for name, stats in analysis["field_ranges"].items()],
        verify,
    )
    controls = []
    for a in checked["manifest"]["attempts"]:
        keys = ("name", "verdict", "reason", "count", "completed")
        controls.append({k: a.get(k) for k in keys} | a["controls"])
    _csv(root, "controls.csv", controls, verify)


def _cells(root, fluid, values, verify=None):
    with _stream(root, "cells.csv", verify) as writer:
        writer.writerow(["native_cell_id", "fluid", *values.keys()])
        for idx, is_fluid in enumerate(fluid):
            writer.writerow(
                [
                    idx + 1,
                    int(is_fluid),
                    *(float(v[idx]) if np.isfinite(v[idx]) else "" for v in values.values()),
                ]
            )


def _number(v):
    if v is None:
        return "—"
    if isinstance(v, (float, int)):
        return f"{v:.8g}"
    return escape(str(v))


def _table(headers, rows):
    return (
        '<div class="wide"><table><thead><tr>'
        + "".join(f"<th>{escape(k)}</th>" for k in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{_number(x)}</td>" for x in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def _image(path, publication=None):
    if publication:
        formats = ["png", *publication["formats"]]
        links = "　".join(f'<a href="{path.stem}.{ext}" download>{ext.upper()}</a>' for ext in formats)
        # High-resolution assets can be very large. Keep the preview bounded
        # and the original local file available at its requested resolution.
        src = path.name
        if publication["dpi"] <= 220 and path.stat().st_size <= 4 * 1024**2:
            src = "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")
        return (
            f"<figure><figcaption>{escape(path.stem)}　{links}</figcaption>"
            f'<a href="{path.name}"><img loading="lazy" alt="{escape(path.stem)}" src="{src}"></a></figure>'
        )
    encoded = b64encode(path.read_bytes()).decode("ascii")
    return f'<figure><img loading="lazy" alt="{escape(path.stem)}" src="data:image/png;base64,{encoded}"></figure>'


_CSS = """
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#1d354c;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:auto;padding:24px}header{padding:30px;background:#102e46;color:white;border-radius:16px}
.tag{font-size:12px;letter-spacing:2px;font-weight:600;color:#95e6d8}h1{font-size:30px;margin:.24em 0}h2{font-size:20px;margin:0 0 14px}
h3{font-size:16px;margin:18px 0 6px}p{margin:10px 0}header p{color:#c0d8e6;margin:0}
section,article{background:white;border:1px solid #d9e4ea;border-radius:13px;padding:22px;margin:16px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
article{margin:0;padding:16px;color:#526776}strong{display:block;color:#126e65;font-size:21px;font-weight:650;font-variant-numeric:tabular-nums}
.wide{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e0e8ee;padding:9px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{background:#eef5f6;color:#30536b}
.note{background:#fffaf1;border-color:#ead9b7}li+li{margin-top:5px}small,footer{color:#5c7487}
figure{margin:12px 0}img{width:100%;height:auto}a{color:#126e65;text-decoration:none}nav{display:flex;gap:14px;flex-wrap:wrap;margin:15px 0 2px}
code{overflow-wrap:anywhere;font-size:12px}footer{padding:12px 0}
@media(max-width:600px){main{padding:10px}header,section{padding:16px}h1{font-size:23px}}
@media print{body{background:white}main{padding:0}section,figure,tr{break-inside:avoid}nav{display:none}}
"""


def _phase_html(diagnostics):
    reviewed = bool(diagnostics["review_reasons"])
    snapshots = diagnostics["frames"]
    frames = snapshots if len(snapshots) <= 8 else [*snapshots[:2], *snapshots[-6:]]
    parts = ['<section id="lee"><h2>VOF 回流与 Lee 传质复核</h2>']
    parts.append(
        "<p>部分字段缺失或超出容差，需复核。</p>" if reviewed else "<p>可用传质数据符合逐格容差。</p>"
    )
    parts.append(
        "<p>以已保存的面为准，流入和流出分别取正数。出口的流入、入口的流出均记为回流。"
        "零步复读与原保存时刻相同。未保存的时间步不作插值。</p>"
    )
    if history := diagnostics["outlet_history"]:
        parts.append(
            _table(
                [
                    "出口",
                    "有效 / 保存点",
                    "测到回流",
                    "双向流动",
                    "峰值 / kg·s⁻¹",
                    "峰值时刻 / s",
                    "末次回流时刻 / s",
                ],
                [
                    [
                        zone,
                        f"{p['measured']} / {p['saved']}",
                        p["reverse"],
                        p["mixed"],
                        p["peak_reverse_kg_s"],
                        p["peak_time_s"],
                        p["last_reverse_time_s"],
                    ]
                    for zone, p in history.items()
                ],
            )
        )
        parts.append(
            "<p>出口汇总包含初始保存和已采纳的段末检查点，排除同一时刻的复读。"
            "双向流动指同一出口同时存在流入面与流出面。</p>"
        )

    def frame_name(frame):
        return {"initial": "初始", "readback": "零步复读"}.get(frame["frame"], frame["frame"])

    parts.append(
        _table(
            [
                "检查点",
                "时间 / s",
                "端口",
                "流入 / kg·s⁻¹",
                "流出 / kg·s⁻¹",
                "回流面数",
                "回流面积 / %",
                "原生报告",
            ],
            [
                [
                    frame_name(r),
                    r["time_s"],
                    name,
                    p.get("inward_kg_s"),
                    p.get("outward_kg_s"),
                    p.get("reverse_faces"),
                    100 * p["reverse_area_fraction"] if "reverse_area_fraction" in p else None,
                    "核对一致"
                    if p.get("matches_native_report") and p["status"] == "measured"
                    else "待核对"
                    if p["status"] != "measured"
                    else None,
                ]
                for r in frames
                for name, p in r["ports"].items()
            ],
        )
    )
    parts.append(
        "<p>按液相过热蒸发、汽相过冷冷凝复算。下表两项质量率为公式的体积分。"
        "逐格偏差容差为 10⁻⁹ kg/(m³·s) 加原始值绝对值的 2 × 10⁻⁷ 倍。</p>"
    )
    parts.append(
        _table(
            ["检查点", "物理步", "蒸发 / kg·s⁻¹", "冷凝 / kg·s⁻¹", "超差单元", "最大容差比", "最差单元 ID"],
            [
                [
                    frame_name(r),
                    r["step"],
                    r["lee"].get("formula", {}).get("evaporation_kg_s"),
                    r["lee"].get("formula", {}).get("condensation_kg_s"),
                    *(
                        r["lee"].get("delta", {}).get(k)
                        for k in ("exceed_count", "max_ratio", "worst_cell_id")
                    ),
                ]
                for r in frames
            ],
        )
    )
    if pair := diagnostics.get("comparison"):
        if pair.get("consistent_with_lee_rebuild"):
            parts.append(
                "<p>已检查的源项以外单元场逐值相同，复读传质场与 Lee 复算仅有舍入量级的差异。"
                "这与派生场重建一致，原始超差仍保留。</p>"
            )
        if pair["changed_cell_fields"]:
            parts.append("<p>检测到其他单元场发生变化，不能把差异仅归因于源项重建。</p>")
        exact = [name for name, p in pair["ports"].items() if p["status"] == "exact_face_product"]
        if exact:
            parts.append(
                "<p>" + escape("、".join(exact)) + " 的纯相面流量复读值逐面等于原始体积流量乘以密度，"
                "两项因子与面相分数均未变。收支分析仍采用原生报告。</p>"
            )
    if len(frames) < len(snapshots):
        parts.append("<p>此处展示前两个与最后六个保存点。</p>")
    parts.append(
        "<p>完整明细见同目录的 port-directions.csv、lee-sources.csv 和 analysis.json。"
        "详细逐面或超差单元清单可用 case phase-audit 导出。</p></section>"
    )
    return "".join(parts)


def _html(root, checked, a, images, notes):
    receipt = checked["receipt"]
    info = checked["bundle"]["source"]["case"]
    req = checked["bundle"]["request"]
    last = a["final"]
    transient = a["mode"] == "transient"
    phase = info["phases"]
    title = "两相流动沸腾续算" if phase else "瞬态计算" if transient else "稳态计算"
    status = {
        "completed": "按计划完成",
        "paused": "已保存并暂停",
        "target_reached": "数值目标触发提前停止",
        "review_required": "已保存检查点，存在需要复核的差异",
    }[a["status"]]
    clock = a.get("auto_time")
    if clock and a["status"] == "completed":
        status = {"trial": "已完成短试算，物理终点待确定", "limited": "已完成预算内区间，未到原生目标"}.get(
            clock["purpose"], status
        )
    revision = a["solver"]["version"]
    build = a["solver"]["build"]
    cards = [
        ("单元数", f"{a['cell_count']:,}"),
        ("新增迭代", f"{a['iterations']:,}"),
        ("物理时间 / s", a["time_end_s"] if transient else None),
        ("末次残差最大比值", last["residual_max_ratio"]),
        ("独立复开", "已核对" if receipt["reopened"] else "未执行"),
    ]
    if not transient:
        cards[2] = ("质量净差 / kg·s⁻¹", last["mass_kg_s"]["Net"])
    body = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; style-src 'unsafe-inline'\">",
        f"<title>{title} · Fluent Auto CFD</title><style>{_CSS}</style><main>",
        '<header><div class="tag">FLUENT AUTO CFD · CASE REVIEW</div>',
        f"<h1>{title}</h1><p>{status}　·　Fluent {revision} Build {build}　·　{a['dimension']}D</p></header>",
        '<nav><a href="#assessment">判读</a><a href="#fields">场数据</a><a href="#figures">图表</a><a href="#evidence">证据</a></nav>',
        '<div class="cards">'
        + "".join(f"<article>{k}<strong>{_number(v)}</strong></article>" for k, v in cards)
        + "</div>",
        '<section id="assessment"><h2>求解检查</h2>',
        "<p>几何、边界与受保护的物理设置已按归档逐段核对。残差比值按打印值除以指定限值计算，≤ 1 表示达到该项数值目标。</p>",
        (
            f"<p>能量限值 {_number(req['energy_limit'])}，其余方程 {_number(req['residual_limit'])}。"
            f"在 {a['records']} 个{'物理步末' if transient else '采样点'}中，{a['target_misses']} 个超过目标。</p>"
        ),
        _table(
            ["方程", "起始", "末次", "最小", "最大", "下降数量级"],
            [
                [key, v["first"], v["last"], v["minimum"], v["maximum"], v["log10_reduction"]]
                for key, v in a["residuals"].items()
            ],
        ),
        "<small>计算完成、数值收敛、独立复开及工程验收应分别判读。本报告不签发工程验收结论。</small></section>",
    ]
    if rule := checked["bundle"]["plan"].get("pseudo_time"):
        body.extend(
            [
                "<section><h2>稳态耦合求解与自动伪时间</h2>",
                _table(
                    ["控制项", "数值"],
                    [
                        ["自动长度选项", rule["length_option"]],
                        ["原始比例", rule["reference"]],
                        ["允许的最小比例", rule["minimum"]],
                        ["末段比例", a["checkpoints"][-1]["pseudo_scale"]],
                    ],
                ),
                (
                    "<p>保持压力基耦合方法和原自动长度选项。伪时间比例仅控制稳态求解过程，物理时钟保持不变。"
                    "逐段比例和调整原因见 controls.csv。</p></section>"
                ),
            ]
        )
    if clock:
        origin = {
            "specified_duration": "指定的新增时长",
            "specified_end_time": "指定的物理终点减去当前 Data 时间",
            "specified_steps": "指定的名义步数",
            "case_end_time": "Case 总时间减去当前 Data 时间",
            "case_total_steps": "Case 总步数减去当前 Data 步号",
            "case_incremental_time": "Case 新增时长",
            "case_incremental_steps": "Case 新增步数",
            "case_step_hint": "上次保存的单步设置，仅用于试算",
            "bounded_trial": "缺少有效目标，限制为短试算",
        }[clock["origin"]]
        dt_source = {
            "specified": "指定步长",
            "case": "Case 原步长",
            "data": "Data 记录的步长",
            "duration_partition": "按时长估计",
        }[clock["dt_source"]]
        if clock["parent_manifest_sha256"]:
            dt_source = "已核对的暂停计划"
        body.extend(
            [
                "<section><h2>自动时间计划</h2>",
                _table(
                    ["依据", "取值"],
                    [
                        ["计算区间来源", origin],
                        ["初始步长来源", dt_source],
                        ["按最大步长截断", "是" if clock["dt_capped"] else "否"],
                        ["起始步号", clock["from_step"]],
                        ["计划名义步数", clock["nominal_intervals"]],
                        ["原生目标时间 / s", clock["native_end_s"]],
                        ["原生目标步号", clock["native_step"]],
                        ["原生剩余时长 / s", a["time_advice"]["remaining_native_time_s"]],
                        ["原生剩余步数", a["time_advice"]["remaining_native_steps"]],
                        ["末段尾步 / s", clock["tail_s"] or None],
                        ["每段最多重试次数", clock["retries"]],
                    ],
                ),
                "<small>采用检查点自适应。当前区间的结束时间只代表计算计划。程序不会自动延长实际观测窗口。</small></section>",
            ]
        )
    if a["next_checks"]:
        body.append(
            '<section class="note"><h2>需要复核</h2><ul>'
            + "".join(f"<li>{escape(x)}</li>" for x in a["next_checks"])
            + "</ul></section>"
        )
    if transient:
        t = a["schedule"]
        body.extend(
            [
                "<section><h2>物理时间与求解调整</h2>",
                _table(
                    ["指标", "数值"],
                    [
                        ["起始物理时间 / s", a["time_start_s"]],
                        ["本次计划结束时间 / s" if clock else "目标结束时间 / s", t["target_time_s"]],
                        ["实际推进时长 / s", t["advanced_time_s"]],
                        ["实际推进物理步数", a["physical_steps"]],
                        ["物理步数上限", t["physical_step_cap"]],
                        ["名义步长 / s", t["nominal_dt_s"]],
                        ["最小步长 / s", t["min_dt_s"]],
                        ["最大步长 / s", t["max_dt_s"]],
                        ["末步步长 / s", t["last_dt_s"]],
                        ["步长变化次数", t["dt_changes"]],
                        ["平均内迭代次数", t["inner_iterations_mean"]],
                        ["最大内迭代次数", t["inner_iterations_max"]],
                        ["全局 Courant 数打印峰值", a["global_courant_max"]],
                        ["失败后回滚次数", t["rollback_attempts"]],
                        ["候选段重算次数", t["rejected_candidates"]],
                    ],
                ),
                "<small>仅统计写入轨迹的物理步和内迭代。controls.csv 另列每段的重算原因和求解设置。</small></section>",
            ]
        )
    if phase:
        s = a["checkpoints"][-1]
        body.extend(
            [
                "<section><h2>流动沸腾与相变</h2>",
                f"<p>模型 {escape(phase['mechanism'])}　液相 {escape(phase['liquid'])}　汽相 {escape(phase['vapor'])}</p>",
                _table(
                    ["指标", "数值"],
                    [
                        ["固定饱和温度 / K", phase["saturation_temperature_k"]],
                        [
                            "汽相平均体积分数"
                            + ("（体积加权）" if s["weight"] == "volume" else "（平面面积加权）"),
                            s["vapor_fraction_weighted"],
                        ],
                        ["各相体积分数和偏离 1 的最大值", s["alpha_sum_error_max"]],
                        ["出口净流量质量含汽率", a["outlet_net_vapor_mass_fraction"]],
                        ["液相质量 / kg", s.get("liquid_mass_kg")],
                        ["汽相质量 / kg", s.get("vapor_mass_kg")],
                        ["末段步末积分净流入 / kg", s.get("end_step_net_inflow_kg")],
                        ["末段总质量变化 / kg", s.get("domain_storage_change_kg")],
                        ["末段储量变化减净流入 / kg", s.get("storage_minus_inflow_kg")],
                        ["末段归一化差异", s.get("normalized_difference")],
                        ["储量复核阈值", req["storage_limit"]],
                        ["末步最大汽相体积分数变化", s.get("alpha_jump_max")],
                        ["混合物与分相质量积分之差 / kg", s.get("phase_mass_discrepancy_kg")],
                    ],
                ),
                "<small>二维仅报告面积加权量。空项表示条件不足。质量收支使用步末流量近似，未包含未声明的外部源项。</small></section>",
            ]
        )
    if walls := a.get("rpi_walls"):
        body.append(
            "<section><h2>末态 RPI 壁面热流 · W</h2>"
            + _table(
                ["壁面", "液相", "淬冷", "蒸发", "汽相", "分项和减总量", "核对"],
                [
                    [
                        name,
                        wall.get("rpi_liquid_w"),
                        wall.get("rpi_quenching_w"),
                        wall.get("rpi_evaporation_w"),
                        wall.get("rpi_vapor_w"),
                        wall.get("rpi_sum_minus_report_w"),
                        {"verified": "相符", "mismatch": "偏差超限", "unavailable": "缺项"}[
                            wall["rpi_status"]
                        ],
                    ]
                    for name, wall in walls.items()
                ],
            )
            + "<small>仅统计三维检查点。四项按原始壁面编号直接求和，与同一步 Fluent 壁面总热流核对。"
            "分项缺失或不符时保留总量，请核对辐射等额外热传递。</small></section>"
        )
    ports = open_ports(info)
    if ports:
        body.append(
            "<section><h2>末态端口</h2>"
            + _table(
                [
                    "区域",
                    "质量流量 kg/s",
                    "总热流 W",
                    "静压 Pa",
                    *(["液相静温 K", "汽相静温 K"] if "liquid_temperature_k" in last else ["静温 K"]),
                    "液相 kg/s",
                    "汽相 kg/s",
                ],
                [
                    [
                        z,
                        *[
                            last.get(k, {}).get(z)
                            for k in (
                                "mass_kg_s",
                                "heat_w",
                                "pressure_pa",
                                *(
                                    ("liquid_temperature_k", "vapor_temperature_k")
                                    if "liquid_temperature_k" in last
                                    else ("temperature_k",)
                                ),
                                "liquid_kg_s",
                                "vapor_kg_s",
                            )
                        ],
                    ]
                    for z in ports
                ],
            )
            + "<small>按 Fluent 原生符号显示。静压取面积加权平均，静温取质量加权平均。内部面不计入外部质量净差。</small></section>"
        )
    body.append(
        '<section id="fields"><h2>末态单元范围</h2>'
        + _table(
            ["字段", "有效单元", "最小", "最大"],
            [[name, v["cells"], v["min"], v["max"]] for name, v in a["field_ranges"].items()],
        )
        + "</section>"
    )
    if "phase_audit" in a:
        body.append(_phase_html(a["phase_audit"]))
    if images or notes:
        body.append('<section id="figures"><h2>曲线与截面</h2>')
        body.extend("<p>" + escape(n) + "</p>" for n in notes)
        body.append(
            "<p>三维截面按单元截交面着色。流线使用截面内投影速度与掩膜采样网格，只反映面内流动趋势。</p>"
        )
        if pub := a.get("figure_export"):
            body.append(
                f"<p>点击图像查看原图。PNG 输出为 {pub['dpi']} dpi。请将图文件与本报告保存在同一目录。</p>"
            )
        body.extend(_image(root / name, pub) for name in images)
        body.append("</section>")
    body.append('<section id="evidence"><h2>归档核对</h2>')
    for label, k in (
        ("文件清单", "manifest_sha256"),
        ("网格", "geometry_sha256"),
        ("边界与区域", "boundary_sha256"),
        ("物理模型", "physics_sha256"),
    ):
        body.append(f"<p>{label}<br><code>{a[k]}</code></p>")
    if info["format"] == "legacy":
        body.append(
            "<p>旧版 Case 的网格指纹来自 Fluent 首次只读载入后写出的 CFF 基线，源文件由 SHA-256 绑定。</p>"
        )
    if a["import_field_error"]:
        body.append(
            "<h3>原始 Data 与首次载入后逐单元最大绝对差</h3>"
            + _table(["字段", "最大绝对差"], list(a["import_field_error"].items()))
        )
        if "mass_transfer_raw" in a["import_field_error"]:
            body.append("<p>相变源项由求解器重建，原始值与重建值可能不同。续算主变量另行逐单元核对。</p>")
    if checked["manifest"]["readback"]:
        errors = checked["manifest"]["readback"]["maximum_absolute_error"]
        body.append(
            "<h3>独立复开逐单元最大绝对差</h3>" + _table(["字段", "最大绝对差"], list(errors.items()))
        )
    body.append(
        "<p>内容自洽性核对不能证明文件来源。归档随附原始执行证据，分发前请审查专有数据。</p></section>"
    )
    body.append("<footer>Fluent Auto CFD · 现有 Case 路径 · 离线报告</footer></main></html>")
    return "\n".join(body)


def _draw_report(checked, root, axis, fraction, publication, *, cell_csv=False, verify=None):
    """Use the identical data selection in both export and optional plot replay."""
    images, notes = [], []
    if publication or cell_csv:
        folder = checked["root"] / checked["manifest"]["checkpoint"]
        case = folder / "final.cas.h5"
        info = case_info(case)
        fluid, values = fields(case, folder / "final.dat.h5", info)
        if cell_csv:
            _cells(root, fluid, values, verify=verify)
        if publication:
            from . import graphics

            with export_options(**publication):
                images = graphics.series(checked, root)
                try:
                    spatial, issues = graphics.spatial(root, case, info, values, axis, fraction)
                except ExportError:
                    raise
                except ValueError as exc:
                    notes.append(f"未生成截面图，请核查切面位置和网格类型。{exc}")
                else:
                    images.extend(spatial)
                    notes.extend(issues)
    return images, notes


def _figure_files(images, publication):
    for name in images:
        yield name
        if publication:
            for ext in publication["formats"]:
                yield name[:-3] + ext


def export(
    checked, output: Path, *, plots=False, axis="auto", fraction=0.503, cell_csv=False, dpi=None, formats=()
):
    if axis not in ("auto", "x", "y", "z") or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Choose a Cartesian slice and a fraction strictly between 0 and 1")
    if output.resolve().is_relative_to(checked["root"]):
        raise ValueError("Choose a new report outside the original calculation")
    publication = settings(plots, dpi, formats)
    with staged_output(output, "report-manifest.json") as root:
        result = _write(checked, root, publication, axis, fraction, cell_csv)
    result["report"] = str(output.resolve() / "index.html")
    return result


def _write(checked, root, publication, axis, fraction, cell_csv):
    a = analyze(checked)
    if lee_audit.supported(checked["bundle"]["source"]["case"]):
        a["phase_audit"] = phase_audit.archive(checked)
    _tables(checked, a, root)
    images, notes = _draw_report(checked, root, axis, fraction, publication, cell_csv=cell_csv)
    if publication:
        a["figure_export"] = publication
    a["plot_warnings"] = notes
    a["images"] = images
    document(root / "analysis.json", a)
    with (root / "index.html").open("x", encoding="utf-8", newline="\n") as f:
        f.write(_html(root, checked, a, images, notes))
    inventory = {p.name: signature(p) for p in sorted(root.iterdir()) if p.is_file()}
    if len(inventory) > _MAX_ITEMS:
        raise ValueError("Report has too many files. Limit output formats or split the study")
    expected_plots = set(_figure_files(images, publication))
    generated = {n for n in inventory if n.endswith((".svg", ".pdf", ".png"))}
    if generated != expected_plots:
        raise ValueError("Incomplete figure output")
    document(
        root / "report-manifest.json",
        {
            "schema": "case-report/v1",
            **({"phase_diagnostics": phase_audit.SCHEMA} if "phase_audit" in a else {}),
            "files": inventory,
            "case_manifest_sha256": checked["receipt"]["manifest_sha256"],
            "plots": bool(publication),
            **({"figure_export": publication} if publication else {}),
            "axis": axis,
            "fraction": fraction,
            "cell_csv": cell_csv,
        },
    )
    return {
        "status": "exported",
        "case_status": a["status"],
        **({"figure_export": publication} if publication else {}),
        "images": images,
        "plot_warnings": notes,
        "report_sha256": signature(root / "report-manifest.json"),
        "solver_started": False,
    }


def verify_report(
    path: Path, *, expected=None, archive=None, case_expected=None, regenerate_plots=False, checked=None
):
    """Read-only verification. A digest validates bytes, not a chart's numerical interpretation."""
    root = directory(Path(path).resolve())
    manifest = bound(root, "report-manifest.json")
    digest = signature(manifest, expected)
    obj = read_json(manifest, limit=1024**2)
    files = obj["files"]
    if (
        obj.get("schema") != "case-report/v1"
        or not isinstance(files, dict)
        or len(files) > _MAX_ITEMS
        or type(obj["plots"]) is not bool
        or type(obj["cell_csv"]) is not bool
        or obj["axis"] not in ("auto", "x", "y", "z")
        or not 0 < obj["fraction"] < 1
        or not re.fullmatch("[a-f0-9]{64}", obj["case_manifest_sha256"])
    ):
        raise ValueError("Invalid report manifest")
    publication = obj.get("figure_export")
    if "figure_export" in obj:
        if not obj["plots"] or not isinstance(publication, dict) or set(publication) != {"dpi", "formats"}:
            raise ValueError("Invalid report figure settings")
        opt = settings(True, publication["dpi"], publication["formats"])
        if canonical(opt) != canonical(publication):
            raise ValueError("Noncanonical figure settings")
    if regenerate_plots and (archive is None or not publication):
        raise ValueError(
            "Plot regeneration needs --archive and a report exported with current plot settings"
        )
    source_hash = obj["case_manifest_sha256"]
    if case_expected and case_expected.lower() != source_hash:
        raise ValueError("Report refers to another Case manifest")
    if {p.name for p in root.iterdir()} != {*files, "report-manifest.json"}:
        raise ValueError("Missing or unexpected report files")
    for name, checksum in files.items():
        if not isinstance(checksum, str) or not re.fullmatch("[a-f0-9]{64}", checksum):
            raise ValueError("Missing or malformed report checksum")
        signature(bound(root, name), checksum)
    data = read_json(bound(root, "analysis.json"))
    images = data["images"]
    notes = data["plot_warnings"]
    if (
        data.get("schema") != "case-diagnostics/v1"
        or data.get("manifest_sha256") != source_hash
        or not isinstance(images, list)
        or any(not isinstance(n, str) for n in images)
        or len(images) != len(set(images))
        or data.get("figure_export") != publication
        or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,96}\.png", n) for n in images)
        or bool(images) != obj["plots"]
        or not isinstance(notes, list)
        or not all(isinstance(s, str) for s in notes)
    ):
        raise ValueError("Invalid report metadata or Case reference")
    required = {
        "analysis.json",
        "index.html",
        "monitors.csv",
        "controls.csv",
        "zone-fluxes.csv",
        "field-ranges.csv",
        "residuals.csv",
        "checkpoints.csv",
        *_figure_files(images, publication),
    }
    if obj["cell_csv"]:
        required.add("cells.csv")
    if "phase_diagnostics" in obj or "phase_audit" in data:
        if (
            obj.get("phase_diagnostics") != phase_audit.SCHEMA
            or not isinstance(data.get("phase_audit"), dict)
            or data["phase_audit"].get("schema") != phase_audit.SCHEMA
        ):
            raise ValueError("Invalid VOF diagnostics reference")
        required.update(("lee-sources.csv", "port-directions.csv"))
    if set(files) != required:
        raise ValueError("Incomplete report table or image inventory")
    for name in _figure_files(images, publication):
        with bound(root, name).open("rb") as stream:
            header = stream.read(1024)
        if name.endswith(".png") and not header.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected a PNG image")
        if name.endswith(".pdf") and not header.startswith(b"%PDF-"):
            raise ValueError("Expected a PDF figure")
        if name.endswith(".svg") and b"<svg " not in header:
            raise ValueError("Expected an SVG figure")
    if archive is not None:
        from .replay import replay

        if checked is None:
            checked = replay(archive, expected=source_hash)
        elif (
            checked["root"] != Path(archive).resolve()
            or checked["receipt"]["manifest_sha256"] != source_hash
        ):
            raise ValueError("Replayed source does not match the report")
        actual = {**analyze(checked), "images": images, "plot_warnings": notes}
        if publication:
            actual["figure_export"] = publication
        if "phase_diagnostics" in obj:
            actual["phase_audit"] = phase_audit.archive(checked)
        if canonical(data) != canonical(actual):
            raise ValueError("Recomputed metrics differ from the Case report")
        _tables(checked, actual, root, verify=files)
        if regenerate_plots:
            # Windows can supply TEMP using an 8.3 alias. Canonicalize only the
            # system scratch parent, keeping bound() strict for all evidence.
            scratch = Path(gettempdir()).resolve(strict=True)
            with TemporaryDirectory(prefix="cfd-figures-", dir=scratch) as folder:
                target = Path(folder)
                names, findings = _draw_report(
                    checked,
                    target,
                    obj["axis"],
                    obj["fraction"],
                    publication,
                    cell_csv=obj["cell_csv"],
                    verify=files,
                )
                if (
                    names != images
                    or findings != notes
                    or {p.name for p in target.iterdir()} != set(_figure_files(images, publication))
                ):
                    raise ValueError("Regenerated plot inventory differs from the report")
                for name in _figure_files(images, publication):
                    signature(bound(target, name), files[name])
        elif obj["cell_csv"]:
            _draw_report(checked, root, obj["axis"], obj["fraction"], None, cell_csv=True, verify=files)
        html = _html(root, checked, actual, images, notes)
        if sha256(html.encode("utf-8")).hexdigest() != files["index.html"]:
            raise ValueError("Generated report HTML differs from archive")
    signature(manifest, digest)
    return {
        "status": "verified",
        "report_sha256": digest,
        "case_manifest_sha256": source_hash,
        "case_status": data["status"],
        "archive_replayed": archive is not None,
        "tables_recomputed": archive is not None,
        "image_check": "regenerated" if regenerate_plots else "hashes_only",
        "report_integrity": "pinned" if expected else "self_consistency",
        "solver_started": False,
    }
