"""Standalone Chinese view of native CFF inlet and outlet temperatures."""

from __future__ import annotations

from html import escape
from math import isclose, isfinite
import re


_SIDES = {"hot": "热侧", "cold": "冷侧"}
_ROLES = {"inlet": "入口", "outlet": "出口"}
_NATIVE = {
    "area_m2": ("面积", "m²"),
    "temperature_area_k": ("面积加权均温", "K"),
    "t_abs_k": ("绝对质量流量加权均温", "K"),
    "temperature_facet_std_k": ("等面数总体标准差", "K"),
    "uniformity_area": ("面积均匀度 UI", "1"),
}
_TEMPERATURES = ("temperature_min_k", "temperature_max_k", "temperature_area_k", "t_abs_k", "t_forward_k")
_DISPERSIONS = ("temperature_area_std_k", "temperature_area_mad_k", "temperature_facet_std_k",
                "temperature_forward_std_k")
_RATIOS = ("uniformity_area", "reverse_area_fraction", "reverse_mass_fraction")
_SHA = re.compile(r"[a-f0-9]{64}")
_STYLE = """
:root{color-scheme:light;--ink:#16333c;--muted:#48616a;--line:#d7e4e7;--paper:#fff;--surface:#f2f7f7;--hot:#a84029;--cold:#135f86}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--ink);font:15px/1.6 system-ui,"Microsoft YaHei UI",sans-serif}
header,main{width:min(1120px,100% - 48px);margin:auto}header{padding:35px 0 16px}main{padding-bottom:28px}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(27px,4vw,44px);line-height:1.2}h2{font-size:21px}h3{font-size:17px}
p{margin-top:7px}.muted,figcaption{font-size:13px;color:var(--muted)}.panel{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:16px;margin:0 0 14px}
.status{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.badge{border-radius:6px;background:#def1ef;padding:4px 9px;font-size:13px;font-weight:650}
.badge.warn{background:#fff0e1;color:#813709}.badge.quiet{background:#e7eff2;color:#3c5864}
.columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.side{min-width:0}
.hot{--series:var(--hot)}.cold{--series:var(--cold)}.side h2,.range-label{color:var(--series)}
.range-row{display:grid;grid-template-columns:95px minmax(0,1fr);align-items:center;margin:9px 0;gap:9px;font-size:13px}
.track{position:relative;height:22px;margin:0 9px;border-bottom:1px solid #d3e0e3}
.span{position:absolute;top:10px;height:3px;background:var(--series);min-width:1px}
.marker{position:absolute;transform:translateX(-50%);font-size:12px;line-height:1;color:var(--series)}
.marker.area{top:2px}.marker.mass{top:10px;color:#224b52}
.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);padding:0 9px 0 113px}
dl{display:grid;grid-template-columns:max-content minmax(0,1fr);margin:0;gap:5px 15px;font-size:13px}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
code{font:12px/1.45 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
.scroll{overflow:auto;margin-top:8px}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #e1e9ed;vertical-align:top}thead th{background:#edf4f5;color:#36565f}
tbody th{font-weight:550}td.num,th.num{text-align:right;white-space:nowrap}tr:last-child>*{border-bottom:0}
tr.exceeded>*{color:#803408;background:#fff4ea}
details{margin-top:9px;padding:8px 0 0;border-top:1px solid var(--line)}summary{cursor:pointer;font-weight:650}
:focus-visible{outline:2px solid #136f72;outline-offset:3px}
@media(max-width:740px){header,main{width:calc(100% - 24px)}header{padding-top:21px}.panel{padding:12px}.columns{grid-template-columns:1fr}}
@media(max-width:410px){dl{grid-template-columns:1fr;gap:4px}.range-row{grid-template-columns:54px minmax(0,1fr)}.scale{padding-left:72px}}
@media print{body{background:white}header,main{width:100%}.panel{break-inside:avoid}}
"""


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {name}")
    return escape(value)


def _num(value, name):
    if type(value) in (int, float):
        try:
            value = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(value):
                return value
    raise ValueError(f"Expected finite {name}")


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}")
    return value


def _digest(value, name):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"Invalid {name} SHA-256")
    return value


def _port(record, role):
    if not isinstance(record, dict):
        raise ValueError("Missing original CFF port")
    _label(record.get("zone"), "CFF zone")
    _integer(record.get("zone_id"), "CFF zone ID")
    count = _integer(record.get("face_count"), "port face count")
    ids = record.get("face_ids")
    if (not isinstance(ids, (list, tuple)) or len(ids) != 2 or any(type(v) is not int or v < 1 for v in ids)
            or ids[1] - ids[0] + 1 != count):
        raise ValueError("Port face IDs disagree with the face count")
    reverse = _integer(record.get("reverse_faces"), "reverse face count", 0)
    area = _num(record.get("area_m2"), "port area")
    mass = _num(record.get("mass_inward_kg_s"), "net inward mass rate")
    temperatures = {key: _num(record.get(key), key) for key in _TEMPERATURES}
    dispersions = {key: _num(record.get(key), key) for key in _DISPERSIONS}
    ratios = {key: _num(record.get(key), key) for key in _RATIOS}
    lo, hi = temperatures["temperature_min_k"], temperatures["temperature_max_k"]
    if (area <= 0 or min(temperatures.values()) <= 0 or lo > hi or min(dispersions.values()) < 0
            or any(not 0 <= v <= 1 for v in ratios.values()) or reverse >= count
            or (role == "inlet" and mass < 0) or (role == "outlet" and mass > 0)):
        raise ValueError("Nonphysical port geometry, temperature or flow statistic")
    reverse_t = record.get("t_reverse_k")
    if reverse_t is not None:
        reverse_t = _num(reverse_t, "reverse flow temperature")
    if (bool(reverse) != (reverse_t is not None) or bool(reverse) != bool(ratios["reverse_area_fraction"])
            or bool(reverse) != bool(ratios["reverse_mass_fraction"])):
        raise ValueError("Reverse flow counts, fractions and temperature disagree")
    sample = record.get("temperature_facet_sample_std_k")
    if sample is not None:
        sample = _num(sample, "facet sample standard deviation")
        if sample < 0 or count < 2:
            raise ValueError("Invalid facet sample standard deviation")
    for value in (*temperatures.values(), reverse_t):
        if value is not None and (
            (value < lo and not isclose(value, lo, rel_tol=1e-12))
            or (value > hi and not isclose(value, hi, rel_tol=1e-12))
        ):
            raise ValueError("Port weighted temperature falls outside its face range")
    expected_ui = 1 - .5 * dispersions["temperature_area_mad_k"] / temperatures["temperature_area_k"]
    if not isclose(ratios["uniformity_area"], expected_ui, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("Port area uniformity is inconsistent with area mean absolute deviation")
    return {**record, **temperatures, **dispersions, **ratios, "t_reverse_k": reverse_t,
            "temperature_facet_sample_std_k": sample, "area_m2": area, "mass_inward_kg_s": mass}


def _comparison(comparison, data, ports):
    if not isinstance(comparison, dict) or (
        comparison.get("run_id") != data["run_id"] or comparison.get("source_status") != data["source_status"]
        or comparison.get("verdict_changed") is not False or comparison.get("diagnostic_only") is not True
        or type(comparison.get("passed")) is not bool
    ):
        raise ValueError("Independent comparison does not match the original run or verdict")
    rows = comparison.get("comparisons")
    count = len(ports) * len(_NATIVE)
    if not isinstance(rows, list) or len(rows) != count or _integer(comparison.get("values_checked"), "comparison count") != count:
        raise ValueError("Expected five native reductions for each of the four ports")
    checked = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("passed")) is not bool:
            raise ValueError("Malformed native comparison row")
        side, role, metric = (row.get(key) for key in ("side", "role", "metric"))
        if not all(isinstance(value, str) for value in (side, role, metric)):
            raise ValueError("Unknown port or metric in native comparison")
        key = (side, role, metric)
        port = ports.get((side, role))
        if port is None or metric not in _NATIVE or key in checked or row.get("zone") != port["zone"]:
            raise ValueError("Unexpected or repeated native comparison port or metric")
        native, offline, error, limit = (_num(row.get(k), k) for k in ("native", "offline", "absolute_error", "limit"))
        line = _integer(row.get("native_line"), "native transcript line")
        if (offline != port[metric] or native < 0 or error < 0 or limit < 0
                or not isclose(error, abs(native - offline), rel_tol=1e-10, abs_tol=1e-13)
                or row["passed"] != (error <= limit)):
            raise ValueError("Native comparison values or tolerance result are inconsistent")
        checked[key] = (offline, native, error, limit, row["passed"], line)
    if comparison["passed"] != all(row[4] for row in checked.values()):
        raise ValueError("Native comparison has inconsistent overall agreement")
    return checked


def _f(value, precision=9):
    return "—" if value is None else f"{value or 0:.{precision}g}"


def _percent(value):
    return _f(value * 100, 7) + "%"


def _ranges(ports):
    outlets = {side: ports[side, "outlet"] for side in _SIDES}
    low = min(port["temperature_min_k"] for port in outlets.values())
    high = max(port["temperature_max_k"] for port in outlets.values())
    width = high - low

    def at(value):
        return (value - low) / width * 100 if width else 50.0

    tracks = []
    for side, port in outlets.items():
        low_port, high_port = (port[k] for k in ("temperature_min_k", "temperature_max_k"))
        start, end = at(low_port), at(high_port)
        area, mass = (port[k] for k in ("temperature_area_k", "t_abs_k"))
        description = f"{_SIDES[side]}出口 {_f(low_port)} 至 {_f(high_port)} K。面积均温 {_f(area)} K，绝对质量流量均温 {_f(mass)} K"
        tracks.append(
            f'<div class="range-row {side}" role="img" aria-label="{description}"><b class="range-label">{_SIDES[side]}出口</b>'
            f'<div class="track"><span class="span" style="left:{start:.6f}%;width:{end-start:.6f}%"></span>'
            f'<span class="marker area" style="left:{at(area):.6f}%" aria-hidden="true">●</span>'
            f'<span class="marker mass" style="left:{at(mass):.6f}%" aria-hidden="true">◆</span></div></div>'
        )
    scale = f'<div class="scale"><span>{_f(low)} K</span><span>{_f(high)} K</span></div>' if width else (
        f'<div class="scale"><span>两侧出口均为 {_f(low)} K</span></div>'
    )
    return (f'<figure>{"".join(tracks)}{scale}<figcaption>两侧使用相同的绝对温标。横线为原始面静温最小至最大值，'
            '● 为面积加权均温，◆ 为绝对质量流量加权均温。</figcaption></figure>')


def _port_table(side, ports):
    inlet, outlet = (ports[side, role] for role in _ROLES)
    specs = (
        ("area_m2", "面积 (m²)"), ("temperature_min_k", "最低静温 (K)"), ("temperature_max_k", "最高静温 (K)"),
        ("temperature_area_k", "面积加权均温 (K)"), ("temperature_area_std_k", "面积加权总体 σ (K)"),
        ("temperature_area_mad_k", "面积平均绝对偏差 (K)"), ("uniformity_area", "面积均匀度 UI"),
        ("temperature_facet_std_k", "等面数总体 σ (K)"), ("temperature_facet_sample_std_k", "等面数样本 σ (K)"),
        ("t_abs_k", "绝对质量流量均温 (K)"), ("t_forward_k", "正向质量流量均温 (K)"),
        ("temperature_forward_std_k", "正向质量流量总体 σ (K)"), ("t_reverse_k", "反向质量流量均温 (K)"),
        ("mass_inward_kg_s", "净流入质量流量 (kg/s)"),
        ("reverse_faces", "反流面数"), ("reverse_area_fraction", "反流面积占比"), ("reverse_mass_fraction", "反流质量占比"),
    )
    rows = []
    for key, title in specs:
        fmt = _percent if key in ("reverse_area_fraction", "reverse_mass_fraction") else _f
        rows.append(f'<tr><th scope="row">{title}</th><td class="num">{fmt(inlet[key])}</td>'
                    f'<td class="num">{fmt(outlet[key])}</td></tr>')
    zones = "".join(
        f'<p class="muted">{_ROLES[role]} <code>{_label(port["zone"], "CFF zone")}</code>，域 ID {port["zone_id"]}，'
        f'CFF 面 {port["face_ids"][0]:,}–{port["face_ids"][1]:,}（{port["face_count"]:,} 个）</p>'
        for role, port in zip(_ROLES, (inlet, outlet))
    )
    return (f'<section class="panel side {side}"><h2>{_SIDES[side]}</h2>{zones}'
            '<div class="scroll" tabindex="0" aria-label="进出口温度统计"><table><thead><tr><th scope="col">指标</th>'
            '<th scope="col" class="num">入口</th><th scope="col" class="num">出口</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></section>')


def _native_table(checked, ports):
    sections = []
    matched = sum(row[4] for row in checked.values())
    for side, role in ports:
        rows = []
        bad = False
        for metric, (title, unit) in _NATIVE.items():
            offline, native, error, limit, passed, line = checked[side, role, metric]
            bad |= not passed
            style = "" if passed else ' class="exceeded"'
            rows.append(f'<tr{style}><th scope="row">{title} ({unit})</th>'
                        + "".join(f'<td class="num">{_f(value)}</td>' for value in (offline, native, error, limit))
                        + f'<td class="num">{line}</td><td>{"相符" if passed else "超限"}</td></tr>')
        sections.append(
            f'<details{" open" if bad else ""}><summary>{_SIDES[side]}{_ROLES[role]}原生读数</summary>'
            '<div class="scroll" tabindex="0" aria-label="原生对照明细"><table><thead><tr>'
            + "".join(f'<th scope="col">{text}</th>' for text in ("指标", "离线", "原生", "绝对差", "容限", "转录行", "结果"))
            + f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>'
        )
    return (f'<section class="panel"><h2>独立原生对照</h2><p>{matched} / {len(checked)} 项相符。'
            'Fluent 的 Standard Deviation 在本对照中使用等面数总体 σ。转录行号用于定位原生报告。</p>'
            f'{"".join(sections)}</section>')


def render_temperature(data, comparison=None) -> str:
    """Render checked CFF port statistics and optional independent V221 readback."""
    if (not isinstance(data, dict) or data.get("source_status") not in ("passed", "failed")
            or data.get("diagnostic_only", True) is not True or data.get("verdict_changed", False) is not False):
        raise ValueError("Expected diagnostic data with the original G3/G4 verdict")
    run = _label(data.get("run_id"), "run ID")
    iteration = _integer(data.get("iteration"), "terminal iteration")
    case, mesh = (_digest(data.get(key + "_sha256"), key) for key in ("case", "mesh"))
    extra = []
    if "solver_sha256" in data:
        extra.append(("求解器 SHA-256", _digest(data["solver_sha256"], "solver")))
    if "native_files" in data:
        files = data["native_files"]
        if not isinstance(files, dict) or files.keys() != {"final.cas.h5", "final.dat.h5"}:
            raise ValueError("Invalid final CFF file inventory")
        for name in ("final.cas.h5", "final.dat.h5"):
            extra.append((name + " SHA-256", _digest(files[name], name)))
    provenance = "".join(f"<dt>{name}</dt><dd><code>{signature}</code></dd>" for name, signature in extra)
    if any(not isinstance(data.get(side), dict) for side in _SIDES):
        raise ValueError("Expected hot and cold port data")
    ports = {(side, role): _port(data[side].get(role), role) for side in _SIDES for role in _ROLES}
    if (len({port["zone"] for port in ports.values()}) != len(ports)
            or len({port["zone_id"] for port in ports.values()}) != len(ports)):
        raise ValueError("Repeated native port zone")
    failed_checks = data.get("failed_checks")
    if not isinstance(failed_checks, list):
        raise ValueError("Expected original failed-check list")
    checks = "原始未通过项 " + "、".join(_label(item, "failed check") for item in failed_checks) if failed_checks else ""
    rejected = data["source_status"] == "failed"
    status = "原始 G3 拒绝，仅用于诊断" if rejected else "原始 G4 通过"
    nitrogen = data.get("fluid") == "scn2"
    if nitrogen:
        if (rejected or failed_checks or data.get("qualified") is not True
                or data.get("operating_pressure_pa") != 5_000_000):
            raise ValueError("Expected qualified 5 MPa nitrogen port evidence")
        status += " · 5 MPa 变物性氮 · 逐面核算通过"
    if comparison is None:
        badge = '<span class="badge quiet">未作独立原生对照</span>'
        detail = ""
        if nitrogen:
            badge = '<span class="badge quiet">已核对原生质量加权均温，未另做五项原生对照</span>'
    else:
        checked = _comparison(comparison, data, ports)
        badge = ('<span class="badge">独立原生对照通过</span>' if comparison["passed"]
                 else '<span class="badge warn">独立原生对照存在超限</span>')
        detail = _native_table(checked, ports)
        if not comparison["passed"]:
            from .port_temperature import cancellation_examples
            examples = cancellation_examples(data, comparison)
            if examples:
                detail += '<section class="panel"><h2>恒温口面的标准差复核</h2>'
                for row in examples:
                    detail += (f'<p>{_SIDES[row["side"]]}{_ROLES[row["role"]]}的 {row["face_count"]} 个原始面'
                               f'均为 {_f(row["constant_k"])} K。先减均值再求总体标准差为 0 K。'
                               f'直接累加二阶矩后相减得到 {_f(row["uncentered_std_k"])} K，'
                               f'原生报告为 {_f(row["native_k"])} K。</p>')
                detail += ('<p>两项接近的大数相减可能损失有效数字。上述计算只用于检验舍入效应，'
                           '无法确定求解器的内部算法。这里保留原生差异和原判定。</p></section>')
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>出口温度均匀性</title><style>{_STYLE}</style></head>
<body><header><h1>出口温度均匀性</h1>
<div class="status"><span class="badge{' warn' if rejected else ''}">{status}</span>{badge}</div>
<p>统计使用最终 CFF 原始进出口面的静温。原始验收结论保持不变。</p>
{f'<p class="muted">{checks}</p>' if checks else ''}</header>
<main><section class="panel"><h2>出口温度范围</h2>{_ranges(ports)}</section>
<div class="columns">{''.join(_port_table(side, ports) for side in _SIDES)}</div>
{detail}
<section class="panel"><h2>指标口径</h2>
<p>面积加权总体 σ 和面积平均绝对偏差（MAD）按各原始面的实际面积加权。等面数总体 σ 对每个面赋相同权重。等面数样本 σ 使用 n−1 作分母，单面时留空。</p>
<p>绝对质量流量均温按各面质量流量的绝对值加权，包含正向和反向。正向质量流量均温和总体 σ 只使用正向面。入口向域内为正向，出口向域外为正向。净流入质量流量始终以流入域为正。</p>
<p>反流面积占比以口面的总面积为分母，包含零通量面。反流质量占比分母是各面绝对质量流量之和。无反流时反向均温留空。</p>
<p>面积均匀度 UI = 1 − MAD /（2 × 面积加权均温的绝对值，以 K 计）。相近的高 UI 可能对应不同的温差，需结合温度范围和标准差判读。换热性能与验收以原始验收记录为准。</p>
</section><section class="panel"><h2>归档来源</h2><dl>
<dt>运行标识</dt><dd><code>{run}</code></dd><dt>归档迭代</dt><dd>{iteration:,}</dd>
<dt>工况 SHA-256</dt><dd><code>{case}</code></dd><dt>网格 SHA-256</dt><dd><code>{mesh}</code></dd>{provenance}
</dl></section></main></body></html>"""
