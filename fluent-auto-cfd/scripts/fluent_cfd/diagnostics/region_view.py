"""Portable Chinese view of thresholded CFF cell regions."""

from __future__ import annotations

from html import escape
from math import fsum, isclose, isfinite


_AXES = "xyz"
_DOMAINS = {"hot": "热侧流体", "cold": "冷侧流体", "solid": "固体"}
_DETECTIONS = {
    "hotspot": ("热点", "hotspot_k", "K", "静温 T ≥ {v} K", "最高静温"),
    "low_speed": ("低速区", "low_speed_m_s", "m/s", "速度模 |u| ≤ {v} m/s", "最低速度模"),
    "reverse_axial": ("逆轴区", "reverse_speed_m_s", "m/s", "沿名义流向的速度投影 u·e &lt; −({v}) m/s", "最小轴向速度"),
}
_COLORS = ("#106987", "#a3402d", "#614286", "#406b26", "#765513")
_PREVIEW = len(_COLORS)
_STYLE = """
:root{color-scheme:light;--ink:#18324a;--muted:#4a6174;--line:#d9e4eb;--canvas:#f4f8fa;--blue:#146585}
*{box-sizing:border-box}body{margin:0;background:var(--canvas);color:var(--ink);font:15px/1.6 system-ui,"Microsoft YaHei UI",sans-serif}
header,main{width:min(1160px,100% - 48px);margin:auto}header{padding:32px 0 15px}main{padding-bottom:28px}
h1,h2,h3,p,figure{margin:0}h1{line-height:1.22;font-size:clamp(27px,4vw,42px)}h2{font-size:23px}h3{font-size:18px}
p,nav{margin-top:7px}nav a{margin-right:16px}a{color:var(--blue);text-underline-offset:2px}
.panel{background:white;border:1px solid var(--line);border-radius:12px;margin-bottom:14px;padding:16px}
.notice{border-left:4px solid #146585;padding:8px 10px;background:#eff7fb}.rejected{border-color:#a3402d;background:#fff4ed}
ul{padding-left:1.4em;margin:8px 0}.context,.caption{color:var(--muted);font-size:13px}
code{font:12px/1.4 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
section section{margin-top:13px;padding-top:12px;border-top:1px solid var(--line)}
.projection{margin:9px 0}.chart,.table-wrap{overflow:auto}.chart svg{display:block;width:100%;max-width:720px;min-width:465px;height:auto;margin:5px auto}
svg text{font:12px system-ui,sans-serif;fill:var(--ink)}.axis{stroke:#71889a}.frame{fill:#f7fafb;stroke:var(--line)}
.bounds{stroke-width:1.4;stroke-dasharray:5 3;fill:none}.projection input:not(:checked)~.chart .bounds{display:none}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin:4px 0}.legend i{width:.7em;height:.7em;display:inline-block;margin-right:.4em;border-radius:50%}
table{margin-top:8px;border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e3ebf1;padding:7px 10px;text-align:left;white-space:nowrap;vertical-align:top}
thead th{background:#edf4f7;color:#334f65}tbody tr:hover{background:#f5faff}
:focus-visible{outline:2px solid #146585;outline-offset:3px}
@media(max-width:720px){header,main{width:min(1160px,100% - 24px)}header{padding-top:21px}.panel{padding:12px}}
@media print{body{background:white}header,main{width:100%}thead{display:table-header-group}.projection label,.projection input{display:none}}
"""


def _num(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"Invalid number for {name}")
    try:
        n = float(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid number for {name}") from exc
    if not isfinite(n):
        raise ValueError(f"Invalid number for {name}")
    return n


def _integer(obj, key, minimum=0):
    value = obj.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid integer for {key}")
    return value


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty region label")
    return escape(value)


def _vector(value, n, label):
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"Invalid vector for {label}")
    return tuple(_num(v, label) for v in value)


def _region(row, first_id, last_id, key, threshold, minimum):
    if not isinstance(row, dict):
        raise ValueError("Expected a region record")
    first = _integer(row, "first_cell_id", first_id)
    extreme_id = _integer(row, "extreme_cell_id", first)
    count = _integer(row, "cell_count", minimum)
    volume = _num(row.get("volume_m3"), "region volume")
    if extreme_id > last_id or count > last_id - first + 1 or volume <= 0 or (
        _integer(row, "extreme_cell_index") != extreme_id - first_id
    ):
        raise ValueError("Region volume or CFF cell numbering is inconsistent")

    center = _vector(row.get("center_m"), 3, "volume-weighted center")
    extreme_center = _vector(row.get("extreme_cell_center_m"), 3, "extreme cell center")
    xyz = row.get("bounds_m")
    if not isinstance(xyz, dict) or xyz.keys() != set(_AXES):
        raise ValueError("Expected all three region bounds")
    bounds = tuple(_vector(xyz[c], 2, f"{c} bound") for c in _AXES)
    for (lo, hi), p, q in zip(bounds, center, extreme_center):
        if (lo >= hi or not isfinite((hi - lo) * 1000) or not isfinite(max(abs(lo), abs(hi)) * 1000)
                or any(value < lo - 1e-12 or value > hi + 1e-12 for value in (p, q))):
            raise ValueError("Region points or projected bounds are inconsistent")
    lo, hi = _vector(row.get("value_range"), 2, "value range")
    extreme = _num(row.get("extreme_value"), "extreme value")
    criteria = {"hotspot": threshold <= lo and extreme == hi,
                "low_speed": lo >= 0 and hi <= threshold and extreme == lo,
                "reverse_axial": hi < -threshold and extreme == lo}
    if lo > hi or not criteria[key]:
        raise ValueError("Region values or extreme are inconsistent with the threshold")
    return first, extreme_id, count, volume, center, extreme_center, bounds, (lo, hi), extreme


def _selection(data, domain_count, domain_volume, bounds, min_cells, max_regions, key, threshold):
    if not isinstance(data, dict) or data.get("value_unit") != _DETECTIONS[key][2]:
        raise ValueError("Invalid detection units or record")
    selected = _integer(data, "selected_cell_count")
    total = _integer(data, "component_count")
    kept = _integer(data, "components_meeting_min_cells")
    omitted = _integer(data, "components_omitted_by_limit")
    volume = _num(data.get("selected_volume_m3"), "selected volume")
    fraction = _num(data.get("selected_volume_fraction"), "selected volume fraction")
    rows = data.get("regions")
    if (not isinstance(rows, list) or not 0 <= kept <= total <= selected <= domain_count
            or bool(total) != bool(selected) or kept * min_cells + total - kept > selected
            or (min_cells == 1 and kept != total)
            or len(rows) != min(kept, max_regions) or omitted != kept - len(rows)
            or volume < 0 or (volume > 0) != bool(selected) or bool(fraction) != bool(selected)
            or not 0 <= fraction <= 1 + 1e-12
            or not isclose(fraction, volume / domain_volume, abs_tol=1e-12, rel_tol=1e-9)):
        raise ValueError("Inconsistent component counts or selected volume")
    regions = [_region(row, *bounds, key, threshold, min_cells) for row in rows]
    ordering = [(-row[3], row[0]) for row in regions]
    n = sum(row[2] for row in regions)
    try:
        included = fsum(row[3] for row in regions)
    except OverflowError as exc:
        raise ValueError("Displayed region volume exceeds the finite range") from exc
    if (ordering != sorted(ordering) or len({row[0] for row in regions}) != len(rows)
            or n + total - len(rows) > selected or (included > volume and not isclose(included, volume, rel_tol=1e-9))
            or (len(rows) == total and (n != selected or not isclose(included, volume, rel_tol=1e-9)))):
        raise ValueError("Region ordering or displayed totals differ from the selection")
    return selected, total, kept, omitted, volume, fraction, regions


def _fmt(value, precision=12):
    return f"{value or 0:.{precision}g}"


def _coords(point):
    return " / ".join(_fmt(1000 * value, 8) for value in point)


def _figure(regions, axis, marker):
    preview = regions[:_PREVIEW]
    limits = [(min(row[6][i][0] for row in preview), max(row[6][i][1] for row in preview)) for i in range(3)]
    spans = [hi - lo for lo, hi in limits]
    if not all(isfinite(span * 1000) for span in spans):
        raise ValueError("Invalid combined bounds for projection")
    i = _AXES.index(axis[-1]) if axis else max(range(3), key=spans.__getitem__)
    j = max((k for k in range(3) if k != i), key=spans.__getitem__)
    width, height = spans[i], spans[j]
    base = max(width, height)
    factor = min(478 * base / width, 177 * base / height)

    # Center slender selections without altering the equal physical scales.
    left = 72 + (478 - width / base * factor) / 2

    def x(v):
        return left + (v - limits[i][0]) / base * factor

    def y(v):
        return 212 - (v - limits[j][0]) / base * factor

    right, top = x(limits[i][1]), y(limits[j][1])
    a, b = _AXES[i], _AXES[j]
    svg = [f'<svg role="img" aria-label="重心的 {a}–{b} 正交投影，单位毫米" viewBox="-35 0 690 291">',
           f'<rect class="frame" x="{left:.3f}" y="{top:.3f}" width="{right - left:.3f}" height="{212 - top:.3f}"/>']
    if right - left >= 160:
        for value, anchor in zip(limits[i], ("start", "end")):
            svg.append(f'<text x="{x(value):.3f}" y="229" text-anchor="{anchor}">{_fmt(value * 1000, 6)}</text>')
    if 212 - top >= 30:
        for value in limits[j]:
            svg.append(f'<text x="{left-7:.3f}" y="{y(value) + 4:.3f}" text-anchor="end">{_fmt(value * 1000, 6)}</text>')
    svg.extend((f'<text x="311" y="247" text-anchor="middle">全局 {a}（mm）</text>',
                f'<text x="{left:.3f}" y="22">全局 {b}（mm）</text>'))
    legends, circles = [], []
    for rank, (row, color) in enumerate(zip(preview, _COLORS), 1):
        lo_x, hi_x = row[6][i]
        lo_y, hi_y = row[6][j]
        svg.append(f'<rect class="bounds" x="{x(lo_x):.3f}" y="{y(hi_y):.3f}" '
                   f'width="{x(hi_x) - x(lo_x):.3f}" height="{y(lo_y) - y(hi_y):.3f}" stroke="{color}"/>')
        point = row[4]
        circles.append(f'<circle cx="{x(point[i]):.3f}" cy="{y(point[j]):.3f}" r="5" fill="{color}" stroke="white">'
                       f'<title>区域 {rank} · 体积重心 x/y/z（mm）{_coords(point)}</title></circle>')
        legends.append(f'<span><i style="background:{color}" aria-hidden="true"></i>区域 {rank}</span>')
    scale_mm = (base / 4) * 1000
    svg.extend(circles)
    svg.append(f'<path class="axis" d="M72,270 h{factor / 4:.3f}"/><text x="{85 + factor / 4:.3f}" y="274">比例尺 {_fmt(scale_mm, 5)} mm</text></svg>')
    return (
        f'<figure class="projection"><input id="boxes-{marker}" type="checkbox">'
        f'<label for="boxes-{marker}">显示区域包围框</label><div class="chart">{"".join(svg)}</div>'
        f'<div class="legend">{"".join(legends)}</div>'
        f'<figcaption class="caption">从保留区域中按体积取前 {len(preview)} 个，只投影体积加权重心。'
        f'横轴 {a} 为 {_coords(limits[i])} mm，纵轴 {b} 为 {_coords(limits[j])} mm，两轴等比例。'
        '同一投影位置可能重合。虚线框是顶点包围盒的投影，框内可能有未选中的单元。'
        '图面为坐标投影，不能用于读取截面场或插值场。</figcaption></figure>'
    )


def _table(regions, unit, extreme_label):
    rows = []
    for rank, (first, extreme_id, count, volume, center, extreme_center, bounds, values, extreme) in enumerate(regions, 1):
        spans = "<br>".join(f"{axis} {_coords(pair)}" for axis, pair in zip(_AXES, bounds))
        rows.append(f'<tr><th scope="row">{rank}</th><td>{count:,}</td><td>{_fmt(volume)}</td>'
                    f'<td>{_fmt(values[0])} 至 {_fmt(values[1])}</td><td>{_fmt(extreme)}</td>'
                    f'<td>{first:,} / {extreme_id:,}</td><td>{_coords(center)}</td><td>{_coords(extreme_center)}</td>'
                    f'<td>{spans}</td></tr>')
    return (f'<div class="table-wrap" tabindex="0" aria-label="区域明细，可横向滚动"><table><thead><tr><th>区域</th><th>单元数</th><th>体积 (m³)</th>'
            f'<th>量值范围 ({unit})</th><th>{extreme_label} ({unit})</th><th>首个 / 极值 CFF 单元 ID</th>'
            f'<th>体积重心 x / y / z (mm)</th><th>极值单元重心 x / y / z (mm)</th><th>包围范围 (mm)</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _domain(role, domain, thresholds, min_cells, limit):
    if not isinstance(domain, dict):
        raise ValueError("Missing CFF domain")
    ids = domain.get("cell_ids")
    if not isinstance(ids, list) or len(ids) != 2 or any(type(n) is not int or n < 1 for n in ids):
        raise ValueError("Invalid domain CFF cell range")
    count = _integer(domain, "domain_cell_count", 1)
    zone_id = _integer(domain, "zone_id", 1)
    volume = _num(domain.get("domain_volume_m3"), "domain volume")
    axis = domain.get("axis")
    if count != ids[1] - ids[0] + 1 or volume <= 0 or (
        axis is not None if role == "solid" else axis not in ("+x", "-x", "+y", "-y", "+z", "-z")
    ):
        raise ValueError("Invalid domain count, volume or flow axis")
    applicable = {key: value for key, value in thresholds.items() if role != "solid" or key == "hotspot"}
    detections = domain.get("detections")
    if not isinstance(detections, dict) or detections.keys() != applicable.keys():
        raise ValueError("Enabled thresholds and domain detections disagree")
    sections = []
    for key, threshold in applicable.items():
        title, _, unit, rule, extreme_label = _DETECTIONS[key]
        selected, total, valid, omitted, measured, fraction, regions = _selection(
            detections[key], count, volume, ids, min_cells, limit, key, threshold
        )
        summary = (f'选中 {selected:,} 个单元，体积 {_fmt(measured)} m³，占本域体积 {_fmt(100*fraction)}%。'
                   f'共 {total:,} 个连通区，其中 {total-valid:,} 个低于单元数门槛，'
                   f'{omitted:,} 个因区域数上限截断，表内保留 {len(regions):,} 个。')
        detail = (
            _figure(regions, axis, f"{role}-{key}") + _table(regions, unit, extreme_label) if regions
            else '<p class="context">' + ("无单元满足此阈值。" if not selected else "没有区域达到最小单元数。") + "</p>"
        )
        sections.append(f'<section><h3>{title}</h3><p>{rule.format(v=_fmt(threshold, 16))}。{summary}</p>{detail}</section>')
    name = _text(domain.get("zone"))
    flow = f"；名义流向 <code>{axis}</code>" if axis else ""
    body = "".join(sections) or '<p class="context">当前启用的阈值适用于流体域。</p>'
    return (f'<section id="{role}" class="panel"><h2>{_DOMAINS[role]}</h2>'
            f'<p class="context">域名 <code>{name}</code> · 域 ID {zone_id} · CFF 单元 {ids[0]:,}–{ids[1]:,}'
            f' · 体积 {_fmt(volume)} m³{flow}</p>{body}</section>'), ids


def render_regions(data: dict) -> str:
    """Render the three-domain CFF cell-regions-v1 document to self-contained HTML."""
    if (not isinstance(data, dict) or data.get("schema") != "fluent-auto-cfd/cell-regions-v1"
            or data.get("diagnostic_only") is not True or data.get("verdict_changed") is not False
            or data.get("source_status") not in ("passed", "failed")):
        raise ValueError("Expected diagnostic CFF regions with unchanged G3/G4 verdict")
    raw = data.get("thresholds")
    if not isinstance(raw, dict) or raw.keys() != {spec[1] for spec in _DETECTIONS.values()}:
        raise ValueError("Missing cell selection thresholds")
    thresholds = {key: _num(raw[spec[1]], spec[1]) for key, spec in _DETECTIONS.items() if raw[spec[1]] is not None}
    if not thresholds or any(value < 0 or (key == "hotspot" and value == 0) for key, value in thresholds.items()):
        raise ValueError("Invalid cell selection thresholds")
    minimum = _integer(data, "min_cells", 1)
    limit = _integer(data, "max_regions_per_detection", 1)
    count = _integer(data, "cell_count", 1)
    iteration = _integer(data, "iteration")
    domains = data.get("domains")
    if not isinstance(domains, dict) or domains.keys() != _DOMAINS.keys() or limit > 1000:
        raise ValueError("Invalid CFF domain set or region display limit")
    reports, spans = zip(*(_domain(role, domains[role], thresholds, minimum, limit) for role in _DOMAINS))
    spans = sorted(spans)
    if spans[0][0] != 1 or spans[-1][1] != count or any(a[1] + 1 != b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("CFF domain ranges do not partition the archive cell count")
    rejected = data["source_status"] == "failed"
    status = "原始 G3 拒绝，未进入 G4，仅用于内部诊断" if rejected else "原始 G3 通过，G4 独立复开复验通过"
    checks = data.get("failed_checks")
    if not isinstance(checks, list):
        raise ValueError("Expected original failed-check list")
    reasons = "。未通过项目 " + "、".join(f"<code>{_text(check)}</code>" for check in checks) if checks else ""
    navigation = "".join(f'<a href="#{role}">{label}</a>' for role, label in _DOMAINS.items())
    material_note = ""
    if "scn2_material_readback" in data:
        readback = data["scn2_material_readback"]
        if not isinstance(readback, dict):
            raise ValueError("Invalid SCN2 material readback")
        pressure = _num(readback.get("operating_pressure_pa"), "SCN2 operating pressure")
        material_note = (f"<p>两流体域使用 {_fmt(pressure / 1e6)} MPa 氮物性表。逐单元静温与密度已核对。"
                         "固体采用 SS316，仅参与温度区域筛选。</p>\n")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>单元连通区域诊断</title><style>{_STYLE}</style></head>
<body><header><h1>单元连通区域诊断</h1><p class="notice{' rejected' if rejected else ''}">{status}。原始验收结论保持不变{reasons}。</p>
<p class="context">运行 <code>{_text(data.get("run_id"))}</code> · 归档迭代 {iteration:,} · {count:,} 个 CFF 单元</p>
<nav aria-label="计算域">{navigation}</nav></header><main>
<section class="panel"><h2>筛选依据</h2>
<p>本页用于定位一个归档快照中的局部区域。仅连接同一域内共享真实内部面的选中单元。棱边、顶点、壁面与周期配对不用于连接。汇总先于筛选和截断。</p>
<p>每区至少 {minimum:,} 个单元。每域每阈值最多保留 {limit:,} 个区域，按体积降序，体积相同按首个 CFF 单元 ID 升序。ID 从 1 起，仅适用于此归档。</p>
<p>不同阈值命中的区域可重叠。低速区不能单独判定为死区。逆轴体积分数按整域体积归一化，出口回流须根据出口面通量判断。</p>
{material_note}</section>{''.join(reports)}</main></body></html>"""
