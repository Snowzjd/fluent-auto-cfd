"""Standalone Chinese HTML for a batch comparison evidence package."""

from __future__ import annotations

from html import escape
from math import isclose, isfinite
import re

from ..post.nitrogen_metrics import OWNER_ENTHALPY_BASIS


_HOT_SPEED = "hot.inlet_velocity_m_s"
_COLD_SPEED = "cold.inlet_velocity_m_s"
_PARAMETERS = {
    _HOT_SPEED: ("热侧入口速度", "m/s"),
    _COLD_SPEED: ("冷侧入口速度", "m/s"),
    "hot.inlet_temperature_k": ("热侧入口温度", "K"),
    "cold.inlet_temperature_k": ("冷侧入口温度", "K"),
    "hot.outlet_gauge_pressure_pa": ("热侧出口表压", "Pa"),
    "cold.outlet_gauge_pressure_pa": ("冷侧出口表压", "Pa"),
}
_SUMMARY = (
    ("hot.dp_pa", "热侧压降", "Pa"), ("cold.dp_pa", "冷侧压降", "Pa"),
    ("hot.q_wall_w", "热侧壁热", "W"), ("cold.q_wall_w", "冷侧壁热", "W"),
    ("balance.energy_error.global", "全局能量失衡", "1"),
)
_THERMAL = tuple(
    (f"{key}.{metric}", f"{side}{label}", unit)
    for key, side in (("hot", "热侧"), ("cold", "冷侧"))
    for metric, label, unit in (
        ("dp_pa", "静压降", "Pa"), ("duty_w", "壁面换热量", "W"),
        ("q_wall_w", "带符号壁热", "W"), ("q_adv_w", "焓差显热", "W"),
        ("q_ports_w", "带符号端口热流", "W"), ("t_wall_k", "壁面均温", "K"),
        ("h_effective_w_m2_k", "有效换热系数", "W/(m^2 K)"), ("re", "雷诺数", "1"),
        ("nu_effective", "有效努塞尔数", "1"), ("darcy_apparent", "表观 Darcy 系数", "1"),
    )
)
_BALANCE = (
    ("balance.mass_error.hot", "热侧质量失衡", "1"),
    ("balance.mass_error.cold", "冷侧质量失衡", "1"),
    ("balance.energy_error.hot", "热侧能量失衡", "1"),
    ("balance.energy_error.cold", "冷侧能量失衡", "1"),
    ("balance.energy_error.solid", "固体能量失衡", "1"),
    ("balance.energy_error.global", "全局能量失衡", "1"),
    ("balance.residual_w.global", "全局能量残差", "W"),
    ("balance.wall_mismatch.hot", "热侧壁热与显热差", "1"),
    ("balance.wall_mismatch.cold", "冷侧壁热与显热差", "1"),
    ("exchanger.wall_imbalance", "两侧壁面换热量差", "1"),
    ("exchanger.advective_imbalance", "两侧焓差显热差", "1"),
)
_NITROGEN_LABELS = {
    "hot.q_adv_w": "热侧邻接单元焓流差",
    "cold.q_adv_w": "冷侧邻接单元焓流差",
    "balance.wall_mismatch.hot": "热侧壁热与邻接单元焓流差的偏差",
    "balance.wall_mismatch.cold": "冷侧壁热与邻接单元焓流差的偏差",
    "exchanger.advective_imbalance": "两侧邻接单元焓流差的失衡",
}
_PERCENT = {key for key, _, unit in _BALANCE if unit == "1"}
_REASONS = {
    "missing_hydraulic_diameter": "缺少水力直径 Dh",
    "missing_flow_length": "缺少流向长度",
    "nonpositive_static_pressure_drop": "静压降非正",
    "unresolved_balance": "守恒量尚未核实",
    "cross_flow_requires_validated_correction": "叉流需要已验证的温差修正",
    "nonpositive_or_unresolved_terminal_difference": "端温差非正或无法核实",
    "zero_native_owner_enthalpy_difference": "两侧原生焓流差均为零",
}
_RELATIVE = {
    "zero_reference": "参考值为零",
    "reference_unavailable": "参考值未定义",
    "value_unavailable": "本行未定义",
    "relative_overflow": "超过相对差表示范围",
}
_EXCLUDED = {
    "failed": "失败", "blocked": "受阻", "interrupted": "中断", "paused": "暂停",
    "running": "运行中", "pending": "未运行",
}
_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
_CASE = re.compile(r"case-[0-9]{4}-[0-9a-f]{12}")
_HASH = re.compile(r"[0-9a-f]{64}")
_HOT_COLOR, _COLD_COLOR = "#a34532", "#237e85"
_STYLE = """
:root{color-scheme:light;--ink:#18324a;--muted:#4e6477;--line:#d9e4eb;--canvas:#f4f8fa;--blue:#146585}
*{box-sizing:border-box}body{margin:0;background:var(--canvas);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei UI",sans-serif}
header,main{width:min(1320px,100% - 48px);margin:auto}header{padding:38px 0 18px}h1,h2,h3,p{margin:0}h1{font-size:clamp(28px,4vw,43px);line-height:1.2}
h2{font-size:21px}h3{font-size:16px}header p,section>p{color:var(--muted);margin-top:7px}a{color:var(--blue);text-underline-offset:2px}
a:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid #287599;outline-offset:3px}
.stats,.charts{display:grid;gap:12px;grid-template-columns:repeat(2,minmax(0,1fr))}
.stats{grid-template-columns:repeat(4,minmax(0,1fr));margin:13px 0}.stats div,.panel,details{background:white;border:1px solid var(--line);border-radius:12px}
.stats div{padding:12px 16px}.stats b{display:block;font-size:24px;font-variant-numeric:tabular-nums}.stats span,.caption,.empty{font-size:13px;color:var(--muted)}
main{padding-bottom:28px}.panel{padding:18px;margin:0 0 15px}.wide{grid-column:1/-1}.wide svg{max-width:940px;margin-inline:auto}
.charts p{margin-top:4px}.charts{align-items:start;margin:14px 0 0}.caption{margin-top:8px!important}.empty{border:1px dashed var(--line);border-radius:6px;padding:10px}
svg{width:100%;height:auto;display:block;margin-top:6px;color:var(--ink)}svg text{font-size:11px;fill:currentColor}
svg .axis,svg .tick{stroke:#4d6574;fill:none;vector-effect:non-scaling-stroke}svg a:hover{opacity:.7}svg .reference-ring{stroke:#142c40;stroke-width:1.4;fill:none}
.sample{stroke:#245775;stroke-width:.5}.tile{stroke:white;stroke-width:.7}.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}.legend i{width:9px;height:9px;display:inline-block}.wide .legend{justify-content:center}
.legend .hot{background:#a34532;border-radius:50%}.legend .cold{background:#237e85}.legend .ring{border:2px solid #142c40;border-radius:50%}
dl{margin:12px 0;display:grid;grid-template-columns:minmax(110px,auto) minmax(0,1fr);gap:5px 16px;font-size:13px}dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
code{display:inline-block;font:12px/1.4 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}td code{display:block;color:var(--muted);margin-top:3px}
.toolbar{display:flex;align-items:end;gap:10px;flex-wrap:wrap;margin:13px 0}.toolbar label{display:grid;gap:3px;font-size:13px}
input,select{background:white;border:1px solid #aabfcd;border-radius:6px;padding:6px 8px;font:inherit;color:inherit;max-width:100%}
.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e4ecf1;text-align:left;padding:7px 10px}thead th{background:#eef4f7;color:#334e63}tbody tr:focus-within,tbody tr:hover{background:#f5faff}
.undefined{color:#7a573b;font-size:12px}.status{font-weight:600}.ref-badge{color:#215064;background:#e1f0f4;border-radius:5px;padding:1px 5px;font-size:11px}
details{padding:12px 16px;margin:8px 0;scroll-margin-top:14px}details:target{border-color:#217391}summary{cursor:pointer;font-weight:650}
[hidden]{display:none!important}
@media(max-width:750px){header,main{width:min(1320px,100% - 24px)}header{padding-top:20px}.charts,.stats{grid-template-columns:1fr 1fr}.charts{display:block}dl{grid-template-columns:1fr}.toolbar{align-items:start}.panel{padding:13px}}
@media print{body{background:white}.toolbar{display:none}header,main{width:100%}.charts,.stats{break-inside:avoid}a{color:inherit;text-decoration:none}}
"""
_SCRIPT = """
(() => {
  const table=document.querySelector('#cases tbody'), rows=Array.from(table.rows);
  const search=document.querySelector('#query'), filter=document.querySelector('#status'), sort=document.querySelector('#sort');
  const count=document.querySelector('#visible');
  const value=(row,key)=>row.dataset[key]==='' ? null : Number(row.dataset[key]);
  function compareRows(a,b){
    const key=sort.value;
    if(key!=='row'){
      const first=value(a,key), second=value(b,key);
      if(first===null && second!==null)return 1;
      if(second===null && first!==null)return -1;
      if(first!==null && second!==null && first!==second)return second-first;
    }
    return value(a,'row')-value(b,'row');
  }
  function update(){
    const query=search.value.trim().toLowerCase(), status=filter.value;
    let visible=0;
    rows.slice().sort(compareRows).forEach(row=>{
      const matches=query.startsWith('#') ? row.dataset.row===query.slice(1) : row.textContent.toLowerCase().includes(query);
      row.hidden=!(matches&&(status==='all'||row.dataset.state===status));
      if(!row.hidden)visible++;
      table.appendChild(row);
    });
    count.textContent='显示 '+visible+' / '+rows.length+' 行';
  }
  function locate(){
    if(!/^#case-[1-9][0-9]*$/.test(location.hash))return;
    const detail=document.getElementById(location.hash.slice(1));
    if(detail){detail.open=true;detail.scrollIntoView({block:'start'});}
  }
  search.addEventListener('input',update);
  filter.addEventListener('change',update);
  sort.addEventListener('change',update);
  window.addEventListener('hashchange',locate);
  update();
  locate();
})();
"""


def _number(value):
    if type(value) not in (int, float):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    return numeric if isfinite(numeric) else None


def _label(pattern, value):
    return value if isinstance(value, str) and pattern.fullmatch(value) else "未提供或无效"


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _format(value):
    return "—" if value is None else f"{value:.5g}"


def _digest(value):
    return "<code>" + _label(_HASH, value) + "</code>"


def _metric(row, key, unit):
    item = _mapping(row.get("metrics")).get(key)
    if not isinstance(item, dict):
        return None, "缺项"
    if item.get("unit") != unit:
        return None, "单位不一致"
    if item.get("value") is None:
        return None, _REASONS.get(
            item.get("unavailable_reason") if isinstance(item.get("unavailable_reason"), str) else "",
            "未定义",
        )
    number = _number(item["value"])
    return (number, "") if number is not None else (None, "无效数值")


def _display(value, reason, key):
    if value is None:
        return f'<span class="undefined">{reason}</span>'
    if key in _PERCENT:
        percentage = _number(100 * value)
        return _format(percentage) + "%" if percentage is not None else _format(value) + "（比值）"
    return _format(value)


def _limits(values, pad=0):
    low, high = min(values), max(values)
    if low == high:
        step = max(abs(low) * 0.04, 1e-9)
        proposed = low - step, high + step
        low = proposed[0] if isfinite(proposed[0]) else low
        high = proposed[1] if isfinite(proposed[1]) else high
    elif pad:
        scale = max(abs(low), abs(high))
        margin = ((high / scale - low / scale) * pad) * scale
        proposed = low - margin, high + margin
        low = proposed[0] if isfinite(proposed[0]) else low
        high = proposed[1] if isfinite(proposed[1]) else high
    return low, high


def _position(value, bounds):
    low, high = bounds
    scale = max(abs(low), abs(high))
    if scale == 0:
        return 0.5
    span = high / scale - low / scale
    return max(0.0, min(1.0, (value / scale - low / scale) / span)) if span else 0.5


def _ticks(bounds):
    lo, hi = bounds
    return [(i / 4, lo * (1 - i / 4) + hi * (i / 4)) for i in range(5)]


def _axes(x_ticks, y_ticks, xlabel, ylabel, *, width=476, height=198):
    x0, y0 = 75, 32
    result = [f'<path class="axis" d="M{x0},{y0}V{y0 + height}H{x0 + width}"/>']
    for fraction, value in x_ticks:
        x, y = x0 + width * fraction, y0 + height
        result.append(f'<path class="tick" d="M{x},{y}v5"/><text x="{x}" y="{y + 19}" text-anchor="middle">{_format(value)}</text>')
    for fraction, value in y_ticks:
        x, y = x0, y0 + height * (1 - fraction)
        result.append(f'<path class="tick" d="M{x - 5},{y}h5"/><text x="{x - 9}" y="{y + 4}" text-anchor="end">{_format(value)}</text>')
    result.extend((
        f'<text x="{x0 + width / 2}" y="{y0 + height + 40}" text-anchor="middle">{escape(xlabel)}</text>',
        f'<text transform="translate(20,{y0 + height / 2}) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>',
    ))
    return "".join(result)


def _objective(runs, reference):
    points = []
    for row in runs:
        for side, label, color in (("hot", "热侧", _HOT_COLOR), ("cold", "冷侧", _COLD_COLOR)):
            pressure, _ = _metric(row, f"{side}.dp_pa", "Pa")
            heat, _ = _metric(row, f"{side}.duty_w", "W")
            if pressure is not None and heat is not None:
                points.append((row["row"], label, color, pressure, heat))
    missing = len(runs) * 2 - len(points)
    if not points:
        return '<p class="empty">没有同时具备有效压降和壁面换热量的工况点。</p>'
    x_range, y_range = (_limits([point[index] for point in points], pad=0.05) for index in (3, 4))
    marks = []
    for row, side, color, pressure, heat in points:
        x = 75 + 476 * _position(pressure, x_range)
        y = 230 - 198 * _position(heat, y_range)
        if side == "热侧":
            mark = f'<circle cx="{x:.3f}" cy="{y:.3f}" r="5" fill="{color}"/>'
        else:
            mark = f'<rect x="{x - 4.5:.3f}" y="{y - 4.5:.3f}" width="9" height="9" fill="{color}"/>'
        highlight = f'<circle cx="{x:.3f}" cy="{y:.3f}" r="8" class="reference-ring"/>' if row == reference else ""
        title = f"第 {row} 行 · {side} · {_format(pressure)} Pa · {_format(heat)} W"
        marks.append(f'<a href="#case-{row}" aria-label="{title}"><title>{title}</title>{highlight}{mark}</a>')
    svg = '<svg viewBox="0 0 584 287" role="img" aria-label="压降与壁面换热量散点图">'
    svg += _axes(_ticks(x_range), _ticks(y_range), "静压降 (Pa)", "壁面换热量 (W)") + "".join(marks) + "</svg>"
    legend = '<div class="legend"><span><i class="hot"></i>热侧</span><span><i class="cold"></i>冷侧</span><span><i class="ring"></i>参考行</span></div>'
    return svg + legend + f'<p class="caption">按流体侧壁热换算，热侧放热与冷侧吸热为正。缺少配对指标的侧别：{missing}。</p>'


def _regular(values):
    if len(values) < 2:
        return False
    gaps = [right - left for left, right in zip(values, values[1:])]
    return isfinite(gaps[0]) and gaps[0] > 0 and all(isclose(gap, gaps[0], rel_tol=1e-9) for gap in gaps[1:])


def _color(fraction):
    low, high = (229, 242, 250), (16, 75, 127)
    rgb = (round(a + (b - a) * fraction) for a, b in zip(low, high))
    return "#" + "".join(f"{value:02x}" for value in rgb)


def _grid_ticks(values):
    stride = max(1, (len(values) - 1) // 5 + 1)
    indices = sorted({*range(0, len(values), stride), len(values) - 1})
    return [((index + 0.5) / len(values), values[index]) for index in indices]


def _factor_chart(runs, excluded, params, metric, title, unit, reference, chart_id):
    speed_axes = {_HOT_SPEED: "m/s", _COLD_SPEED: "m/s"}
    if any(params.get(key) != value for key, value in speed_axes.items()):
        return '<p class="empty">参数表未同时提供冷热侧入口速度，二维因子图不可用。</p>'
    points = []
    for row in runs:
        x, y = (_number(_mapping(row.get("inputs")).get(key)) for key in speed_axes)
        value, _ = _metric(row, metric, unit)
        if x is not None and x > 0 and y is not None and y > 0 and value is not None:
            points.append((x, y, value, row["row"]))
    if not points:
        return '<p class="empty">没有具备两侧速度和有效响应的工况行。</p>'
    xs, ys = (sorted({point[index] for point in points}) for index in (0, 1))
    unique = {(x, y) for x, y, _, _ in points}
    heatmap = (
        not excluded and len(params) == 2 and len(points) == len(runs) == len(unique) == len(xs) * len(ys)
        and _regular(xs) and _regular(ys)
    )
    x_range, y_range, value_range = (_limits([point[i] for point in points], pad=0.05 if i < 2 else 0) for i in range(3))
    ticks = (_grid_ticks(xs), _grid_ticks(ys)) if heatmap else (_ticks(x_range), _ticks(y_range))
    width, height, x0, y0 = 406, 198, 75, 32
    marks = []
    for x, y, value, row in points:
        color = _color(_position(value, value_range))
        if heatmap:
            lx, ly = width / len(xs), height / len(ys)
            px = x0 + lx * xs.index(x)
            py = y0 + height - ly * (ys.index(y) + 1)
            mark = f'<rect x="{px:.3f}" y="{py:.3f}" width="{lx:.3f}" height="{ly:.3f}" fill="{color}" class="tile"/>'
            center_x, center_y = px + lx / 2, py + ly / 2
        else:
            center_x = x0 + width * _position(x, x_range)
            center_y = y0 + height * (1 - _position(y, y_range))
            mark = f'<circle cx="{center_x:.3f}" cy="{center_y:.3f}" r="5.5" fill="{color}" class="sample"/>'
        focus = f'<circle cx="{center_x:.3f}" cy="{center_y:.3f}" r="8" class="reference-ring"/>' if row == reference else ""
        label = f"第 {row} 行 · {_format(x)}, {_format(y)} m/s · {_format(value)} {unit}"
        marks.append(f'<a href="#case-{row}" aria-label="{label}"><title>{label}</title>{mark}{focus}</a>')
    mode = "heatmap" if heatmap else "scatter"
    gradient = f'<linearGradient id="{chart_id}" x2="0" y2="100%"><stop stop-color="{_color(1)}"/><stop offset="1" stop-color="{_color(0)}"/></linearGradient>'
    svg = f'<svg viewBox="0 0 584 287" role="img" aria-label="{title}因子分布" data-chart-mode="{mode}"><defs>{gradient}</defs>'
    svg += "".join(marks) + _axes(*ticks, "热侧入口速度 (m/s)", "冷侧入口速度 (m/s)", width=width)
    svg += f'<rect x="505" y="48" width="11" height="155" fill="url(#{chart_id})"/>'
    for fraction, value in _ticks(value_range):
        svg += f'<text x="521" y="{207 - 155 * fraction}">{_format(value)}</text>'
    svg += f'<text x="505" y="38">{unit}</text></svg>'
    caption = "完整等距二维格点 · 每格对应一个实算值。" if heatmap else "按原始位置绘制散点；无插值。重合的投影点可在工况表逐行查看。"
    return svg + f'<p class="caption">{caption} 有效响应 {len(points)} / {len(runs)} 行。空心环表示参考行。</p>'


def _table_row(row, params, reference):
    accepted = "metrics" in row
    index = row["row"]
    raw_status = row.get("status")
    state = "已入对比" if accepted else _EXCLUDED.get(raw_status if isinstance(raw_status, str) else "", "排除")
    cells = []
    for key, _, unit in _SUMMARY:
        value, reason = _metric(row, key, unit) if accepted else (None, "排除")
        cells.append(f"<td>{_display(value, reason, key)}</td>")
    inputs = _mapping(row.get("inputs"))
    input_cells = "".join(f'<td>{_format(_number(inputs.get(key)))}</td>' for key in params)
    elapsed = _number(row.get("elapsed_s"))
    elapsed = elapsed if elapsed is not None and elapsed >= 0 else None
    hot_dp, _ = _metric(row, "hot.dp_pa", "Pa")
    hot_duty, _ = _metric(row, "hot.duty_w", "W")
    attributes = (
        f'data-row="{index}" data-state="{"accepted" if accepted else "excluded"}" '
        f'data-elapsed="{elapsed if elapsed is not None else ""}" '
        f'data-dp="{hot_dp if hot_dp is not None else ""}" data-duty="{hot_duty if hot_duty is not None else ""}"'
    )
    uid = _label(_RUN, row.get("run_id")) if accepted else _label(_CASE, row.get("id"))
    ref = ' <span class="ref-badge">参考</span>' if index == reference else ""
    lead = f'<td><a href="#case-{index}">{index}</a>{ref}</td><td><span class="status">{state}</span><code>{uid}</code></td>'
    return f'<tr {attributes}>{lead}{input_cells}{"".join(cells)}<td>{_format(elapsed)}</td></tr>'


def _measurement(row, key, title, unit):
    item = _mapping(_mapping(row.get("metrics")).get(key))
    value, reason = _metric(row, key, unit)
    current = _display(value, reason, key)
    baseline = _number(item.get("reference_value")) if item.get("unit") == unit else None
    delta = _number(item.get("delta")) if value is not None and item.get("unit") == unit else None
    relative = _number(item.get("relative_delta")) if value is not None and item.get("relative_status") == "available" else None
    relative_status = item.get("relative_status")
    relative_status = relative_status if isinstance(relative_status, str) else ""
    percent = _number(relative * 100) if relative is not None else None
    relative_text = _format(percent) + "%" if percent is not None else _RELATIVE.get(relative_status, "—")
    stated_unit = "%" if key in _PERCENT else unit
    return (
        f"<tr><th>{title}</th><td>{stated_unit}</td><td>{current}</td>"
        f"<td>{_display(baseline, '—', key)}</td><td>{_display(delta, '—', key)}</td><td>{relative_text}</td></tr>"
    )


def _heat_gap(row, enthalpy_label):
    values = []
    for side, label in (("hot", "热侧"), ("cold", "冷侧")):
        wall, _ = _metric(row, f"{side}.duty_w", "W")
        advective, _ = _metric(row, f"{side}.q_adv_w", "W")
        gap = _number(wall - advective) if wall is not None and advective is not None else None
        values.append(f"{label} {_format(gap)} W" if gap is not None else f"{label}未定义")
    return f"壁面换热量减{enthalpy_label}：" + "；".join(values) + "。"


def _details(row, reference, *, owner_enthalpy):
    index = row["row"]
    marker = ' · 参考行' if index == reference else ""
    elapsed = _number(row.get("elapsed_s"))
    attempts = row.get("attempts")
    iteration = row.get("iteration")
    if "metrics" not in row:
        code = _label(_CASE, row.get("id"))
        raw_status = row.get("status")
        state = _EXCLUDED.get(raw_status if isinstance(raw_status, str) else "", "排除")
        return f'<details id="case-{index}"><summary>第 {index} 行 · {state}</summary><p><code>{code}</code> · 已记录尝试耗时 {_format(elapsed)} s。该行不参与图表、参考差值及工程排序。</p></details>'
    uid = _label(_RUN, row.get("run_id"))
    files = _mapping(row.get("native_files"))
    source = _mapping(row.get("source"))
    source_file = source.get("file")
    if source_file not in ("source.json", "source.yaml", "source.yml"):
        source_file = "未提供或无效"
    entries = [
        ("运行 ID", f"<code>{uid}</code>"), ("配置 SHA-256", _digest(row.get("case_sha256"))),
        (f"输入快照 SHA-256 · {source_file}", _digest(source.get("sha256"))),
        ("最终 Case SHA-256", _digest(files.get("final.cas.h5"))),
        ("最终 Data SHA-256", _digest(files.get("final.dat.h5"))),
    ]
    context = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in entries)
    duration = f"已记录尝试耗时 {_format(elapsed)} s"
    if type(attempts) is int and attempts >= 0:
        duration += f" · {attempts} 次尝试"
    if type(iteration) is int and iteration > 0:
        duration += f" · 末次迭代 {iteration}"
    enthalpy_label = "邻接单元焓流差" if owner_enthalpy else "焓差显热"
    labels = _NITROGEN_LABELS if owner_enthalpy else {}
    quantities = "".join(
        _measurement(row, field, labels.get(field, label), unit)
        for field, label, unit in (*_THERMAL, *_BALANCE)
    )
    if owner_enthalpy and "exchanger.inlet_pressure_power_uw" in row.get("metrics", {}):
        quantities += _measurement(row, "exchanger.inlet_pressure_power_uw", "两侧入口折算静压功率", "uW")
    return f'''<details id="case-{index}">
<summary>第 {index} 行{marker} · {uid}</summary><dl>{context}</dl><p class="caption">{duration}。</p>
<p class="caption">{_heat_gap(row, enthalpy_label)}</p>
<div class="table-wrap"><table><thead><tr><th>量</th><th>单位</th><th>本行</th><th>参考</th><th>差值</th><th>相对差</th></tr></thead><tbody>{quantities}</tbody></table></div>
</details>'''


def _validate(report):
    if not isinstance(report, dict) or report.get("units") != "SI":
        raise ValueError("比较报告须为 SI comparison.json 对象")
    runs, excluded = report.get("runs"), report.get("excluded", [])
    if not isinstance(runs, list) or not runs or not isinstance(excluded, list):
        raise ValueError("比较报告须含入选行和排除行清单")
    seen = set()
    for row in (*runs, *excluded):
        index = row.get("row") if isinstance(row, dict) else None
        if type(index) is not int or index < 1 or index in seen:
            raise ValueError("比较报告包含缺失或重复的原批次行号")
        seen.add(index)
    if any(not isinstance(row.get("metrics"), dict) for row in runs):
        raise ValueError("入选行缺少结构化工程指标")
    reference = report.get("reference_row")
    anchor = next((row for row in runs if row["row"] == reference), None)
    if type(reference) is not int or anchor is None:
        raise ValueError("参考行必须是入选的原批次行")
    evidence = _mapping(report.get("reference"))
    if any(evidence.get(key, anchor.get(key)) != anchor.get(key) for key in ("run_id", "case_sha256")):
        raise ValueError("参考行身份与入选工况不匹配")
    declarations = report.get("parameters", [])
    if not isinstance(declarations, list):
        raise ValueError("参数定义须为数组")
    parameters = {}
    for item in declarations:
        declaration = _mapping(item)
        key = declaration.get("field")
        if isinstance(key, str) and key in _PARAMETERS and declaration.get("unit") == _PARAMETERS[key][1]:
            parameters[key] = declaration["unit"]
    excluded = [{key: row.get(key) for key in ("row", "id", "status", "elapsed_s")} for row in excluded]
    return runs, excluded, reference, parameters


def render_comparison(report: dict) -> str:
    """Render a portable report from the batch analysis JSON object."""
    runs, excluded, reference, parameters = _validate(report)
    rows = sorted((*runs, *excluded), key=lambda row: row["row"])
    anchor = next(row for row in runs if row["row"] == reference)
    times = [_number(row.get("elapsed_s")) for row in rows]
    measured = [value for value in times if value is not None and value >= 0]
    elapsed = _number(sum(measured)) if measured else None
    elapsed_note = "" if len(measured) == len(rows) else f"（{len(rows) - len(measured)} 行缺项）"
    names = "".join(f"<th>{_PARAMETERS[key][0]} ({unit})</th>" for key, unit in parameters.items())
    headers = "".join(f'<th>{title} ({"%" if key in _PERCENT else unit})</th>' for key, title, unit in _SUMMARY)
    table = "".join(_table_row(row, parameters, reference) for row in rows)
    owner_enthalpy = _mapping(report.get("definitions")).get("advective_basis") == OWNER_ENTHALPY_BASIS
    details = "".join(_details(row, reference, owner_enthalpy=owner_enthalpy) for row in rows)
    heat_note = ("壁热、端口总热流和邻接单元焓流差分别列出。邻接单元焓流差用于诊断，端口效能需要经核验的面焓。"
                 if owner_enthalpy else "壁热与焓差显热分别列出。")
    if owner_enthalpy and "exchanger.inlet_pressure_power_uw" in report.get("definitions", {}):
        heat_note += " 两侧入口折算静压功率取实测质量流量除以入口密度后与静压降相乘并求和，仅供工况比较。"
    objective = _objective(runs, reference)
    factors = [
        (title, _factor_chart(runs, excluded, parameters, metric, title, unit, reference, chart_id))
        for metric, title, unit, chart_id in (
            ("hot.duty_w", "热侧壁面换热量", "W", "heat-scale"),
            ("hot.dp_pa", "热侧静压降", "Pa", "pressure-scale"),
        )
    ]
    charts = "".join(f"<section class='panel'><h3>{title}</h3>{plot}</section>" for title, plot in factors)
    run_id = _label(_RUN, anchor.get("run_id"))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><title>批次工程对比</title><style>{_STYLE}</style></head>
<body><header><h1>批次工程对比</h1><p>V221 稳态算例 · 原生 G3 末次报告与 G4 独立复开复验 · SI 单位</p></header>
<main>
<section class="stats" aria-label="批次统计">
<div><b>{len(runs)} / {len(rows)}</b><span>入选 / 原批次行</span></div>
<div><b>{len(excluded)}</b><span>隔离行</span></div>
<div><b><a href="#case-{reference}">第 {reference} 行</a></b><span>参考工况</span></div>
<div><b>{_format(elapsed)} s</b><span>尝试累计耗时{elapsed_note}</span></div>
</section>
<section class="panel"><h2>证据与参考</h2><dl>
<dt>批次计划 SHA-256</dt><dd>{_digest(report.get("plan_sha256"))}</dd>
<dt>共用网格 SHA-256</dt><dd>{_digest(report.get("mesh_sha256"))}</dd>
<dt>求解器 SHA-256</dt><dd>{_digest(report.get("solver_sha256"))}</dd>
<dt>参考运行 ID</dt><dd><code>{run_id}</code></dd>
<dt>参考配置 SHA-256</dt><dd>{_digest(anchor.get("case_sha256"))}</dd>
</dl><p>各行保留原始批次行号、配置及最终 Case/Data 哈希。失败和未验收行单独保留，图表与差值仅使用入选算例。</p>
<p>相对差以参考值绝对值为分母。壁热保留原生符号；壁面换热量按热侧失热和冷侧吸热取正。</p></section>
<section class="panel wide"><h2>换热量与压降</h2>{objective}</section>
<div class="charts" aria-label="入口速度因子分布">{charts}</div>
<section class="panel"><h2>工况表</h2><p>筛选和排序作用于工况表，图表保留完整入选集。输入 # 加原批次行号可精确查找。</p>
<div class="toolbar">
<label>查找原行号或运行 ID<input id="query" type="search" placeholder="#1"></label>
<label>状态<select id="status"><option value="all">全部</option><option value="accepted">入选</option><option value="excluded">隔离</option></select></label>
<label>排序<select id="sort"><option value="row">原批次行号升序</option><option value="elapsed">耗时降序</option>
<option value="dp">热侧压降降序</option><option value="duty">热侧壁面换热量降序</option></select></label>
<span id="visible" class="caption" aria-live="polite"></span></div>
<div class="table-wrap"><table id="cases"><thead><tr><th>原行号</th><th>运行与状态</th>{names}{headers}<th>耗时 (s)</th></tr></thead>
<tbody>{table}</tbody></table></div></section>
<section class="panel"><h2>逐行追溯</h2><p>工况行号与图中样点均可定位到原始量、参考量和差值。未定义项保留原因。</p>{details}</section>
<section class="panel"><h2>适用性</h2>
<p>比较使用通过原生复验的同网格、同求解器稳态软件回归工况。实验精度、网格独立性和预测能力尚需分别验证。</p>
<p>缺失水力直径 Dh 时，相应雷诺数、努塞尔数或 Darcy 系数依字段标为未定义。压力降包含入口、出口及发展段影响。守恒比值按百分比显示，{heat_note}</p>
</section></main><script>{_SCRIPT}</script></body></html>"""
