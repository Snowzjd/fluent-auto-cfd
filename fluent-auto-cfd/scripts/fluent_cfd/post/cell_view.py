"""Small in-report diagnostics for the native three-domain CFF cell audit."""
from __future__ import annotations

from html import escape
import math

_STYLES = {"hot":("热侧","#c44624"),"solid":("固体","#62738c"),"cold":("冷侧","#007797")}


def _profile_chart(audit, *, reverse=False):
    name = "reverse_volume_fraction" if reverse else "t_volume_k"
    layers = [s for s in _STYLES if not reverse or s != "solid"]
    title = "局部轴向速度为负的体积分数" if reverse else "按单元体积加权的静温"
    unit = "%" if reverse else "K"
    scale = 100 if reverse else 1
    axis = escape(audit["profile_axis"])
    rows = {s:audit["domains"][s]["profile"] for s in layers}
    all_values = [r[name]*scale for entries in rows.values() for r in entries if r[name] is not None]
    if not all_values or (reverse and max(all_values) <= 0):
        return ""
    lo = 0 if reverse else math.floor(min(all_values))
    hi = max(lo+1,math.ceil(max(all_values)))
    left,right,bottom,top = 72,914,248,56
    n = audit["profile_count"]
    def x(i):
        return left+(right-left)*i/n
    def y(d):
        return bottom-(d-lo)/(hi-lo)*(bottom-top)
    display = [f'<figure><svg role="img" aria-label="{title}" viewBox="0 0 960 300" '
               'style="width:100%;height:auto;display:block" font-size="14" fill="#395267">',
               f'<title>{title}（{unit}）</title><rect width="960" height="300" fill="#f6f9fc" rx="10"/>',
               f'<text x="20" y="29" font-size="17" font-weight="600">{title}（{unit}）</text>']
    for i in range(5):
        value = lo+(hi-lo)*i/4
        display.append(f'<path d="M{left},{y(value):.2f} H{right}" stroke="#d8e3ed"/>'
                       f'<text x="{left-10}" y="{y(value)+5:.2f}" text-anchor="end">{value:.5g}</text>')
    for i in sorted({round(n*j/4) for j in range(5)}):
        value = rows["hot"][i]["start_m"] if i < n else rows["hot"][-1]["end_m"]
        display.append(f'<text x="{x(i):.2f}" y="269" text-anchor="middle">{value*1000:.6g}</text>')
    display.append(f'<text x="493" y="291" text-anchor="middle">全局 {axis} 坐标（mm）</text>')
    for j, role in enumerate(layers):
        label, color = _STYLES[role]
        display.append(f'<circle cx="{622+105*j}" cy="23" r="5" fill="{color}"/>'
                       f'<text x="{634+105*j}" y="28">{label}</text>')
        last = None
        for i, section in enumerate(rows[role]):
            if section[name] is None:
                last = None
                continue
            current = section[name]*scale
            px, py = x(i+.5), y(current)
            if last:
                display.append(f'<line x1="{last[0]:.2f}" y1="{last[1]:.2f}" x2="{px:.2f}" y2="{py:.2f}" '
                               f'stroke="{color}" stroke-width="2.5"/>')
            display.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4" fill="{color}" stroke="white">'
                           f'<title>{label} · 区间 {i+1} · {current:.7g} {unit} · {section["count"]} 单元</title></circle>')
            last = px, py
    display.append("</svg></figure>")
    return "".join(display)


def render_cells(audit, table, note):
    if not audit:
        return ""
    domains = audit["domains"]
    rejected = audit["source_status"] != "passed"
    body = "<h2>原生单元场复核</h2>"
    if rejected:
        body += note("下列结果来自被拒绝的末步场，仅用于定位问题。原有验收结论保持不变。")
    body += (f'<p>按 Case 内的面节点顺序重建 {audit["cell_count"]:,} 个单元。与 Fluent 原生报告对照，'
             f'三域最大体积相对差为 {100*audit["max_relative_volume_error"]:.4g}%，'
             f'体积均温最大绝对差为 {audit["max_mean_error_k"]:.4g} K。</p>')
    body += table(["计算域","单元数","体积 mm³","体积均温 K","体积标准差 K","最低温 K","最高温 K"],
                  [[label, f'{domains[s]["count"]:,}', domains[s]["volume_m3"]*1e9,domains[s]["mean_k"],
                    domains[s]["volume_std_k"],domains[s]["min_k"]["value"],domains[s]["max_k"]["value"]]
                   for s,(label,_) in _STYLES.items()])
    low, high = audit["temperature_envelope_k"]
    if audit["flags"]["thermal_excursion"]:
        body += note(f"发现超出初始与边界温度范围 {low:.7g}–{high:.7g} K 的单元。统计忽略 1×10⁻⁷ K 内的舍入波动，原始温度未裁剪。")
        body += table(["域","低于下限的单元","最大低出 K","高于上限的单元","最大超出 K"],[
            [label,domains[s]["below_envelope"]["count"],domains[s]["under_k"],
             domains[s]["above_envelope"]["count"],domains[s]["over_k"]] for s,(label,_) in _STYLES.items()])
    if audit["flags"]["nonpositive_absolute_pressure"]:
        body += note("检测到非正绝对压力。需核对操作压力和原始压力场，再判断适用性。")
    body += table(["流体域","名义流向","最小绝对压力 Pa","最大速率 m/s","最小轴向速度 m/s","反向体积分数"],[
        [_STYLES[s][0],domains[s]["axis"],domains[s]["min_absolute_pa"]["value"],
         domains[s]["max_speed_m_s"]["value"],domains[s]["min_axial_m_s"]["value"],
         f'{100*domains[s]["reverse_axial"]["volume_fraction"]:.5g}%'] for s in ("hot","cold")])
    body += ("<p>沿全局坐标分段，每个单元按体积重心整体归入一个区间。曲线显示体积统计，截面混合温度另行核算。"
             "反向体积按各侧名义流向的负速度分量统计。弯曲流道可有局部反向流动，不能直接据此认定流动死区或出口回流。</p>")
    body += _profile_chart(audit) + _profile_chart(audit,reverse=True)
    extrema = []
    for role,(label,_) in _STYLES.items():
        for key,quantity in (("min_k","最低温 K"),("max_k","最高温 K"),("min_axial_m_s","最小轴速 m/s")):
            if key not in domains[role]:
                continue
            point = domains[role][key]
            extrema.append([label,quantity,point["value"],point["cell_id"],*[v*1000 for v in point["center_m"]]])
    body += ('<details><summary>定位极值单元</summary>'
             + table(["域","量","值","CFF 单元 ID","x mm","y mm","z mm"],extrema)
             + '<p>坐标为有向四面体积分的体积重心。先以顶点均值作扇分，再以三角形面积加权得到的面心重新扇分。翘曲面的重心可能与求解器内部结果略有不同。'
               '单元 ID 仅用于当前 CFF 文件。</p></details>'
               '<p><a href="cell-audit.json">逐域与分段数据、证据哈希和统计定义</a></p>')
    return body
