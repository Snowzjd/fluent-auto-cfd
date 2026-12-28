"""Evidence tables and offline gallery for cell-volume measurements."""

from __future__ import annotations

import csv
from html import escape
from pathlib import Path

import numpy as np

from . import cell_stats, probe, section

_STATS = (
    "count",
    "measure",
    "min",
    "min_cell_id",
    "weighted_mean",
    "weighted_std",
    "max",
    "max_cell_id",
    "p05",
    "p50",
    "p95",
    "max_abs",
    "max_abs_cell_id",
    "weighted_mean_abs",
    "weighted_rms",
    "current_mean",
    "reference_mean",
    "phase_measure",
)


def _xyz(value):
    return [*value, *([None] if len(value) == 2 else [])]


class Tables:
    def __init__(self, stack, root, meta):
        self.meta = meta

        def table(name, cols):
            out = csv.writer(stack.enter_context((root / name).open("x", encoding="utf-8-sig", newline="")))
            out.writerow(["zone_id", "zone", "kind", "phase", "quantity", "unit", "measure_unit", *cols])
            return out

        self.summary_csv = table(
            "cell-summary.csv", [*_STATS, "min_x_m", "min_y_m", "min_z_m", "max_x_m", "max_y_m", "max_z_m"]
        )
        if meta["selection"]["bounds"]:
            self.band_csv = table("cell-bands.csv", ["low", "high", "group", "count", "measure", "share"])
        if meta["selection"]["axes"]:
            self.profile_csv = table(
                "cell-profiles.csv",
                [
                    "axis",
                    "bin",
                    "from_m",
                    "to_m",
                    "mid_m",
                    "count",
                    "measure",
                    "min",
                    "weighted_mean",
                    "max",
                ],
            )

    def _keys(self, zone, item):
        field = ("delta_" if self.meta["reference"] else "") + item["field"]
        return [
            zone.id,
            probe._label(zone.name),
            probe._label(zone.kind),
            self.meta["phase"],
            field,
            item["unit"],
            self.meta["geometry"]["unit"],
        ]

    def summary(self, zone, item):
        stats = item["statistics"]
        prefix = self._keys(zone, item)
        self.summary_csv.writerow(
            [
                *prefix,
                *(stats.get(k) for k in _STATS),
                *_xyz(stats["min_point_m"]),
                *_xyz(stats["max_point_m"]),
            ]
        )
        for key, row in stats.get("band", {}).items():
            self.band_csv.writerow(
                [
                    *prefix,
                    *self.meta["selection"]["bounds"],
                    key,
                    row["cells"],
                    row["measure"],
                    row["fraction"],
                ]
            )

    def profile(self, zone, item, axis, group, curve):
        prefix = self._keys(zone, item)
        self.profile_csv.writerows([*prefix, axis, *row] for row in cell_stats.rows(group, curve))


def detail(path, options, measure, centers, first, columns):
    if options["detail"] == "exceptions":
        low, high = options["bounds"]
        values = columns[next(reversed(columns))]
        indices = np.flatnonzero((values < low) | (values > high))
    else:
        indices = range(len(centers))
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        label = "volume_m3" if centers.shape[1] == 3 else "planar_area_m2"
        writer.writerow(["native_cell_id", "x_m", "y_m", "z_m", label, *columns])
        writer.writerows(
            [int(i) + first, *_xyz(centers[i]), measure[i], *(v[i] for v in columns.values())]
            for i in indices
        )
    return len(indices)


def _caption(meta, zone, item):
    label = section.label(item["field"])[1]
    time = meta["clock"]
    if meta["reference"]:
        label = "Change in " + label
        time = f"{time} minus {meta['reference']['clock']}"
    key = f"Zone {zone.id}"
    if zone.name.isascii() and len(zone.name) < 35:
        key += " / " + zone.name
    info = f"{key}    |    {meta['phase_label']}    |    {time}"
    return label, info


def distribution(root, base, meta, zone, item, x, cdf):
    from .face_plots import empirical

    title, caption = _caption(meta, zone, item)
    quantiles = {key: item["statistics"][key] for key in ("p05", "p50", "p95")}
    dimension = len(meta["mesh_extent_m"])
    return empirical(
        root,
        base + "-distribution",
        x,
        cdf,
        quantiles,
        title,
        item["unit"],
        caption,
        dimension,
        weight="Volume" if dimension == 3 else "Area",
    )


def plot_profile(root, base, meta, zone, item, axis, group, curve):
    from matplotlib.ticker import MaxNLocator

    from .face_plots import INK, MUTED, _axes, _base
    from .figure_export import save_figure

    title, caption = _caption(meta, zone, item)
    label = "Volume" if len(meta["mesh_extent_m"]) == 3 else "Area"
    fig = _base(title + "   /   " + axis.upper() + " profile", caption, width=11.6, height=6.05)
    ax = fig.add_axes([0.092, 0.195, 0.848, 0.535])
    _axes(ax)
    edges, mid = group["edges"], group["mid"]
    offset = 0.0
    if abs(edges[0]) > 1e4 * (edges[-1] - edges[0]):
        offset = edges[0]
    x = mid - offset
    ax.set_xlim(edges[0] - offset, edges[-1] - offset)
    x_label = f"Bin center along {axis.upper()} [m]"
    if offset:
        x_label += f"   (origin {offset:.14g} m)"
    ax.set_xlabel(x_label, color=INK, labelpad=7)
    y = curve["weighted_mean"]
    vmin, vmax = curve["min"], curve["max"]
    active = group["count"] > 0
    # Show each occupied bin's extrema, including isolated bins without a
    # neighbour. The mean line breaks at every empty interval.
    widths = np.diff(edges)[active]
    low, high = vmin[active], vmax[active]
    x_on = x[active]
    ax.bar(
        x_on,
        high - low,
        width=widths,
        bottom=low,
        color="#cce4f1",
        linewidth=0,
        label="Observed min to max",
    )
    ax.hlines(low, x_on - widths / 2, x_on + widths / 2, color="#5798b9", linewidth=0.75)
    ax.hlines(high, x_on - widths / 2, x_on + widths / 2, color="#5798b9", linewidth=0.75)
    ax.plot(
        x,
        y,
        color="#00655f",
        lw=1.8,
        marker="o",
        ms=3.5 if len(x) < 120 else 1.9,
        label=label + "-weighted mean",
    )
    if low.min() < 0 < high.max():
        ax.axhline(0, color=MUTED, linestyle=":", linewidth=0.85)
    if meta["selection"]["bounds"]:
        limits = meta["selection"]["bounds"]
        for threshold in dict.fromkeys(limits):
            if low.min() <= threshold <= high.max():
                ax.axhline(threshold, color="#bc4d21", linestyle="--", linewidth=0.9)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_ylabel(title + f" [{item['unit']}]", color=INK, labelpad=10)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1.012), frameon=False, ncol=2, fontsize=9.2, labelcolor=INK
    )
    fig.text(
        0.065,
        0.04,
        f"Centroid assignment   /   {int(active.sum())} of {len(x)} bins occupied. Empty bins stay blank.",
        fontsize=9,
        color=MUTED,
    )
    return save_figure(fig, root / f"{base}-profile-{axis}.png")


def html(path, meta):
    def fmt(x):
        return f"{x:.9g}"

    def ref(file, text):
        return f'<a href="{escape(file, quote=True)}">{escape(text)}</a>'

    opts = meta["selection"]
    solid = meta["geometry"]["weight"] == "volume"
    unit = "m³" if solid else "m²"
    measure = "体积" if solid else "平面面积"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        emit = f.write
        emit("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>单元区统计</title><style>
body{margin:0 auto;padding:16px;max-width:1130px;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;background:#f2f6f9;color:#18394b;overflow-wrap:anywhere}
header,article{margin:14px 0;padding:19px 25px;border-radius:12px;border:1px solid #d7e2e9;background:white}
header{border-top:4px solid #10756b}
a{color:#006961;text-underline-offset:3px}
h1,h2,h3,p{margin:6px 0}h1{font-size:24px}h2{font-size:21px}h3{font-size:18px}
section{border-top:1px solid #d7e2e9;margin-top:16px;padding:12px 0}
.grid{display:grid;gap:8px;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));margin:12px 0}
.grid div{background:#eef5f7;border-radius:6px;padding:9px 15px}.grid b{display:block;font-size:18px;color:#006459}
img{width:100%;display:block}summary{cursor:pointer;color:#006961}
small{color:#46687a}.warn{background:#fff3dc;border-left:3px solid #c57b2c;padding:8px 13px;color:#734514}
@media(max-width:650px){body{font-size:14px;padding:4px}header,article{padding:12px}}
</style><header>""")
        emit("<h1>" + ("单元区场量变化" if meta["reference"] else "单元区统计") + "</h1>")
        emit(
            f"<p>{escape(meta['phase_label'])}　{escape(meta['clock'])}　共 {len(meta['zones'])} 个有数据的单元区</p>"
        )
        if meta["reference"]:
            emit(
                f"<p>当前场减参考场（{escape(meta['reference']['clock'])}），按相同网格单元号对齐。差值只描述两次保存的变化。</p>"
            )
        if meta["source_restrictions"] or (meta["reference"] and meta["reference"]["source_restrictions"]):
            emit("<p>输入存在续算限制，详细信息见校验清单。这里仅统计已保存场。</p>")
        if "mass_transfer_raw" in opts["fields"]:
            emit(
                '<p class="warn">原始传质场按存储值统计，量纲、符号和相间方向需按模型复核。VOF/Lee 的专门核对见 case phase-audit。</p>'
            )
        if not solid:
            emit("<p>所有权重均为二维平面面积，未换算成轴对称旋转体积。</p>")
        links = [ref("cell-summary.csv", "各区汇总"), ref("cells.json", "输入与校验清单")]
        if opts["axes"]:
            links.append(ref("cell-profiles.csv", "各轴分布表"))
            emit(
                "<p>按全网格坐标范围等宽分箱，每个单元按形心归入一箱，保留空箱。分箱统计反映该段单元分布，精确截面另用 case slice。</p>"
            )
        if opts["bounds"]:
            links.append(ref("cell-bands.csv", "区间统计"))
            emit(f"<p>用户指定闭区间 [{fmt(opts['bounds'][0])}, {fmt(opts['bounds'][1])}]。</p>")
        emit("<p>" + "　".join(links) + "</p>")
        if meta["status"] == "review_required":
            emit('<p class="warn">存在需要复核的数据，详见对应物理量。</p>')
        emit(
            "<small>以下百分位、均值和标准差按"
            + measure
            + "加权。极值位置使用几何形心。此项离线统计不判定求解是否收敛。</small></header>"
        )
        for zone in meta["zones"]:
            emit(f"<article><h2>{escape(zone['name'])}　#{zone['id']}</h2>")
            emit(f"<p>{zone['count']:,} 个单元　{measure} {fmt(zone['measure'])} {unit}</p>")
            if zone["missing"]:
                emit("<p>本区未保存或不适用的量　" + escape("、".join(zone["missing"])) + "</p>")
            if "csv" in zone:
                emit(
                    ref(
                        zone["csv"],
                        ("超限单元" if opts["detail"] == "exceptions" else "单元明细")
                        + f"（{zone['detailed_rows']:,} 行）",
                    )
                )
            for field in zone["fields"]:
                q = field["statistics"]
                title = section.label(field["field"])[0] + ("变化量" if meta["reference"] else "")
                quantity_unit = "原始值" if field["unit"] == "raw" else field["unit"]
                emit(f"<section><h3>{escape(title)}　{escape(quantity_unit)}</h3>")
                for note in field["warnings"]:
                    emit('<p class="warn">' + escape(note) + "</p>")
                emit('<div class="grid">')
                for key, name in (
                    ("weighted_mean", measure + "加权平均"),
                    ("weighted_std", "加权标准差"),
                    ("min", "最小值"),
                    ("max", "最大值"),
                ):
                    emit(f"<div>{name}<b>{fmt(q[key])}</b></div>")
                emit("</div>")
                emit(f"<p>第 5、50、95 百分位　{fmt(q['p05'])}　·　{fmt(q['p50'])}　·　{fmt(q['p95'])}</p>")
                if meta["reference"]:
                    emit(
                        f"<p>平均绝对变化 {fmt(q['weighted_mean_abs'])}　均方根变化 {fmt(q['weighted_rms'])}　最大绝对变化 {fmt(q['max_abs'])}（#{q['max_abs_cell_id']}）</p>"
                    )
                    emit(f"<p>当前均值 {q['current_mean']:.15g}　参考均值 {q['reference_mean']:.15g}</p>")
                if "phase_measure" in q:
                    name = "相占据" + measure + ("变化" if meta["reference"] else "")
                    emit(f"<p>{name}　{fmt(q['phase_measure'])} {unit}</p>")
                if "band" in q:
                    for name, row in zip(
                        ("低于下限", "区间内", "高于上限"), q["band"].values(), strict=True
                    ):
                        emit(
                            f"<p>{name}　{row['cells']:,} 个单元　{fmt(row['measure'])} {unit}　占{measure} {row['fraction']:.4%}</p>"
                        )
                emit("<details><summary>查看极值位置</summary>")
                for key, name in (("min", "最小"), ("max", "最大")):
                    pos = ", ".join(fmt(v) for v in q[key + "_point_m"])
                    emit(f"<p>{name}值所在单元 #{q[key + '_cell_id']}　({pos}) m</p>")
                emit("</details>")
                for img in field["images"]:
                    emit(f'<a href="{img}"><img loading="lazy" src="{img}" alt="{escape(title)}"></a>')
                    emit(
                        "<p>下载　"
                        + "　".join(
                            ref(Path(img).stem + "." + ext, ext.upper())
                            for ext in ["png", *opts["figure_export"]["formats"]]
                        )
                        + "</p>"
                    )
                emit("</section>")
            emit("</article>")
        emit("</html>")
