"""Directional mass-flow rates across saved surface observations."""

from __future__ import annotations

import csv
import math
from array import array
from html import escape

import numpy as np

from . import probe, time_stats
from .face_directions import FaceDirections

_CSV = "flow-directions.csv"
_RATES = ("positive_rate", "negative_rate_abs", "net_signed_rate")
_FRACTIONS = ("positive_measure_fraction", "negative_measure_fraction", "zero_measure_fraction")
_DATA = (
    *_RATES,
    "gross_rate",
    *_FRACTIONS,
    "positive_count",
    "negative_count",
    "zero_count",
    "net_near_zero",
    "mass_tolerance",
)


def _point(sample):
    flow = sample.get("flow")
    if flow is None:
        raise ValueError(
            f"Missing complete native mass flow on {sample['zone']!r}. Check saved SV_FLUX, selected phase and initial field. "
            "For an archive with an incomplete initial field, try --saved-only."
        )
    measure = "area_m2" if "area_m2" in sample else "length_m"
    info = {
        "zone": sample["zone"],
        "zone_id": sample["id"],
        "side": sample["side"],
        "phase": sample["phase"],
        "faces": sample["count"],
        "measure_key": measure,
        "measure": sample[measure],
        "unit": flow["unit"],
        "direction": flow["direction"],
    }
    vals = (
        abs(flow["positive"]),
        abs(flow["negative"]),
        flow["net"],
        flow["gross"],
        *(flow[k] for k in _DATA[4:]),
    )
    return info, vals


def _plots(root, prefix, info, ticks, values, transient):
    from .trends import _pages

    boundary = info["direction"] == "inward_positive"
    a, b, c = (
        ("Inflow", "Outflow", "Signed net inflow")
        if boundary
        else ("Positive", "Negative magnitude", "Signed net")
    )
    measure = "Area" if info["measure_key"] == "area_m2" else "Length"
    axis = "Physical time [s]" if transient else "Solver iteration"
    title = f"Zone {info['zone_id']}  |  {info['phase']}"
    figures = []
    for suffix, caption, labels, keys, unit in (
        ("rates", "Directional mass flow", (a, b, c), _RATES, info["unit"]),
        ("shares", measure + " fractions", (a, b, "Zero"), _FRACTIONS, "Fraction [1]"),
    ):
        figures.extend(
            _pages(
                root,
                prefix + "-" + suffix,
                caption + "   /   " + title,
                "Native face mass rates. First two directions shown as magnitudes. Lines connect saved samples.",
                ticks,
                {k: values[v] for k, v in zip(labels, keys, strict=True)},
                xlabel=axis,
                ylabel=unit,
                contiguous=False,
            )
        )
    return figures


def _summary(stats, values, info):
    pos, neg, net = (np.asarray(values[key])[stats.interval] for key in _RATES)
    ticks = stats.x
    mixed = (pos > 0) & (neg > 0)
    balanced = np.asarray(values["net_near_zero"], dtype=bool)[stats.interval]
    summary = {
        "observations": len(ticks),
        "positive_samples": int(np.count_nonzero(pos)),
        "negative_samples": int(np.count_nonzero(neg)),
        "mixed_samples": int(np.count_nonzero(mixed)),
        "mixed_net_positive": int(np.count_nonzero(mixed & ~balanced & (net > 0))),
        "mixed_net_negative": int(np.count_nonzero(mixed & ~balanced & (net < 0))),
        "mixed_net_near_zero": int(np.count_nonzero(mixed & balanced)),
        "zero_gross_samples": int(np.count_nonzero((pos == 0) & (neg == 0))),
    }
    for key in (*_RATES, *_FRACTIONS):
        v = np.asarray(values[key])[stats.interval]
        lo, hi = int(v.argmin()), int(v.argmax())
        summary[key] = {
            "min": float(v[lo]),
            "min_x": ticks[lo].item(),
            "max": float(v[hi]),
            "max_x": ticks[hi].item(),
        }
    if stats.transient and len(ticks) > 1:
        estimates = {}
        for key in _RATES:
            measures = stats.row(values[key])
            integrated = measures["time_mean"] * measures["covered_s"]
            if not math.isfinite(integrated):
                raise ValueError("Directional mass estimate exceeds the finite numeric range")
            estimates[key.replace("rate", "mass")] = integrated
        summary["trapezoidal_estimate"] = {
            "unit": "kg" if info["measure_key"] == "area_m2" else "kg/m",
            "covered_s": float(ticks[-1] - ticks[0]),
            "largest_gap_s": float(stats.widths.max()),
            **estimates,
        }
    return summary


class Directions:
    """Consume the same native flux as the surface reducer, once per zone and save."""

    def __init__(self, track, plots):
        self.tracker = FaceDirections(plots) if track else None
        self.sink = self.tracker.accept if track else None
        self.zones = {}

    def observe(self, samples):
        seen = set()
        for sample in samples:
            zone = sample["zone"]
            if zone in seen:
                continue
            seen.add(zone)
            info, row = _point(sample)
            if zone not in self.zones:
                self.zones[zone] = (
                    info,
                    {k: array("q" if k.endswith("_count") or k == "net_near_zero" else "d") for k in _DATA},
                )
            original, values = self.zones[zone]
            if info != original:
                raise ValueError("Mass-flow direction, units or face geometry changed between saved frames")
            for key, value in zip(_DATA, row, strict=True):
                values[key].append(value)
        if self.tracker:
            self.tracker.finish_frame(seen)

    def export(self, root, meta, options):
        ticks = [frame[meta["axis"]] for frame in meta["frames"]]
        stats = time_stats.Statistics(meta["axis"], ticks, options or {"window_s": None})
        result = {"file": _CSV, "statistics": stats.metadata(), "zones": [], "images": []}
        with (root / _CSV).open("x", encoding="utf-8-sig", newline="") as stream:
            out = csv.writer(stream)
            clocks = ("frame", "iteration", "step", "time_s", "interval_s")
            out.writerow(
                [
                    *clocks,
                    "zone_id",
                    "zone",
                    "phase",
                    "direction",
                    "unit",
                    "measure_key",
                    "measure",
                    *_DATA,
                    "positive_gross_fraction",
                    "negative_gross_fraction",
                ]
            )
            for index, (info, values) in enumerate(self.zones.values(), 1):
                for i, frame in enumerate(meta["frames"]):
                    gross = values["gross_rate"][i]
                    out.writerow(
                        [
                            *(frame[k] for k in clocks),
                            info["zone_id"],
                            probe._label(info["zone"]),
                            info["phase"],
                            info["direction"],
                            info["unit"],
                            info["measure_key"],
                            info["measure"],
                            *(values[key][i] for key in _DATA),
                            *(values[k][i] / gross if gross else None for k in _RATES[:2]),
                        ]
                    )
                record = {**info, "summary": _summary(stats, values, info)}
                prefix = f"flow-{index:03d}"
                if "figure_export" in meta:
                    record["images"] = _plots(root, prefix, info, ticks, values, stats.transient)
                    result["images"].extend(record["images"])
                if self.tracker:
                    record["tracking"] = self.tracker.export(root, prefix, info)
                    result["images"].extend(record["tracking"].get("images", ()))
                result["zones"].append(record)
        return result


def _gallery(out, files, formats):
    for name in files:
        links = "　".join(
            f'<a href="{name[:-3]}{fmt}" download>{fmt.upper()}</a>' for fmt in ("png", *formats)
        )
        out(
            f'<p>{links}</p><a href="{name}"><img alt="流向分布" loading="lazy" style="width:100%" src="{name}"></a>'
        )


def html(out, meta):
    data = meta["directions"]
    formats = meta.get("figure_export", {}).get("formats", [])
    transient = meta["axis"] == "time_s"
    unit = " s" if transient else " 次迭代"
    axis = data["statistics"]
    out('<article style="grid-column:1/-1"><h2>双向质量流量</h2>')
    out(
        f'<p><a href="{_CSV}">流向逐帧表</a>　每个面区每帧一行。统计取 {axis["first_observation"]:.10g} – {axis["last_observation"]:.10g}{unit}。</p>'
    )
    out(
        "<p>同相原始面流量分正负累计。正、负向分别列绝对值，净值保留符号。仅按实际符号计数，微小数值也计入。流量占比的分母是双向流量绝对值之和，无流动时留空。</p>"
    )
    out(
        "<p>在预期流出的外边界，局部流入需要复核。内部面以文件正向为准。保存点次数不能直接作为持续时长。</p></article>"
    )
    for zone in data["zones"]:
        s = zone["summary"]
        boundary = zone["direction"] == "inward_positive"
        a, b = ("流入", "流出") if boundary else ("正向", "负向")
        measure = "面积" if zone["measure_key"] == "area_m2" else "边长"
        n = s["observations"]
        out('<article style="grid-column:1/-1">')
        out(f"<h2>{escape(zone['zone'])} · {escape(zone['phase'])} · 面区 {zone['zone_id']}</h2>")
        out(
            f"<p>有{a} {s['positive_samples']} / {n}　有{b} {s['negative_samples']} / {n}　双向共存 {s['mixed_samples']} / {n}　无流动 {s['zero_gross_samples']} / {n}</p>"
        )
        if s["mixed_net_near_zero"]:
            out(
                f"<p>双向共存且净流量接近零的保存点有 {s['mixed_net_near_zero']} 个，数值容差见表中 mass_tolerance。</p>"
            )
        if boundary and s["mixed_net_negative"]:
            out(
                f'<p class="scale">{s["mixed_net_negative"]} 个保存点净流出且存在局部流入。请结合端口功能、量级与局部区域判断。</p>'
            )
        for label, key in [(a, "positive"), (b, "negative")]:
            rate = s["positive_rate" if key == "positive" else "negative_rate_abs"]
            share = s[key + "_measure_fraction"]
            out(
                f"<p>{label}峰值 <b>{rate['max']:.8g}</b> {escape(zone['unit'])}（{rate['max_x']:.10g}{unit}）　最高{measure}占比 {share['max']:.4%}</p>"
            )
        if "trapezoidal_estimate" in s:
            e = s["trapezoidal_estimate"]
            out(
                f"<p>按相邻保存点梯形积分估计，{a} {e['positive_mass']:.8g}，{b} {e['negative_mass_abs']:.8g}，有符号净值 {e['net_signed_mass']:.8g} {e['unit']}。覆盖 {e['covered_s']:.8g} s，最长间隔 {e['largest_gap_s']:.8g} s。未保存的变化无法确认。</p>"
            )
        _gallery(out, zone.get("images", ()), formats)
        if trace := zone.get("tracking"):
            out(
                f'<p><a href="{trace["file"]}">逐面流向记录</a>　全部 {trace["frames"]} 个保存点，按原始面号跟踪。相邻保存点异号才计一次，零值中断。</p>'
            )
            out(
                f"<p>始终{a}的{measure}占比 {trace['always_positive']['measure_fraction']:.4%}　始终{b} {trace['always_negative']['measure_fraction']:.4%}　曾出现两个方向 {trace['both_signs']['measure_fraction']:.4%}　相邻异号的面 {trace['adjacent_opposite']['faces']:,} / {trace['faces']:,}</p>"
            )
            out(f"<p>图示正向为{a}，负向为{b}。频率按保存点个数计算。</p>" if trace.get("images") else "")
            _gallery(out, trace.get("images", ()), formats)
        out("</article>")
