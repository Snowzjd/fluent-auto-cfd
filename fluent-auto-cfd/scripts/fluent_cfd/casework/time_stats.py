"""Observation statistics on true solver clocks, independent of display downsampling."""

from __future__ import annotations

import csv
import math
from html import escape

import numpy as np

from . import probe

FIELDS = {
    "observations": "窗口点数",
    "valid": "有效点数",
    "first_x": "首观测",
    "last_x": "末观测",
    "sample_mean": "有效点算术平均",
    "minimum": "最小值",
    "min_x": "最小值位置",
    "maximum": "最大值",
    "max_x": "最大值位置",
    "intervals": "积分区间数",
    "covered_s": "有效时长 (s)",
    "max_interval_s": "最长积分区间 (s)",
    "coverage": "时间覆盖率 (0–1)",
    "time_mean": "时间加权平均",
    "fluctuation_rms": "时间脉动均方根",
}
DETAILS = "时间均值按相邻有效观测之间的梯形面积除以有效时长。脉动均方根按同一段线性变化相对时间均值计算。缺测两侧不跨接。"


def request(args):
    window = getattr(args, "stats_window_s", None)
    if window is not None and (
        len(window) != 2 or not all(math.isfinite(t) for t in window) or not 0 <= window[0] < window[1]
    ):
        raise ValueError("--stats-window-s requires nonnegative finite increasing seconds")
    if getattr(args, "statistics", False) or window is not None:
        return {"window_s": window}
    return None


class Statistics:
    """Window bounds select measured samples. No fabricated window endpoints."""

    def __init__(self, axis, ticks, options, *, allow_empty=False):
        self.transient = axis == "time_s"
        self.axis = axis
        coordinate = axis == "coordinate"
        self.ticks = np.asarray(ticks, dtype=np.float64 if coordinate or self.transient else np.int64)
        t = self.ticks
        if (
            t.ndim != 1
            or not len(t)
            or not np.isfinite(t).all()
            or (not coordinate and t[0] < 0)
            or not np.all(t[1:] > t[:-1])
        ):
            raise ValueError("Statistics need a strictly increasing observation axis")
        start, end = t[0].item(), t[-1].item()
        window = options["window_s"]
        if window is not None:
            if not self.transient:
                raise ValueError("--stats-window-s applies only to transient histories")
            start, end = window
        self.start, self.end = start, end
        # Capture decimal endpoint round-off but never pull a distinct, closely
        # spaced saved instant into a window by using a large relative epsilon.
        self.interval = slice(int(np.searchsorted(t, start)), int(np.searchsorted(t, end, side="right")))
        if window is not None:
            i, j = self.interval.start, self.interval.stop
            if (
                i
                and start - t[i - 1] <= 4 * math.ulp(start)
                and (i == len(t) or t[i] - start > 4 * math.ulp(start))
            ):
                i -= 1
            if (
                j < len(t)
                and t[j] - end <= 4 * math.ulp(end)
                and (not j or end - t[j - 1] > 4 * math.ulp(end))
            ):
                j += 1
            self.interval = slice(i, j)
        self.x = t[self.interval]
        if not len(self.x) and not allow_empty:
            raise ValueError("No saved observations within the requested statistics window")
        self.widths = np.diff(self.x) if self.transient else None

    def metadata(self):
        return {
            "axis": self.axis,
            "from": self.start,
            "to": self.end,
            "first_observation": self.x[0].item() if len(self.x) else None,
            "last_observation": self.x[-1].item() if len(self.x) else None,
            "observations": len(self.x),
            "weight": "linear_between_adjacent_valid_observations" if self.transient else "sample",
        }

    def row(self, values):
        series = np.asarray(values, dtype=float)
        if series.shape != self.ticks.shape or np.isinf(series).any():
            raise ValueError("Invalid observation vector for statistics")
        y = series[self.interval]
        ok = np.isfinite(y)
        n = int(ok.sum())
        row = dict.fromkeys(FIELDS)
        row.update(observations=len(y), valid=n)
        if len(y):
            row.update(first_x=self.x[0].item(), last_x=self.x[-1].item())
        span = self.end - self.start
        if self.transient:
            row.update(intervals=0, covered_s=0.0, coverage=0.0 if span > 0 else None)
        if not n:
            return row
        indices = np.flatnonzero(ok)
        z = y[indices]
        imin, imax = indices[z.argmin()], indices[z.argmax()]
        lo, hi = float(y[imin]), float(y[imax])
        # A large offset must not make a small but measurable ripple vanish.
        # Across zero, scale first so extreme signed values remain representable.
        offset = lo if lo >= 0 else hi if hi <= 0 else 0.0
        scale = max(abs(lo - offset), abs(hi - offset)) or 1.0
        normalized = (y - offset) / scale

        def restore(v):
            return float(min(hi, max(lo, offset + scale * float(v))))

        row.update(
            minimum=lo,
            maximum=hi,
            min_x=self.x[imin].item(),
            max_x=self.x[imax].item(),
            sample_mean=restore(math.fsum(normalized[indices]) / n),
        )
        if not self.transient or n < 2:
            return row
        keep = ok[1:] & ok[:-1]
        if not keep.any():
            return row
        widths = self.widths[keep]
        covered = math.fsum(widths)
        w = widths / covered
        a = normalized[:-1][keep]
        b = normalized[1:][keep]
        mid = (a + b) / 2
        mean = math.fsum(mid * w)
        # Exact second central moment of a linear segment. Averaging the
        # squared endpoints instead would overestimate a resolved linear ramp.
        variance = math.fsum(w * ((mid - mean) ** 2 + (a - b) ** 2 / 12))
        row.update(
            intervals=len(widths),
            covered_s=covered,
            max_interval_s=float(widths.max()),
            coverage=min(1.0, covered / span),
            time_mean=restore(mean),
            fluctuation_rms=float(scale * min(1.0, math.sqrt(variance))),
        )
        return row


def export(root, stats, labels, records):
    export_scoped(root, labels, ((prefix, stats, row) for prefix, row in records))


def export_scoped(root, labels, records):
    """Write independent clocks for grouped tables without forcing a common observation grid."""
    with (root / "statistics.csv").open("x", encoding="utf-8-sig", newline="") as file:
        out = csv.writer(file)
        out.writerow([*labels, "axis", "requested_from", "requested_to", *FIELDS])
        for prefix, stats, row in records:
            out.writerow(
                [
                    *(probe._label(x) if isinstance(x, str) else x for x in prefix),
                    stats.axis,
                    stats.start,
                    stats.end,
                    *(row[k] for k in FIELDS),
                ]
            )


def caption(meta):
    unit = " s" if meta["axis"] == "time_s" else " 次迭代"
    a, b = meta["first_observation"], meta["last_observation"]
    bounds = f"{a:.12g}–{b:.12g}{unit}" if meta["axis"] == "time_s" else f"{a}–{b}{unit}"
    note = DETAILS if meta["axis"] == "time_s" else "稳态只统计实际观测点。"
    return f'<p><a href="statistics.csv">统计表</a>　记录范围 {bounds}，共 {meta["observations"]} 点。{note}</p>'


def summary(row, unit):
    def fmt(n):
        return "—" if n is None else f"{n:.8g}"

    suffix = f" {escape(unit)}" if unit != "1" else ""
    text = f"有效点 {row['valid']} / {row['observations']}　算术平均 {fmt(row['sample_mean'])}{suffix}"
    if row["intervals"] is not None:
        cover = "—" if row["coverage"] is None else f"{row['coverage']:.1%}"
        text += f"<br>时间平均 {fmt(row['time_mean'])}{suffix}　脉动均方根 {fmt(row['fluctuation_rms'])}{suffix}　覆盖 {cover}"
    return f'<p class="scale">{text}</p>'
