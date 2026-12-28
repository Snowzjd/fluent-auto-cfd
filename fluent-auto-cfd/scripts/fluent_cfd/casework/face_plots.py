"""Location and distribution plots for verified native face measurements."""

from __future__ import annotations

import math
import textwrap

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import cloud, section
from .figure_export import save_figure

_MORE = {
    "mass_flow": ("单面质量流量", "Mass flow per face", "coolwarm"),
    "mass_flux": ("质量通量", "Mass flux", "coolwarm"),
    "heat_flow": ("单面热流量", "Heat flow per face", "coolwarm"),
    "heat_flux": ("热流密度", "Heat flux", "coolwarm"),
    "yplus": ("壁面 y⁺", "Wall y+", "viridis"),
}
INK = "#17384c"
MUTED = "#486478"


def label(key):
    return _MORE[key] if key in _MORE else section.label(key)


def projection(vertices, counts, ids):
    """Project only a single plane through its most stable coordinate pair.

    A folded wall or a collection of disconnected planes has no unique filled
    orthographic map. Show the measured centroids in three views in that case.
    """
    if vertices.shape[1] == 2:
        return "edges", vertices.reshape(-1, 2, 2)
    n = int(counts[0])
    ring = vertices[:n] - vertices[0]
    normal = np.cross(ring, np.roll(ring, -1, axis=0)).sum(axis=0)
    length = math.hypot(*normal)
    if not length or not math.isfinite(length):
        raise ValueError("Invalid face normal")
    normal /= length
    span = float(np.ptp(vertices, axis=0).max())
    tol = max(32 * math.ulp(float(np.max(np.abs(vertices)))), 1e-10 * span)
    depth = np.einsum("ij,j->i", vertices - vertices[0], normal)
    if np.max(np.abs(depth)) > tol:
        return "centers", None
    axes = [i for i in range(3) if i != int(np.abs(normal).argmax())]
    pts = vertices[:, axes]
    paths = pts.reshape(-1, n, 2) if np.all(counts == n) else np.split(pts, counts.cumsum()[:-1])
    return "polygons", {
        "entity": "face",
        "polygons": paths,
        "cell_indices": np.arange(len(ids)),
        "native_indices": ids,
        "plane_axes": axes,
    }


def distribution(values, measure):
    """Empirical quantiles of native faces weighted by length or area, no interpolation."""
    order = np.argsort(values, kind="stable")
    x = values[order]
    head = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
    levels = x[head]
    sorted_measure = np.asarray(measure[order], dtype=np.float64)
    total = math.fsum(sorted_measure)
    cdf = np.cumsum(np.add.reduceat(sorted_measure, head)) / total
    np.minimum(cdf, 1.0, out=cdf)
    cdf[-1] = 1.0
    # Cumulative addition can skip an exact boundary after thousands of
    # equal-area faces. Recheck only ambiguous prefixes by compensated sums.
    margin = (len(values) + 4) * math.ulp(1.0)
    ends = np.r_[head[1:], len(values)]
    q = {}
    for p in (5, 50, 95):
        fraction = p / 100
        lo, hi = np.searchsorted(cdf, [fraction - margin, fraction + margin])
        hi = min(hi, len(levels) - 1)
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = math.fsum(sorted_measure[: ends[mid]]) / total
            if prefix >= fraction - 2 * math.ulp(fraction):
                hi = mid
            else:
                lo = mid + 1
        q[f"p{p:02d}"] = float(levels[lo])
    return q, levels, cdf


def _base(title, note, width=11.9, height=5.6):
    fig = Figure(figsize=(width, height), dpi=132, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.065, 0.919, title, color=INK, fontsize=15, weight="bold", parse_math=False)
    fig.text(
        0.065,
        0.88,
        "\n".join(textwrap.wrap(note, 130)),
        va="top",
        color=MUTED,
        fontsize=9.4,
        parse_math=False,
    )
    return fig


def _axes(ax):
    ax.grid(color="#dde6ec", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(colors=MUTED, labelsize=9, pad=6, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def empirical(root, name, x, cdf, q, title, unit, note, dim):
    measure = "Area" if dim == 3 else "Length"
    fig = _base(f"{title}   /   {measure}-weighted distribution", note)
    ax = fig.add_axes([0.084, 0.15, 0.873, 0.529])
    _axes(ax)
    row = "      ·      ".join(f"{k.upper()}   {v:.12g}" for k, v in q.items())
    fig.text(0.065, 0.756, row, color=INK, fontsize=10.5, weight="bold")
    ax.set_xlabel(f"{title} [{unit}]", color=INK, labelpad=8)
    ax.set_ylabel(f"{measure} at or below value [%]", color=INK, labelpad=8)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    # Display one jump per actual measured level. Keep both sides of each
    # vertical jump in the vector copy. Narrow plateaus are not smoothed away.
    if x[0] == x[-1] or x[-1] - x[0] <= 32 * math.ulp(max(abs(x[0]), abs(x[-1]))):
        ax.plot([0, 0], [0, 100], lw=2, color="#00796c")
        ax.set_xticks([0], [f"{x[0]:.9g}"])
        ax.text(
            0.58,
            0.48,
            "Uniform" if x[0] == x[-1] else "Roundoff-scale variation",
            color=MUTED,
            transform=ax.transAxes,
        )
    else:
        delta = bool(x[-1] - x[0] < 1e-4 * max(abs(x[0]), abs(x[-1])))
        origin = x[0] if delta else 0.0
        if delta:
            ax.set_xlabel(f"Δ {title} [{unit}]   ·   Reference {origin:.14g}", color=INK, labelpad=8)
        xx = np.repeat(x - origin, 2)
        yy = np.empty_like(xx, dtype=float)
        yy[0::2] = np.r_[0, cdf[:-1]] * 100
        yy[1::2] = cdf * 100
        (curve,) = ax.plot(xx, yy, color="#00796c", linewidth=1.65)
        curve.get_path().should_simplify = False
        ax.scatter(
            np.asarray(list(q.values())) - origin,
            [5, 50, 95],
            s=30,
            color="#c95130",
            zorder=3,
            edgecolors="white",
            linewidths=0.6,
        )
        if x[0] < 0 < x[-1]:
            ax.axvline(0, ls="--", lw=0.9, color=INK)
    return save_figure(fig, root / (name + ".png"))


def _edges(root, name, title, units, edges, scale, note):
    flat = edges.reshape(-1, 2)
    run = np.ptp(flat, axis=0)
    span = np.maximum(run * 1.05, run.max() * 0.186)
    low = flat.min(axis=0) - (span - run) / 2
    size = cloud._size(span)
    fig, ax, *legend = cloud._header(title, note + " Native face segments.", units, size, low, span, [0, 1])
    collection = LineCollection(
        (edges - low) / span * size,
        linewidths=5.5,
        capstyle="butt",
        array=scale["colors"],
        cmap=scale["cmap"],
        clim=(0, 1),
    )
    if len(edges) > 5000:
        collection.set_rasterized(True)
    ax.add_collection(collection, autolim=False)
    extremes = f"Min  {scale['range'][0]:.7g}     Max  {scale['range'][1]:.7g}"
    cloud._legend(fig, collection, scale, extremes, *legend)
    return save_figure(fig, root / (name + ".png"))


def _centers(root, name, title, unit, centers, scale, note):
    fig = _base(
        f"{title} [{unit}]  /  Face centers",
        note + "    Views overlap. Each axis is scaled independently.",
        13.4,
        6.4,
    )
    for j, (a, b, c) in enumerate([(0, 1, 2), (0, 2, 1), (1, 2, 0)]):
        ax = fig.add_axes([0.067 + 0.318 * j, 0.326, 0.249, 0.39])
        _axes(ax)
        sign = -1 if c == 1 else 1
        order = np.argsort(sign * centers[:, c], kind="stable")
        dots = ax.scatter(
            centers[order, a],
            centers[order, b],
            s=max(2, min(36, 46000 / len(order))),
            c=scale["colors"][order],
            cmap=scale["cmap"],
            vmin=0,
            vmax=1,
            linewidths=0.28,
            edgecolors=(0.07, 0.15, 0.22, 0.42),
            rasterized=len(order) > 5000,
        )
        ax.set_xlabel("XYZ"[a] + " [m]", color=INK, labelpad=6)
        ax.set_ylabel("XYZ"[b] + " [m]", color=INK, labelpad=6)
        ax.set_title("View from " + ("+" if sign > 0 else "−") + "XYZ"[c], color=INK, fontsize=11, pad=14)
        for axis, values in ((ax.xaxis, centers[:, a]), (ax.yaxis, centers[:, b])):
            if np.ptp(values) == 0:
                axis.set_ticks([values[0]], labels=[f"{values[0]:.7g}"])

    def text(x, y, s, *, ink=MUTED, size=9, bold=False, align="left"):
        fig.text(
            x,
            y / 6.4,
            s,
            color=ink,
            fontsize=size,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    cloud._legend(
        fig,
        dots,
        scale,
        f"Min  {scale['range'][0]:.7g}     Max  {scale['range'][1]:.7g}",
        text,
        0.065,
        0.956,
        [],
    )
    return save_figure(fig, root / (name + ".png"))


def draw(root, name, display, centers, field, unit, values, note, limits):
    kind, geometry = display
    _, title, cmap = label(field)
    scale = cloud._scale(values, cmap, limits)
    if kind == "polygons":
        path = cloud._field(
            root,
            name,
            title,
            unit,
            cmap,
            geometry,
            values,
            note + " Native face projection.",
            limits=limits,
        )
    elif kind == "edges":
        path = _edges(root, name, title, unit, geometry, scale, note)
    else:
        path = _centers(root, name, title, unit, centers, scale, note)
    return path, scale
