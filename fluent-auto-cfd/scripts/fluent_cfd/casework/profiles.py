"""Exact axis-aligned line profiles on native planar sections, without nodal interpolation."""

from __future__ import annotations

import math

import numpy as np

from ..post.cell_geometry import _ROUNDOFF
from . import probe, section

COLUMNS = (
    "section",
    "line",
    "fixed_axis",
    "fixed_m",
    "along_axis",
    "from_m",
    "to_m",
    "length_m",
    "native_cell_id",
    "zone_id",
    "zone",
)
STATS = (
    "section",
    "line",
    "fixed_axis",
    "fixed_m",
    "along_axis",
    "field",
    "unit",
    "valid_length_m",
    "intervals",
    "length_weighted_mean",
    "min",
    "min_cell_id",
    "max",
    "max_cell_id",
)


def parse(specs):
    result = []
    for raw in specs or []:
        letter, _, value = raw.lower().partition("=")
        if letter not in ("x", "y", "z") or not value:
            raise ValueError("Use --profile-at x=auto or an absolute coordinate such as y=0.002")
        try:
            position = None if value == "auto" else float(value)
        except ValueError as exc:
            raise ValueError("Profile positions must be auto or metres") from exc
        if position is not None and not math.isfinite(position):
            raise ValueError("Profile positions must be finite")
        item = {"axis": letter, "position_m": position}
        if item in result:
            raise ValueError("Duplicate profile line")
        result.append(item)
    return result


def _crossings(polygons, axis, where, tol):
    """Half-open edge rule counts through-vertices once and ignores a zero-measure tangent."""
    count = np.fromiter(map(len, polygons), dtype=np.int64)
    ends = np.cumsum(count) - 1
    p = np.vstack(polygons)
    q = np.roll(p, -1, axis=0)
    q[ends] = p[np.r_[0, ends[:-1] + 1]]
    x, pair = p[:, axis], q[:, axis]
    near = np.abs(x - where) <= tol
    if np.any(near & (np.abs(pair - where) <= tol)):
        raise ValueError("Profile lies on a native cell edge")
    if np.any(near & (x != where)):
        raise ValueError("Profile nearly coincides with a mesh vertex")
    crosses = (x <= where) != (pair <= where)
    indices = np.flatnonzero(crosses)
    if not len(indices):
        return None
    owners = np.searchsorted(ends, indices, side="left")
    # Interpolate every shared edge in the same order so adjacent polygons
    # yield identical endpoints, irrespective of their native winding.
    left, right = p[indices], q[indices]
    flip = left[:, axis] > right[:, axis]
    lo, hi = np.where(flip[:, None], right, left), np.where(flip[:, None], left, right)
    t = (where - lo[:, axis]) / (hi[:, axis] - lo[:, axis])
    s = lo[:, 1 - axis] + t * (hi[:, 1 - axis] - lo[:, 1 - axis])
    if not np.isfinite(s).all() or len(owners) % 2 or not np.array_equal(owners[::2], owners[1::2]):
        raise ValueError("Inconsistent line intersections in a native section")
    order = np.lexsort((s, owners))
    start, end = s[order[::2]], s[order[1::2]]
    keep = end > start
    return start[keep], end[keep], owners[::2][keep]


def intervals(cut, spec):
    label = spec["axis"]
    axis = "xyz".index(label)
    axes = cut["plane_axes"]
    if axis not in axes:
        raise ValueError(f"A line at {label} needs a section containing the {label} axis")
    fixed = axes.index(axis)
    polys = cut["polygons"]
    coords = np.concatenate([p[:, fixed] for p in polys])
    where = spec["position_m"]
    if where is None:
        where = section._positions(coords, [], [], label)[0]
    if not coords.min() < where < coords.max():
        raise ValueError(f"Profile must be inside the selected section's {label} extent in metres")
    tol = max(_ROUNDOFF * float(np.ptp(coords)), 8 * math.ulp(where))
    pieces = []
    for lo in range(0, len(polys), 16384):
        try:
            result = _crossings(polys[lo : lo + 16384], fixed, where, tol)
        except ValueError as exc:
            suggestions = section._safe_positions(coords, where - tol, where + tol)
            hint = " or ".join(f"--profile-at {label}={x:.16g}" for x in suggestions)
            raise ValueError(f"{exc} at {label}={where:.16g} m. Try {hint or 'another line'}") from exc
        if result is not None and len(result[0]):
            pieces.append((result[0], result[1], result[2] + lo))
    if not pieces:
        raise ValueError("Profile does not intersect the selected cell zones")
    left, right, owner = (np.concatenate(items) for items in zip(*pieces, strict=True))
    order = np.lexsort((right, left))
    left, right, owner = left[order], right[order], owner[order]
    atol = max(_ROUNDOFF * float(right[-1] - left[0]), 8 * math.ulp(max(abs(left[0]), abs(right[-1]))))
    if np.any(right[:-1] - left[1:] > atol):
        raise ValueError("Overlapping cell intervals on the requested profile")
    return {
        "fixed_axis": label,
        "fixed_m": where,
        "along_axis": "xyz"[axes[1 - fixed]],
        "from_m": left,
        "to_m": right,
        "length_m": right - left,
        "owner": owner,
        "cell": cut["cell_indices"][owner] + 1,
        "zone": cut["zone_ids"][owner],
    }


def _metrics(profile, key, column):
    valid = np.isfinite(column)
    if not valid.any():
        return None
    y = column[valid]
    cells = profile["cell"][valid]
    lengths = profile["length_m"][valid]
    length = math.fsum(lengths)
    norm = float(np.max(np.abs(y))) or 1.0
    mean = norm * math.fsum((y / norm) * (lengths / length))
    if not math.isfinite(mean):
        raise ValueError("Nonfinite weighted mean on profile")
    lo, hi = int(y.argmin()), int(y.argmax())
    return {
        "field": key,
        "unit": section.unit(key),
        "valid_length_m": length,
        "intervals": len(y),
        "length_weighted_mean": float(mean),
        "min": float(y[lo]),
        "min_cell_id": int(cells[lo]),
        "max": float(y[hi]),
        "max_cell_id": int(cells[hi]),
    }


def _length_unit(value):
    """Scale only the displayed horizontal axis. Always export raw coordinates in metres."""
    if value >= 0.1:
        return 1.0, "m"
    if value >= 1e-4:
        return 1e3, "mm"
    if value >= 1e-7:
        return 1e6, "µm"
    return 1.0, "m"


def _draw(root, name, cut, profile, column, summary, phase):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    from .figure_export import save_figure

    key = summary["field"]
    valid = np.isfinite(column)
    left, right = profile["from_m"], profile["to_m"]
    # Only connect native neighbors of the same zone. Coincident boundary
    # edges or missing cells must not fill a break in the sampled line.
    join = valid[:-1] & valid[1:] & (right[:-1] == left[1:]) & (profile["zone"][:-1] == profile["zone"][1:])
    ids = profile["cell"] - 1
    adj = cut["neighbors"]
    keep = np.isin(adj[:, 0], ids) & np.isin(adj[:, 1], ids)
    linked = {tuple(sorted(pair)) for pair in adj[keep].tolist()}
    for k in np.flatnonzero(join):
        join[k] = ids[k] == ids[k + 1] or tuple(sorted((ids[k], ids[k + 1]))) in linked
    fig = Figure(figsize=(11.8, 5.3), dpi=132, facecolor="white")
    FigureCanvasAgg(fig)
    ink = "#14354d"
    soft = "#455f74"
    pos = f"{profile['fixed_axis']} = {profile['fixed_m']:.9g} m"
    if "axis" in cut:
        pos = f"{'xyz'[cut['axis']]} = {cut['position_m']:.9g} m, " + pos
    title = section.label(key)[1] + " along " + profile["along_axis"].upper()
    fig.text(0.09, 0.927, title, fontsize=16, color=ink, fontweight="bold")
    fig.text(
        0.09,
        0.875,
        f"{phase}   |   {pos}",
        fontsize=9.5,
        color=soft,
    )
    fig.text(
        0.09,
        0.81,
        f"Length-weighted mean  {summary['length_weighted_mean']:.8g}    ·    Min  {summary['min']:.8g}    ·    Max  {summary['max']:.8g}",
        fontsize=10,
        color=ink,
    )
    fig.text(
        0.955, 0.038, "Native cell intervals. Gaps are unmeasured.", ha="right", color=soft, fontsize=8.5
    )
    ax = fig.add_axes([0.09, 0.145, 0.865, 0.585])
    scale, xunit = _length_unit(max(abs(float(left[0])), abs(float(right[-1]))))
    left, right = left * scale, right * scale
    start = np.column_stack([left, column])
    end = np.column_stack([right, column])
    if join.any():
        ax.add_collection(
            LineCollection(
                np.stack([end[:-1][join], start[1:][join]], axis=1), colors="#65a9a5", linewidths=1.0
            )
        )
    ax.add_collection(
        LineCollection(np.stack([start[valid], end[valid]], axis=1), colors="#00756d", linewidths=1.65)
    )
    if valid.sum() < 22:
        ax.scatter((left[valid] + right[valid]) * 0.5, column[valid], s=16, color="#00756d")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e4eb", linewidth=0.65)
    ax.grid(axis="x", color="#edf3f6", linewidth=0.65)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=soft, labelsize=9, length=0, pad=5)
    ax.set_ylabel(f"{section.label(key)[1]} [{section.unit(key)}]", color=ink, labelpad=10)
    ax.set_xlabel(profile["along_axis"].upper() + f" [{xunit}]", color=ink, labelpad=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.ticklabel_format(style="sci", scilimits=(-3, 5), useOffset=True)
    ax.autoscale_view()
    ax.set_xlim(float(left[0]), float(right[-1]))
    if summary["min"] == summary["max"]:
        ax.set_yticks([summary["min"]], [f"{summary['min']:.8g}"])
        ax.text(
            0.5,
            0.62,
            "Constant across measured intervals",
            transform=ax.transAxes,
            ha="center",
            color=soft,
            fontsize=10,
        )
    return save_figure(fig, root / (name + ".png"))


def export(root, ordinal, cut, zones, values, phase, options, writers):
    summary, detail = writers
    names = {z.id: probe._label(z.name) for z in zones}
    records = []
    warnings = []
    for line, spec in enumerate(options["profiles"], 1):
        profile = intervals(cut, spec)
        loc = {k: profile[k] for k in ("fixed_axis", "fixed_m", "along_axis")}
        if any(all(rec[k] == v for k, v in loc.items()) for rec in records):
            raise ValueError("Two profiles resolve to the same line")
        prefix = [ordinal, line, *loc.values()]
        columns = {key: v[profile["owner"]] for key, v in values.items()}
        stats = []
        for key, column in columns.items():
            row = _metrics(profile, key, column)
            if row is None:
                warnings.append(f"第 {line} 条线缺少有效的{section.label(key)[0]}数据。")
                continue
            summary.writerow([*prefix, *row.values()])
            if options["plots"]:
                stem = f"profile-{ordinal:03d}-{line:02d}-{key}"
                row["file"] = _draw(root, stem, cut, profile, column, row, phase)
            stats.append(row)
        if not stats:
            raise ValueError("No valid quantities along the selected line")
        for i, cell in enumerate(profile["cell"]):
            zone = profile["zone"][i]
            detail.writerow(
                [
                    *prefix,
                    profile["from_m"][i],
                    profile["to_m"][i],
                    profile["length_m"][i],
                    int(cell),
                    int(zone),
                    names[zone],
                    *(v[i] if np.isfinite(v[i]) else "" for v in columns.values()),
                ]
            )
        records.append({"line": line, **loc, "segments": len(profile["owner"]), "summary": stats})
    return records, warnings


def html(emit, records, publication):
    for rec in records:
        a = rec["fixed_axis"].upper()
        b = rec["along_axis"].upper()
        emit(f"<h3>沿 {b} 方向的剖面　{a} = {rec['fixed_m']:.10g} m</h3>")
        emit(
            '<div class="wide"><table><tr><th>物理量</th><th>单位</th><th>有效长度 (m)</th><th>长度加权平均</th><th>最小</th><th>最大</th></tr>'
        )
        for row in rec["summary"]:
            emit(f"<tr><td>{section.label(row['field'])[0]}</td><td>{row['unit']}</td>")
            for k in ("valid_length_m", "length_weighted_mean", "min", "max"):
                emit(f"<td>{row[k]:.8g}</td>")
            emit("</tr>")
        emit("</table></div>")
        if publication:
            emit('<div class="grid">')
            for row in rec["summary"]:
                name = row["file"]
                title = section.label(row["field"])[0]
                links = "　".join(
                    f'<a href="{name[:-3]}{ext}">{ext.upper()}</a>'
                    for ext in ["png", *publication["formats"]]
                )
                emit(
                    f'<figure><figcaption>{title}　{links}</figcaption><a href="{name}"><img src="{name}" alt="{title}沿线剖面" loading="lazy"></a></figure>'
                )
            emit("</div>")
