"""Native cell colors and conservative projected streamlines for CFF sections."""

from __future__ import annotations

import math
import textwrap

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MaxNLocator

from .figure_export import save_figure as _save

_INK = "#152f44"
_MUTED = "#466276"
_BLANK = "#e0e7ed"
_EPS = 128 * np.finfo(float).eps


def _geometry(polygons):
    n = np.fromiter(map(len, polygons), np.intp)
    if not len(n) or n.min() < 3:
        raise ValueError("Degenerate section polygon")
    if isinstance(polygons, np.ndarray) and polygons.ndim == 3 and polygons.shape[-1] == 2:
        pts = np.asarray(polygons, dtype=float).reshape(-1, 2)
    else:
        pts = np.concatenate(polygons, dtype=float)
    if pts.shape != (n.sum(), 2) or not np.isfinite(pts).all():
        raise ValueError("Section coordinates must be finite planar pairs")
    low, high = pts.min(axis=0), pts.max(axis=0)
    with np.errstate(over="ignore"):
        span = high - low
    if np.any(span <= 0) or not np.isfinite(span).all():
        raise ValueError("Degenerate section")
    return pts, np.r_[0, n.cumsum()], low, span


def _edges(vertices, offsets):
    """Flatten rings into directed edges, keeping disjoint pieces separate."""
    next_vertex = np.arange(1, len(vertices) + 1, dtype=np.intp)
    next_vertex[offsets[1:] - 1] = offsets[:-1]
    owners = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    return vertices, vertices[next_vertex], owners


def _sample(edges, x, y):
    """Even-odd scanlines handle concave cells. Half-open intervals own shared edges once."""
    a, b, owners = edges
    result = np.full((len(y), len(x)), -1, dtype=np.intp)
    # Use the same endpoint order on both copies of a shared edge. Opposite
    # interpolation orders can disagree by one ulp at a grid sample.
    lower = a[:, 1] < b[:, 1]
    for row, position in zip(result, y, strict=True):
        crossed = np.flatnonzero((a[:, 1] > position) != (b[:, 1] > position))
        if not len(crossed):
            continue
        lo = np.where(lower[crossed, None], a[crossed], b[crossed])
        hi = np.where(lower[crossed, None], b[crossed], a[crossed])
        at = (position - lo[:, 1]) / (hi[:, 1] - lo[:, 1])
        col = lo[:, 0] + at * (hi[:, 0] - lo[:, 0])
        order = np.lexsort((col, owners[crossed]))
        in_cell = owners[crossed[order]]
        if len(order) % 2 or not np.array_equal(in_cell[::2], in_cell[1::2]):
            raise ValueError("Unpaired cell boundary on streamline grid")
        bounds = np.searchsorted(x, col[order])
        counts = bounds[1::2] - bounds[::2]
        total = counts.sum()
        if total > len(x):
            raise ValueError("Overlapping cells on streamline grid")
        picks = np.repeat(bounds[::2] + counts - counts.cumsum(), counts) + np.arange(total)
        if len(np.unique(picks)) != total:
            raise ValueError("Overlapping cells on streamline grid")
        row[picks] = np.repeat(in_cell[::2], counts)
    return result


def _raster(polygons, indices, a, b, vector):
    """Sample the containing polygon, without smoothing into solids or holes."""
    pts, offsets, _, _ = _geometry(polygons)
    span = np.asarray(b, dtype=float) - a
    indices = np.asarray(indices)
    vector = np.ma.asarray(vector, dtype=float).filled(np.nan)
    if span.shape != (2,) or not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("Invalid raster extent")
    if (
        indices.shape != (len(polygons),)
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or vector.ndim != 2
        or vector.shape[1] != 2
        or len(vector) <= indices.max()
    ):
        raise ValueError("Invalid raster velocities")
    shape = np.maximum(72, np.round(520 * (span / span.max())).astype(int))
    x, y = [np.linspace(lo, hi, int(n) + 2)[1:-1] for lo, hi, n in zip(a, b, shape, strict=True)]
    cells = _sample(_edges(pts, offsets), x, y)
    uv = np.full((*cells.shape, 2), np.nan)
    active = cells >= 0
    uv[active] = vector[indices[cells[active]]]
    uv[~np.isfinite(uv).all(axis=2)] = np.nan
    return x, y, np.ma.masked_invalid(uv)


def _pair_codes(left, right):
    """Order-independent native pair code, without relying on a mesh-specific stride."""
    if np.any(left < 0) or np.any(right < 0) or np.any(left > 0xFFFFFFFF) or np.any(right > 0xFFFFFFFF):
        raise ValueError("Invalid native cell pair")
    return (np.minimum(left, right).astype(np.uint64) << 32) | np.maximum(left, right).astype(np.uint64)


def _winding(edges, offsets):
    a, b, owners = edges
    base = a[offsets[owners], 1]
    twice = np.add.reduceat((a[:, 0] - b[:, 0]) * ((a[:, 1] - base) + (b[:, 1] - base)), offsets[:-1])
    if np.any(twice == 0):
        raise ValueError("Degenerate section polygon")
    return np.sign(twice)


def _links(edges, native, neighbors, orientation):
    """Connect only exact, unambiguous shared edges with a matching native face.

    Matching coordinates alone would allow a streamline to cross a zero-
    thickness wall. The CFF caller supplies the original face adjacency.
    """
    a, _, owner = edges
    links = np.full(len(owner), -1, np.intp)
    if neighbors is None:
        # Coordinate coincidences alone do not prove a two-sided face.
        return links
    order = np.lexsort((a[:, 1], a[:, 0]))
    ordered = a[order]
    ids = np.empty(len(order), np.intp)
    ids[order] = np.r_[0, np.any(ordered[1:] != ordered[:-1], axis=1).cumsum()]
    next_ids = np.roll(ids, -1)
    ends = np.r_[np.flatnonzero(owner[1:] != owner[:-1]), len(a) - 1]
    next_ids[ends] = ids[np.r_[0, ends[:-1] + 1]]
    keys = _pair_codes(ids, next_ids)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    same = sorted_keys[:-1] == sorted_keys[1:]
    pairs = np.flatnonzero(same & ~np.r_[False, same[:-1]] & ~np.r_[same[1:], False])
    e, f = order[pairs], order[pairs + 1]
    left, right = native[owner[e]], native[owner[f]]
    valid = (left != right) & (ids[e] != next_ids[e])
    # Neighboring interiors must lie on opposite sides, independent of each
    # ring's stored winding. Three-way and repeated edges stay closed.
    valid &= (ids[e] == ids[f]) == (orientation[owner[e]] != orientation[owner[f]])
    neighbors = np.asarray(neighbors)
    if neighbors.ndim != 2 or neighbors.shape[1] != 2 or neighbors.dtype.kind not in "iu":
        raise ValueError("Expected an integer table of native face neighbors")
    if np.any(neighbors < 0):
        raise ValueError("Invalid native cell pair")
    if native.max() > 0xFFFFFFFF or neighbors.max(initial=0) > 0xFFFFFFFF:
        # Compact sparse 64-bit native identifiers before pairing.
        ids = np.concatenate(
            [arr.astype(np.uint64, copy=False) for arr in (left, right, neighbors.ravel())]
        )
        _, mapped = np.unique(ids, return_inverse=True)
        left, right, flat = np.split(mapped, [len(left), 2 * len(left)])
        neighbors = flat.reshape(-1, 2)
    valid &= np.isin(_pair_codes(left, right), _pair_codes(*neighbors.T))
    links[e[valid]] = owner[f[valid]]
    links[f[valid]] = owner[e[valid]]
    return links


def _follow(origin, seed, sign, directions, edges, offsets, links, blocked, dims, visited):
    """Trace a ray to the first boundary of each native cell in display coordinates."""
    px, py = origin
    cell = seed
    nx, ny, width, height = dims
    points = []
    while True:
        visited.add(cell)
        vx, vy = directions[cell]
        dx, dy = sign * vx, sign * vy
        best, edge, hit_vertex = math.inf, -1, False
        for i in range(offsets[cell], offsets[cell + 1]):
            ax, ay, ex, ey, _ = edges[i]
            det = dx * ey - dy * ex
            if abs(det) <= _EPS * (abs(ex) + abs(ey)):
                continue
            rx, ry = ax - px, ay - py
            along = (rx * ey - ry * ex) / det
            if along <= _EPS or along >= best:
                continue
            part = (rx * dy - ry * dx) / det
            if -_EPS <= part <= 1 + _EPS:
                best, edge, hit_vertex = along, i, part <= _EPS or part >= 1 - _EPS
        if edge < 0 or best > max(width, height) * (1 + _EPS):
            break
        _, _, ex, ey, orientation = edges[edge]
        # An entrance as the first hit can occur when a seed lies exactly
        # on a concave edge. Do not jump the recess to the opposite side.
        if (dx * ey - dy * ex) * orientation <= 0:
            break
        # Occupancy only controls line spacing. It never supplies a velocity
        # or lets a step skip an edge, even on a sub-pixel wall.
        count = max(1, math.ceil(2 * best * max(abs(dx) * nx / width, abs(dy) * ny / height)))
        stop = False
        for step in range(1, count + 1):
            t = best * step / count
            ix = min(nx - 1, max(0, int((px + t * dx) * nx / width)))
            iy = min(ny - 1, max(0, int((py + t * dy) * ny / height)))
            if blocked[iy, ix]:
                best = best * (step - 1) / count
                stop = True
                break
        px, py = px + best * dx, py + best * dy
        if best > _EPS:
            points.append((px, py))
        cell = links[edge]
        if stop or hit_vertex or cell < 0 or cell in visited:
            break
        # Opposing fluxes are ambiguous, as are velocities parallel to the
        # face. Never invent a direction, hop a gap, or backtrack in a loop.
        ux, uy = directions[cell]
        if (dx * ey - dy * ex) * sign * (ux * ey - uy * ex) <= 0:
            break
    return points


def _outline(edges, orientation, links, active):
    """Clip against an oriented perimeter instead of copying every cell into SVG and PDF."""
    a, b, owners = edges
    outer = np.flatnonzero(active[owners] & ((links < 0) | ~active[links]))
    # Disconnected fragments have little reduction potential; keep the native
    # compound clip in that case, or if a contour cannot be closed.
    if not len(outer) or len(outer) * 2 >= len(a):
        return None
    # Each incident cell contributes a CCW edge, so holes wind clockwise.
    outgoing = {}
    for edge in outer:
        start, end = tuple(a[edge]), tuple(b[edge])
        if orientation[owners[edge]] < 0:
            start, end = end, start
        outgoing.setdefault(start, []).append(end)
    vertices, codes = [], []
    for first in list(outgoing):
        while first in outgoing:
            point = first
            vertices.append(first)
            codes.append(PlotPath.MOVETO)
            while True:
                if point not in outgoing:
                    return None
                next_point = outgoing[point].pop()
                if not outgoing[point]:
                    del outgoing[point]
                point = next_point
                vertices.append(point)
                if point == first:
                    codes.append(PlotPath.CLOSEPOLY)
                    break
                codes.append(PlotPath.LINETO)
    return PlotPath(vertices, codes)


def _seeds(edges, offsets, valid, size, x, y):
    """Add active-cell seeds in narrow passages that a regular grid misses."""
    cells = _sample(edges, x, y)
    cells[(cells < 0) | ~valid[cells]] = -1
    origins = np.stack(np.meshgrid(x, y), axis=-1)
    if (cells >= 0).all():
        return cells, origins
    pts = edges[0]
    centre = np.add.reduceat(pts, offsets[:-1], axis=0) / np.diff(offsets)[:, None]
    ny, nx = cells.shape
    bins = np.clip((centre / size * [nx, ny]).astype(int), 0, [nx - 1, ny - 1])
    free = valid & (cells[bins[:, 1], bins[:, 0]] < 0)
    available = np.flatnonzero(free)
    _, indexes = np.unique(bins[free, 1] * nx + bins[free, 0], return_index=True)
    for i in available[indexes]:
        origin = _marker_location(pts[offsets[i] : offsets[i + 1]])
        if origin is not None:
            col, row = bins[i]
            cells[row, col] = i
            origins[row, col] = origin
    return cells, origins


def _traces(pts, offsets, size, velocity, native, neighbors):
    """Seed on a masked grid. Trace both ways using piecewise constant native velocities."""
    scale = np.abs(velocity).max(axis=1)
    valid = np.isfinite(scale) & (scale > 0)
    if not valid.any():
        raise ValueError("No in-plane flow is resolved on the plot grid")
    directions = np.zeros_like(velocity, dtype=float)
    directions[valid] = velocity[valid] / scale[valid, None]
    width, height = size
    density = max(3.45, min(5.5, 17 / min(size)))
    nx, ny = (max(10, round(density * side)) for side in size)
    # Noninteger offsets make exact hits on regular mesh vertices uncommon.
    x = (np.arange(nx) + 0.4761) * width / nx
    y = (np.arange(ny) + 0.5327) * height / ny
    edges = _edges(pts, offsets)
    cells, origins = _seeds(edges, offsets, valid, size, x, y)
    if (cells < 0).all():
        raise ValueError("No in-plane flow is resolved on the plot grid")
    orientation = _winding(edges, offsets)
    links = _links(edges, native, neighbors, orientation)
    clip = _outline(edges, orientation, links, valid)
    a, b, owner = edges
    geometry = np.column_stack((a, b - a, orientation[owner]))
    del edges, a, b, owner
    # Do not box millions of native vertices as Python floats on large cuts.
    if len(geometry) < 100_000:
        directions, geometry, offsets, links = map(
            lambda a: a.tolist(), (directions, geometry, offsets, links)
        )
    taken = np.zeros(cells.shape, dtype=bool)
    blocked = np.zeros((ny * 3, nx * 3), dtype=bool)
    dims = nx * 3, ny * 3, float(width), float(height)
    lines = []
    # Prefer seeds near a transverse centreline. A row-major sweep would
    # preferentially seed at one inlet and break up otherwise through-going
    # trajectories in expanding or contracting passages.
    rows, cols = np.nonzero(cells >= 0)
    vel = np.abs(velocity[cells[rows, cols]])
    dist = np.abs(origins[rows, cols] / size - 0.5)
    dist = np.where(vel[:, 0] >= vel[:, 1], dist[:, 0], dist[:, 1])
    for k in np.argsort(dist, kind="stable"):
        j, i = rows[k], cols[k]
        if taken[j, i]:
            continue
        origin = tuple(origins[j, i].tolist())
        seed = int(cells[j, i])
        visited = set()
        params = directions, geometry, offsets, links, blocked, dims, visited
        forward = _follow(origin, seed, 1, *params)
        backward = _follow(origin, seed, -1, *params)
        curve = np.array(backward[::-1] + [origin] + forward)
        length = np.r_[0, np.hypot(*np.diff(curve, axis=0).T).cumsum()]
        if length[-1] < 0.23:
            continue
        # Reject redundant seeds along this curve, including long segments
        # that cross many display bins inside a single large native cell.
        samples = np.linspace(0, length[-1], 1 + math.ceil(36 * length[-1]))
        ix = np.interp(samples, length, curve[:, 0]) * nx / width
        iy = np.interp(samples, length, curve[:, 1]) * ny / height
        taken[iy.astype(int).clip(0, ny - 1), ix.astype(int).clip(0, nx - 1)] = True
        blocked[(3 * iy).astype(int).clip(0, 3 * ny - 1), (3 * ix).astype(int).clip(0, 3 * nx - 1)] = True
        lines.append((curve, length))
    if not lines:
        raise ValueError("No streamlines resolved on this section")
    return lines, clip


def _overlay(ax, collection, valid, traces, clip):
    """A two-tone stroke stays visible over both dark and bright colormaps."""
    # Clip arrowheads and the stroke width, not just the polyline centre, to
    # active polygons. This also respects curved, concave and perforated cuts.
    if clip is None:
        clip = PlotPath.make_compound_path(
            *(ring for ring, ok in zip(collection.get_paths(), valid, strict=True) if ok)
        )
    arrows = []
    for index, (points, distance) in enumerate(traces):
        n = max(1, round(distance[-1] / 4.4))
        fraction = 0.5 + 0.085 * (index % 3 - 1)
        for at in (np.arange(n) + fraction) * distance[-1] / n:
            k = np.searchsorted(distance, at) - 1
            unit = (points[k + 1] - points[k]) / (distance[k + 1] - distance[k])
            centre = points[k] + (at - distance[k]) * unit
            side = np.array((-unit[1], unit[0])) * 0.035
            back = centre - 0.04 * unit
            arrows.append([back + side, centre + 0.05 * unit, back - side])
    paths = [line for line, _ in traces]
    for artist in (
        LineCollection(paths, colors="#152435", linewidths=1.75, alpha=0.74),
        LineCollection(paths, colors="white", linewidths=0.76),
        PolyCollection(arrows, facecolors="white", edgecolors="#203044", linewidths=0.52),
    ):
        for path in artist.get_paths():
            path.should_simplify = False
        artist.set_clip_path(clip, ax.transData)
        ax.add_collection(artist, autolim=False)


def _scale(field, cmap, limits):
    """Normalize colors explicitly. Never expand a flat field to a fabricated range."""
    good = np.isfinite(field)
    if not good.any():
        raise ValueError("No active cells intersect this slice")
    data = field[good]
    low, high = float(data.min()), float(data.max())
    flat = False
    if limits is not None:
        lo, hi = map(float, limits)
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
            raise ValueError("Color limits must be finite increasing values")
        kind = "Fixed scale"
    elif high - low <= _EPS * max(abs(low), abs(high)):
        lo, hi = low, high
        kind = "Uniform" if lo == hi else "Roundoff-scale variation"
        flat = True
    elif cmap == "coolwarm" and low < 0 < high:
        hi = max(-low, high)
        lo, kind = -hi, "Zero-centered scale"
    else:
        lo, hi, kind = low, high, "Native scale"
    palette = colormaps[cmap]
    if cmap == "coolwarm":
        palette = colormaps["viridis"]
        if lo < 0 < hi:
            # Keep white anchored at zero even for an asymmetric fixed scale.
            # A true zero should also be visibly distinct from a missing cell.
            bound = max(abs(lo), abs(hi))
            positions = 0.5 + 0.5 * np.linspace(lo / bound, hi / bound, 256)
            palette = ListedColormap(colormaps["RdBu_r"](positions))
    colors = np.full(len(field), np.nan)
    if flat:
        colors[good] = 0.5
    else:
        clipped = np.clip(data, lo, hi)
        if math.isfinite(hi - lo):
            colors[good] = (clipped - lo) / (hi - lo)
        else:
            # Opposite, large, finite endpoints may overflow on subtraction.
            colors[good] = (0.5 * clipped - 0.5 * lo) / (0.5 * hi - 0.5 * lo)
    below, above = np.count_nonzero(data < lo), np.count_nonzero(data > hi)
    return {
        "colors": colors,
        "cmap": palette.with_extremes(bad=_BLANK),
        "flat": flat,
        "kind": kind,
        "limits": (lo, hi),
        "range": (low, high),
        "masked": int((~good).sum()),
        "below": below,
        "above": above,
    }


def _coordinates(label, origin, span, extent):
    """Use readable axis units without rounding away a large coordinate offset."""
    power = 3 * math.floor(math.log10(span) / 3)
    power = max(-306, min(power, 306))
    unit = {-9: "nm", -6: "µm", -3: "mm", 0: "m", 3: "km"}.get(power, f"1e{power} m")
    step = 10.0**power
    if abs(origin) > 1000 * span:
        title = f"Δ{label} [{unit}]"
        start = 0.0
    else:
        title = f"{label} [{unit}]"
        start = origin / step
    run = span / step
    locator = MaxNLocator(nbins=max(5, int(extent / 1.06)), steps=[1, 2, 2.5, 5, 10])
    ticks = locator.tick_values(start, start + run)
    cells = (ticks - start) / run
    mask = (cells > -1e-10) & (cells < 1 + 1e-10)
    labels = ["0" if abs(value) < 1e-12 * run else f"{value:.8g}" for value in ticks[mask]]
    return title, np.clip(cells[mask], 0, 1) * extent, labels


def _size(span):
    ratio = float(span[0]) / float(span[1])
    if ratio <= 0 or not math.isfinite(ratio) or not math.isfinite(1.0 / ratio):
        raise ValueError("Unrepresentable section aspect ratio")
    display = max(0.74, min(3.8, ratio))
    width = min(9.8, max(6.5, display * 7.6))
    return np.array([width, width / display])


def _number(v):
    return f"{v:.6g}" if v != 0 else "0"


def _header(title, note, units, size, low, span, axes):
    width, height = size
    x, y = ("XYZ"[i] for i in axes)
    ratio = float(span[0]) / float(span[1])
    aspect = ratio * (height / width)
    notes = []
    if not math.isclose(aspect, 1.0):
        axis, factor = (y, aspect) if aspect > 1 else (x, 1 / aspect)
        notes.append(f"{axis} magnified {factor:.4g}× for display")
    lines = textwrap.wrap(note, width=int(width * 13.8)) or [""]
    origins = [
        f"{name}₀ = {v:.16g} m"
        for name, v, run in zip((x, y), low, span, strict=True)
        if abs(v) > 1000 * float(run)
    ]
    if origins:
        lines.append("Axis origin   " + "    ·    ".join(origins))
    head = 0.62 + len(lines) * 0.195
    pad = 0.91
    foot = 1.4
    total_w, total_h = width + pad + 0.28, height + head + foot
    fig = Figure(figsize=(total_w, total_h), dpi=132, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([pad / total_w, foot / total_h, width / total_w, height / total_h])
    left, right = pad / total_w, (pad + width) / total_w

    def text(xpos, ypos, content, *, ink=_MUTED, size=9, bold=False, align="left"):
        fig.text(
            xpos,
            ypos / total_h,
            content,
            color=ink,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            va="center",
            ha=align,
            parse_math=False,
        )

    text(left, total_h - 0.21, title, size=14, bold=True, ink=_INK)
    units = {"1": "Dimensionless", "raw": "Raw value", "1/s": "s⁻¹", "Pa s": "Pa·s"}.get(units, units)
    units = units.replace("^2", "²").replace("^3", "³")
    text(right, total_h - 0.215, units, size=11, bold=True, ink=_INK, align="right")
    for i, line in enumerate(lines):
        text(left, total_h - 0.51 - i * 0.195, line, size=9)
    for axis, name, lower, run, distance in zip((ax.xaxis, ax.yaxis), (x, y), low, span, size, strict=True):
        label, tick_pos, tick_text = _coordinates(name, float(lower), float(run), distance)
        axis.set_ticks(tick_pos, labels=tick_text)
        axis.set_label_text(label, fontsize=9.5, color=_MUTED)
    ax.tick_params(colors=_MUTED, labelsize=8.5, length=3.0, pad=4, width=0.6)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_facecolor("#f5f7fa")
    for edge in ax.spines.values():
        edge.set_color("#9dabb8")
        edge.set_linewidth(0.5)
    return fig, ax, text, left, right, notes


def _marker_location(ring):
    """Pick a point in a true interior chord, including for a concave ring."""
    levels = np.unique(ring[:, 1])
    if len(levels) < 2:
        return None
    i = np.argmax(np.diff(levels))
    y = (levels[i] + levels[i + 1]) * 0.5
    end = np.roll(ring, -1, axis=0)
    hits = (ring[:, 1] > y) != (end[:, 1] > y)
    a, b = ring[hits], end[hits]
    x = np.sort(a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]))
    if not len(x) or len(x) % 2:
        return None
    j = np.argmax(x[1::2] - x[::2]) * 2
    return (x[j] + x[j + 1]) * 0.5, y


def _extremes(ax, scale, field, native, paths, entity="cell"):
    """Locate isolated extrema in thin cells without inflating their visible area."""
    labels = ["Min", "Max"]
    lo, hi = scale["range"]
    if lo == hi:
        return f"Uniform value   {_number(lo)}"
    if _number(lo) == _number(hi):
        return f"Span   {hi - lo:.5g}"
    if not scale["flat"]:
        for k, value in enumerate(scale["range"]):
            candidates = np.flatnonzero(field == value)
            if len(candidates) != 1:
                continue
            i = int(candidates[0])
            ring = paths[i]
            local = ring - ring[0]
            x, y = local.T
            area = 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))
            # Half a typographic point is difficult to see in print or at
            # screen resolution. Use only a hollow location symbol.
            if area * 144 >= np.ptp(local, axis=0).max():
                continue
            location = _marker_location(ring)
            if location is None:
                continue
            for color, weight in (("white", 2.1), (_INK, 0.92)):
                ax.plot(
                    *location,
                    marker=("s", "o")[k],
                    ms=(7.3, 5.0)[k],
                    mfc="none",
                    mec=color,
                    mew=weight,
                    ls="none",
                    clip_on=False,
                    zorder=5,
                )
            labels[k] = f"{('□', '○')[k]} {labels[k]} · {entity} {int(native[i]) + 1}"
    return f"{labels[0]}  {_number(lo)}       {labels[1]}  {_number(hi)}"


def _ticks(lo, hi, kind, count):
    """Prefer readable ticks; retain both endpoints on a prescribed scale."""
    width = hi - lo
    if max(abs(lo), abs(hi)) * 1e-4 < width and 1e-250 < width < 1e250:
        ticks = MaxNLocator(nbins=count + 1, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
        positions = (ticks - lo) / width
        keep = (positions >= -1e-10) & (positions <= 1 + 1e-10)
        ticks, positions = ticks[keep], positions[keep].clip(0, 1)
        if kind == "Fixed scale":
            inner = (positions > 0.105) & (positions < 0.895)
            ticks = np.r_[lo, ticks[inner], hi]
            positions = np.r_[0, positions[inner], 1]
    else:
        positions = np.linspace(0, 1, count)
        positions[count // 2] = 0.5
        ticks = (1 - positions) * lo + positions * hi
    labels = [f"{v:.5g}" if abs(v) > 1e-13 * max(abs(lo), abs(hi)) else "0" for v in ticks]
    if kind == "Fixed scale":
        # A user-selected nonzero endpoint must not be rounded to zero,
        # even when the opposite end is many orders of magnitude larger.
        labels[0], labels[-1] = _number(lo), _number(hi)
    if len(set(labels)) != len(labels):
        labels = ["0" if t == 0 else f"{t * width:.4g}" for t in positions]
        kind = f"Δ from {lo:.16g}"
    return positions, labels, kind


def _legend(fig, collection, scale, extremes, text, left, right, notes):
    lo, hi = scale["limits"]
    low, high = scale["range"]
    below, above = scale["below"], scale["above"]
    height = fig.get_figheight()
    if scale["masked"]:
        notes.append(f"Gray = {scale['masked']:,} unfilled")
    if below:
        notes.append(f"{below:,} below scale")
    if above:
        notes.append(f"{above:,} above scale")
    if scale["kind"] == "Fixed scale" and lo <= low < high <= hi:
        portion = (
            (high - low) / (hi - lo)
            if math.isfinite(hi - lo)
            else ((0.5 * high - 0.5 * low) / (0.5 * hi - 0.5 * lo))
        )
        # A real variation can occupy less than a single palette interval.
        if portion < 0.01:
            percent = f"{100 * portion:.3g}%" if portion > 0 else "<1e-12%"
            notes.append(f"Data spans {percent} of the color scale")
    if scale["flat"]:
        label = (
            f"Uniform value   {_number(low)}"
            if low == high
            else (f"Value ≈ {_number(low)}      Span {high - low:.4g} (roundoff scale)")
        )
        patch = fig.add_axes([left, 0.435 / height, 0.035, 0.145 / height])
        patch.set_axis_off()
        patch.axhspan(0, 1, color=scale["cmap"](0.5))
        text(left + 0.047, 0.507, label, size=10, ink=_INK)
    else:
        ext = "both" if below and above else "min" if below else "max" if above else "neither"
        bar = fig.colorbar(
            collection,
            cax=fig.add_axes([left, 0.455 / height, right - left, 0.143 / height]),
            orientation="horizontal",
            extend=ext,
            extendfrac=0.017,
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8.5, colors=_MUTED, length=2.5, width=0.65)
        ts, labels, scale_note = _ticks(lo, hi, scale["kind"], 5 if fig.get_figwidth() < 9 else 7)
        bar.set_ticks(ts, labels=labels)
        text(left, 0.746, scale_note, size=9, ink=_INK, bold=True)
        text(right, 0.746, extremes, size=9, ink=_INK, align="right")
    if notes:
        text((left + right) / 2, 0.077, "     ·     ".join(notes), size=8.5, align="center")


def _field(root, name, title, units, cmap, cut, values, note, *, vector=None, limits=None):
    """Render one section without gridding the scalar or changing its extrema."""
    indices = np.asarray(cut["cell_indices"])
    polygons = cut["polygons"]
    if not len(indices):
        raise ValueError("Section did not intersect any cells")
    if indices.shape != (len(polygons),) or indices.dtype.kind not in "iu" or indices.min() < 0:
        raise ValueError("Invalid section cell indices")
    pts, offsets, low, span = _geometry(polygons)
    size = _size(span)
    pts = (pts - low) / span * size
    values = np.ma.asarray(values, dtype=float).filled(np.nan)
    if values.ndim != 1 or len(values) <= indices.max():
        raise ValueError("Invalid section cell values")
    field = values[indices]
    if limits is None and name == "vapor_fraction":
        limits = (0.0, 1.0)
    scale = _scale(field, cmap, limits)
    native = np.asarray(cut.get("native_indices", indices))
    if native.shape != indices.shape or native.dtype.kind not in "iu" or native.min() < 0:
        raise ValueError("Invalid native section indices")
    traces = None
    if vector is not None:
        vector = np.ma.asarray(vector, dtype=float).filled(np.nan)
        if vector.ndim != 2 or vector.shape[1] != 2 or len(vector) <= indices.max():
            raise ValueError("Invalid section in-plane velocities")
        velocity = vector[indices]
        velocity[~np.isfinite(field)] = np.nan
        active = np.isfinite(velocity).all(axis=1)
        # Use the displayed axes only to transform directions. The color
        # magnitude remains the original physical field, including the normal.
        scale_v = np.abs(velocity).max(axis=1)
        moving = active & (scale_v > 0)
        velocity[moving] /= scale_v[moving, None]
        velocity *= (span.min() / span) * size
        traces = _traces(pts, offsets, size, velocity, native, cut.get("neighbors"))

    fig, ax, *legend = _header(title, note, units, size, low, span, cut["plane_axes"])
    # Matplotlib can reuse one set of path codes for an equal-sided mesh.
    if np.all(np.diff(offsets) == offsets[1]):
        paths = pts.reshape(len(indices), -1, 2)
    else:
        paths = [pts[i:j] for i, j in zip(offsets[:-1], offsets[1:], strict=True)]
    collection = PolyCollection(
        paths,
        array=np.ma.masked_invalid(scale["colors"]),
        cmap=scale["cmap"],
        edgecolors="none",
        antialiaseds=False,
        clim=(0, 1),
    )
    ax.add_collection(collection, autolim=False)
    if traces:
        _overlay(ax, collection, moving, *traces)
    extremes = _extremes(ax, scale, field, native, paths, cut.get("entity", "cell"))
    _legend(fig, collection, scale, extremes, *legend)
    return _save(fig, root / (name + ".png"))
