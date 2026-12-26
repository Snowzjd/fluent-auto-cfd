"""Headless PNG plots using native-cell values. Never interpolate through solid regions."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.path import Path as Polygon
from matplotlib.ticker import MaxNLocator

from ..post.cell_slice import slice_cells
from . import fields
from .analysis import boiling_balance

_COLOR = ("#087c74", "#cf593b", "#4158aa", "#95549b", "#bc8827", "#447383", "#659343", "#be4a71", "#2d4e68")
_INK = "#172d45"
_MUTED = "#536b7e"


def _figure(title, note, *, height=5.0):
    fig = Figure(figsize=(11.8, height), dpi=132, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.082, 1 - 0.38 / height, title, fontsize=15, fontweight="bold", color=_INK)
    fig.text(0.082, 1 - 0.63 / height, note, fontsize=9, color=_MUTED)
    return fig


def _axis(fig, rect):
    ax = fig.add_axes(rect)
    ax.tick_params(colors=_MUTED, labelsize=8)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#dce4ea", linewidth=0.65)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    return ax


def _save(fig, path):
    with path.open("xb") as f:
        fig.savefig(
            f,
            format="png",
            dpi=132,
            bbox_inches="tight",
            pad_inches=0.18,
            metadata={"Software": "Fluent Auto CFD"},
        )
    fig.clear()
    return path.name


def _line_plot(path, title, note, x, y, *, xlabel, ylabel, log=False, discrete=False):
    fig = _figure(title, note)
    ax = _axis(fig, [0.088, 0.15, 0.72, 0.65])
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9, min_n_ticks=1))
        if len(x) == 1:
            ax.set_xlim(x[0] - 0.49, x[0] + 0.49)
    positive = [v for series in y.values() for v in series if v is not None and v > 0]
    floor = max(1e-300, min(positive) / 10) if positive else 1e-16
    for i, (key, series) in enumerate(y.items()):
        values = np.asarray([np.nan if v is None else max(v, floor) if log else v for v in series])
        if np.isfinite(values).any():
            reference = discrete and i > 0
            ax.plot(
                x,
                values,
                color=_COLOR[i % len(_COLOR)],
                label=key,
                lw=1.4,
                drawstyle="steps-mid" if discrete else "default",
                linestyle="--" if reference else "-",
                marker=("s" if reference else "o") if len(x) <= 30 else None,
                markerfacecolor="none" if reference else _COLOR[i % len(_COLOR)],
                ms=6 if reference else 3.5,
            )
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel, color=_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=_MUTED, fontsize=9)
    if ax.lines:
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8, labelcolor=_INK)
    return _save(fig, path)


def series(checked, root):
    parts = checked["parts"]
    bundle = checked["bundle"]
    info = bundle["source"]["case"]
    transient = bundle["plan"]["mode"] == "transient"
    rows = [r for p in parts for r in p["rows"]]
    samples = [r for p in parts for r in p["records"]]
    keys = list(dict.fromkeys(k for row in rows for k in row["residuals"]))
    paths = [
        _line_plot(
            root / "residuals.png",
            "Fluent residual history",
            "Fluent printed values. Zero is drawn one decade below the smallest positive residual.",
            [r["iteration"] for r in rows],
            {k: [r["residuals"].get(k) for r in rows] for k in keys},
            xlabel="Solver iteration",
            ylabel="Residual",
            log=True,
        )
    ]
    xlabel = "Physical time [s]" if transient else "Solver iteration"
    x = [r["time_s"] if transient else r["iteration"] for r in samples]
    ports = [
        z["name"]
        for z in info["zones"]
        if z["kind"]
        in (
            "mass-flow-inlet",
            "velocity-inlet",
            "pressure-inlet",
            "pressure-outlet",
            "mass-flow-outlet",
            "outflow",
        )
    ]
    y = {k: [r["mass_kg_s"][k] for r in samples] for k in [*ports[:8], "Net"]}
    paths.append(
        _line_plot(
            root / "mass.png",
            "Native mass flow",
            "Signed through-flow. Net excludes internal faces. Transient storage must be evaluated separately.",
            x,
            y,
            xlabel=xlabel,
            ylabel="Mass flow [kg/s]",
        )
    )
    if rule := bundle["plan"].get("pseudo_time"):
        paths.append(
            _line_plot(
                root / "pseudo-time.png",
                "Coupled solver pseudo-time scale",
                "Automatic global scale during accepted steady iterations. Physical time stays fixed.",
                [r["iteration"] for r in rows],
                {
                    "Applied": [p["controls"]["pseudo_scale"] for p in parts for _ in p["rows"]],
                    "Original": [rule["reference"]] * len(rows),
                },
                xlabel="Solver iteration",
                ylabel="Scale factor [1]",
                discrete=True,
            )
        )
    if transient:
        step = [r["step"] for r in samples]
        paths.append(
            _line_plot(
                root / "time-step.png",
                "Physical time step",
                "Accepted physical steps only. Nominal dt is the requested interval before subdivisions or a tail step.",
                step,
                {"Actual": [r["dt"] for r in samples], "Nominal": [bundle["plan"]["dt"]] * len(step)},
                xlabel="Physical step",
                ylabel="Time step [s]",
                discrete=True,
            )
        )
        paths.append(
            _line_plot(
                root / "inner-iterations.png",
                "Inner iterations per physical step",
                "The active limit includes changes after a retry. Rejected candidates are listed in controls.csv.",
                step,
                {
                    "Used": [r["inner_iterations"] for r in samples],
                    "Limit": [p["controls"]["inner"] for p in parts for _ in p["records"]],
                },
                xlabel="Physical step",
                ylabel="Inner iterations",
                discrete=True,
            )
        )
        if any(r["courant_max"] is not None for r in samples):
            y = {"Printed peak": [r["courant_max"] for r in samples]}
            if limit := bundle["request"].get("max_courant"):
                y["Trigger"] = [limit] * len(step)
            paths.append(
                _line_plot(
                    root / "courant.png",
                    "Global Courant number",
                    "Maximum value printed within each physical step. Missing output leaves a gap.",
                    step,
                    y,
                    xlabel="Physical step",
                    ylabel="Courant number [1]",
                    discrete=True,
                )
            )
    if "liquid_temperature_k" in samples[-1]:
        y = {}
        for key, role in (("liquid_temperature_k", "Liquid"), ("vapor_temperature_k", "Vapor")):
            for port in sorted({name for r in samples for name in r[key]}):
                y[f"{role} / {port}"] = [r[key].get(port) for r in samples]
        if y:
            paths.append(_line_plot(
                root / "ports.png",
                "Phase temperatures at ports",
                "Native mass-weighted static temperature. No temperature inferred for zero flow.",
                x, y, xlabel=xlabel, ylabel="Temperature [K]",
            ))
    if "temperature_k" in samples[-1]:
        y = {k: [r["temperature_k"][k] for r in samples] for k in samples[-1]["temperature_k"]}
        paths.append(
            _line_plot(
                root / "ports.png",
                "Port temperatures",
                "Mass-weighted static temperature from Fluent surface reports.",
                x,
                y,
                xlabel=xlabel,
                ylabel="Temperature [K]",
            )
        )
    if info["phases"]:
        q = [parts[0]["initial_fields"]["phases"], *[p["fields"]["phases"] for p in parts]]
        tx = [parts[0]["initial"]["time_s"], *[p["final"]["time_s"] for p in parts]]
        paths.append(
            _line_plot(
                root / "phase-history.png",
                "Vapor volume fraction",
                "Checkpoint mean weighted by cell "
                + ("volume" if info["dimension"] == 3 else "planar area")
                + ". Outlet vapor mass quality is reported separately.",
                tx,
                {"Vapor fraction": [p["vapor_fraction_weighted"] for p in q]},
                xlabel=xlabel,
                ylabel="Mean volume fraction [1]",
            )
        )
        if "liquid_mass_kg" in q[-1]:
            paths.append(
                _line_plot(
                    root / "phase-mass.png",
                    "Phase inventories",
                    "Integral of phase density times volume fraction over fluid cells at saved checkpoints.",
                    tx,
                    {k.title(): [p[k + "_mass_kg"] for p in q] for k in ("liquid", "vapor", "total")},
                    xlabel=xlabel,
                    ylabel="Mass [kg]",
                )
            )
            balances = [boiling_balance(q[i], q[i + 1], part["records"]) for i, part in enumerate(parts)]
            paths.append(
                _line_plot(
                    root / "phase-storage.png",
                    "Mass storage and boundary flux",
                    "Each point covers one saved interval. Boundary integration uses end-step fluxes and omits volume sources.",
                    tx[1:],
                    {
                        "Storage change": [b["domain_storage_change_kg"] for b in balances],
                        "Net inflow": [b["end_step_net_inflow_kg"] for b in balances],
                    },
                    xlabel=xlabel,
                    ylabel="Mass per interval [kg]",
                )
            )
    return paths


def planar_polygons(arrays):
    """Follow edge adjacency per native 2D cell. Centroid sorting can cross concave boundaries."""
    if np.any(arrays["face_sizes"] != 2):
        raise ValueError("Expected two-node planar mesh edges")
    c0, c1 = arrays["c0"], arrays["c1"]
    edges = arrays["face_nodes"].reshape(-1, 2)
    both = np.flatnonzero(c1 >= 0)
    owners = np.concatenate([c0, c1[both]])
    order = np.argsort(owners, kind="stable")
    lens = np.bincount(owners, minlength=len(arrays["fluid"]))
    if np.any(lens < 3):
        raise ValueError("Open two-dimensional cell")
    secondary = order >= len(edges)
    order[secondary] = both[order[secondary] - len(edges)]
    start = 0
    polygons = []
    for n in lens:
        graph = {}
        for a, b in edges[order[start : start + n]]:
            graph.setdefault(a, []).append(b)
            graph.setdefault(b, []).append(a)
        start += n
        if any(len(v) != 2 or v[0] == v[1] for v in graph.values()) or len(graph) != n:
            raise ValueError("Non-manifold planar cell")
        ring = [next(iter(graph))]
        previous = None
        for i in range(n):
            candidates = graph[ring[-1]]
            node = candidates[1] if candidates[0] == previous else candidates[0]
            previous = ring[-1]
            if node == ring[0]:
                if i != n - 1:
                    raise ValueError("Disconnected cell polygon")
                break
            ring.append(node)
        if len(ring) != n:
            raise ValueError("Open planar cell boundary")
        polygons.append(arrays["xyz"][ring])
    return {"polygons": polygons, "cell_indices": np.arange(len(polygons)), "plane_axes": (0, 1)}


def _raster(polygons, indices, a, b, vector):
    """Sample the actual containing fluid cell. Keep solids and holes masked."""
    span = b - a
    shape = np.maximum(72, np.round(520 * span / span.max()).astype(int))
    x, y = [np.linspace(lo, hi, int(n) + 2)[1:-1] for lo, hi, n in zip(a, b, shape)]
    uv = np.full((len(y), len(x), 2), np.nan)
    for poly, idx in zip(polygons, indices, strict=True):
        vel = vector[idx]
        if not np.isfinite(vel).all():
            continue
        lower = poly.min(axis=0)
        upper = poly.max(axis=0)
        lo, hi = np.searchsorted(x, [lower[0], upper[0]])
        bot, top = np.searchsorted(y, [lower[1], upper[1]])
        if hi <= lo or top <= bot:
            continue
        xx, yy = np.meshgrid(x[lo:hi], y[bot:top])
        mask = Polygon(poly).contains_points(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        uv[bot:top, lo:hi][mask] = vel
    return x, y, np.ma.masked_invalid(uv)


def _field(root, name, title, units, cmap, cut, values, note, *, vector=None):
    polygons = cut["polygons"]
    indices = cut["cell_indices"]
    if len(indices) == 0:
        raise ValueError("Section did not intersect any cells")
    points = np.vstack(polygons)
    lower, upper = points.min(axis=0), points.max(axis=0)
    span = upper - lower
    if np.any(span <= 0):
        raise ValueError("Degenerate section")
    field = np.ma.masked_invalid(values[indices])
    if field.count() == 0:
        raise ValueError("No active cells intersect this slice")
    ratio = span[0] / span[1]
    aspect = max(1.0, ratio / 4.35) if ratio >= 1 else min(1.0, ratio * 1.2)
    if aspect != 1:
        factor = aspect if aspect > 1 else 1 / aspect
        direction = "vertical" if aspect > 1 else "horizontal"
        note += f"  The {direction} scale is magnified x{factor:.3g}."
    fig = _figure(title, note, height=max(5.2, min(9.0, 2.3 + 9 * aspect / ratio)))
    ax = _axis(fig, [0.09, 0.267, 0.84, 0.555])
    ax.grid(False)
    ax.set_facecolor("#eef2f5")
    collection = PolyCollection(polygons, array=field, cmap=cmap, edgecolors="none", antialiaseds=False)
    if name == "vapor_fraction":
        collection.set_clim(0, 1)
    ax.add_collection(collection)
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_aspect(aspect, adjustable="box")
    ax.set_xlabel("XYZ"[cut["plane_axes"][0]] + " [m]", fontsize=9, color=_MUTED)
    ax.set_ylabel("XYZ"[cut["plane_axes"][1]] + " [m]", fontsize=9, color=_MUTED)
    if vector is not None:
        x, y, uv = _raster(polygons, indices, lower, upper, vector)
        if not uv.count() or np.ma.max(np.ma.abs(uv)) == 0:
            raise ValueError("No in-plane flow is resolved on the plot grid")
        lines = ax.streamplot(
            x,
            y,
            uv[:, :, 0],
            uv[:, :, 1],
            density=(1.5, 0.65),
            linewidth=0.85,
            arrowsize=0.88,
            color="#f9ffff",
            maxlength=4,
            broken_streamlines=True,
        )
        if not lines.lines.get_segments():
            raise ValueError("No streamlines resolved on this section")
    bar = fig.colorbar(collection, cax=fig.add_axes([0.12, 0.069, 0.74, 0.032]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=_MUTED)
    bar.set_label(units, fontsize=9, color=_MUTED)
    return _save(fig, root / (name + ".png"))


def spatial(root, case, info, values, axis, fraction):
    arrays = fields.geometry(case, info)
    if info["dimension"] == 2:
        cut = planar_polygons(arrays)
        note = "Native planar cells. No nodal averaging."
    else:
        if axis == "auto":
            short, middle, long = map(int, np.argsort(np.ptp(arrays["xyz"], axis=0)))
            candidates = [middle, short, long]
        else:
            candidates = ["xyz".index(axis)]
        for ix in candidates:
            coords = arrays["xyz"][:, ix]
            pos = float(coords.min() + fraction * np.ptp(coords))
            try:
                cut = slice_cells(arrays, axis=ix, position_m=pos)
            except ValueError:
                if ix == candidates[-1]:
                    raise
                continue
            if arrays["fluid"][cut["cell_indices"]].any() or ix == candidates[-1]:
                break
        note = f"Native cell sections at {'xyz'[ix]} = {pos:.8g} m. No nodal averaging."
    items = [
        ("pressure_pa", "Static gauge pressure", "Pa", "viridis"),
        ("temperature_k", "Static temperature", "K", "inferno"),
        ("liquid_temperature_k", "Liquid temperature", "K", "inferno"),
        ("vapor_temperature_k", "Vapor temperature", "K", "magma"),
        ("speed_m_s", "Velocity magnitude", "m/s", "viridis"),
        ("speed_liquid_m_s", "Liquid velocity magnitude", "m/s", "viridis"),
        ("speed_vapor_m_s", "Vapor velocity magnitude", "m/s", "viridis"),
        ("vapor_fraction", "Vapor volume fraction", "Fraction", "cividis"),
    ]
    paths = []
    notes = []
    for k, title, unit, cmap in items:
        if k in values:
            try:
                paths.append(_field(root, k, title, unit, cmap, cut, values[k], note))
            except ValueError as exc:
                notes.append(f"{k}: {exc}")
    for suffix in ("", "_liquid", "_vapor"):
        key = "speed" + suffix + "_m_s"
        if key not in values:
            continue
        vector = np.column_stack([values["v" + "xyz"[i] + suffix + "_m_s"] for i in cut["plane_axes"]])
        try:
            paths.append(
                _field(
                    root,
                    "streamlines" + suffix,
                    "Projected streamlines" + suffix.replace("_", ", "),
                    "Speed [m/s]",
                    "viridis",
                    cut,
                    values[key],
                    note + "  In-plane integration on a masked sampling grid.",
                    vector=vector,
                )
            )
        except ValueError as exc:
            notes.append(f"streamlines{suffix}: {exc}")
    return paths, notes
