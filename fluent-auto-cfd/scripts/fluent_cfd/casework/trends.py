"""Reproducible monitor charts from accepted records or one observed log segment."""

from __future__ import annotations

import math
import textwrap
import unicodedata

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

from .analysis import boiling_balance, net_quality, pressure_drop
from .figure_export import save_figure as _save

# Colour, dash pattern and point shape all encode identity, including in greyscale.
_STYLES = (
    ("#006ba6", "solid", "o"),
    ("#c34900", (0, (4, 2)), "s"),
    ("#007959", (0, (5, 1.5, 1, 1.5)), "^"),
    ("#954487", (0, (1, 1.4)), "D"),
)
_INK, _MUTED = "#142d44", "#465e72"
_BINS = 2000
_FULL = 6 * _BINS
_WRAP = 22
_LEADING = 0.155  # inches per additional legend line, independent of output DPI


def _envelope(x, y, breaks):
    """Keep observed samples in time order. Break even across a gap inside one bin."""
    valid = np.isfinite(y)
    take = np.flatnonzero(valid)
    if len(take) > _FULL:
        # Bin on the actual abscissa. Recovery steps can have very different dt.
        bins = np.minimum(((x[take] - x[0]) / (x[-1] - x[0]) * _BINS).astype(int), _BINS - 1)
        edges = np.r_[0, np.flatnonzero(np.diff(bins)) + 1, len(bins)]
        values = y[take]
        retained = []
        for start, end in zip(edges[:-1], edges[1:], strict=True):
            block = values[start:end]
            retained.extend((start, start + block.argmin(), start + block.argmax(), end - 1))
        take = take[np.unique(retained)]
    xs, ys = x[take], y[take]
    cuts = np.flatnonzero(~valid | breaks)
    if len(cuts):
        gaps = np.flatnonzero(np.diff(np.searchsorted(cuts, take, side="right"))) + 1
        xs = np.insert(xs.astype(float, copy=False), gaps, np.nan)
        ys = np.insert(ys.astype(float, copy=False), gaps, np.nan)
    return xs, ys


def _abscissa(x, label):
    x = np.asarray(x)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.any(x[1:] <= x[:-1]):
        raise ValueError("Chart coordinates must be finite and strictly increasing")
    integer = np.issubdtype(x.dtype, np.integer)
    # Remove a very large restart origin before float conversion. Otherwise separate
    # integer steps can collapse onto a single pixel coordinate even before plotting.
    if (integer and abs(int(x[0])) >= 2**53) or (
        x.size > 1 and abs(float(x[0])) > 10000 * float(x[-1] - x[0])
    ):
        label += f"  −  {x[0].item()}"
        x = x - x[0]
    return x.astype(float, copy=False), integer, label


def _log_limits(ax, low, high, zeros):
    """A zero is a separate observation below the log axis, never a positive residual."""
    # Matplotlib treats an entire range of subnormal observations as singular.
    # Normalize only the plotted coordinates and label them in native units.
    scale = 1e250 if high < 1e-260 else 1.0
    low, high = low * scale, high * scale
    a, b = math.log10(low), math.log10(high)
    pad = max(0.075 * (b - a), (1.0 - b + a) / 2)
    a, b = max(-323, a - pad), min(308, b + pad)
    step = max(1, math.ceil((b - a) / 5))
    powers = range(math.ceil(a / step) * step, math.floor(b) + 1, step)
    ticks = [10.0**e for e in powers]
    if b - a < 1.9:
        ticks = [
            value
            for e in range(math.floor(a), math.floor(b) + 1)
            for k in (1, 2, 5)
            if a <= math.log10(value := k * 10.0**e) <= b
        ]
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks(ticks, [f"{v / scale:.3g}" for v in ticks])
    ax.set_ylim(min(low, 10.0**a), max(high, 10.0**b))
    if zeros:
        ax.text(
            -0.012, -0.063, "0", transform=ax.transAxes, color=_MUTED, ha="right", va="center", fontsize=8
        )
    return scale


def _axis(fig, rect, x, *, integer, integer_y, data, log, xlabel, ylabel):
    ax = fig.add_axes(rect)
    ax.tick_params(colors=_MUTED, labelsize=8.4, length=0, pad=6)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d3dfe6", linewidth=0.7)
    ax.grid(axis="x", color="#e2e9ed", linewidth=0.6, linestyle=(0, (2, 3)))
    log_scale = None
    if xlabel:
        ax.set_xlabel(xlabel, color=_INK, fontsize=9.5, labelpad=9)
    else:
        ax.tick_params(labelbottom=False)
    span = x[-1] - x[0]
    if len(x) == 1:
        ax.set_xticks(x, [f"{int(x[0])}" if integer else f"{x[0]:.12g}"])
        margin = max(abs(x[0]) * 0.05, 0.5)
    else:
        margin = span * 0.025
        if len(x) <= 7 and np.diff(x).min() > 0.13 * span:
            ax.set_xticks(x)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=integer, nbins=7, min_n_ticks=2))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}" if integer else "{x:.9g}"))
    ax.set_xlim(x[0] - margin, x[-1] + margin)
    # Print native quantities. Additive offset notation can hide small changes
    # on top of a much larger physical baseline.
    lo = min(float(np.fmin.reduce(v, initial=np.inf)) for v in data)
    hi = max(float(np.fmax.reduce(v, initial=-np.inf)) for v in data)
    if not math.isfinite(lo):
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No valid observations", transform=ax.transAxes, ha="center", color=_MUTED)
    elif log and hi > 0:
        positive = min(float(np.min(v, where=v > 0, initial=np.inf)) for v in data)
        log_scale = _log_limits(ax, positive, hi, lo == 0)
        ylabel += " (log)"
    else:
        magnitude = max(abs(hi), abs(lo))
        margin = max(0.1 * (hi - lo), 1e-10 * magnitude) if hi > lo else magnitude * 0.05 or 1.0
        ax.set_ylim(lo - margin, hi + margin)
        if hi == lo:
            ax.set_yticks([hi], [f"{hi:.8g}"])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(integer=integer_y, nbins=5, min_n_ticks=2))
            precision = max(5, math.ceil(math.log10(magnitude / margin)) + 2)
            ax.yaxis.set_major_formatter(StrMethodFormatter(f"{{x:.{precision}g}}"))
    ax.set_ylabel(ylabel, color=_INK, fontsize=9.5, labelpad=9)
    return ax, log_scale, log_scale is not None and lo == 0


def _trace(ax, x, values, breaks, style, label, log_scale):
    if log_scale is not None and (values == 0).any():
        zeros, _ = _envelope(x, np.where(values == 0, 0.0, np.nan), False)
        zeros = zeros[np.isfinite(zeros)]
        ax.scatter(
            zeros,
            np.full(zeros.shape, -0.063),
            marker=style["marker"],
            s=style["markersize"] ** 2,
            transform=ax.get_xaxis_transform(),
            facecolors="none",
            edgecolors=style["color"],
            linewidths=1,
            clip_on=False,
        )
        values = np.where(values > 0, values, np.nan)
    xs, ys = _envelope(x, values, breaks)
    if not len(xs):
        return
    # Long traces usually need no markers. Keep singleton runs visible between gaps.
    finite = np.isfinite(ys)
    isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
    if log_scale is not None and np.nanmax(ys) > np.nanmin(ys):
        isolated[np.nanargmax(ys)] = True
    marks = None if len(xs) < 24 else np.flatnonzero(isolated).tolist()
    if log_scale is not None and log_scale != 1:
        ys *= log_scale
    (line,) = ax.plot(xs, ys, **style, label=label, markevery=marks)
    line.get_path().should_simplify = False


def _label_lines(label):
    rows = []
    for line in textwrap.wrap(label, width=_WRAP, break_on_hyphens=False):
        start = width = 0
        for i, char in enumerate(line):
            step = 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
            if width + step > _WRAP:
                rows.append(line[start:i])
                start, width = i, 0
            width += step
        rows.append(line[start:])
    return rows or [""]


def _peak(x, values):
    """Locate the first maximum on the original clock, even with a shifted axis."""
    high = np.fmax.reduce(values, initial=-np.inf)
    if high <= np.fmin.reduce(values, initial=np.inf):
        return None
    coordinate = x[np.argmax(values == high)]
    return f"Max {high:.8g} at {coordinate}"


def _legend(fig, y, label, value, style, peak):
    left = 0.77
    swatch = {k: v for k, v in style.items() if k != "drawstyle"}
    fig.add_artist(
        Line2D(
            [left, left + 0.014, left + 0.028], [y] * 3, markevery=[1], **swatch, transform=fig.transFigure
        )
    )
    name = "\n".join(_label_lines(label))
    y += 0.072 / fig.get_figheight()
    fig.text(left + 0.04, y, name, fontsize=8.6, color=_INK, va="top", parse_math=False, linespacing=1.08)
    y -= (_LEADING * (name.count("\n") + 1) + 0.02) / fig.get_figheight()
    number = f"{value or 0:.8g}" if np.isfinite(value) else "—"
    fig.text(left + 0.04, y, number, fontsize=9.2, color=_INK, va="top", fontweight="bold")
    if peak:
        fig.text(left + 0.04, y - 0.17 / fig.get_figheight(), peak, fontsize=8, color=_MUTED, va="top")


def _line_plot(
    path,
    title,
    note,
    x,
    y,
    *,
    xlabel,
    ylabel,
    log=False,
    discrete=False,
    contiguous=None,
    integer_y=False,
    clocks=None,
):
    """Draw one page. Missing values and gaps in consecutive counters split the lines."""
    raw = np.asarray(x)
    x, integer, xlabel = _abscissa(raw, xlabel)
    if not y:
        raise ValueError("A chart needs at least one series")
    values = {label: np.asarray(v, dtype=float) for label, v in y.items()}
    # A long table can contain independent observation clocks. Use the
    # common axis only for display limits, never to resample a trace.
    original = {}
    display = {}
    offset = raw[0] if x[0] != raw[0] else None
    for key, v in values.items():
        if clocks is None:
            original[key], display[key] = raw, x
        else:
            native = np.asarray(clocks[key], dtype=float)
            if (
                contiguous
                or discrete
                or native.ndim != 1
                or not len(native)
                or not np.isfinite(native).all()
                or np.any(native[1:] <= native[:-1])
                or native[0] < raw[0]
                or native[-1] > raw[-1]
            ):
                raise ValueError("Invalid independent series clock")
            original[key] = native
            display[key] = native if offset is None else native - offset
        if v.shape != display[key].shape or np.isinf(v).any() or (log and (v < 0).any()):
            raise ValueError("Missing or invalid chart values")
    if contiguous is None:
        contiguous = clocks is None and integer and (log or discrete)
    breaks = np.r_[False, np.diff(x) != 1] if contiguous else False
    labels = list(values)
    panels = [labels[i : i + len(_STYLES)] for i in range(0, len(labels), len(_STYLES))]
    if log and any(
        any((values[k] == 0).any() for k in panel) and any((values[k] > 0).any() for k in panel)
        for panel in panels
    ):
        note += " Hollow marks below the log scale denote zero readings."
    if any(len(v) > _FULL for v in values.values()):
        note += " Dense lines retain bin endpoints and extrema."
    if any(np.isnan(v).any() for v in values.values()) or np.any(breaks):
        note += " Gaps indicate missing samples."
    peaks = {
        k: _peak(original[k], values[k]) for k in labels if log and len(values[k]) >= 24 and len(k) <= _WRAP
    }
    heights = {k: (0.58 if peaks.get(k) else 0.47) + _LEADING * (len(_label_lines(k)) - 1) for k in labels}
    minimum = 3.0 if len(panels) == 1 and len(x) > 1 else 2.25
    sizes = [max(minimum, sum(heights[k] for k in panel)) for panel in panels]
    lines = textwrap.wrap(note, width=119)
    top = 0.85 + 0.175 * len(lines)
    height = top + sum(sizes) + 0.48 * (len(panels) - 1) + 0.85
    fig = Figure(figsize=(11.8, height), dpi=132, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.092, 1 - 0.34 / height, title, color=_INK, fontsize=15.2, fontweight="bold")
    fig.text(
        0.96,
        1 - 0.34 / height,
        f"{len(labels):,} series"
        if clocks is not None
        else f"{len(x):,} sample" + ("s" if len(x) != 1 else ""),
        color=_MUTED,
        fontsize=9.5,
        ha="right",
    )
    fig.text(0.092, 1 - 0.50 / height, "\n".join(lines), color=_MUTED, fontsize=9, va="top")
    fig.text(0.77, 1 - (top - 0.1) / height, "LAST SAMPLE", color=_MUTED, fontsize=8, fontweight="bold")

    for p, (panel, size) in enumerate(zip(panels, sizes, strict=True)):
        rect = [0.092, 1 - (top + size) / height, 0.644, size / height]
        ax, log_scale, zeros = _axis(
            fig,
            rect,
            x,
            integer=integer,
            integer_y=integer_y,
            data=[values[k] for k in panel],
            log=log,
            xlabel=xlabel if p == len(panels) - 1 else None,
            ylabel=ylabel,
        )
        if zeros:
            ax.tick_params(axis="x", pad=size * 5 + 8)
        cursor = top + 0.085 + (size - sum(heights[k] for k in panel)) / 2
        for j, label in enumerate(panel):
            color, linestyle, marker = _STYLES[j]
            style = dict(
                color=color,
                linestyle=linestyle,
                marker=marker,
                markerfacecolor="none" if j else color,
                markeredgewidth=1.1,
                markersize=3.4 + j * 1.7,
                linewidth=1.5 if j < 3 else 1.8,
                drawstyle="steps-mid" if discrete else "default",
            )
            _trace(ax, display[label], values[label], breaks, style, label, log_scale)
            _legend(fig, 1 - cursor / height, label, values[label][-1], style, peaks.get(label))
            cursor += heights[label]
        top += size + 0.48
    return _save(fig, path)


def _pages(root, name, title, note, x, values, **kwargs):
    """Load a bounded number of traces per page, including every requested port."""
    capacity = 8 if any(len(k) > _WRAP for k in values) else 12
    count = math.ceil(len(values) / capacity)
    labels = list(values)
    for i in range(count):
        suffix = "" if not i else f"-{i + 1:02d}"
        caption = title if count == 1 else f"{title}    {i + 1} / {count}"
        group = labels[i * capacity : (i + 1) * capacity]
        y = {k: values[k]() if callable(values[k]) else values[k] for k in group}
        yield _line_plot(root / f"{name}{suffix}.png", caption, note, x, y, **kwargs)


def _column(records, key, field):
    # Defer allocation until this trace's page is rendered.
    empty = {}
    return lambda: np.fromiter((r.get(key, empty).get(field) for r in records), float, len(records))


def _columns(records, key):
    fields = dict.fromkeys(k for r in records for k in r.get(key, {}))
    return {k: _column(records, key, k) for k in fields}


def series(checked, root):
    """Save accepted records, retaining source clocks and excluding rejected candidates."""
    from .caseio import open_ports

    parts = checked["parts"]
    bundle = checked["bundle"]
    info = bundle["source"]["case"]
    transient = bundle["plan"]["mode"] == "transient"
    samples = [r for p in parts for r in p["records"]]
    rows = [r for p in parts for r in p["rows"]]
    axis = "time_s" if transient else "iteration"
    label = "Physical time [s]" if transient else "Solver iteration"
    x = np.asarray([r[axis] for r in samples])
    iterations = np.asarray([r["iteration"] for r in rows])
    paths = []

    def chart(name, title, note, values, ylabel, *, clock=x, xlabel=label, **options):
        paths.extend(
            _pages(root, name, title, note, clock, values, xlabel=xlabel, ylabel=ylabel, **options)
        )

    note = "Fluent printed residuals for saved iterations."
    attempts = checked.get("manifest", {}).get("attempts", ())
    if any(a["verdict"] in ("retry", "rollback") for a in attempts):
        note += " Rejected attempts are listed separately in controls.csv."
    chart(
        "residuals",
        "Fluent residual history",
        note,
        _columns(rows, "residuals"),
        "Residual",
        clock=iterations,
        xlabel="Solver iteration",
        log=True,
    )
    ratios = np.asarray([r["residual_max_ratio"] for r in samples])
    where = "physical step end" if transient else "reported iteration"
    chart(
        "residual-target",
        "Residuals relative to workflow targets",
        f"Maximum residual-to-limit ratio across equations at each {where}. "
        f"{np.count_nonzero(ratios > 1):,} of {len(ratios):,} samples exceed 1.",
        {"Worst ratio": ratios, "Target": np.ones(len(x))},
        "Residual / limit [1]",
        log=True,
        contiguous=False,
    )
    ports = open_ports(info)
    chart(
        "mass",
        "Signed mass flow",
        "Positive flow enters the domain. Net excludes internal faces. Check transient storage separately.",
        {k: _column(samples, "mass_kg_s", k) for k in [*ports, "Net"]},
        "Mass flow [kg/s]",
    )
    if rule := bundle["plan"].get("pseudo_time"):
        chart(
            "pseudo-time",
            "Coupled solver pseudo-time scale",
            "Applied scale for each accepted steady iteration. The physical clock stays fixed.",
            {
                "Applied": [p["controls"]["pseudo_scale"] for p in parts for _ in p["rows"]],
                "Original": np.full(len(rows), rule["reference"]),
            },
            "Scale factor [1]",
            clock=iterations,
            xlabel="Solver iteration",
            discrete=True,
        )
    if transient:
        step = np.asarray([r["step"] for r in samples])

        def steps(*args, **options):
            chart(*args, **options, clock=step, xlabel="Physical step", discrete=True)

        steps(
            "time-step",
            "Physical time step",
            "Accepted steps. The nominal interval comes from the plan before subdivisions or a shorter final step.",
            {"Actual": [r["dt"] for r in samples], "Nominal": np.full(len(step), bundle["plan"]["dt"])},
            "Time step [s]",
        )
        steps(
            "inner-iterations",
            "Inner iterations per physical step",
            "Accepted steps and their active limits. Attempt history is available in controls.csv.",
            {
                "Used": [r["inner_iterations"] for r in samples],
                "Limit": [p["controls"]["inner"] for p in parts for _ in p["records"]],
            },
            "Inner iterations",
            integer_y=True,
        )
        if any(r["courant_max"] is not None for r in samples):
            y = {"Printed peak": [r["courant_max"] for r in samples]}
            if limit := bundle["request"].get("max_courant"):
                y["Trigger"] = np.full(len(step), limit)
            steps(
                "courant",
                "Global Courant number",
                "Maximum global value printed within each physical step.",
                y,
                "Courant number [1]",
            )
    pressure = _columns(samples, "pressure_pa")
    if pressure:
        note = "Area-weighted static pressure at reported ports."
        dp = [pressure_drop(r, info) for r in samples]
        if any(v is not None for v in dp):
            pressure["Inlet − outlet"] = dp
            note += " Pressure drop is inlet static pressure minus outlet static pressure."
        chart("pressure", "Port static pressure", note, pressure, "Gauge pressure [Pa]")
    if "liquid_temperature_k" in samples[-1]:
        temperatures = {}
        for key, role in (("liquid_temperature_k", "Liquid"), ("vapor_temperature_k", "Vapor")):
            for port, column in _columns(samples, key).items():
                temperatures[f"{role} / {port}"] = column
        chart(
            "ports",
            "Phase temperatures at ports",
            "Mass-weighted static temperature. Zero-flow phase temperatures are omitted.",
            temperatures,
            "Temperature [K]",
        )
    elif "temperature_k" in samples[-1]:
        chart(
            "ports",
            "Port temperatures",
            "Mass-weighted static temperature from Fluent surface reports.",
            _columns(samples, "temperature_k"),
            "Temperature [K]",
        )
    if info["phases"]:
        quality = [net_quality(r, info) for r in samples]
        if any(v is not None for v in quality):
            chart(
                "outlet-quality",
                "Outlet vapor mass quality",
                "Net vapor outflow divided by total net outflow at all outlets. Invalid flow directions are omitted.",
                {"Mass quality": quality},
                "Vapor mass fraction [1]",
            )
        q = [parts[0]["initial_fields"]["phases"], *[p["fields"]["phases"] for p in parts]]
        tx = [parts[0]["initial"][axis], *[p["final"][axis] for p in parts]]
        weight = "volume" if info["dimension"] == 3 else "planar area"
        chart(
            "phase-history",
            "Vapor volume fraction",
            f"Fluid-cell mean weighted by {weight} at saved checkpoints. Outlet mass quality is separate.",
            {"Vapor fraction": [p["vapor_fraction_weighted"] for p in q]},
            "Mean volume fraction [1]",
            clock=tx,
        )
        if "liquid_mass_kg" in q[-1]:
            chart(
                "phase-mass",
                "Phase inventories",
                "Integral of phase density times volume fraction over fluid cells at saved checkpoints.",
                {k.title(): [p[k + "_mass_kg"] for p in q] for k in ("liquid", "vapor", "total")},
                "Mass [kg]",
                clock=tx,
            )
            if transient:
                balances = [
                    boiling_balance(q[i], q[i + 1], part["records"]) for i, part in enumerate(parts)
                ]
                chart(
                    "phase-storage",
                    "Mass storage and boundary flux",
                    "Each sample covers one saved interval. Inflow uses end-step fluxes and excludes volume sources.",
                    {
                        "Storage change": [b["domain_storage_change_kg"] for b in balances],
                        "Net inflow": [b["end_step_net_inflow_kg"] for b in balances],
                    },
                    "Mass per interval [kg]",
                    clock=tx[1:],
                )
    return paths
