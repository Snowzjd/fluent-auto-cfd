"""Monitor charts represent observed values and never connect across missing records."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("h5py")
from fluent_cfd.casework import trends
from fluent_cfd.casework.figure_export import _bounds, export_options


@pytest.fixture
def figures(monkeypatch):
    figures = []

    def save(fig, path):
        figures.append(fig)
        return path.name

    monkeypatch.setattr(trends, "_save", save)
    yield figures
    for fig in figures:
        fig.clear()


def plot(x, y, **options):
    return trends._line_plot(
        Path("residuals.png"),
        "History",
        "Observed readings.",
        x,
        y,
        xlabel="Iteration",
        ylabel="Residual",
        **options,
    )


def test_nonuniform_history_preserves_each_bin_extrema_and_never_bridges_gaps(monkeypatch):
    monkeypatch.setattr(trends, "_BINS", 7)
    monkeypatch.setattr(trends, "_FULL", 40)
    x = np.arange(1001, dtype=float) ** 2
    y = np.sin(x)
    y[2], y[3] = 100, -200
    y[7] = y[530:560] = np.nan
    breaks = np.zeros_like(x, dtype=bool)
    breaks[801] = True
    xs, ys = trends._envelope(x, y, breaks)
    retained = np.isfinite(xs)
    assert retained.sum() <= 4 * 7
    assert (np.diff(xs[retained]) > 0).all()
    original = np.searchsorted(x, xs[retained])
    np.testing.assert_array_equal(ys[retained], y[original])
    for indices in np.split(np.arange(len(x)), np.searchsorted(x, np.linspace(x[0], x[-1], 8)[1:-1])):
        valid = indices[np.isfinite(y[indices])]
        assert {valid[0], valid[-1], valid[y[valid].argmin()], valid[y[valid].argmax()]} <= set(original)
    for gap in x[[7, 530, 801]]:
        assert not ((xs[:-1] < gap) & (xs[1:] >= gap)).any()


def test_gaps_zero_and_missing_terminal_values_are_distinct(figures):
    values = [0.2, 0.1, 0.3, 0, 0.4, None]
    assert plot([1, 2, 4, 5, 6, 7], {"A": values}, log=True) == "residuals.png"
    ax = figures[0].axes[0]
    assert ax.get_yscale() == "log"
    np.testing.assert_equal(ax.lines[0].get_xdata(), [1, 2, np.nan, 4, np.nan, 6])
    np.testing.assert_equal(ax.lines[0].get_ydata(), [0.2, 0.1, np.nan, 0.3, np.nan, 0.4])
    assert ax.collections[0].get_offsets()[0, 0] == 5
    assert figures[0].texts[-1].get_text() == "—"
    assert values == [0.2, 0.1, 0.3, 0, 0.4, None]


def test_dense_peak_uses_the_original_counter_and_the_first_occurrence(figures):
    base = 2**53 + 1
    x = np.arange(trends._FULL + 100) + base
    y = np.full(len(x), 0.1)
    y[91:93] = 7
    y[120] = np.nan
    plot(x, {"continuity": y}, log=True)
    fig = figures[0]
    assert f"Max 7 at {base + 91}" in [label.get_text() for label in fig.texts]
    line = fig.axes[0].lines[0]
    assert 91 in line.get_xdata()[line.get_markevery()]
    assert not line.get_path().should_simplify


def test_zeros_and_sparse_singletons_are_visible(figures):
    plot([27], {"A": [0]}, log=True)
    ax = figures[0].axes[0]
    assert ax.get_yscale() == "linear"
    np.testing.assert_equal(ax.get_xticks(), [27])
    np.testing.assert_equal(ax.get_yticks(), [0])
    assert "zero readings" not in figures[0].texts[2].get_text()
    y = np.ones(90)
    y[28:50] = np.nan
    y[38] = 2
    plot(np.arange(len(y)), {"flow": y})
    line = figures[1].axes[0].lines[0]
    assert 38 in line.get_xdata()[line.get_markevery()]


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([1, 1], [0, 1]),
        ([2, 1], [0, 1]),
        ([1, np.nan], [0, 1]),
        ([1, 2], [-1, 1]),
        ([1, 2], [1, np.inf]),
        ([1, 2], [1]),
        ([], []),
    ],
)
def test_invalid_counters_or_values_cannot_be_silently_reordered_or_clipped(figures, x, y):
    with pytest.raises(ValueError):
        plot(x, {"continuity": y}, log=True)
    assert not figures


def test_ticks_keep_small_physical_changes_and_large_restart_counters(figures):
    base = 2**53 + 1
    plot([base, base + 1, base + 2], {"liquid": [373.15, 373.15011, 373.15026]})
    ax = figures[0].axes[0]
    np.testing.assert_equal(ax.get_xticks(), [0, 1, 2])
    assert str(base) in ax.get_xlabel()
    assert not ax.yaxis.get_offset_text().get_text()
    shown = [float(t.get_text()) for t in ax.get_yticklabels()]
    assert min(shown) > 373 and max(shown) < 374 and len(shown) == len(set(shown))
    plot([base], {"light": [1e-312], "heavy": [1e-310]}, log=True)
    ax = figures[1].axes[0]
    assert str(base) in ax.get_xlabel()
    assert ax.get_ylim()[0] <= ax.lines[0].get_ydata()[0] <= ax.get_ylim()[1]
    assert any("e-31" in t.get_text() for t in ax.get_yticklabels())


def test_long_names_split_into_legible_panels_and_preserve_all_traces(figures):
    keys = [f"feed_{i}_" + "x" * 64 for i in range(14)]
    paths = list(
        trends._pages(
            Path("charts"),
            "mass",
            "Port flows",
            "Signed fluxes.",
            [10, 20],
            {k: [0.1, i] for i, k in enumerate(keys)},
            xlabel="Iteration",
            ylabel="Mass [kg/s]",
        )
    )
    assert paths == ["mass.png", "mass-02.png"]
    assert [line.get_label() for fig in figures for ax in fig.axes for line in ax.lines] == keys
    for fig in figures:
        assert all(len(ax.lines) <= 4 for ax in fig.axes)
        fig.canvas.draw()
        labels = [t for t in fig.texts if t.get_text().startswith("feed_")]
        boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in labels]
        assert all(a.y0 > b.y1 for a, b in zip(boxes[:-1], boxes[1:], strict=True))


def test_extreme_legend_width_still_fits_high_dpi_limit(figures):
    labels = {"W" * 74 + str(i): [1e-4, None, 0, 1e-8] for i in range(8)}
    plot([1, 3, 6, 8], labels, log=True)
    fig = figures[0]
    fig.canvas.draw()
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in fig.texts if t.get_position()[0] > 0.8]
    assert all(a.y0 > b.y1 for a, b in zip(boxes[:-1], boxes[1:], strict=True))
    _bounds(fig, 600)


def test_real_png_exports_repeatably_in_a_new_directory(tmp_path):
    with export_options(dpi=96):
        for i in range(2):
            dest = tmp_path / f"chart{i}.png"
            result = trends._line_plot(
                dest,
                "Inner iterations",
                "Accepted steps.",
                [9, 10, 11],
                {"Used": [14, 15, 12], "Limit": [18, 18, 16]},
                xlabel="Step",
                ylabel="Iterations",
                discrete=True,
                integer_y=True,
            )
            assert result == dest.name and dest.read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "chart0.png").read_bytes() == (tmp_path / "chart1.png").read_bytes()


@pytest.fixture
def charts(monkeypatch):
    charts = {}

    def save(path, title, note, x, y, **options):
        assert path.name not in charts
        charts[path.name] = dict(title=title, note=note, x=x, y=y, **options)
        return path.name

    monkeypatch.setattr(trends, "_line_plot", save)
    return charts


def _checked():
    info = {
        "zones": [
            {"name": "feed", "kind": "velocity-inlet"},
            {"name": "exhaust", "kind": "pressure-outlet"},
            {"name": "middle", "kind": "interior"},
        ],
        "dimension": 3,
        "phases": {"liquid": "water", "vapor": "steam"},
    }
    samples = [
        {
            "time_s": t,
            "dt": dt,
            "step": 21 + i,
            "iteration": 123 + i * 3,
            "inner_iterations": 3,
            "residual_max_ratio": (3, 1, 0.5)[i],
            "courant_max": (0.1, None, 0.7)[i],
            "mass_kg_s": {"feed": 3, "exhaust": -2, "Net": 1, "middle": 145},
            "mass_scale_kg_s": 2.5,
            "pressure_pa": {"feed": 1900 + i, "exhaust": 400},
            "liquid_kg_s": {"feed": 3, "exhaust": -2 - vapor},
            "vapor_kg_s": {"feed": 0, "exhaust": vapor},
            "liquid_temperature_k": {"exhaust": 370, "feed": 350},
            "vapor_temperature_k": {} if i == 1 else {"exhaust": 382.5},
        }
        for i, (t, dt, vapor) in enumerate([(0.12, 0.02, -1), (0.14, 0.02, 0.1), (0.145, 0.005, -0.4)])
    ]
    rows = [{"iteration": i, "residuals": {"continuity": 1 / i}} for i in range(121, 130)]

    def phases(vapor):
        return {
            "phases": {
                "vapor_fraction_weighted": vapor * 0.8,
                "liquid_mass_kg": 2,
                "vapor_mass_kg": vapor,
                "total_mass_kg": 2 + vapor,
            }
        }

    return {
        "bundle": {
            "source": {"case": info},
            "plan": {"mode": "transient", "dt": 0.02},
            "request": {"max_courant": 0.5},
        },
        "manifest": {
            "attempts": [
                {"verdict": "retry", "controls": {"inner": 2}},
                {"verdict": "saved"},
                {"verdict": "saved"},
            ]
        },
        "parts": [
            {
                "initial_fields": phases(0.01),
                "initial": {"time_s": 0.1},
                "fields": phases(0.05),
                "final": {"time_s": 0.14},
                "controls": {"inner": 6},
                "records": samples[:2],
                "rows": rows[:6],
            },
            {
                "fields": phases(0.06),
                "final": {"time_s": 0.145},
                "controls": {"inner": 4},
                "records": samples[2:],
                "rows": rows[6:],
            },
        ],
    }


def test_transient_charts_preserve_source_clocks_limits_and_gaps(charts):
    checked = _checked()
    assert trends.series(checked, Path(".")) == list(charts)
    history = charts["residuals.png"]
    assert "Rejected" in history["note"]
    np.testing.assert_equal(history["x"], np.arange(121, 130))
    ratio = charts["residual-target.png"]
    np.testing.assert_equal(ratio["y"]["Worst ratio"], [3, 1, 0.5])
    np.testing.assert_equal(ratio["x"], [0.12, 0.14, 0.145])
    assert "1 of 3" in ratio["note"]
    np.testing.assert_equal(charts["time-step.png"]["x"], [21, 22, 23])
    assert charts["time-step.png"]["y"]["Actual"] == [0.02, 0.02, 0.005]
    assert charts["inner-iterations.png"]["y"]["Limit"] == [6, 6, 4]
    assert charts["courant.png"]["y"]["Printed peak"] == [0.1, None, 0.7]
    np.testing.assert_equal(charts["courant.png"]["y"]["Trigger"], [0.5] * 3)
    assert "middle" not in charts["mass.png"]["y"]
    assert charts["pressure.png"]["y"]["Inlet − outlet"] == [1500, 1501, 1502]
    np.testing.assert_equal(charts["ports.png"]["y"]["Vapor / exhaust"], [382.5, np.nan, 382.5])
    assert charts["outlet-quality.png"]["y"]["Mass quality"] == [0.5, None, 0.2]
    assert charts["phase-history.png"]["x"] == [0.1, 0.14, 0.145]
    assert charts["phase-storage.png"]["x"] == [0.14, 0.145]
    assert charts["phase-storage.png"]["y"]["Storage change"] == pytest.approx([0.04, 0.01])
    assert charts["phase-storage.png"]["y"]["Net inflow"] == pytest.approx([0.04, 0.005])


def test_reports_never_invent_an_unavailable_quality_or_courant_trigger(charts):
    checked = _checked()
    checked["bundle"]["request"].clear()
    for part in checked["parts"]:
        for row in part["records"]:
            row["mass_kg_s"]["exhaust"] = 0
    trends.series(checked, Path("."))
    assert "outlet-quality.png" not in charts
    assert "Trigger" not in charts["courant.png"]["y"]


def test_steady_chart_uses_every_port_no_ambiguous_pressure_pair_or_physical_clock(charts):
    checked = _checked()
    info = checked["bundle"]["source"]["case"]
    info["phases"] = None
    checked["bundle"]["plan"] = {"mode": "steady", "pseudo_time": {"reference": 1}}
    names = [f"out-{i}" for i in range(17)]
    info["zones"].extend({"name": k, "kind": "pressure-outlet"} for k in names)
    for i, part in enumerate(checked["parts"]):
        part["controls"] = {"pseudo_scale": 1 / (1 + i)}
        for r in part["records"]:
            r["mass_kg_s"].update(dict.fromkeys(names, 0))
            del r["liquid_temperature_k"], r["vapor_temperature_k"]
            r["temperature_k"] = {"feed": 290, "exhaust": 300}
    trends.series(checked, Path("."))
    assert list(charts["mass.png"]["y"]) + list(charts["mass-02.png"]["y"]) == [
        "feed",
        "exhaust",
        *names,
        "Net",
    ]
    np.testing.assert_equal(charts["ports.png"]["x"], [123, 126, 129])
    assert not charts["residual-target.png"]["contiguous"]
    assert set(charts["pressure.png"]["y"]) == {"feed", "exhaust"}
    assert charts["pseudo-time.png"]["y"]["Applied"] == [1] * 6 + [0.5] * 3
    assert {"time-step.png", "courant.png", "inner-iterations.png", "phase-history.png"}.isdisjoint(charts)
