"""Measured sample and time-weighted statistics, coverage and reproducible tables."""

import csv
import json
import math

import numpy as np
import pytest

pytest.importorskip("h5py")

from auto_cfd_case import parser
from fluent_cfd.casework import commands, time_stats, workbook
from test_casework_history import fixture, raw
from test_casework_workbook import page, parse, run_data


def stats(t, x, window=None):
    return time_stats.Statistics("time_s", t, {"window_s": window}).row(x)


def test_nonuniform_ramp_plateau_and_linear_second_central_moment():
    r = stats([0.0, 1.0, 4.0], [0, 10, 10])
    assert r["sample_mean"] == pytest.approx(20 / 3)
    assert r["time_mean"] == pytest.approx(8.75)
    assert r["fluctuation_rms"] == pytest.approx(math.sqrt((100 / 3 + 300) / 4 - 8.75**2))
    assert (r["covered_s"], r["max_interval_s"], r["intervals"]) == (4, 3, 2)
    assert (r["minimum"], r["min_x"], r["maximum"], r["max_x"]) == (0, 0, 10, 1)
    assert r["coverage"] == 1


@pytest.mark.parametrize("offset,gain", [(0, 1), (1e12, 1), (-1e12, 1), (0, 1e-302), (0, 1e308)])
def test_fluctuation_scale_and_offset(offset, gain):
    r = stats([0.0, 2.0], [offset - gain, offset + gain])
    assert r["time_mean"] == offset
    assert r["fluctuation_rms"] / gain == pytest.approx(1 / math.sqrt(3))


def test_missing_intervals_and_no_window_endpoint_interpolation():
    r = stats([0.0, 1.0, 2.0, 4.0, 9.0], [0, None, 5, 8, 2], window=(0.0, 6.0))
    assert r["observations"] == 4 and r["valid"] == 3
    assert r["first_x"] == 0 and r["last_x"] == 4
    assert r["coverage"] == pytest.approx(1 / 3)
    assert r["time_mean"] == 6.5
    assert r["sample_mean"] == pytest.approx(13 / 3)
    for x in [[None, None, None], [1, None, 1], [None, 2, None]]:
        r = stats([1.2, 1.5, 1.9], x)
        assert r["time_mean"] is None and r["coverage"] == 0
    r = stats([0.1, 0.2, 0.1 + 0.2], [2, 4, 6], [0.2, 0.3])
    assert r["valid"] == 2 and r["time_mean"] == 5
    assert r["coverage"] == pytest.approx(1)


def test_steady_never_gets_a_physical_clock_and_large_iterations_remain_exact():
    i = 2**57
    r = time_stats.Statistics("iteration", [i, i + 1], {"window_s": None}).row([1, 10])
    assert r["time_mean"] is None and r["covered_s"] is None
    assert r["max_x"] == i + 1
    with pytest.raises(ValueError, match="transient"):
        time_stats.Statistics("iteration", [1, 2], {"window_s": [0, 1]})
    with pytest.raises(ValueError, match="observations"):
        stats([1.0, 4.0], [1, 2], [2.0, 3.0])


@pytest.mark.parametrize(
    "ticks,y",
    [
        ([1.0, 1.0], [1.0, 2.0]),
        ([2.0, 1.0], [1.0, 2.0]),
        ([0.0, 1.0], [0.0]),
        ([1.0, 2.0], [1.0, math.inf]),
        ([], []),
        ([0.0, math.nan], [1.0, 2.0]),
    ],
)
def test_invalid_inputs_refuse_to_be_summarized(ticks, y):
    with pytest.raises(ValueError):
        stats(ticks, y)


def cli(*args):
    return commands.invoke(parser().parse_args(["case", *map(str, args)]))


def test_saved_face_and_cell_history_statistics_and_recomputed_files(tmp_path):
    pytest.importorskip("matplotlib")
    files = [
        fixture(tmp_path, f"part{n}", n * 2, step=n, time=t, value=v)
        for n, (t, v) in enumerate([(0, 0), (1, 10), (4, 10)])
    ]
    for cmd, extra in [("history", ["--zone", "outlet"]), ("frames", ["--dpi", 96])]:
        root = tmp_path / cmd
        opts = [cmd, *raw(*files), *extra, "--field", "pressure", "--statistics"]
        result = cli(*opts, "--output", root)
        assert result["statistics"]["observations"] == 3
        with (root / "statistics.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if cmd == "history":
            assert float(rows[0]["time_mean"]) == pytest.approx(8.75)
            assert len(rows) == 1
        else:
            assert len(rows) == 3 and float(rows[0]["time_mean"]) == 12.0
        assert "时间平均" in (root / "index.html").read_text(encoding="utf-8")
        assert cli(*opts, "--verify", root)["verified"]
        with pytest.raises(ValueError):
            cli(*opts, "--stats-window-s", 1, 4, "--verify", root)
        (root / "statistics.csv").write_text("tamper")
        with pytest.raises(ValueError):
            cli(*opts, "--verify", root)


def test_excel_statistics_cover_full_monitor_history_independent_of_stride(tmp_path):
    run = run_data()
    obs = [r for p in run["parts"] for r in p["records"]]
    for r, t, v in zip(obs, [1.0, 2.0, 3.0, 5.0, 6.0], [0.0, 0.0, 20.0, 0.0, 0.0], strict=True):
        r["time_s"] = t
        r["temperature_k"]["in"] = v
    out = tmp_path / "monitors"
    opts = ["--stats-window-s", "2", "5"]
    meta = workbook.run(run, parse(out, 5, extra=opts))
    assert meta["rows"]["监测"] == 1 and meta["statistics"]["observations"] == 3
    sheet = page(out, 5)
    data = [dict(zip(sheet[1].values(), [row.get(k) for k in sheet[1]], strict=True)) for row in sheet[2:]]
    r = next(r for r in data if "静温" in r["物理量"])
    assert r["有效点数"] == 3 and r["最大值"] == 20 and r["最大值位置"] == 3
    assert r["时间加权平均"] == pytest.approx(10)
    assert r["有效点算术平均"] == pytest.approx(20 / 3)
    assert workbook.run(run, parse(out, 5, True, opts))["verified"]
    with pytest.raises(ValueError, match="statistics"):
        workbook.run(run, parse(out, 5, True, ["--statistics"]))
    assert json.loads((out / "workbook.json").read_bytes())["statistics"]["window_s"] == [2, 5]


@pytest.mark.parametrize("window", [("-1", "1"), ("0", "inf"), ("nan", "1"), ("0", "0"), ("3", "1")])
def test_window_validation(tmp_path, window):
    with pytest.raises(ValueError, match="--stats-window-s"):
        workbook.run(run_data(), parse(tmp_path / "bad", extra=["--stats-window-s", *window]))


def test_linear_statistics_invariant_to_refinement():
    rng = np.random.default_rng(951)
    x = np.r_[0, np.sort(rng.uniform(0, 1, size=4000)), 1]
    r = stats(x, 0.12 + 8.1 * x)
    assert r["time_mean"] == pytest.approx(4.17)
    assert r["fluctuation_rms"] == pytest.approx(8.1 / math.sqrt(12))
