"""Long-form monitor tables with mixed clocks and independent provenance."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from fluent_cfd.casework import table_data, trends
from fluent_cfd.casework.storage import signature
from test_casework_table_plots import cli, rows


def sample(tmp_path):
    p = tmp_path / "observations.csv"
    p.write_text(
        "t,zone,phase,temp,drop\n"
        "0,left,water,300,5\n"
        "0.5,right,water,290,1\n"
        "1,left,water,302,4\n"
        "1,left,gas,800,0\n"
        "1.5,right,water,294,2\n"
        "2.5,right,water,298,3\n"
        "4,left,water,308,1\n",
        encoding="utf8",
    )
    return p


def test_independent_clocks_never_use_interpolated_or_unrelated_values(tmp_path, monkeypatch):
    src = sample(tmp_path)
    before = signature(src)
    dest = tmp_path / "plots"
    flags = [
        "--x",
        "t",
        "--time-s",
        "--y",
        "temp",
        "--y",
        "drop",
        "--group-by",
        "zone",
        "--where",
        "phase",
        "water",
        "--format",
        "pdf",
        "--format",
        "svg",
        "--strict",
    ]
    calls = []
    trace = trends._trace

    def record(ax, x, y, breaks, style, label, log):
        calls.append((label, x.tolist(), y.tolist()))
        return trace(ax, x, y, breaks, style, label, log)

    monkeypatch.setattr(trends, "_trace", record)
    result = cli(src, *flags, "--output", dest)
    assert result["rows"] == 6 and result["passed"] and signature(src) == before
    assert calls == [
        ("G1 · left", [0.0, 1.0, 4.0], [300, 302, 308]),
        ("G2 · right", [0.5, 1.5, 2.5], [290, 294, 298]),
        ("G1 · left", [0.0, 1.0, 4.0], [5, 4, 1]),
        ("G2 · right", [0.5, 1.5, 2.5], [1, 2, 3]),
    ]
    assert [p["column"] for p in result["plots"]] == ["temp", "drop"]
    for ext in ("png", "pdf", "svg"):
        assert (dest / ("plot-002." + ext)).stat().st_size > 1000
    left, right = result["series"]["Y1-G1"], result["series"]["Y1-G2"]
    assert left["statistics"]["time_mean"] == pytest.approx(304)
    assert right["statistics"]["time_mean"] == pytest.approx(294)
    assert left["statistics"]["covered_s"] == 4 and right["statistics"]["covered_s"] == 2
    table = rows(dest / "observations.csv")
    assert table[0] == ["source_line", "group_id", "zone", "t", "temp", "drop"]
    assert [int(r[0]) for r in table[1:]] == [2, 3, 4, 6, 7, 8]
    assert [r[1] for r in table[1:]] == ["G1", "G2", "G1", "G2", "G2", "G1"]
    with (dest / "statistics.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = list(csv.DictReader(f))
    assert [(r["group:zone"], r["requested_from"], r["requested_to"]) for r in summary[:2]] == [
        ("left", "0.0", "4.0"),
        ("right", "0.5", "2.5"),
    ]
    verify = [*flags, "--verify", dest, "--plot-sha256", result["plot_sha256"]]
    assert cli(src, *verify)["verified"]
    assert "各组保留原始横坐标" in (dest / "index.html").read_text("utf8")
    with pytest.raises(ValueError, match="original chart options"):
        cli(src, "--x", "t", "--y", "temp", "--group-by", "phase", "--verify", dest)
    (dest / "observations.csv").write_bytes(b"forged")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(src, *verify)


def test_group_keys_keep_order_and_mark_unobserved_windows(tmp_path):
    src = sample(tmp_path)
    out = tmp_path / "out"
    args = [
        "--x",
        "t",
        "--time-s",
        "--y",
        "temp",
        "--group-by",
        "zone",
        "--group-by",
        "phase",
        "--stats-window-s",
    ]
    r = cli(src, *args, 1.4, 2.6, "--strict", "--output", out)
    assert r["status"] == "review_required" and not r["passed"]
    assert len(r["series"]) == 3
    single = r["series"]["Y1-G3"]
    assert single["group"] == {"zone": "left", "phase": "gas"} and single["samples"] == 1
    assert single["statistics"]["valid"] == 0 and single["statistics"]["first_x"] is None
    assert single["statistics"]["time_mean"] is None and single["statistics"]["coverage"] == 0
    right = r["series"]["Y1-G2"]["statistics"]
    assert right["coverage"] == pytest.approx(1 / 1.2) and right["time_mean"] == pytest.approx(296)
    assert "没有观测点" in (out / "index.html").read_text("utf8")
    assert len(rows(out / "observations.csv")) == 8
    with pytest.raises(ValueError, match="No saved observations"):
        cli(src, *args, 5, 6, "--output", tmp_path / "none")
    assert not (tmp_path / "none").exists()


def test_large_common_clock_shift_and_missing_values_keep_their_own_sample_positions(tmp_path, monkeypatch):
    src = tmp_path / "data.csv"
    t = 1e10
    src.write_text(
        "x,g,y\n"
        + "\n".join(
            f"{t + i},{g},{y}"
            for i, g, y in [(0, "A", 1), (3, "B", 0), (5, "A", "NaN"), (7, "B", 2), (9, "A", 3)]
        ),
        encoding="utf8",
    )
    seen = {}
    trace = trends._trace

    def capture(ax, x, y, breaks, style, label, log):
        seen[label] = (x, y)
        return trace(ax, x, y, breaks, style, label, log)

    monkeypatch.setattr(trends, "_trace", capture)
    r = cli(
        src, "--x", "x", "--y", "y", "--time-s", "--group-by", "g", "--log-y", "--output", tmp_path / "plot"
    )
    assert r["status"] == "review_required"
    assert seen["G1 · A"][0].tolist() == [0, 5, 9] and np.isnan(seen["G1 · A"][1][1])
    assert seen["G2 · B"][0].tolist() == [3, 7]
    assert r["series"]["Y1-G1"]["statistics"]["covered_s"] == 0
    assert r["series"]["Y1-G2"]["statistics"]["max_x"] == t + 7


def test_long_or_untrusted_group_names_are_escaped_and_reversible(tmp_path):
    src = tmp_path / "source.csv"
    names = ["</script><img src=x>", "=1+2", "＠formula", "z" * 130]
    src.write_text("source_line,group_id,y\n" + "\n".join(f"1,{v},2" for v in names), encoding="utf8")
    out = tmp_path / "out"
    r = cli(src, "--x", "source_line", "--y", "y", "--group-by", "group_id", "--output", out)
    assert r["series"]["Y1-G4"]["key"] == "G4"
    assert names[0] not in (out / "index.html").read_text("utf8")
    data = json.loads((out / "plot.json").read_bytes())
    assert [g["group_id"] for g in data["table"]["groups"]] == names
    obs = rows(out / "observations.csv")
    assert obs[0] == ["_source_line", "_group_id", "group_id", "source_line", "y"]
    assert obs[2][2] == "'=1+2" and obs[3][2] == "'＠formula"
    assert rows(out / "statistics.csv")[2][2] == "'=1+2"


@pytest.mark.parametrize(
    ("more", "error"),
    [
        (["--group-by", "t"], "distinct label"),
        (["--group-by", "temp"], "distinct label"),
        (["--group-by", "zone", "--group-by", "zone"], "distinct label"),
        (["--group-by", "zone", "--where", "zone", "left"], "distinct label"),
        (["--group-by", "zone", "--combine"], "Omit --combine"),
        (["--group-by", "unknown"], "Unknown column"),
        (["--group-by", "zone"], "line 5 in group"),
    ],
)
def test_ambiguous_group_selection_leaves_no_artifacts(tmp_path, more, error):
    src = sample(tmp_path)
    with pytest.raises(ValueError, match=error):
        cli(src, "--x", "t", "--y", "temp", *more, "--output", tmp_path / "charts")
    assert not (tmp_path / "charts").exists()


def test_bad_labels_and_group_budget_fail_before_rendering(tmp_path, monkeypatch):
    src = sample(tmp_path)
    with pytest.raises(ValueError, match="header only"):
        cli(src, "--list-columns", "--group-by", "zone")
    args = ["--x", "t", "--y", "temp", "--group-by", "zone", "--output", tmp_path / "charts"]
    monkeypatch.setattr(table_data, "_MAX_GROUPS", 1)
    with pytest.raises(ValueError, match="Choose categorical"):
        cli(src, *args)
    src.write_text("t,zone,temp\n1,,302", encoding="utf8")
    with pytest.raises(ValueError, match="group label at line 2"):
        cli(src, *args)
    assert not (tmp_path / "charts").exists()


def test_wide_legend_wrapping_and_pagination(tmp_path):
    assert all(len(s) <= 11 for s in trends._label_lines("中文监测曲线" * 4))
    src = tmp_path / "many.csv"
    src.write_text(
        "t,g,y\n" + "\n".join(f"{i},{j},{i + j}" for i in range(2) for j in range(15)), encoding="utf8"
    )
    r = cli(src, "--x", "t", "--y", "y", "--group-by", "g", "--output", tmp_path / "many")
    assert len(r["series"]) == 15 and len(r["plots"][0]["files"]) == 2
    assert r["series"]["Y1-G15"]["statistics"]["sample_mean"] == 14.5
