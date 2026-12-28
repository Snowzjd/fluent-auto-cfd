"""No-solver table selection, uncertainty and plot replay checks."""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from auto_cfd_case import parser
from fluent_cfd.casework import commands, table_data, table_plots
from fluent_cfd.casework.storage import signature


def cli(table, *args):
    return commands.invoke(parser().parse_args(["case", "plot", str(table), *map(str, args)]))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.reader(src))


def test_quoted_report_table_keeps_clock_and_numerics(tmp_path):
    t, out = tmp_path / "个人 报表.out", tmp_path / "保存"
    t.write_text(
        '"Temp History"\n("Time Step" "T outlet [K]" "T inlet [K]" "flow-time")\n'
        "1 278.125 2.80000d2 0.0\n2 280 280 1D-4\n3\t285\t2.801d2\t5D-4\n",
        encoding="utf-8",
    )
    initial = signature(t)
    header = cli(t, "--list-columns")
    assert header["header_line"] == 2 and header["delimiter"] == "space"
    assert header["columns"] == ["Time Step", "T outlet [K]", "T inlet [K]", "flow-time"]
    assert header["sha256"] is None
    opt = [
        "--x",
        "flow-time",
        "--time-s",
        "--y",
        "T inlet [K]",
        "--y",
        "T outlet [K]",
        "--combine",
        "--format",
        "pdf",
        "--format",
        "svg",
        "--sha256",
        initial,
    ]
    result = cli(t, *opt, "--output", out)
    stats = result["series"]["T outlet [K]"]["statistics"]
    assert result["rows"] == 3 and stats["valid"] == 3
    assert stats["time_mean"] == pytest.approx((279.0625 + 282.5 * 4) / 5)
    assert stats["max_x"] == 0.0005
    assert rows(out / "observations.csv")[1] == ["3", "0.0", "280.0", "278.125"]
    assert rows(out / "statistics.csv")[1][1] == "time_s"
    assert (out / "plot-001.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "plot-001.svg").is_file()
    assert not (out / "plot-002.png").exists()
    verified = cli(t, *opt, "--verify", out, "--plot-sha256", result["plot_sha256"])
    assert verified["integrity"] == "pinned" and verified["verified"]
    assert signature(t) == initial and not verified["solver_started"]
    with pytest.raises(ValueError, match="original chart"):
        cli(t, *opt, "--dpi", 250, "--verify", out)
    with pytest.raises(ValueError, match="SHA-256"):
        cli(t, *opt, "--verify", out, "--plot-sha256", "0" * 64)
    (out / "plot-001.svg").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(t, *opt, "--verify", out)


def test_csv_row_filter_avoids_joining_zones_and_missing_values(tmp_path):
    t = tmp_path / "series.csv"
    t.write_text(
        'time,zone,metric,"flux, SI",speed\n'
        "0,a,max,-5,N/A\n0,b,max,-4,N/A\n0,b,min,-70,N/A\n"
        "1,b,max,1,0\n2,b,max,NaN,0.3\n3,b,max,5,0.4\n4,b,max,40,\n",
        encoding="utf-8-sig",
    )
    args = ["--x", "time", "--time-s", "--y", "flux, SI", "--y", "speed"]
    with pytest.raises(ValueError, match="--where"):
        cli(t, *args, "--output", tmp_path / "mixed")
    out = tmp_path / "filtered"
    res = cli(
        t,
        *args,
        "--where",
        "zone",
        "b",
        "--where",
        "metric",
        "max",
        "--stats-window-s",
        "0",
        "3",
        "--strict",
        "--output",
        out,
    )
    assert res["rows"] == 5
    assert not res["passed"] and res["status"] == "review_required"
    assert len(res["plots"]) == 2
    s = res["series"]["flux, SI"]["statistics"]
    assert (s["valid"], s["observations"], s["coverage"]) == (3, 4, pytest.approx(1 / 3))
    assert s["time_mean"] == pytest.approx(-1.5) and s["maximum"] == 5.0
    observed = rows(out / "observations.csv")
    assert observed[1][0] == "3" and observed[-1][2] == "40.0" and observed[3][2] == ""
    assert json.loads((out / "plot.json").read_text("utf8"))["table"]["total_rows"] == 7


@pytest.mark.parametrize(
    ("sep", "kind", "encoding"),
    [("\t", "tab", "utf-16"), (";", "semicolon", "gb18030"), (",", "comma", "utf-8-sig")],
)
def test_discovery_correct_delimiters_and_encoding(tmp_path, sep, kind, encoding):
    path = tmp_path / "monitor.txt"
    path.write_text(f"# monitored\n坐标{sep}温度\n-1{sep}1\n0{sep}2\n", encoding=encoding)
    opt = ["--encoding", "gb18030"] if encoding == "gb18030" else []
    header = cli(path, *opt, "--list-columns")
    assert header["columns"] == ["坐标", "温度"] and header["delimiter"] == kind


def test_signed_coordinate_and_untrusted_names_are_data(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text(
        "source_line,=SUM(A2),<img 源>,中文\n-2,1,2,1\n-0.125,3,4,3\n0.2,5,4,2\n", encoding="utf-8"
    )
    out = tmp_path / "gallery"
    result = cli(
        path,
        "--x",
        "source_line",
        "--y",
        "=SUM(A2)",
        "--y",
        "<img 源>",
        "--y",
        "中文",
        "--combine",
        "--output",
        out,
    )
    assert result["series"]["中文"]["statistics"]["max_x"] == -0.125
    assert result["series"]["中文"]["statistics"]["time_mean"] is None
    assert rows(out / "observations.csv")[0][:3] == ["_source_line", "source_line", "'=SUM(A2)"]
    html = (out / "index.html").read_text("utf8")
    assert "<img 源>" not in html and "&lt;img 源&gt;" in html and "中文" in html
    (out / "unlisted").write_bytes(b"hello")
    with pytest.raises(ValueError, match="inventory"):
        cli(
            path,
            "--x",
            "source_line",
            "--y",
            "=SUM(A2)",
            "--y",
            "<img 源>",
            "--y",
            "中文",
            "--combine",
            "--verify",
            out,
        )


@pytest.mark.parametrize(
    ("body", "options", "error"),
    [
        ("t,y\n0,1\n0,2", "", "increase"),
        ("t,y\n0.00,1\n1,2,3", "", "width"),
        ("t,y\n0.00,1\n1,error", "", "finite"),
        ("t,y\n0.00,1\n1,inf", "", "finite"),
        ("t,y\nnan,1", "", "finite"),
        ("t,y\n-1,2", "--time-s", "Negative clock"),
        ("t,y\n0,-1", "--log-y", "Negative"),
        ("t,y\n0,0", "--where y 1", "No observations"),
        ("t,y\n0,1", "--where y 1 --where y 2", "only once"),
        ("t,y\n0,1", "--where z 1", "Unknown column"),
        ("t,y\n0,1", "--stats-window-s 0 1", "time-s"),
        ("t,y\n0,1", "--time-s --stats-window-s 1 2", "No saved"),
        ("t,y\n0,1", "--y t", "distinct"),
        ("t,y\n0,1", "--combine", "at least two"),
        ("t,y\n0,1", "--plot-sha256 a", "requires"),
        ("t,t\n0,1", "", "column names"),
        ('"name"\n', "", "No table header"),
        ("t,y\n0,1\n1,2\n3", "", "width"),
        ("1 2\n0 1", "", "column names"),
        ('t,y\n2,"broken', "", "quoted"),
        ("t,\x00y\n2,3", "", "Invalid"),
    ],
)
def test_reject_ambiguous_or_inapplicable_tables_without_delivery(tmp_path, body, options, error):
    f = tmp_path / "input"
    f.write_text(body, encoding="utf8")
    with pytest.raises(ValueError, match=error):
        cli(f, "--x", "t", "--y", "y", *options.split(), "--output", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_header_only_does_not_parse_numeric_rows_and_refuses_mixed_options(tmp_path):
    f = tmp_path / "table"
    f.write_text("i,value\n1,2,3\n", encoding="utf8")
    assert cli(f, "--list-columns")["columns"] == ["i", "value"]
    with pytest.raises(ValueError, match="header only"):
        cli(f, "--list-columns", "--x", "i")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(f, "--list-columns", "--sha256", "a" * 64)


def test_change_during_parse_rejected(tmp_path, monkeypatch):
    f = tmp_path / "input"
    f.write_text("t,y\n1,2\n", encoding="utf8")
    original = table_data.read

    def changing(*args, **kwargs):
        value = original(*args, **kwargs)
        f.write_text("t,y\n1,2\n2,3\n", encoding="utf8")
        return value

    monkeypatch.setattr(table_plots.table_data, "read", changing)
    with pytest.raises(ValueError, match="changed"):
        cli(f, "--x", "t", "--y", "y", "--output", tmp_path / "out")


def test_label_override_is_literal_and_does_not_change_values(tmp_path):
    table = tmp_path / "a.csv"
    table.write_text("x,signal,rate\n0,1,0.5\n1,2,1.25\n", encoding="utf8")
    out = tmp_path / "frame"
    result = cli(
        table,
        "--x",
        "x",
        "--y",
        "signal",
        "--x-label",
        "Length [mm]",
        "--y-label",
        "T [K]",
        "--title",
        "Mean $T$ <series>",
        "--format",
        "svg",
        "--output",
        out,
    )
    assert result["series"]["signal"]["statistics"]["maximum"] == 2
    assert "Mean $T$ &lt;series&gt;" in (out / "index.html").read_text("utf8")
    svg = (out / "plot-001.svg").read_text("utf8")
    assert all(v in svg for v in ("Mean $T$ &lt;series&gt;", "T [K]", "Length [mm]"))
    with pytest.raises(ValueError, match="plain label"):
        cli(table, "--x", "x", "--y", "signal", "--title", "超" * 23, "--output", tmp_path / "long")


def test_padding_missing_fields_and_adaptive_clock(tmp_path):
    f = tmp_path / "input.tsv"
    f.write_text("x\ty\tz\n0\t\t1\n1\t-2\t\n3\t4\t\n", encoding="utf8")
    result = cli(
        f, "--x", "x", "--y", "y", "--y", "z", "--time-s", "--combine", "--output", tmp_path / "out"
    )
    assert result["series"]["y"]["statistics"]["time_mean"] == 1
    assert result["series"]["z"]["missing"] == 2


def test_fixed_width_title_and_tab_separators_do_not_damage_report_name(tmp_path):
    f = tmp_path / "table.out"
    f.write_text(
        '"name"\n( "Time Step"    "wall A, [W]"   "pos" )\n(1 12.25 0.01)\n(2 43 0.02)\n', encoding="utf8"
    )
    meta, (_, values) = table_data.read(
        f,
        "auto",
        "auto",
        {"x": "Time Step", "y": ["wall A, [W]"], "time_s": False, "log_y": False, "where": {}},
    )
    assert meta["columns"] == ["Time Step", "wall A, [W]", "pos"]
    assert values["wall A, [W]"].tolist() == [12.25, 43]
