"""The interactive inspection page must never invent samples or confuse source lines."""

from __future__ import annotations

import base64
import json
import re

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from fluent_cfd.casework import table_view, viewer_payload
from test_casework_group_charts import sample
from test_casework_table_plots import cli, rows


def payload(folder):
    body = (folder / "chart-view.html").read_text(encoding="utf8")
    (raw,) = re.findall(r'id="payload">([^<]+)</script>', body)
    assert "%%TABLE%%" not in body and "connect-src 'none'" in body
    assert not any(k in body for k in ["fetch(", "innerHTML", "document.write(", "eval(", "<script src"])
    return json.loads(raw)


def decode(value, dtype="<f8"):
    return np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype)


def test_grouped_viewer_preserves_row_order_and_has_no_inserted_gaps(tmp_path):
    src = sample(tmp_path)
    out = tmp_path / "view"
    args = [
        "--x",
        "t",
        "--time-s",
        "--y",
        "temp",
        "--y",
        "drop",
        "--where",
        "phase",
        "water",
        "--group-by",
        "zone",
        "--stats-window-s",
        1,
        3,
        "--viewer",
    ]
    result = cli(src, *args, "--output", out)
    assert result["viewer"] == "chart-view.html" and result["viewer"] in (out / "index.html").read_text(
        "utf8"
    )
    page = payload(out)
    assert page["count"] == 6 and page["groups"] == [["zone = left"], ["zone = right"]]
    assert page["window"] == [1.0, 3.0] and page["clock"] and not page["log"]
    assert page["where"] == {"phase": "water"} and page["fields"] == ["temp", "drop"]
    assert decode(page["ids"], "<u4").tolist() == [0, 1, 0, 1, 1, 0]
    assert decode(page["lines"]).tolist() == [2, 3, 4, 6, 7, 8]
    assert decode(page["x"]).tolist() == [0, 0.5, 1, 1.5, 2.5, 4]
    assert decode(page["y"][0]).tolist() == [300, 290, 302, 294, 298, 308]
    assert decode(page["y"][1]).tolist() == [5, 1, 4, 2, 3, 1]
    check = [*args, "--verify", out, "--plot-sha256", result["plot_sha256"]]
    assert cli(src, *check)["verified"]
    (out / "chart-view.html").write_bytes(b"stale")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(src, *check)


def test_wide_log_table_preserves_zero_missing_gaps_and_literal_text(tmp_path):
    src = tmp_path / "table.csv"
    src.write_text("# comment\nt,y,</script>\n1,1,0\n\n4,,3\n5,2,1e-14", encoding="utf8")
    out = tmp_path / "out"
    cli(
        src,
        "--x",
        "t",
        "--y",
        "y",
        "--y",
        "</script>",
        "--log-y",
        "--combine",
        "--viewer",
        "--title",
        "<b>View</b>",
        "--output",
        out,
    )
    data = payload(out)
    assert data["combine"] and data["log"] and data["groups"] == [] and data["ids"] is None
    assert data["fields"] == ["y", "</script>"] and data["title"] == "<b>View</b>"
    assert "<b>View</b>" not in (out / "chart-view.html").read_text("utf8")
    assert np.isnan(decode(data["y"][0])[1]) and decode(data["y"][1]).tolist() == [0, 3, 1e-14]
    assert decode(data["lines"]).tolist() == [3, 5, 6]
    assert [int(r[0]) for r in rows(out / "observations.csv")[1:]] == [3, 5, 6]


def test_no_viewer_by_default_and_budget_is_atomic(tmp_path, monkeypatch):
    src = sample(tmp_path)
    out = tmp_path / "small"
    flags = ["--x", "t", "--y", "drop", "--group-by", "zone", "--where", "phase", "water"]
    r = cli(src, *flags, "--output", out)
    assert "viewer" not in r and not (out / "chart-view.html").exists()
    with pytest.raises(ValueError, match="header only"):
        cli(src, "--list-columns", "--viewer")
    monkeypatch.setattr(table_view, "_MAX_BYTES", 65)
    monkeypatch.setattr(viewer_payload, "encode", lambda *_: pytest.fail("over budget"))
    with pytest.raises(ValueError, match="96 MiB"):
        cli(src, *flags, "--viewer", "--output", tmp_path / "large")
    assert not (tmp_path / "large").exists()


def test_template_requires_exact_marker(tmp_path):
    path = tmp_path / "must-not-exist.html"
    with pytest.raises(ValueError, match="Incomplete viewer template"):
        viewer_payload.write(path, "table_view.html", "%%POINTS%%", {})
    assert not path.exists()
