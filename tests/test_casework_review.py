"""A composed offline review must replay only once and never take file names from metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

h5py = pytest.importorskip("h5py")
import test_casework_archive as factory
from auto_cfd import parser as main_parser
from auto_cfd_case import parser
from fluent_cfd.casework import replay, review
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.storage import signature


def cli(root, *opts):
    args = ["case", "review", str(root), *map(str, opts)]
    primary = main_parser(case_only=True).parse_args(args)
    portable = parser().parse_args(args)
    assert vars(primary) == vars(portable)
    return invoke(portable)


def source(tmp_path, monkeypatch):
    make = factory.cas

    def with_zone_ranges(*args, **kwargs):
        result = make(*args, **kwargs)
        with h5py.File(result, "r+") as f:
            topo = f["meshes/1/faces/zoneTopology"]
            topo["minId"] = [1, 2, 3]
            topo["maxId"] = [1, 2, 4]
            rings = f["meshes/1/faces/nodes/1"]
            rings.attrs["minId"], rings.attrs["maxId"] = [1], [4]
            st = f["settings"]
            text = st["Rampant Variables"][0]
            del st["Rampant Variables"]
            factory._string(
                st,
                "Rampant Variables",
                text.decode().replace("(rp-3d? . #f)", "(rp-3d? . #f) (rp-axi? . #f)"),
            )
        return result

    monkeypatch.setattr(factory, "cas", with_zone_ranges)
    return factory.fixture_run(tmp_path, monkeypatch)


def test_review_replays_once_per_operation_and_keeps_children_independent(tmp_path, monkeypatch):
    root, base = source(tmp_path, monkeypatch)
    calls = []
    read = replay.replay

    def counted(*args, **kwargs):
        calls.append(args[0])
        return read(*args, **kwargs)

    monkeypatch.setattr(replay, "replay", counted)
    dest = tmp_path / "审核 综合"
    common = ["--manifest-sha256", base["manifest_sha256"]]
    r = cli(
        root,
        *common,
        "--output",
        dest,
        "--no-plots",
        "--cell-csv",
        "--every",
        5,
        "--zone",
        "inlet",
        "--zone",
        "outlet",
        "--field",
        "pressure",
        "--source",
        "c0",
    )
    assert r["case_status"] == "completed" and r["summary"]["history_frames"] == 2
    assert calls == [root] and Path(r["index"]).is_file()
    html = (dest / "index.html").read_text("utf-8")
    for name in re.findall(r'href="([^"]+)"', html):
        assert (dest / name).is_file()
    assert "监测表" in html and "面区历史" in html
    assert r["review_sha256"] == signature(dest / "review.json")
    assert r["source_pinned"] and not r["solver_started"] and r["engineering_acceptance"] is None
    checked = cli(root, *common, "--verify", dest, "--review-sha256", r["review_sha256"])
    assert calls == [root, root] and checked["verified"] and checked["integrity"] == "pinned"
    assert checked["summary"] == r["summary"]
    with pytest.raises(ValueError, match="selection"):
        cli(root, "--verify", dest, "--every", 3)
    with pytest.raises(ValueError, match="did not select plots"):
        cli(root, "--verify", dest, "--regenerate-plots")
    (dest / "history" / "history.csv").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(root, "--verify", dest)


def test_includes_reproducible_figures(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    root, _ = source(tmp_path, monkeypatch)
    out = tmp_path / "figures"
    data = cli(
        root,
        "--output",
        out,
        "--zone",
        "inlet",
        "--field",
        "pressure",
        "--source",
        "c0",
        "--format",
        "svg",
        "--dpi",
        110,
    )
    assert data["summary"]["report_images"] >= 3 and data["summary"]["history_images"] == 1
    assert (out / "report" / "residuals.svg").is_file()
    assert cli(root, "--verify", out, "--regenerate-plots")["report_plot_check"] == "regenerated"
    assert cli(root, "--verify", out)["report_plot_check"] == "hashes_only"


@pytest.mark.parametrize(
    "change", ["file", "workbook", "overview", "digest", "schema", "location", "options", "extra"]
)
def test_rejects_altered_review_and_untrusted_options(tmp_path, monkeypatch, change):
    root, _ = source(tmp_path, monkeypatch)
    out = tmp_path / "out"
    cli(root, "--output", out, "--no-plots")
    m = out / "review.json"
    obj = json.loads(m.read_bytes())
    if change == "file":
        (out / "report" / "controls.csv").write_text("bad")
    elif change == "workbook":
        (out / "workbook" / "monitors.xlsx").write_bytes(b"bad")
    elif change == "overview":
        (out / "index.html").write_text("changed")
        obj["files"]["index.html"] = signature(out / "index.html")
    elif change == "digest":
        obj["files"]["index.html"] = None
    elif change == "schema":
        obj["schema"] = "invalid"
    elif change == "options":
        obj["selection"]["executable"] = "unexpected"
    elif change == "location":
        obj["files"]["../unrelated.csv"] = "a" * 64
    else:
        (out / "extra").mkdir()
    m.write_text(json.dumps(obj), "utf-8")
    with pytest.raises(ValueError):
        cli(root, "--verify", out)


def test_invalid_request_and_interrupted_export_leave_no_unusable_product(tmp_path, monkeypatch):
    root, _ = factory.fixture_run(tmp_path, monkeypatch)
    dest = tmp_path / "out"
    for opts in (
        ["--field", "pressure"],
        ["--no-plots", "--format", "pdf"],
        ["--phase", "vapor"],
        ["--review-sha256", "0" * 64],
        ["--every-seconds", 1],
        ["--no-plots", "--zone", "bad", "--field", "speed"],
    ):
        with pytest.raises(ValueError):
            cli(root, "--output", dest, *opts)
        assert not dest.exists()
    with pytest.raises(ValueError, match="outside"):
        cli(root, "--output", root / "review")
    stamps = review._input_stamps
    n = []

    def changed(checked):
        n.append(1)
        return stamps(checked) if len(n) == 1 else {}

    monkeypatch.setattr(review, "_input_stamps", changed)
    with pytest.raises(ValueError, match="changed"):
        cli(root, "--output", dest, "--no-plots")
    assert not dest.exists()
