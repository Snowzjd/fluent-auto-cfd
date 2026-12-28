"""Cross-frame consistency, physical clocks, color scales and offline gallery receipts."""

from __future__ import annotations

import csv
import json
import re

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from auto_cfd_case import parser
from fluent_cfd.casework import commands, frames
from fluent_cfd.casework.storage import signature
from test_casework_history import fixture, raw
from test_casework_review import source


def make(tmp_path):
    seq = []
    for i, (at, v) in enumerate(
        zip((0, 0.0002, 0.0006, 0.0007), (-50.0, 300.0, 2000.0, 20.0), strict=True)
    ):
        case, data = fixture(tmp_path, f"点 {i}", i * 19, step=5 * i, time=at)
        with h5py.File(data, "r+") as f:
            f["results/1/phase-1/cells/SV_P/1"][0] = v
        seq.append((case, data))
    return seq


def cli(*args):
    return commands.invoke(parser().parse_args(["case", "frames", *map(str, args)]))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_series_keeps_one_verified_section_and_one_scale(tmp_path, monkeypatch):
    pairs = make(tmp_path)
    digest = [[signature(p) for p in pair] for pair in pairs]
    old = frames.fields.geometry
    calls = []

    def trace(*a):
        calls.append(a[0])
        return old(*a)

    monkeypatch.setattr(frames.fields, "geometry", trace)
    out = tmp_path / "截面 对比"
    opts = [*raw(*pairs), "--field", "pressure", "--every", "2", "--csv", "--format", "svg", "--dpi", "102"]
    result = cli(*opts, "--output", out)
    assert calls == [pairs[0][0]]
    assert result["axis"] == "time_s" and result["normal"] == "xy"
    assert result["selected_frames"] == 3 and result["available_frames"] == 4
    assert result["scale"] == {"kind": "data", "min": -50.0, "max": 2000.0, "range": [-50.0, 2000.0]}
    assert not result["solver_started"] and result["source_status"] == "snapshots_only"
    observations = json.loads((out / "frames.json").read_bytes())
    assert [r["selected"] for r in observations["inventory"]] == [True, False, True, True]
    assert [r["step"] for r in observations["frames"]] == [0, 10, 15]
    assert [r["time_s"] for r in observations["frames"]] == [0, 0.0006, 0.0007]
    assert [r["image"] for r in observations["frames"]] == [f"frame-{i:04d}.png" for i in [1, 2, 3]]
    values = table(out / "frame-values.csv")
    assert [float(r["pressure"]) for r in values] == [-50.0, 2000.0, 20.0]
    assert [int(r["step"]) for r in values] == [0, 10, 15]
    assert len(table(out / "frame-summary.csv")) == 6
    html = (out / "index.html").read_text("utf-8")
    assert 'type="range"' in html and "统一色阶" in html and "等间隔浏览" in html
    assert (out / "section-history.svg").is_file()
    for name in re.findall(r'(?:href|src)="([^"]+)"', html):
        assert name == "#history" or (out / name).is_file()
    assert not any(p.is_dir() for p in out.iterdir())
    checked = cli(*opts, "--verify", out, "--frames-sha256", result["frames_sha256"])
    assert checked["integrity"] == "pinned" and checked["verified"]
    assert digest == [[signature(p) for p in pair] for pair in pairs]
    with pytest.raises(ValueError, match="selection"):
        cli(*opts, "--verify", out, "--range", "-50", "5000")
    (out / "frame-0001.svg").write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(*opts, "--verify", out)


@pytest.mark.parametrize("change", ["clock", "mesh", "boundary", "data"])
def test_change_in_any_source_even_skipped_frame_is_observed(tmp_path, change):
    pairs = make(tmp_path)
    out = tmp_path / "out"
    case, data = pairs[1]
    if change == "clock":
        pairs[1] = pairs[0]
    elif change == "mesh":
        with h5py.File(case, "r+") as f:
            f["meshes/1/nodes/coords/1"][1, 0] = 1.1
    elif change == "boundary":
        with h5py.File(case, "r+") as f:
            v = f["settings/Thread Variables"]
            v[0] = v[0].replace(b"speed (constant . 1.0)", b"speed (constant . 3.0)")
    else:
        with h5py.File(data, "r+") as f:
            del f["settings/Case File"]
    with pytest.raises(ValueError):
        cli(*raw(*pairs), "--field", "pressure", "--every", "10", "--output", out)
    assert not out.exists()


def test_repeated_case_and_streamline_overlay_never_switch_phase_silently(tmp_path):
    pairs = make(tmp_path)
    seq = [(pairs[0][0], d) for _, d in pairs[:2]]
    with h5py.File(seq[0][1], "r+") as f:
        f["results/1/phase-1/cells/SV_U/1"][0] = 0.0
    args = [*raw(*seq), "--field", "pressure", "--range", "-10", "100", "--streamlines", "--strict"]
    with pytest.raises(ValueError, match="phase"):
        cli(*args, "--velocity-phase", "mixture", "--output", tmp_path / "rejected")
    out = tmp_path / "out"
    r = cli(*args, "--output", out)
    assert not r["passed"] and r["status"] == "review_required"
    meta = json.loads((out / "frames.json").read_bytes())
    assert meta["scale"] == {"kind": "specified", "min": -50.0, "max": 300.0, "range": [-10.0, 100.0]}
    assert [e["streamlines"] for e in meta["frames"]] == [False, True]
    assert meta["frames"][0]["warnings"]
    assert (out / "frame-0001.png").exists()


@pytest.mark.parametrize(
    ("field", "bounds", "full", "kind", "expected"),
    [
        ("vof", [0.2, 0.3], False, "fraction", [0, 1]),
        ("vof", [0.2, 0.3], True, "data", [0.2, 0.3]),
        ("v", [0, 0], True, "constant", None),
        ("mass_transfer_raw", [-3, 2], False, "zero_centered", [-3, 3]),
        ("temperature", [300, np.nextafter(300.0, 301.0)], False, "roundoff", None),
    ],
)
def test_frame_color_limits(field, bounds, full, kind, expected):
    row = {"summary": dict(zip(("min", "max"), bounds, strict=True))}
    choice = frames._limits([row], dict(field=field, data_range=full, range=None))
    assert choice["kind"] == kind and choice["range"] == expected


@pytest.mark.parametrize(
    "opts",
    [
        ["--velocity-phase", "vapor"],
        ["--fraction", "nan"],
        ["--position-m", 0.5],
        ["--every", 0],
        ["--range", 1, 0],
        ["--field", "unknown"],
        ["--frames-sha256", "a" * 64],
    ],
)
def test_invalid_selector_fails_before_sampling(tmp_path, opts):
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        cli("absent", "--field", "pressure", *opts, "--output", out)
    assert not out.exists()


def test_archive_includes_accepted_clock_and_steady_iterations(tmp_path, monkeypatch):
    run, base = source(tmp_path, monkeypatch)
    out = tmp_path / "series"
    options = [run, "--manifest-sha256", base["manifest_sha256"], "--field", "speed", "--saved-only"]
    r = cli(*options, "--output", out)
    assert r["selected_frames"] == 1 and r["source_pinned"] and r["axis"] == "iteration"
    meta = json.loads((out / "frames.json").read_bytes())
    assert meta["source"]["type"] == "archive" and meta["frames"][0]["iteration"] == 2
    assert meta["frames"][0]["time_s"] is None and meta["scale"]["kind"] == "constant"
    with pytest.raises(ValueError, match="outside"):
        cli(*options, "--output", run / "bad")
