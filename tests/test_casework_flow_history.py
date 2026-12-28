"""Directional evidence over saved frames, including unequal spacing and zero flux."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import test_casework_archive as factory
from auto_cfd_case import parser
from fluent_cfd.casework import (
    commands,
    face_directions,
    surfaces,
)
from fluent_cfd.casework.storage import signature
from test_casework_history import fixture, raw
from test_casework_review import cli as review
from test_casework_review import source as archive


def inputs(tmp_path, fluxes, ticks=None):
    pairs = []
    for i, flux in enumerate(fluxes):
        c, d = fixture(
            tmp_path, f"step-{i}", i * 2, step=(i if ticks else None), time=(ticks[i] if ticks else None)
        )
        with h5py.File(d, "r+") as f:
            # Positive on this boundary means inward. Native SV_FLUX has the opposite sign.
            f["results/1/phase-1/faces/SV_FLUX/1"][2:] = -np.asarray(flux)
        pairs.append((c, d))
    return raw(*pairs)


def run(pairs, *flags):
    cli = ["case", "history", *pairs, "--zone", "walls", "--field", "pressure", *map(str, flags)]
    return commands.invoke(parser().parse_args(cli))


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_inward_area_detected_despite_net_outflow_and_integrated_at_real_times(tmp_path):
    pairs = inputs(tmp_path, [(1, -3), (3, -5), (0, -1)], [0, 1, 4])
    target = tmp_path / "output"
    options = ["--field", "mass_flow", "--directions", "--statistics"]
    result = run(pairs, *options, "--output", target)
    assert result["frames"] == 3 and result["series"] == 2
    (record,) = result["directions"]["zones"]
    assert "tracking" not in record and record["unit"] == "kg/(m s)"
    assert record["direction"] == "inward_positive"
    summary = record["summary"]
    assert summary["positive_samples"] == summary["mixed_samples"] == summary["mixed_net_negative"] == 2
    assert summary["negative_samples"] == 3 and summary["positive_rate"]["max_x"] == 1
    assert summary["positive_measure_fraction"]["max"] == pytest.approx(0.5)
    estimate = summary["trapezoidal_estimate"]
    assert estimate["unit"] == "kg/m" and estimate["covered_s"] == 4 and estimate["largest_gap_s"] == 3
    assert estimate["positive_mass"] == pytest.approx(6.5)
    assert estimate["negative_mass_abs"] == pytest.approx(13)
    assert estimate["net_signed_mass"] == pytest.approx(-6.5)
    csvdata = rows(target / "flow-directions.csv")
    assert len(csvdata) == 3 and len(rows(target / "history.csv")) == 6
    assert [float(r["net_signed_rate"]) for r in csvdata] == [-2, -2, -1]
    assert (
        float(csvdata[0]["positive_gross_fraction"]) == 0.25
        and float(csvdata[0]["positive_measure_fraction"]) == 0.5
    )
    assert "净流出且存在局部流入" in (target / "index.html").read_text("utf8")
    assert run(pairs, *options, "--verify", target, "--history-sha256", result["history_sha256"])[
        "verified"
    ]


def test_window_controls_summary_while_face_tracking_retains_complete_history(tmp_path):
    pairs = inputs(tmp_path, [(1, -1), (-3, 0), (0, 2), (4, -2)], [0, 1, 4, 6])
    out = tmp_path / "track"
    args = ["--track-faces", "--stats-window-s", 1, 4]
    r = run(pairs, *args, "--output", out)
    (record,) = r["directions"]["zones"]
    assert record["summary"]["observations"] == 2 and record["summary"]["mixed_samples"] == 0
    assert record["summary"]["trapezoidal_estimate"]["covered_s"] == 3
    track = record["tracking"]
    assert track["frames"] == 4 and track["both_signs"] == {"faces": 2, "measure_fraction": 1.0}
    assert track["adjacent_opposite"]["faces"] == 2
    a, b = rows(out / track["file"])
    assert (a["face_id"], b["face_id"]) == ("3", "4")
    assert [
        a[k] for k in ("positive_count", "negative_count", "zero_count", "adjacent_opposite_signs")
    ] == ["2", "1", "1", "1"]
    assert [
        b[k] for k in ("positive_count", "negative_count", "zero_count", "adjacent_opposite_signs")
    ] == ["1", "2", "1", "1"]
    assert float(b["min_signed_rate"]) == -2 and float(a["max_signed_rate"]) == 4
    assert (out / track["file"]).read_bytes().startswith(b"\xef\xbb\xbf")
    assert run(pairs, *args, "--verify", out)["verified"]
    (out / track["file"]).write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        run(pairs, *args, "--verify", out)


def test_balance_tolerance_zero_flux_and_no_implicit_time_on_steady(tmp_path):
    p = inputs(tmp_path, [(0, 0), (1, -1 - 1e-14), (2, 0)])
    out = tmp_path / "balance"
    r = run(p, "--directions", "--output", out)
    s = r["directions"]["zones"][0]["summary"]
    assert s["mixed_net_near_zero"] == 1 and not s["mixed_net_negative"]
    assert s["zero_gross_samples"] == 1 and "trapezoidal_estimate" not in s
    zero, balanced, _ = rows(out / "flow-directions.csv")
    assert not zero["positive_gross_fraction"] and zero["negative_rate_abs"] == "0.0"
    assert balanced["net_near_zero"] == "1"
    assert r["axis"] == "iteration" and r["status"] == "recorded"
    assert not list(out.glob("flow-*-faces.csv"))


def test_zero_between_saved_signs_does_not_become_an_adjacent_flip(tmp_path):
    p = inputs(tmp_path, [(1, 0), (0, 0), (-1, 0)])
    out = tmp_path / "track"
    r = run(p, "--track-faces", "--output", out)
    tracker = r["directions"]["zones"][0]["tracking"]
    assert tracker["both_signs"]["faces"] == tracker["always_zero"]["faces"] == 1
    assert not tracker["adjacent_opposite"]["faces"]


def test_rates_projection_and_titles_under_plot_replay(tmp_path):
    pytest.importorskip("matplotlib")
    pairs = inputs(tmp_path, [(-1, 3), (4, -1)])
    out = tmp_path / "pics"
    flags = ["--track-faces", "--plots", "--format", "svg", "--format", "pdf"]
    r = run(pairs, *flags, "--output", out)
    assert len(r["images"]) == 5 and len(set(r["images"])) == 5
    assert r["directions"]["zones"][0]["tracking"]["display"] == "edges"
    for name in r["images"]:
        for ext in (".png", ".svg", ".pdf"):
            assert (out / name).with_suffix(ext).stat().st_size > 500
    assert run(pairs, *flags, "--verify", out, "--history-sha256", r["history_sha256"])["verified"]


def test_derived_scalar_still_uses_native_flux_and_just_one_read_per_frame(tmp_path, monkeypatch):
    p = inputs(tmp_path, [(1, -2), (-3, 4)])
    count = []
    reducer = surfaces._reduce

    def track(*args, **kwargs):
        count.append(args[1].name)
        return reducer(*args, **kwargs)

    monkeypatch.setattr(surfaces, "_reduce", track)
    r = run(p, "--source", "c0", "--field", "u", "--track-faces", "--output", tmp_path / "zone")
    assert count == ["walls", "walls"]
    assert r["directions"]["zones"][0]["summary"]["positive_rate"]["max"] == 4.0


@pytest.mark.parametrize("mode", ["--directions", "--track-faces"])
def test_missing_flux_blocks_directions_but_keeps_standard_scalar_history(tmp_path, mode):
    p = inputs(tmp_path, [(1, -2), (-3, 4)])
    with h5py.File(p[-1], "r+") as f:
        del f["results/1/phase-1/faces/SV_FLUX"]
    out = tmp_path / "fail"
    with pytest.raises(ValueError, match="native mass flow"):
        run(p, mode, "--output", out)
    assert not out.exists()
    r = run(p, "--output", tmp_path / "ok")
    assert "directions" not in r


def test_face_tracking_budget_and_block_validation(tmp_path, monkeypatch):
    p = inputs(tmp_path, [(1, 0), (-1, 0)])
    out = tmp_path / "large"
    monkeypatch.setattr(face_directions, "_MAX_BYTES", 32)
    with pytest.raises(ValueError, match="retained arrays"):
        run(p, "--track-faces", "--output", out)
    assert not out.exists()
    assert run(p, "--directions", "--output", tmp_path / "summary")["status"] == "recorded"


def test_repeated_or_incomplete_tracked_blocks_fail_closed():
    f = face_directions.FaceDirections(False)
    zone = surfaces._Zone(10, "test", "wall", 12, 15)
    args = (zone, np.array([12]), np.array([[1.0, 0.0]]), np.array([1.0]), np.array([2.0]), None, None)
    f.accept(*args)
    with pytest.raises(ValueError, match="identities"):
        f.accept(*args)
    with pytest.raises(ValueError, match="Incomplete"):
        f.finish_frame(["test"])


def test_review_optional_tracking_is_bound_to_reproducible_selection(tmp_path, monkeypatch):
    generate = factory.dat

    def include_flux(*args, **kwargs):
        data = generate(*args, **kwargs)
        with h5py.File(data, "r+") as f:
            group = f.require_group("results/1/phase-1/faces")
            factory._vector(group, "SV_FLUX/1", [-0.25, 0.25, 0.0, 0.0])
        return data

    monkeypatch.setattr(factory, "dat", include_flux)
    root, _ = archive(tmp_path, monkeypatch)
    out = tmp_path / "review"
    result = review(
        root, "--no-plots", "--zone", "outlet", "--field", "mass_flow", "--track-faces", "--output", out
    )
    assert result["review_sha256"] == signature(out / "review.json")
    assert "history/flow-directions.csv" in (out / "index.html").read_text("utf8")
    opts = json.loads((out / "review.json").read_bytes())["selection"]
    assert opts["directions"] and opts["track_faces"]
    assert review(root, "--verify", out, "--review-sha256", result["review_sha256"])["verified"]
    with pytest.raises(ValueError, match="selectors"):
        review(root, "--directions", "--output", tmp_path / "nozone")
