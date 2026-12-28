"""All-cell geometry, weighted statistics and comparisons on independent input pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from auto_cfd import parser
from auto_cfd_case import parser as portable
from fluent_cfd.casework import cell_stats, cell_zones, field_pair
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.storage import signature
from test_casework_probe import pair
from test_casework_slices import _brick, _csv


def cli(files, *args, factory=parser):
    return invoke(
        factory().parse_args(
            ["case", "cells", "--case", str(files[0]), "--data", str(files[1]), *map(str, args)]
        )
    )


def two(tmp_path):
    a = pair(tmp_path)
    sub = tmp_path / "prior"
    sub.mkdir()
    b = pair(sub)
    with h5py.File(b[1], "r+") as f:
        f["results/1/phase-1/cells/SV_P/1"][0] = 14.5
        f["results/1/phase-1/cells/SV_U/1"][0] = -1
    return a, b


def test_planar_discovery_does_not_load_volume_geometry(tmp_path, monkeypatch):
    files = pair(tmp_path)
    monkeypatch.setattr(cell_zones.fields, "geometry", lambda *_: pytest.fail("unexpected full read"))
    r = cli(files, "--list-fields")
    assert r["input_check"] == "metadata_only" and r["cell_fields"]["zones"][0]["name"] == "duct"
    r = cli(files, "--list-fields", "--zone", "duct", "--strict")
    assert r["input_check"] == "full"
    assert "speed" in r["cell_fields"]["zones"][0]["fields"]["phase-1"]


def test_planar_bands_preserve_empty_bins_and_endpoint_membership(tmp_path):
    files = pair(tmp_path)
    target = tmp_path / "stats"
    selection = [
        "--field",
        "pressure",
        "--no-plots",
        "--axis",
        "x",
        "--axis",
        "y",
        "--bins",
        4,
        "--bounds",
        "12",
        "12",
        "--exceptions",
        "--strict",
    ]
    before = [signature(p) for p in files]
    r = cli(files, *selection, "--output", target)
    assert r["passed"] and not r["solver_started"]
    assert r["geometry"] == {"weight": "planar_area", "unit": "m2"}
    (z,) = r["zones"]
    row = z["fields"][0]["statistics"]
    assert row["measure"] == 1.0 and row["weighted_mean"] == 12.0
    assert row["band"]["inside"] == {"cells": 1, "measure": 1.0, "fraction": 1.0}
    assert row["min_point_m"] == [0.5, 0.5] and row["min_cell_id"] == 1
    assert z["detailed_rows"] == 0 and not _csv(target / z["csv"])
    assert len(_csv(target / "cell-bands.csv")) == 3
    bins = _csv(target / "cell-profiles.csv")
    assert len(bins) == 8
    assert [v["weighted_mean"] for v in bins[:4]] == ["", "", "12.0", ""]
    assert bins[4]["axis"] == "y"
    assert not list(target.glob("*.png"))
    replay = cli(
        files, *selection, "--verify", target, "--cells-sha256", r["cells_sha256"], factory=portable
    )
    assert replay["verified"] and replay["integrity"] == "pinned"
    assert [signature(p) for p in files] == before


def test_native_volume_center_magnitude_and_review_flag(tmp_path):
    files = _brick(tmp_path)
    out = tmp_path / "output"
    r = cli(
        files,
        "--axis",
        "z",
        "--field",
        "speed",
        "--strict",
        "--bounds",
        "0",
        "3.5",
        "--exceptions",
        "--no-plots",
        "--output",
        out,
    )
    assert r["status"] == "review_required" and not r["passed"]
    assert r["geometry"]["weight"] == "volume"
    (z,) = r["zones"]
    assert z["measure"] == pytest.approx(96.0)
    s = z["fields"][0]["statistics"]
    assert s["weighted_mean"] == 5 and s["weighted_std"] == 0 and s["max_cell_id"] == 1
    assert s["max_point_m"] == pytest.approx([13.5, 0, -6])
    assert s["band"]["above"]["measure"] == 96.0
    (row,) = _csv(out / z["csv"])
    assert float(row["speed"]) == 5.0 and float(row["volume_m3"]) == 96
    assert float(row["z_m"]) == -6.0
    assert "超出用户区间" in (out / "index.html").read_text("utf8")


def test_current_minus_reference_and_speed_is_change_of_magnitude(tmp_path):
    current, baseline = two(tmp_path)
    before = [signature(p) for p in (*current, *baseline)]
    opts = [
        "--field",
        "pressure",
        "--field",
        "speed",
        "--field",
        "u",
        "--csv",
        "--no-plots",
        "--reference",
        *baseline,
        "--reference-sha256",
        *before[2:],
    ]
    result = cli(current, *opts, "--output", tmp_path / "comparison")
    assert result["reference"]["operation"] == "current_minus_reference"
    (zone,) = result["zones"]
    p, s, u = (f["statistics"] for f in zone["fields"])
    assert p["current_mean"] == 12 and p["reference_mean"] == 14.5
    assert p["weighted_mean"] == -2.5 and p["weighted_rms"] == 2.5 and p["weighted_mean_abs"] == 2.5
    assert s["weighted_mean"] == 0 and u["weighted_mean"] == 2
    (values,) = _csv(Path(result["output"]) / zone["csv"])
    assert (values["current_pressure"], values["reference_pressure"], values["delta_pressure"]) == (
        "12.0",
        "14.5",
        "-2.5",
    )
    assert [signature(p) for p in (*current, *baseline)] == before
    with pytest.raises(ValueError, match="SHA-256"):
        cli(current, *opts[:-1], "0" * 64, "--output", tmp_path / "wrong")


def test_explicitly_reject_mismatched_geometry_and_model(tmp_path):
    a, b = two(tmp_path)
    with h5py.File(b[0], "r+") as f:
        f["meshes/1/nodes/coords/1"][0, 0] -= 0.005
    target = tmp_path / "no-difference"
    with pytest.raises(ValueError, match="geometry_sha256"):
        cli(a, "--field", "pressure", "--reference", *b, "--no-plots", "--output", target)
    assert not target.exists()
    common = {"geometry_sha256": "a", "physics_sha256": "p", "boundary_sha256": "b"}
    for key in ("physics_sha256", "boundary_sha256", "zones", "udf", "dimension", "mode", "release"):
        with pytest.raises(ValueError, match=key):
            field_pair.same_model(common, {**common, key: "changed"})
    with pytest.raises(ValueError, match="evidence|identities"):
        field_pair.same_model({}, {})


@pytest.mark.parametrize("change", ["source", "summary", "unlisted", "digest", "selection", "content"])
def test_no_unverified_replacement(tmp_path, change):
    a = pair(tmp_path)
    out = tmp_path / "out"
    opts = ["--field", "pressure", "--no-plots"]
    original = cli(a, *opts, "--output", out)
    if change == "summary":
        (out / "cell-summary.csv").write_text("changed", encoding="utf8")
    elif change == "source":
        with h5py.File(a[1], "r+") as f:
            f["results/1/phase-1/cells/SV_P/1"][0] = 99
    elif change == "digest":
        opts += ["--cells-sha256", "0" * 64]
    elif change == "unlisted":
        (out / "more.csv").write_bytes(b"extra")
    elif change == "selection":
        opts += ["--axis", "x"]
    else:
        p = out / "cells.json"
        meta = json.loads(p.read_bytes())
        meta["zones"][0]["measure"] = 999.0
        p.write_text(json.dumps(meta), encoding="utf8")
    assert original["cells_sha256"]
    with pytest.raises(ValueError):
        cli(a, *opts, "--verify", out)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (["--axis", "z"], "two-dimensional"),
        (["--field", "temperature"], "complete"),
        (["--zone", "walls"], "cell zones"),
        (["--bins", 2], "--bins"),
        (["--axis", "x", "--bins", 0], "--bins"),
        (["--axis", "x", "--bins", 4097], "--bins"),
        (["--bounds", "nan", 0], "--bounds"),
        (["--bounds", 5, 4], "--bounds"),
        (["--bounds", 0, 1, "--field", "speed"], "--bounds"),
        (["--exceptions"], "--bounds"),
        (["--reference-sha256", "1", "2"], "--reference"),
        (["--cells-sha256", "1"], "--verify"),
        (["--no-plots", "--dpi", 100], "require plotting"),
    ],
)
def test_invalid_selection(tmp_path, bad, message):
    files = pair(tmp_path)
    with pytest.raises(ValueError, match=message):
        cli(files, "--field", "pressure", *bad, "--output", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_weighted_statistics_low_count_and_spatial_bins():
    values = np.array([-2.0, 2.0, 5.0, 8.0])
    weights = np.array([10.0, 1.0, 2.0, 1.0])
    pts = np.array([[3.0, 1.0], [0, 1], [0.25, 1], [3.0, 2.0]])
    stats, _, _ = cell_stats.summarize(values, weights, pts, 7, [-2.0, 5.0])
    assert stats["min_cell_id"] == 7 and stats["max_cell_id"] == 10 and stats["max_abs_cell_id"] == 10
    assert stats["weighted_mean"] == pytest.approx(np.average(values, weights=weights))
    assert stats["weighted_rms"] == pytest.approx(np.sqrt(np.average(values**2, weights=weights)))
    assert stats["weighted_std"] == pytest.approx(
        np.sqrt(np.average((values - stats["weighted_mean"]) ** 2, weights=weights))
    )
    assert stats["p50"] == -2.0 and stats["band"]["above"]["measure"] == 1
    groups = cell_stats.bins(pts[:, 0], weights, (0, 3), 3)
    result = cell_stats.profile(values, weights, groups)
    np.testing.assert_allclose(result["weighted_mean"], [4, np.nan, -12 / 11])
    assert groups["count"].tolist() == [2, 0, 2]
    assert np.isfinite(cell_stats.moments(np.array([-1e300, 1e300]), np.ones(2))["weighted_std"])
    assert cell_stats.moments(1e9 + np.array([2.0, 4.0]), np.ones(2))["weighted_std"] == 1.0


def test_dense_cdf_keeps_plateau_boundaries_and_interested_ranks():
    pytest.importorskip("matplotlib")
    from fluent_cfd.casework import face_plots

    values = np.arange(200000, dtype=float)
    values[90000:] += 400000
    weights = np.ones_like(values)
    weights[135000] = 1e6
    q, x, cdf = face_plots.distribution(values, weights)
    retained, display = face_plots._cdf_vertices(x, cdf, q)
    assert len(retained) < 17000
    assert {0, x[-1], x[89999], x[90000], x[134999], x[135000], *q.values()} <= set(retained)
    assert np.all(np.diff(display) >= 0)
    assert display[0] == cdf[0] and display[-1] == 1


def test_png_and_vector_charts_are_rebuilt_from_the_pair(tmp_path):
    pytest.importorskip("matplotlib")
    files = _brick(tmp_path)
    opts = ["--field", "speed", "--axis", "z", "--bins", "4", "--format", "pdf", "--format", "svg"]
    out = tmp_path / "plots"
    result = cli(files, *opts, "--output", out)
    assert len(list(out.glob("*.png"))) == 2
    assert (out / "zone-001-speed-profile-z.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "zone-001-speed-distribution.svg").exists()
    assert cli(files, *opts, "--verify", out, "--cells-sha256", result["cells_sha256"])["verified"]
