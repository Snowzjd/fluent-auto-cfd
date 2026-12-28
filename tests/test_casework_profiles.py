"""Line profiles are intersections with native CFF polygons, not interpolated point series."""

import numpy as np
import pytest

pytest.importorskip("h5py")
from fluent_cfd.casework import profiles
from test_casework_probe import pair
from test_casework_slices import _brick, _cli, _csv


def cut(*polys):
    return dict(
        plane_axes=[0, 1],
        polygons=[np.array(p, float) for p in polys],
        cell_indices=np.arange(len(polys)) + 20,
        zone_ids=np.arange(len(polys)) + 101,
    )


def at(plane, spec):
    return profiles.intervals(plane, profiles.parse([spec])[0])


def rect(x, y):
    return [(x, 0), (y, 0), (y, 4), (x, 4)]


def test_unequal_lengths_concave_polygons_partial_coverage_and_gaps():
    u = [(0, 0), (4, 0), (4, 4), (2, 4), (2, 1), (1, 1), (1, 4), (0, 4)]
    p = at(cut(rect(6, 8), u, rect(-2, 0)[::-1]), "y=2")
    np.testing.assert_equal(p["from_m"], [-2, 0, 2, 6])
    np.testing.assert_equal(p["length_m"], [2, 1, 2, 2])
    np.testing.assert_equal(p["owner"], [2, 1, 1, 0])
    np.testing.assert_equal(p["cell"], [23, 22, 22, 21])
    np.testing.assert_equal(p["zone"], [103, 102, 102, 101])
    r = profiles._metrics(p, "speed", np.array([2.0, 7.0, 7.0, np.nan]))
    assert r["valid_length_m"] == 5 and r["intervals"] == 3
    assert r["min_cell_id"] == 23 and r["max_cell_id"] == 22
    assert r["length_weighted_mean"] == pytest.approx(5)
    assert profiles._metrics(p, "speed", np.full(4, np.nan)) is None


def test_vertex_crossing_and_tangent_are_measured_once():
    diamond = [(0, 1), (1, 0), (2, 1), (1, 2)]
    tangent = [(3, 1), (2, 2), (4, 2)]
    p = at(cut(diamond, tangent), "Y=1")
    assert p["length_m"].tolist() == [2.0] and p["cell"].tolist() == [21]


def test_gaps_ambiguous_edges_duplicate_area_and_outside_are_rejected():
    for plane, spec, error in [
        (cut(rect(0, 2), rect(2, 4)), "x=2", "Try --profile-at x"),
        (cut(rect(0, 1), rect(2, 4)), "x=1.5", "does not intersect"),
        (cut(rect(0, 2), rect(1, 3)), "y=1", "Overlapping"),
        (cut(rect(0, 1)), "x=0", "inside"),
        (cut(rect(0, 1)), "z=auto", "containing"),
    ]:
        with pytest.raises(ValueError, match=error):
            at(plane, spec)
    assert at(cut(rect(0, 2), rect(2, 4)), "x=auto")["fixed_m"] == pytest.approx(1)


@pytest.mark.parametrize(
    "specs", [["z"], ["y="], ["w=1"], ["x=nan"], ["x=1", "X=1.0"], ["z=1mm"], ["y=inf"]]
)
def test_profile_specs_reject_invalid_or_duplicate_coordinates(specs):
    with pytest.raises(ValueError):
        profiles.parse(specs)


def test_repeated_profiles_csv_replay_and_tampered_rows(tmp_path):
    files = _brick(tmp_path)
    opts = [
        "--axis",
        "y",
        "--fraction",
        0.25,
        "--fraction",
        0.5,
        "--field",
        "speed",
        "--profile-at",
        "x=13",
        "--profile-at",
        "z=auto",
        "--no-plots",
    ]
    root = tmp_path / "剖面"
    r = _cli(files, *opts, "--output", root)
    assert len(r["sections"]) == 2
    rows = _csv(root / "profile-values.csv")
    assert [float(v["length_m"]) for v in rows] == [8, 3] * 2
    assert [v["along_axis"] for v in rows] == ["z", "x"] * 2
    assert all(float(v["speed"]) == 5 and v["native_cell_id"] == "1" for v in rows)
    assert all(float(v["length_weighted_mean"]) == 5 for v in _csv(root / "profile-summary.csv"))
    assert not (root / "section-values.csv").exists()
    assert "长度加权平均" in (root / "index.html").read_text(encoding="utf-8")
    assert _cli(files, *opts, "--verify", root, "--slice-sha256", r["slice_sha256"])["verified"]
    (root / "profile-values.csv").write_text("changes")
    with pytest.raises(ValueError):
        _cli(files, *opts, "--verify", root)


def test_resolve_plane_orthogonal_to_neither_fixed_coordinate(tmp_path):
    files = _brick(tmp_path)
    r = _cli(
        files,
        "--profile-at",
        "x=auto",
        "--profile-at",
        "z=auto",
        "--field",
        "speed",
        "--no-plots",
        "--output",
        tmp_path / "ok",
    )
    assert r["sections"][0]["axis"] == "y"
    out = tmp_path / "no"
    with pytest.raises(ValueError, match="normal"):
        _cli(
            files,
            "--axis",
            "x",
            "--profile-at",
            "x=auto",
            "--field",
            "speed",
            "--no-plots",
            "--output",
            out,
        )
    assert not out.exists()


def test_profile_graphic_and_metadata_are_available_for_native_2d(tmp_path):
    pytest.importorskip("matplotlib")
    files = pair(tmp_path)
    args = ["--field", "pressure", "--profile-at", "y=0.3", "--format", "svg", "--dpi", 120]
    root = tmp_path / "out"
    r = _cli(files, *args, "--output", root)
    rec = r["sections"][0]
    assert rec["images"] == 2
    prof = rec["profiles"][0]
    assert prof["along_axis"] == "x" and prof["fixed_m"] == 0.3
    assert prof["summary"][0]["length_weighted_mean"] == 12.0
    name = prof["summary"][0]["file"]
    assert (root / name).exists()
    assert (root / name).with_suffix(".svg").exists()
    assert _cli(files, *args, "--verify", root)["verified"]


def test_two_specs_cannot_silently_export_identical_lines(tmp_path):
    with pytest.raises(ValueError, match="same line"):
        _cli(
            pair(tmp_path),
            "--field",
            "pressure",
            "--profile-at",
            "x=auto",
            "--profile-at",
            "x=0.5",
            "--no-plots",
            "--output",
            tmp_path / "out",
        )
