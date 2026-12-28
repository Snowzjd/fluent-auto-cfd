"""Cell identity and quantity checks when rendering changes on identical meshes."""

from __future__ import annotations

import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from auto_cfd_case import parser
from fluent_cfd.casework import commands, field_pair
from fluent_cfd.casework.storage import signature
from test_casework_cell_zones import two
from test_casework_slices import _brick, _csv


def run(files, *args):
    return commands.invoke(
        parser().parse_args(
            ["case", "slice", "--case", str(files[0]), "--data", str(files[1]), *map(str, args)]
        )
    )


def test_delta_csv_preserves_both_inputs_native_ids_and_units(tmp_path):
    a, b = two(tmp_path)
    pins = [signature(p) for p in (*a, *b)]
    out = tmp_path / "difference"
    options = [
        "--field",
        "pressure",
        "--field",
        "u",
        "--field",
        "speed",
        "--reference",
        *b,
        "--reference-sha256",
        *pins[2:],
        "--profile-at",
        "x=0.25",
        "--csv",
        "--no-plots",
    ]
    result = run(a, *options, "--output", out)
    assert not result["solver_started"] and result["status"] == "measured"
    assert result["reference"]["operation"] == "current_minus_reference"
    assert sorted(result["reference"]["source_files"].values()) == sorted(pins[2:])
    entries = {s["field"]: s for s in result["sections"][0]["summary"]}
    p = entries["delta_pressure"]
    assert p["unit"] == "Pa" and p["area_weighted_mean"] == -2.5 and p["area_weighted_mean_abs"] == 2.5
    assert p["area_weighted_rms"] == 2.5 and p["max_abs_cell_id"] == 1
    assert entries["delta_speed"]["max_abs"] == 0 and entries["delta_u"]["max_abs"] == 2
    (v,) = _csv(out / "section-values.csv")
    assert (
        v["current_pressure"] == "12.0"
        and v["reference_pressure"] == "14.5"
        and v["delta_pressure"] == "-2.5"
    )
    assert v["native_cell_id"] == "1"
    assert _csv(out / "profile-values.csv")[0]["delta_u"] == "2.0"
    assert _csv(out / "profile-summary.csv")[0]["field"] == "delta_pressure"
    assert "静压（表压）变化量" in (out / "index.html").read_text("utf8")
    assert run(a, *options, "--verify", out, "--slice-sha256", result["slice_sha256"])["verified"]
    assert [signature(p) for p in (*a, *b)] == pins
    with h5py.File(b[1], "r+") as f:
        f["results/1/phase-1/cells/SV_P/1"][0] = 15
    with pytest.raises(ValueError, match="SHA-256"):
        run(a, *options, "--verify", out)


def test_3d_identical_plane_stays_zero_and_finite(tmp_path):
    pytest.importorskip("matplotlib")
    files = _brick(tmp_path)
    dest = tmp_path / "self"
    result = run(files, "--field", "speed", "--axis", "x", "--reference", *files, "--output", dest)
    (row,) = result["sections"][0]["summary"]
    assert row["max_abs"] == row["area_weighted_rms"] == 0.0 and row["area_m2"] == pytest.approx(32)
    assert (dest / "plane-001-delta_speed.png").exists()


def test_signed_overlay_uses_current_velocity_and_symmetric_color_scale(tmp_path):
    pytest.importorskip("matplotlib")
    a, b = two(tmp_path)
    out = tmp_path / "color"
    opts = [
        "--field",
        "pressure",
        "--overlay",
        "--reference",
        *b,
        "--format",
        "svg",
        "--profile-at",
        "x=auto",
    ]
    result = run(a, *opts, "--output", out)
    assert result["overlay_velocity_phase"] == "phase-1"
    img = json.loads((out / "slice.json").read_bytes())["sections"][0]["images"][0]
    assert img["color_range"] == [-2.5, 2.5] and img["streamlines"]
    assert (out / "profile-001-01-delta_pressure.svg").is_file()
    assert "Δ Static gauge pressure" in (out / "plane-001-delta_pressure.svg").read_text("utf8")
    assert run(a, *opts, "--verify", out)["verified"]


def test_differences_refuse_different_zones_or_shortcuts(tmp_path):
    a, b = two(tmp_path)
    with pytest.raises(ValueError, match="--reference"):
        run(
            a,
            "--reference-sha256",
            "f" * 64,
            "e" * 64,
            "--field",
            "pressure",
            "--output",
            tmp_path / "nothing",
        )
    with pytest.raises(ValueError, match="--overlay"):
        run(a, "--reference", *b, "--streamlines", "--output", tmp_path / "nothing")
    with pytest.raises(ValueError, match="--list-fields"):
        run(a, "--reference", *b, "--list-fields")
    with h5py.File(b[0], "r+") as h:
        h["meshes/1/nodes/coords/1"][1, 0] += 0.11
    with pytest.raises(ValueError, match="geometry"):
        run(a, "--reference", *b, "--field", "pressure", "--output", tmp_path / "nothing")
    assert not (tmp_path / "nothing").exists()


def test_differences_reject_hidden_coverage_or_overflow():
    with pytest.raises(ValueError, match="coverage"):
        field_pair.difference(np.array([1.0, np.nan]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="Nonfinite"):
        field_pair.difference(np.array([1.5e308]), np.array([-1.5e308]))
