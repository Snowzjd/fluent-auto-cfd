"""Planar face maps, folded-wall projections and exact centroid inspection."""

import base64
import json
import re

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from auto_cfd_case import parser
from fluent_cfd.casework import commands, face_plots, face_view, probe, surfaces
from fluent_cfd.casework.storage import signature
from test_casework_probe import pair
from test_casework_slices import _brick, _csv


def cli(files, *args):
    case, data = files
    return commands.invoke(
        parser().parse_args(["case", "faces", "--case", str(case), "--data", str(data), *map(str, args)])
    )


def read_view(path):
    html = path.read_text("utf8")
    raw = re.search(r'id="payload">(.*?)</script>', html).group(1)
    assert not any(ch in raw for ch in "<>&")
    assert "http://" not in html and "https://" not in html
    return json.loads(raw)


def decode(raw):
    return np.frombuffer(base64.b64decode(raw, validate=True), dtype="<f8")


def test_2d_native_face_maps_replay_distribution_rows_and_owners(tmp_path, monkeypatch):
    files = pair(tmp_path)
    before = list(map(signature, files))
    out = tmp_path / "位置 核查"
    monkeypatch.setattr(surfaces, "_MAX_FACES", 1)
    options = [
        "--zone",
        "walls",
        "--zone",
        "outlet",
        "--field",
        "pressure",
        "--field",
        "mass_flux",
        "--distribution",
        "--viewer",
        "--csv",
        "--format",
        "pdf",
        "--format",
        "svg",
        "--dpi",
        102,
    ]
    r = cli(files, *options, "--output", out)
    assert r["status"] == "measured" and not r["solver_started"]
    assert all(z["display"] == "edges" for z in r["zones"])
    assert r["zones"][1]["flow"]["negative_count"] == 1
    assert r["zones"][1]["flow"]["negative"] == -0.125
    assert r["zones"][1]["flow"]["direction"] == "inward_positive"
    assert (out / "zone-002-mass_flux-cdf.pdf").read_bytes().startswith(b"%PDF")
    assert len(_csv(out / "face-summary.csv")) == 4
    rows = _csv(out / "zone-001.csv")
    assert [int(x["face_id"]) for x in rows] == [3, 4]
    assert [float(x["pressure"]) for x in rows] == [2.0, 3.0]
    report = read_view(out / "zone-001-view.html")
    assert report["first"] == 3 and report["dim"] == 2
    np.testing.assert_array_equal(decode(report["fields"][0]["values"]), [2, 3])
    np.testing.assert_array_equal(decode(report["c0"]), [1, 1])
    assert report["c1"] is None
    reference = probe.query(*files, zones=["walls", "outlet"], fields=["pressure", "mass_flux"])
    assert [a["stats"] for a in reference["samples"]] == [
        a["stats"] for z in r["zones"] for a in z["fields"]
    ]
    assert list(map(signature, files)) == before
    assert cli(files, *options, "--verify", out, "--faces-sha256", r["faces_sha256"])["verified"]
    with pytest.raises(ValueError, match="SHA-256"):
        cli(files, *options, "--verify", out, "--faces-sha256", "a" * 64)
    with pytest.raises(ValueError, match="selection"):
        cli(files, *options, "--zone", "inlet", "--verify", out)


def test_3d_folded_and_planar_zones_are_marked_and_mapped_differently(tmp_path):
    p = _brick(tmp_path)
    out = tmp_path / "out"
    options = [
        "--field",
        "speed",
        "--zone",
        "inlet",
        "--zone",
        "walls",
        "--source",
        "c0",
        "--range",
        0,
        6,
        "--viewer",
        "--dpi",
        96,
    ]
    r = cli(p, *options, "--output", out)
    xy, wall = r["zones"]
    assert xy["display"] == "polygons" and wall["display"] == "centers"
    assert xy["fields"][0]["min_face_id"] == 1
    assert len(xy["projection_axes"]) == 2
    assert xy["fields"][0]["stats"]["area_weighted_mean"] == 5
    assert wall["fields"][0]["minimum_count"] == 4
    data = read_view(out / wall["viewer"])
    np.testing.assert_array_equal(decode(data["fields"][0]["values"]), [5.0] * 4)
    assert data["dim"] == 3 and len(decode(data["xyz"])) == 12
    assert "不共面" in (out / "index.html").read_text("utf8")
    (out / wall["viewer"]).write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        cli(p, *options, "--verify", out)


def test_planar_oblique_projection_and_actual_face_ids():
    ring = np.array([[0, 0, 1], [1, 0, 2], [1, 1, 3], [0, 1, 2]], dtype=float)
    other = ring + [2, 0, 2]
    ids = np.array([9080, 9264])
    mode, t = face_plots.projection(np.vstack([ring, other]), np.array([4, 4]), ids)
    assert mode == "polygons"
    np.testing.assert_array_equal(t["native_indices"], ids)
    assert t["entity"] == "face" and t["polygons"].shape == (2, 4, 2)
    assert (
        face_plots.projection(np.vstack([ring, other + [0, 0, 0.001]]), np.array([4, 4]), ids)[0]
        == "centers"
    )


def test_discrete_quantiles_use_individual_face_measures():
    q, x, cdf = face_plots.distribution(np.array([2.0, 9.0, 1.0, 2.0]), np.array([7.0, 1.0, 1.0, 11.0]))
    assert q == {"p05": 1.0, "p50": 2.0, "p95": 2.0}
    np.testing.assert_array_equal(x, [1.0, 2.0, 9.0])
    np.testing.assert_allclose(cdf, [0.05, 0.95, 1.0])


def test_inspection_payload_treats_names_only_as_plain_text(tmp_path):
    target = tmp_path / "view.html"
    hostile = "</script><script>boom()</script> & extra"
    data = {
        "ids": np.array([1]),
        "c0": np.array([0]),
        "c1": None,
        "centers": np.array([[1.0, 2.0]]),
        "measure": np.array([2.0]),
        "pressure": np.array([3.0]),
    }
    zone = {
        "name": hostile,
        "id": 1,
        "kind": "wall",
        "side": "boundary",
        "count": 1,
        "fields": [{"field": "pressure", "unit": "Pa", "min_face_id": 2, "max_face_id": 2}],
    }
    scales = {"pressure": face_plots.cloud._scale(data["pressure"], "viridis", None)}
    face_view.write(target, zone, data, scales, "phase-1", "iteration 1", "native")
    assert read_view(target)["name"] == hostile and hostile not in target.read_text("utf8")


@pytest.mark.parametrize(
    "field,zone,extras",
    [
        ("bad", "walls", []),
        ("pressure", "missing", []),
        ("pressure", "outlet", ["--source", "c1"]),
        ("temperature", "inlet", []),
        ("speed", "inlet", ["--range", 1, 1]),
        ("pressure", "inlet", ["--field", "mass_flow", "--range", 0, 1]),
        ("pressure", "inlet", ["--faces-sha256", "0" * 64]),
        ("mass_flux", "outlet", ["--phase", "liquid"]),
    ],
)
def test_rejected_fields_or_invalid_options_leave_no_published_report(tmp_path, field, zone, extras):
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        cli(pair(tmp_path), "--zone", zone, "--field", field, *extras, "--output", out)
    assert not out.exists()


@pytest.mark.parametrize("area", [1.0, 1e-11, 0.25])
def test_equal_area_quantiles_resolve_exact_threshold_over_many_faces(area):
    x = np.arange(1, 20001, dtype=float)[::-1]
    weights = np.full_like(x, area)
    q, _, _ = face_plots.distribution(x, weights)
    assert q == {"p05": 1000.0, "p50": 10000.0, "p95": 19000.0}
    weights[0] *= 1.001
    q, _, _ = face_plots.distribution(x, weights)
    assert q == {"p05": 1001.0, "p50": 10001.0, "p95": 19001.0}
