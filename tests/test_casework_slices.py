"""Native CFF cuts: verify the selected values and geometry independently of image pixels."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from auto_cfd import parser
from auto_cfd_case import parser as portable
from fluent_cfd.casework import caseio, fields, section, slices, surfaces
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.storage import signature
from test_casework_archive import _vector
from test_casework_probe import pair
from test_cell_slice import _CORNERS, _FACES, _mesh, _prism


def _cli(files, *options, factory=parser):
    case, data = files
    cli = ["case", "slice", "--case", str(case), "--data", str(data)]
    return invoke(factory().parse_args([*cli, *map(str, options)]))


def _brick(tmp_path):
    case, data = pair(tmp_path)
    mesh = _mesh(np.asarray(_CORNERS) * [3, 4, 8] + [12, -2, -10], [_FACES])
    with h5py.File(case, "r+") as f:
        settings = f["settings"]
        text = settings["Rampant Variables"][0].replace(b"(rp-3d? . #f)", b"(rp-3d? . #t)")
        settings["Rampant Variables"][0] = text
        group = f["meshes/1"]
        for k, n in {"dimension": 3, "nodeCount": 8, "faceCount": 6}.items():
            group.attrs[k] = [n]
        del group["nodes/coords/1"], group["faces/c0/1"], group["faces/nodes/1"]
        _vector(group, "nodes/coords/1", mesh["xyz"].astype(float))
        _vector(group, "faces/c0/1", [1] * 6)
        g = group.create_group("faces/nodes/1")
        g.attrs["minId"], g.attrs["maxId"] = [1], [6]
        g["nnodes"] = mesh["face_sizes"]
        g["nodes"] = mesh["face_nodes"] + 1
        group["faces/zoneTopology/maxId"][-1] = 6
    with h5py.File(data, "r+") as f:
        del f["results/1/phase-1/faces"]
        cells = f["results/1/phase-1/cells"]
        cells["SV_U/1"][0] = 3.0
        _vector(cells, "SV_W/1", [4.0])
    return case, data


def _csv(file):
    with file.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def test_planar_catalog_and_read_only_output(tmp_path):
    files = pair(tmp_path)
    before = list(map(signature, files))
    catalog = _cli(files, "--list-fields", factory=portable)
    assert catalog["input_check"] == "metadata_only" and catalog["mode"] == "steady"
    (duct,) = catalog["cell_fields"]["zones"]
    assert duct["name"] == "duct" and duct["cells"] == 1
    assert duct["fields"] == {"phase-1": {"pressure": "Pa", "speed": "m/s", "u": "m/s", "v": "m/s"}}
    assert _cli(files, "--list-fields", "--sha256", before[0])["input_check"] == "full"
    out = tmp_path / "实际 输出"
    args = ["--field", "pressure", "--field", "speed", "--zone", "duct", "--csv", "--no-plots"]
    result = _cli(files, *args, "--output", out)
    assert result["status"] == "measured" and not result["solver_started"]
    assert not result["verified"] and result["engineering_acceptance"] is None
    assert (out / "section-values.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    (row,) = _csv(out / "section-values.csv")
    assert row["zone"] == "duct" and row["native_cell_id"] == "1"
    assert row["x_m"] == row["y_m"] == "0.5" and not row["z_m"]
    assert row["speed"] == row["area_m2"] == "1.0" and row["pressure"] == "12.0"
    stats = _csv(out / "section-summary.csv")
    assert len(stats) == 4 and [r["area_weighted_mean"] for r in stats] == ["12.0", "12.0", "1.0", "1.0"]
    assert "面积加权平均" in (out / "index.html").read_text(encoding="utf-8")
    pin = result["slice_sha256"]
    assert pin == signature(out / "slice.json")
    checked = _cli(files, *args, "--verify", out, "--slice-sha256", pin, factory=portable)
    assert checked["verified"] and checked["integrity"] == "pinned"
    assert before == list(map(signature, files))
    with pytest.raises(ValueError, match="new output"):
        _cli(files, *args, "--output", out)


@pytest.mark.parametrize("change", ["selector", "summary", "inventory", "pin", "input", "manifest"])
def test_sections_are_recomputed_and_archive_content_is_checked(tmp_path, change):
    files = pair(tmp_path)
    out = tmp_path / "out"
    args = ["--field", "pressure", "--no-plots"]
    _cli(files, *args, "--output", out)
    if change == "selector":
        args[1] = "u"
    elif change == "summary":
        (out / "section-summary.csv").write_bytes(b"changed")
    elif change == "inventory":
        (out / "another.csv").write_bytes(b"extra")
    elif change == "pin":
        args.extend(["--slice-sha256", "0" * 64])
    elif change == "input":
        with h5py.File(files[1], "r+") as f:
            f["results/1/phase-1/cells/SV_P/1"][0] = 2.0
    else:
        manifest = out / "slice.json"
        record = json.loads(manifest.read_bytes())
        record["sections"][0]["summary"][0]["min"] = 101325.0
        manifest.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        _cli(files, *args, "--verify", out)


@pytest.mark.parametrize(
    ("axis", "start", "span", "area"), [("x", 12, 3, 32), ("y", -2, 4, 24), ("z", -10, 8, 12)]
)
def test_absolute_and_relative_planes_keep_physical_coordinates(tmp_path, axis, start, span, area):
    files = _brick(tmp_path)
    args = ["--axis", axis, "--field", "speed", "--csv", "--no-plots"]
    out = tmp_path / "cuts"
    r = _cli(files, *args, "--fraction", "0.25", "--fraction", 0.5, "--fraction", "0.75", "--output", out)
    assert [s["position_m"] for s in r["sections"]] == [start + t * span for t in (0.25, 0.5, 0.75)]
    rows = _csv(out / "section-values.csv")
    for row, s in zip(rows, r["sections"], strict=True):
        assert s["summary"][0]["area_m2"] == area
        assert float(row[axis + "_m"]) == s["position_m"]
        assert float(row["speed"]) == 5
        expected = {"x_m": 13.5, "y_m": 0, "z_m": -6, axis + "_m": s["position_m"]}
        assert all(float(row[k]) == v for k, v in expected.items())
    other = tmp_path / "absolute"
    _cli(files, *args, "--position-m", start + 0.5 * span, "--output", other)
    a, b = (json.loads((p / "slice.json").read_bytes()) for p in [out, other])
    assert a["sections"][1]["measurements_sha256"] == b["sections"][0]["measurements_sha256"]


def test_split_connectivity_follows_id_ranges_and_rejects_ambiguous_offsets(tmp_path):
    case, data = pair(tmp_path)
    original = caseio.case_info(case)
    old = fields.geometry(case, original)
    with h5py.File(case, "r+") as f:
        nodes = f["meshes/1/faces/nodes"]
        rings = nodes["1/nodes"][()]
        del nodes["1"]
        for lo, k in [(1, "9"), (3, "2")]:
            g = nodes.create_group(k)
            g.attrs["minId"], g.attrs["maxId"] = [lo], [lo + 1]
            g["nnodes"] = [2, 2]
            g["nodes"] = rings[2 * (lo - 1) : 2 * (lo + 1)]
    info = caseio.case_info(case)
    assert info["geometry_sha256"] != original["geometry_sha256"]
    np.testing.assert_array_equal(fields.geometry(case, info)["face_nodes"], old["face_nodes"])
    r = _cli((case, data), "--field", "pressure", "--no-plots", "--output", tmp_path / "good")
    assert r["sections"][0]["summary"][0]["area_m2"] == 1
    with h5py.File(case, "r+") as f:
        g = f["meshes/1/faces/nodes/2"]
        g.attrs["minId"], g.attrs["maxId"] = [2], [3]
    assert info["geometry_sha256"] != caseio.case_info(case)["geometry_sha256"]
    with pytest.raises(ValueError, match="overlap"):
        fields.geometry(case, info)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (["--phase", "vapor"], "phase"),
        (["--zone", "inlet"], "cell zones"),
        (["--field", "temperature"], "No complete"),
        (["--field", "w"], "No complete"),
        (["--field", "unknown"], "Unknown section"),
        (["--fraction", 0.3], "two-dimensional"),
        (["--fraction", 1], "fraction"),
        (["--fraction", 0.3, "--fraction", 0.3], "Duplicate"),
        (["--position-m", "nan"], "finite"),
        (["--range", 0.3, 0.2], "increasing"),
        (["--field", "u", "--range", 0.1, 0.2], "one plotted"),
        (["--slice-sha256", "a" * 64], "requires"),
        (["--streamlines", "--no-plots"], "requires"),
        (["--list-fields"], "read-only"),
        (["--sha256", "b" * 64], "SHA-256"),
    ],
)
def test_bad_selectors_leave_no_products(tmp_path, bad, match):
    files = pair(tmp_path)
    out = tmp_path / "not-created"
    with pytest.raises(ValueError, match=match):
        _cli(files, "--field", "pressure", *bad, "--output", out)
    assert not out.exists()


@pytest.mark.parametrize(
    "bad",
    [
        ["--position-m", 13],
        ["--axis", "z", "--position-m", -2],
        ["--axis", "x", "--position-m", 13, "--position-m", 100],
    ],
)
def test_invalid_absolute_cut_is_not_shifted(tmp_path, bad):
    files = _brick(tmp_path)
    out = tmp_path / "not-created"
    with pytest.raises(ValueError, match="explicit|strictly inside"):
        _cli(files, "--field", "u", "--no-plots", *bad, "--output", out)
    assert not out.exists()


def test_planar_cell_rings_nonconvexity_and_translation():
    def planar(points, order):
        coords = np.array(points, dtype=float) + [1.0e8, -1.0e7]
        links = np.array([[i, (i + 1) % len(points)] for i in range(len(points))])[order]
        links[1::2] = links[1::2, ::-1]
        n = len(points)
        return section.planar_polygons(
            dict(
                xyz=coords,
                face_nodes=links.ravel(),
                face_sizes=np.full(n, 2),
                c0=np.zeros(n, dtype=int),
                c1=np.full(n, -1),
                fluid=np.array([True]),
            )
        )

    for points, order, area, centroid in [
        ([(0, 0), (3, 0), (0, 4)], [2, 1, 0], 6, [1, 4 / 3]),
        ([(0, 0), (4, 0), (1, 1), (0, 4)], [2, 0, 1, 3], 4, [1, 1]),
        ([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], [2, 0, 4, 3, 1, 5], 3, [5 / 6, 5 / 6]),
    ]:
        cut = planar(points, order)
        a, c = section.polygon_measures(cut)
        assert a[0] == pytest.approx(area)
        np.testing.assert_allclose(c[0] - [1.0e8, -1.0e7], centroid, atol=1e-7)
    with pytest.raises(ValueError, match="Self-intersecting"):
        planar([(0, 0), (4, 4), (0, 5), (2, 0)], [0, 1, 2, 3])


def test_ambiguous_vertex_and_concavity_never_move_manual_cuts():
    arrays = _prism([(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)])
    with pytest.raises(ValueError, match=r"ambiguous.+--position-m"):
        section._one_plane(arrays, 0, 1.0)
    cut = section._one_plane(arrays, 1, 2.0)
    assert cut["cell_indices"].tolist() == [0, 0]
    a, c = section.polygon_measures(cut)
    np.testing.assert_allclose(a, [2.0, 2.0])
    np.testing.assert_allclose(sorted(c[:, 0]), [0.5, 2.5])


def test_auto_normal_rank_covers_solid_and_fluid_not_just_plate():
    # Three adjacent cells along y. A y-normal through the center hits solid only.
    a = np.asarray(_CORNERS, dtype=float) * [6, 1, 1]
    points = np.vstack([a + [0, k, 0] for k in range(3)])
    shells = [[tuple(np.array(face) + 8 * k) for face in _FACES] for k in range(3)]
    arrays = _mesh(points, shells)
    arrays["fluid"] = np.array([True, False, True])
    reader = SimpleNamespace(
        dim=3,
        cells={
            i + 5: surfaces._Zone(i + 5, str(i), k, i, i + 1)
            for i, k in enumerate(["fluid", "solid", "fluid"])
        },
    )
    fields = {"temperature": {5, 6, 7}, "speed": {5, 7}}
    (cut,) = section.sections(arrays, reader, fields, axis="auto", fractions=[], positions=[])
    assert cut["axis"] == 2 and cut["zone_ids"].tolist() == [5, 6, 7]
    with pytest.raises(ValueError, match="misses.*speed"):
        list(section.sections(arrays, reader, fields, axis="y", fractions=[0.5], positions=[]))
    assert section.neighbors(arrays, cut).shape == (0, 2)  # Coincident walls are not adjacency.
    arrays["c1"][0] = 1
    assert section.neighbors(arrays, cut).tolist() == [[0, 1]]


def test_section_statistics_weight_pieces_not_cells_and_flag_unphysical_data():
    cut = {"cell_indices": np.array([1, 1, 4, 5]), "zone_ids": np.array([10, 10, 11, 12])}
    z = [surfaces._Zone(i, f"zone{i}", "fluid", i, i + 1) for i in (10, 11, 12)]
    values = {"vof": np.array([0.5, 0.5, 1.5, np.nan])}
    rows = list(slices._numbers(cut, z, values, np.array([1.0, 2.0, 7.0, 100.0])))
    assert len(rows) == 3 and rows[0]["area_m2"] == 10.0 and rows[0]["polygons"] == 3
    assert rows[0]["area_weighted_mean"] == pytest.approx(1.2)
    assert rows[0]["min_cell_id"] == 2 and rows[0]["max_cell_id"] == 5
    assert "超出" in next(slices._warnings(rows))


def test_zero_vector_and_constant_pressure_preserve_evidence(tmp_path):
    pytest.importorskip("matplotlib")
    files = pair(tmp_path)
    with h5py.File(files[1], "r+") as f:
        f["results/1/phase-1/cells/SV_U/1"][0] = 0.0
    out = tmp_path / "quiet"
    params = ["--field", "pressure", "--range", 10, 20, "--streamlines", "--strict"]
    r = _cli(files, *params, "--output", out)
    assert not r["passed"] and r["status"] == "review_required"
    assert (out / "plane-001-pressure.png").is_file()
    assert (out / "plane-001-speed.png").is_file()
    assert not (out / "plane-001-streamlines.png").exists()
    meta = json.loads((out / "slice.json").read_bytes())
    p, v = meta["sections"][0]["images"]
    assert p["color_range"] == [10.0, 20.0] and v["color_range"] is None
    assert _cli(files, *params, "--verify", out)["verified"]


def test_rejects_invalid_cell_value_without_leaving_output(tmp_path):
    files = pair(tmp_path)
    with h5py.File(files[1], "r+") as f:
        f["results/1/phase-1/cells/SV_P/1"][0] = np.nan
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="Nonfinite"):
        _cli(files, "--field", "pressure", "--csv", "--output", out)
    assert not out.exists()


def _copies(mesh, number=12):
    """Disjoint and translated mesh cells, with no accidental shared topology."""
    n = len(mesh["xyz"])
    nf = len(mesh["face_sizes"])
    assert np.all(mesh["c1"] == -1)
    return {
        "xyz": np.vstack([mesh["xyz"] + [10 * i, 0, 0] for i in range(number)]),
        "face_nodes": np.concatenate([mesh["face_nodes"] + n * i for i in range(number)]),
        "face_sizes": np.tile(mesh["face_sizes"], number),
        "c0": np.repeat(np.arange(number), nf),
        "c1": np.full(number * nf, -1, dtype=int),
        "temperature_k": np.zeros(number),
    }


@pytest.mark.parametrize("kind", ["brick", "concave", "warped", "tetra", "skew", "slender"])
def test_batched_plane_matches_individual_native_rings(kind):
    prism = [(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3)]
    points = np.array(_CORNERS, dtype=float)
    faces = _FACES
    if kind == "warped":
        points[6, 1] += 0.29
    if kind == "skew":
        points = points @ np.array([[1, 0.04, 0.12], [-0.04, 2, 0.02], [0.05, 0, 1.0]])
    if kind == "slender":
        points[:, 1] *= 1e-5
    if kind == "tetra":
        points = points[[0, 1, 2, 6]]
        faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    mesh = _prism(prism) if kind == "concave" else _mesh(points, [faces])
    test = _copies(mesh, number=17)
    for position in [0.273, 0.614]:
        kw = dict(axis=2, position_m=position)
        reference = section.slice_cells(test, **kw)
        cut = section.slice_cells(test, **kw, allow_planar_center=True)
        np.testing.assert_array_equal(reference["cell_indices"], cut["cell_indices"])
        np.testing.assert_allclose(reference["areas_m2"], cut["areas_m2"], rtol=1e-13, atol=0)
        for a, b in zip(reference["polygons"], cut["polygons"], strict=True):
            np.testing.assert_array_equal(a, b)


def test_batch_does_not_hide_nonmanifold_or_folded_faces():
    mesh = _copies(_mesh(_CORNERS, [_FACES]))
    mesh["c0"][2] = 1
    with pytest.raises(ValueError, match="CFF cell 1"):
        section.slice_cells(mesh, axis=2, position_m=0.361, allow_planar_center=True)
    mesh = _copies(_mesh(_CORNERS, [_FACES]))
    mesh["face_nodes"][[9, 10]] = mesh["face_nodes"][[10, 9]]
    with pytest.raises(ValueError, match="CFF face 3"):
        section.slice_cells(mesh, axis=2, position_m=0.361, allow_planar_center=True)


def test_sparse_gather_bounds_reads_and_preserves_noncontiguous_ids():
    class Slab:
        def __init__(self):
            self.count = 0

        def __getitem__(self, key):
            self.count += 1
            if isinstance(key, slice):
                assert 0 < key.stop - key.start <= 131072
                return np.arange(key.start, key.stop, dtype=float)
            assert len(key) <= 512
            return np.array(key, dtype=float)

    ds = Slab()
    ids = np.r_[np.arange(50, 800000, 29), 900000, 8_000_000, 29_000_000]
    values = surfaces._gather([(32, 30000000, ds)], ids)
    assert ds.count < 15
    np.testing.assert_array_equal(values, ids - 32)


@pytest.mark.parametrize(
    "opts",
    [
        ["--overlay", "--streamlines"],
        ["--overlay", "--no-plots"],
        ["--velocity-phase", "phase-1"],
        ["--overlay", "--velocity-phase", ""],
        ["--overlay", "--velocity-phase", "phase-7"],
    ],
)
def test_velocity_mapping_requires_plots_and_known_domain(tmp_path, opts):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        _cli(pair(tmp_path), "--field", "pressure", *opts, "--output", out)
    assert not out.exists()


def test_overlay_uses_only_common_coverage_and_labels_resolved_aliases(monkeypatch):
    aliases = {"mixture": "phase-1", "vapor": "phase-8"}
    reader = SimpleNamespace(aliases=aliases, phases=set(aliases.values()))
    monkeypatch.setattr(section, "active_zones", lambda *a: {"speed": {1, 2, 3}})
    phase, valid = section.overlay_zones(reader, "mixture", [], {"vof": {1, 4}, "temperature": {2, 4}})
    assert (phase, valid) == ("phase-1", {1, 2})
    assert section.phase_label("phase-8", aliases) == "vapor (phase-8)"
    assert section.phase_label("phase-3", aliases) == "phase-3"
    with pytest.raises(ValueError, match="common"):
        section.overlay_zones(reader, "mixture", [], {"vof": {1, 4}, "temperature": {4}})


@pytest.mark.parametrize("stagnant", [False, True])
def test_overlay_does_not_silently_replace_the_scalar(tmp_path, stagnant):
    pytest.importorskip("matplotlib")
    files = pair(tmp_path)
    if stagnant:
        with h5py.File(files[1], "r+") as f:
            f["results/1/phase-1/cells/SV_U/1"][0] = 0
    out = tmp_path / "overlay"
    params = [
        "--field",
        "pressure",
        "--range",
        0,
        50,
        "--overlay",
        "--velocity-phase",
        "phase-1",
        "--strict",
    ]
    r = _cli(files, *params, "--output", out)
    meta = json.loads((out / "slice.json").read_bytes())
    assert r["passed"] == (not stagnant)
    assert r["overlay_velocity_phase"] == "phase-1"
    assert len(r["sections"][0]["summary"]) == 1
    assert r["sections"][0]["summary"][0]["area_weighted_mean"] == 12
    (image,) = meta["sections"][0]["images"]
    assert image["file"] == "plane-001-pressure.png" and image["color_range"] == [0, 50]
    assert image["streamlines"] == (not stagnant)
    assert image["velocity_phase"] == (None if stagnant else "phase-1")
    assert _cli(files, *params, "--verify", out)["verified"]
