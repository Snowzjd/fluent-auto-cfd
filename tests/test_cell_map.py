"""Offline CFF-map statistics, provenance, section view and CLI behavior."""

import csv
from html.parser import HTMLParser
from io import StringIO
import json
from math import sqrt
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import auto_cfd
from fluent_cfd.post import cell_audit, cell_map, cell_map_view, map_reference
from fluent_cfd.post.cell_slice import slice_cells
from fluent_cfd.results import digest, document, hashes, native_files


_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
          (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _geometry():
    # Every x-cut intersects four rectangles with area ratio 1:3:2:2.
    # The hot stream flows along -y and the cold along +z: their axial
    # velocity is intentionally different from the x-normal to the cut.
    points, faces = [], []
    for left, right in ((0, 1), (1, 4), (4, 6), (6, 8)):
        start = len(points)
        points.extend((.02*x, .001*(left+(right-left)*y), .001*z) for x, y, z in _CORNERS)
        faces.extend(tuple(start + i for i in reversed(face)) for face in _FACES)
    return {
        "xyz": np.asarray(points), "face_nodes": np.ravel(faces), "face_sizes": np.full(24, 4),
        "c0": np.repeat(np.arange(4), 6), "c1": np.full(24, -1),
        "temperature_k": np.array([300., 340., 290., 310.]),
        "gauge_pa": np.array([-12., 4., 20., np.nan]),
        "u": np.array([9., 8., -7., np.nan]),
        "v": np.array([2., -3., -1., np.nan]),
        "w": np.array([0., 0., -4., np.nan]),
    }


def _archive(tmp_path, status, arrays):
    suffix = "0" if status == "passed" else "1"
    source = tmp_path / ("20261212T193000Z-" + suffix * 12)
    (source / "results").mkdir(parents=True)
    for name in ("final.cas.h5", "final.dat.h5"):
        (source / "results" / name).write_bytes(b"\x89HDF\r\n\x1a\n" + name.encode("ascii") + suffix.encode("ascii"))
    document(source / "results/g3.json", {"passed": status == "passed"})
    manifest = {"command": "simulate", "version": "V221", "status": status, "solver_sha256": "c" * 64}
    if status == "passed":
        document(source / "results/g4.json", {"passed": True})
        manifest["evidence"] = hashes(source, "results/g3.json", "results/g4.json")
    else:
        document(source / "failure.json", {"status": "failed", "failed_stage": "G3"})
        for stage in ("setup", "solve"):
            (source / stage).mkdir()
            (source / stage / "fluent.trn").write_bytes(b"synthetic native transcript\n")
    document(source / "run-manifest.json", manifest)
    audit = {
        "schema": "fluent-auto-cfd/cell-audit-v1", "run_id": source.name,
        "source_status": status, "diagnostic_only": True, "verdict_changed": False,
        "case_sha256": "a" * 64, "mesh_sha256": "b" * 64,
        "solver_sha256": "c" * 64, "backend_sha256": "d" * 64,
        "evidence_sha256": hashes(source, "run-manifest.json", "results/g3.json"),
        "native_files": native_files(source / "results", "final.cas.h5", "final.dat.h5"),
        "mode": "steady", "iteration": 300, "cell_count": len(arrays["temperature_k"]),
        "failed_checks": [] if status == "passed" else ["advective_balance"],
        "bounds_m": {"x": [0, .02], "y": [0, .008], "z": [0, .001]},
        "domains": {"hot": {"zone": "inner_fluid", "axis": "-y", "cell_ids": [1, 2]},
                    "cold": {"zone": "annulus_fluid", "axis": "+z", "cell_ids": [3, 3]},
                    "solid": {"zone": "tube_wall", "axis": None, "cell_ids": [4, 4]}},
    }
    return source, audit


@pytest.fixture
def synthetic_map(tmp_path, monkeypatch):
    arrays = _geometry()
    cases = {status: _archive(tmp_path, status, arrays) for status in ("passed", "failed")}
    audits = {source: audit for source, audit in cases.values()}
    monkeypatch.setattr(cell_map, "_audited_cells", lambda source: (audits[source], arrays, {}))

    def replay_archive(source):
        audit = audits[source]
        record = _read(source / "run-manifest.json")
        proof = record.get("evidence", {})
        if hashes(source, *proof) != proof:
            raise ValueError("Full synthetic G4 proof changed")
        case = SimpleNamespace(sha256=audit["case_sha256"], mesh=SimpleNamespace(sha256=audit["mesh_sha256"]))
        g3 = {**_read(source / "results/g3.json"), "iteration": audit["iteration"],
              "files": native_files(source / "results", "final.cas.h5", "final.dat.h5")}
        return record, case, {}, {}, {}, g3, hashes(source, *audit["evidence_sha256"])

    monkeypatch.setattr(cell_audit, "_archive", replay_archive)

    def no_native(*args, **kwargs):
        pytest.fail("An offline map attempted native Solver work")

    monkeypatch.setattr(map_reference, "native_reference", no_native)
    return cases, arrays


def _read(path):
    return json.loads(path.read_bytes())


def _create(source, out, **kwargs):
    return cell_map.create(source, out, axis="x", fractions=[.24, .73], **kwargs)


def test_map_preserves_area_statistics_signed_projection_and_solid_nulls(tmp_path, synthetic_map):
    cases, _ = synthetic_map
    source, audit = cases["passed"]
    out = tmp_path / "offline-map"
    receipt = _create(source, out)
    sections = _read(out / "sections.json")

    assert receipt["solver_started"] is False and receipt["native"] is False
    assert receipt["agreement"] is None and receipt["values_checked"] == 0
    assert receipt["source_status"] == "passed" and receipt["verdict_changed"] is False
    assert receipt["sections"] == 2 and receipt["polygons"] == 8
    assert sections["run_id"] == source.name and sections["mode"] == "steady"
    assert sections["plane_axes"] == ["y", "z"]
    assert sections["case_sha256"] == audit["case_sha256"] and sections["native_files"] == audit["native_files"]
    assert sections["evidence_sha256"] == audit["evidence_sha256"]
    for plane, expected_x in zip(sections["planes"], [.0048, .0146]):
        assert plane["position_m"] == expected_x
        assert plane["area_m2"] == pytest.approx(8e-6)
        hot, cold, solid = (plane["domains"][r] for r in ("hot", "cold", "solid"))
        assert hot["cell_count"] == hot["polygons"] == 2
        assert hot["area_m2"] == pytest.approx(4e-6)
        assert hot["temperature_area_k"] == pytest.approx(330.)
        assert hot["temperature_area_std_k"] == pytest.approx(sqrt(300.))
        assert (hot["temperature_min_k"], hot["temperature_max_k"]) == (300., 340.)
        assert hot["pressure_area_pa"] == pytest.approx(0., abs=1e-14)
        assert hot["mean_speed_m_s"] == pytest.approx((sqrt(85) + 3*sqrt(73))/4)
        assert hot["flow_axis"] == "-y" and hot["reverse_axial_area_fraction"] == pytest.approx(.25)
        assert cold["flow_axis"] == "+z" and cold["reverse_axial_area_fraction"] == 1
        assert cold["pressure_area_pa"] == pytest.approx(20.)
        assert solid["temperature_area_k"] == 310. and solid["temperature_area_std_k"] == 0
        assert {"pressure_area_pa", "mean_speed_m_s", "flow_axis", "reverse_axial_area_fraction"}.isdisjoint(solid)

    rows = list(csv.DictReader(StringIO((out / "cells.csv").read_text(encoding="ascii"))))
    assert [r["cell_id"] for r in rows] == ["1", "2", "3", "4"] * 2
    assert [r["stream_axial_m_s"] for r in rows] == ["-2.0", "3.0", "-4.0", ""] * 2
    for row in (r for r in rows if r["domain"] == "solid"):
        assert (row["static_gauge_pa"], row["speed_m_s"], row["stream_axial_m_s"]) == ("", "", "")
    embedded = _html_source((out / "report.html").read_text(encoding="utf-8"))
    assert embedded["metadata"] == sections
    assert embedded["values"][0][3][:7] == [4, 2, 310., None, None, None, pytest.approx(2e-6)]
    assert cell_map.verify(source, out, expected_sha256=receipt["map_sha256"])["verified"] is True


class _Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.script = None
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        if tag == "script":
            self.script = attrs.get("id")

    def handle_endtag(self, tag):
        if tag == "script":
            self.script = None

    def handle_data(self, data):
        if self.script == "source":
            self.parts.append(data)


def _html_source(html):
    parser = _Scripts()
    parser.feed(html)
    assert len([tag for tag, _ in parser.tags if tag == "script"]) == 2
    assert all("src" not in attrs for tag, attrs in parser.tags if tag == "script")
    return json.loads("".join(parser.parts))


def test_report_embeds_json_escaped_and_keeps_metadata_round_trip():
    threat = '</script><img src="https://example.invalid" onerror="alert(1)">&\u2028'
    data = {"run_id": threat, "zones": {"hot": threat}, "failed_checks": [threat]}
    html = cell_map_view.render_map(data, [[[1, 0, 300., None, None, None, 1e-6, [0., 0., 1., 0., 1., 1.]]]])
    assert "<img" not in html and threat not in html
    assert "\\u003c/script\\u003e" in html and "\\u0026\\u2028" in html
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    assert _html_source(html)["metadata"] == data


@pytest.mark.parametrize(("change", "message"), [
    ({"axis": "q", "fractions": [.2]}, "global coordinate frame"),
    ({"axis": "x", "fractions": [0.]}, "distinct increasing"),
    ({"axis": "x", "fractions": [.3, .3]}, "distinct increasing"),
    ({"axis": "x", "fractions": [.3, .2]}, "distinct increasing"),
    ({"axis": "x", "fractions": [True]}, "distinct increasing"),
    ({"axis": "x", "fractions": [.5]}, "face center"),
])
def test_invalid_or_degenerate_planes_fail_without_creating_output(tmp_path, synthetic_map, change, message):
    cases, _ = synthetic_map
    out = tmp_path / "uncreated"
    with pytest.raises(ValueError, match=message):
        cell_map.create(cases["passed"][0], out, **change)
    assert not out.exists()


def test_offline_launcher_rejected_and_source_output_is_never_reused(tmp_path, synthetic_map):
    cases, _ = synthetic_map
    source, _ = cases["passed"]
    with pytest.raises(ValueError, match="only used with explicit native verification"):
        _create(source, tmp_path / "uncreated", exe=tmp_path / "never-run.exe")
    assert not (tmp_path / "uncreated").exists()
    with pytest.raises(ValueError, match="fresh output directory outside"):
        _create(source, source / "subdirectory")
    out = tmp_path / "new-map"
    _create(source, out)
    with pytest.raises(ValueError, match="fresh output directory outside"):
        _create(source, out)


@pytest.mark.parametrize("name", ["report.html", "cells.csv", "sections.json"])
def test_replay_detects_each_changed_artifact_even_if_receipt_is_resealed(tmp_path, synthetic_map, name):
    cases, _ = synthetic_map
    source, _ = cases["passed"]
    out = tmp_path / "original-map"
    original = _create(source, out)
    artifact = out / name
    artifact.write_bytes(artifact.read_bytes() + b" \n")
    with pytest.raises(ValueError, match=name):
        cell_map.verify(source, out, expected_sha256=original["map_sha256"])

    manifest = out / "map-manifest.json"
    receipt = _read(manifest)
    receipt["files"][name] = digest(artifact)
    manifest.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="Map receipt differs"):
        cell_map.verify(source, out)


@pytest.mark.parametrize(("relative", "message"), [
    ("results/g3.json", "source archive changed"),
    ("results/final.dat.h5", "SHA-256 mismatch"),
])
def test_file_identity_is_rechecked_after_geometry(tmp_path, synthetic_map, monkeypatch, relative, message):
    cases, _ = synthetic_map
    source, _ = cases["passed"]
    original = cell_map._map
    file = source / relative

    def in_flight(*args, **kwargs):
        result = original(*args, **kwargs)
        file.write_bytes(file.read_bytes() + b" ")
        return result

    monkeypatch.setattr(cell_map, "_map", in_flight)
    out = tmp_path / "interrupted-map"
    with pytest.raises(ValueError, match=message):
        _create(source, out)
    assert not (out / "map-manifest.json").exists()


def test_replay_rejects_different_source_and_preserves_rejected_diagnosis(tmp_path, synthetic_map):
    cases, _ = synthetic_map
    source, audit = cases["failed"]
    out = tmp_path / "rejected-map"
    original = _create(source, out)

    assert original["source_status"] == "failed" and original["verdict_changed"] is False
    sections = _read(out / "sections.json")
    assert sections["diagnostic_only"] is True and sections["failed_checks"] == ["advective_balance"]
    assert _html_source((out / "report.html").read_text(encoding="utf-8"))["metadata"]["source_status"] == "failed"
    assert cell_map.verify(source, out, expected_sha256=original["map_sha256"])["source_status"] == "failed"
    assert hashes(source, *audit["evidence_sha256"]) == audit["evidence_sha256"]
    with pytest.raises(ValueError, match="Map receipt differs"):
        cell_map.verify(cases["passed"][0], out, expected_sha256=original["map_sha256"])


def test_cli_distinguishes_offline_diagnosis_native_disagreement_and_offline_verification(
    tmp_path, synthetic_map, monkeypatch, capsys
):
    cases, _ = synthetic_map
    rejected, _ = cases["failed"]
    untouched = tmp_path / "offline-cli"
    base = ["cell-map", str(rejected), "--axis", "x", "--fractions", ".24"]
    assert auto_cfd.main([*base, "--output", str(untouched)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is True and result["source_status"] == "failed"
    assert result["agreement"] is None and result["solver_started"] is False
    assert auto_cfd.main([*base, "--output", str(tmp_path / "forbidden"), "--fluent-exe", "fake.exe"]) == 1
    assert "explicit native verification" in json.loads(capsys.readouterr().err)["error"]

    calls = []
    def native(source, location, audit, data, *, replay, exe=None):
        assert source == rejected and data["run_id"] == rejected.name
        calls.append((replay, exe))
        if not replay:
            location.mkdir()
            document(location / "comparison.json", {
                "run_id": audit["run_id"], "passed": False, "values_checked": 1, "native_iterations": 0,
                "comparisons": [{"position_m": .0048, "domain": "hot", "metric": "area_m2", "unit": "m^2",
                                 "offline": 4e-6, "native": 5e-6, "absolute_error": 1e-6, "limit": 5e-9,
                                 "command_line": 85, "passed": False}],
            })
        return {"passed": False}

    monkeypatch.setattr(map_reference, "native_reference", native)
    flagged = tmp_path / "native-cli"
    assert auto_cfd.main([*base, "--output", str(flagged), "--native"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is False and result["agreement"] is False and result["source_status"] == "failed"
    assert result["verdict_changed"] is False and result["values_checked"] == 1
    assert auto_cfd.main(["verify-cell-map", str(rejected), "--report", str(flagged),
                          "--map-sha256", result["map_sha256"]]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["verified"] is True and verified["agreement"] is False and verified["solver_started"] is False
    assert calls == [(False, None), (True, None)]


def test_full_g4_proof_is_replayed_after_html_generation(tmp_path, synthetic_map, monkeypatch):
    cases, _ = synthetic_map
    source, _ = cases["passed"]
    original = cell_map._artifacts
    final_readback = source / "results/g4.json"

    def modify_after_render(*args, **kwargs):
        contents = original(*args, **kwargs)
        final_readback.write_bytes(final_readback.read_bytes() + b" ")
        return contents

    monkeypatch.setattr(cell_map, "_artifacts", modify_after_render)
    out = tmp_path / "unsealed-map"
    with pytest.raises(ValueError, match="Full synthetic G4 proof changed"):
        _create(source, out)
    assert not (out / "report.html").exists()
    assert not (out / "map-manifest.json").exists()


def test_disjoint_polygons_can_share_one_cell_id_without_double_counting_cells(synthetic_map):
    cases, arrays = synthetic_map
    _, audit = cases["passed"]
    cut = slice_cells(arrays, axis=0, position_m=.0048)

    def rectangle(left, right):
        return np.array([[left, 0], [right, 0], [right, .001], [left, .001]])

    cut["polygons"] = [rectangle(0, .0004), rectangle(.0004, .001), *cut["polygons"][1:]]
    cut["areas_m2"] = np.r_[.4e-6, .6e-6, cut["areas_m2"][1:]]
    cut["cell_indices"] = np.r_[0, cut["cell_indices"]]
    plane, rows = cell_map._plane(audit, arrays, cut, .24)

    assert [r[0] for r in rows] == [1, 1, 2, 3, 4]
    hot = plane["domains"]["hot"]
    assert hot["cell_count"] == 2 and hot["polygons"] == 3
    assert hot["temperature_area_k"] == pytest.approx(330.)
    assert hot["temperature_area_std_k"] == pytest.approx(sqrt(300.))
