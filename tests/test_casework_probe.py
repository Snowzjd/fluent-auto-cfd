"""CLI probes and resource bounds. No Fluent installation or imported project is needed."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from auto_cfd import main, parser
from auto_cfd_case import parser as portable
from fluent_cfd.casework import caseio, fields, probe, surfaces
from fluent_cfd.casework.storage import signature
from test_casework_archive import _vector, cas, dat


def pair(folder):
    case = cas(folder)
    data = dat(folder)
    with h5py.File(case, "r+") as f:
        settings = f["settings"]
        old = settings["Rampant Variables"][0]
        del settings["Rampant Variables"]
        settings["Rampant Variables"] = np.array(
            [old.replace(b"(rp-3d? . #f)", b"(rp-3d? . #f) (rp-axi? . #f)")]
        )
        topo = f["meshes/1/faces/zoneTopology"]
        topo["minId"] = [1, 2, 3]
        topo["maxId"] = [1, 2, 4]
        rings = f["meshes/1/faces/nodes/1"]
        rings.attrs["minId"], rings.attrs["maxId"] = [1], [4]
    with h5py.File(data, "r+") as f:
        zones = f.create_group("results/1/phase-1/faces")
        _vector(zones, "SV_P/1", [12.0, -4.0, 2.0, 3.0])
        _vector(zones, "SV_FLUX/1", [-0.125, 0.125, 0.0, 0.0])
    return case, data


def test_cli_probe_distinguishes_lookup_and_evidence(tmp_path, capsys):
    case, data = pair(tmp_path)
    original = [signature(p) for p in (case, data)]
    cli = ["case", "probe", "--case", str(case), "--data", str(data)]
    assert main(cli) == 0
    a = json.loads(capsys.readouterr().out)
    assert not a["launched"] and not a["complete_mesh_fingerprint"]
    assert "geometry_sha256" not in a["case"] and "files" not in a
    assert a["case"]["mode"] == "steady"
    assert not {"dt", "inner"} & a["case"].keys()
    assert main(cli + ["--zone", "outlet", "--list-fields"]) == 0
    b = json.loads(capsys.readouterr().out)
    assert len(b["case"]["zones"]) == 1
    zone = b["face_fields"]["zones"][0]
    assert zone["name"] == "outlet" and "mass_flow" in zone["fields"]["phase-1"]["native"]
    out = tmp_path / "结果 样本"
    options = [
        "--zone",
        "inlet",
        "--zone",
        "outlet",
        "--field",
        "pressure",
        "--field",
        "mass_flow",
        "--face-csv",
        "--output",
        str(out),
    ]
    assert main(cli + options) == 0
    report = json.loads(capsys.readouterr().out)
    record = report.pop("saved")
    assert report["input_check"] == "full" and report["complete_mesh_fingerprint"]
    assert sorted(report["files"].values()) == sorted(original)
    assert report == json.loads((out / "probe.json").read_bytes())
    assert record["sha256"] == signature(out / "probe.json")
    assert report["face_values_sha256"] == signature(out / "face-values.csv")
    with (out / "face-values.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [float(row["value"]) for row in sorted(rows, key=lambda x: int(x["sample"]))] == [
        12.0,
        0.125,
        -4.0,
        -0.125,
    ]
    assert [row["sample"] for row in report["samples"]] == [1, 2, 3, 4]
    assert report["samples"][1]["flow"]["direction"] == "inward_positive"
    assert main(cli + options) == 1
    assert json.loads(capsys.readouterr().err)["status"] == "failed"
    assert original == [signature(p) for p in (case, data)]
    assert main(cli + ["--data-sha256", "0" * 64]) == 1
    assert "SHA-256" in json.loads(capsys.readouterr().err)["error"]


def test_wide_rows_preserve_field_order_face_ids_and_units_across_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(surfaces, "_MAX_FACES", 1)
    case, data = pair(tmp_path)
    target = tmp_path / "wide"
    report = probe.query(
        case,
        data,
        zones=["walls", "outlet"],
        fields=["mass_flow", "pressure"],
        face_wide=True,
        output=target,
    )
    assert report["face_values_layout"] == "wide"
    assert report["face_values_sha256"] == signature(target / "face-values.csv")
    assert report["face_summary_sha256"] == signature(target / "face-summary.csv")
    with (target / "face-values.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0])[-2:] == ["mass_flow", "pressure"]
    assert [(x["zone"], int(x["face_id"]), float(x["pressure"])) for x in rows] == [
        ("walls", 3, 2.0),
        ("walls", 4, 3.0),
        ("outlet", 2, -4.0),
    ]
    assert float(rows[-1]["mass_flow"]) == -0.125
    assert rows[-1]["z_m"] == "" and rows[-1]["area_m2"] == ""
    assert rows[0]["phase"] == "phase-1" and rows[0]["source"] == "native"
    with (target / "face-summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        stats = list(csv.DictReader(stream))
    assert len(stats) == 4 and float(stats[1]["length_weighted_mean"]) == 2.5
    assert stats[1]["mass_weighted_mean"] == "" and stats[1]["unit"] == "Pa"
    assert float(stats[-1]["mass_weighted_mean"]) == -4.0
    assert stats[-1]["flow_direction"] == "inward_positive" and stats[-1]["flow_negative_count"] == "1"


def test_summary_does_not_require_expensive_per_face_export(tmp_path):
    c, d = pair(tmp_path)
    out = tmp_path / "summary"
    probe.query(c, d, zones=["inlet"], fields=["pressure"], output=out)
    assert {f.name for f in out.iterdir()} == {"probe.json", "face-summary.csv"}
    with pytest.raises(ValueError, match="Choose"):
        probe.query(c, d, face_wide=True, face_csv=True)
    with pytest.raises(ValueError, match="--output"):
        probe.query(c, d, zones=["inlet"], fields=["pressure"], face_wide=True)


@pytest.mark.parametrize("unsafe", ["=1+2", " -12", "\tname", "＠foo", "+3", "@sum", "\ruser"])
def test_spreadsheet_zone_is_escaped_without_modifying_normal_names(unsafe):
    assert probe._label(unsafe) == "'" + unsafe
    assert probe._label("管侧 2-D") == "管侧 2-D"


def test_lookup_skips_mesh_payload_and_cell_fields_but_full_guard_does_not(tmp_path, monkeypatch):
    c, d = pair(tmp_path)

    def forbidden(*a, **kw):
        pytest.fail("A metadata lookup read the mesh, rehashed a file or allocated a full cell mask")

    with monkeypatch.context() as m:
        for obj, name in (
            (caseio, "_geometry"),
            (caseio, "signature"),
            (fields, "_zone_mask"),
            (fields, "fields"),
        ):
            m.setattr(obj, name, forbidden)
        v = probe.query(c, d, zones=["walls"], fields=["pressure"])
        assert v["samples"][0]["stats"]["length_weighted_mean"] == 2.5
        probe.query(c, d, list_fields=True)
    with h5py.File(c, "r+") as h:
        h["meshes/1/nodes/coords/1"][3, 0] = np.nan
    assert not probe.query(c, d)["complete_mesh_fingerprint"]
    with pytest.raises(ValueError, match="Nonfinite mesh"):
        probe.query(c, d, strict=True)
    with pytest.raises(ValueError, match="Nonfinite mesh"):
        caseio.inspect(c, d)


@pytest.mark.parametrize(
    "options",
    [
        {"zones": ["not-a-zone"]},
        {"zones": ["duct"], "list_fields": True},
        {"source": "native"},
        {"phase": "liquid"},
        {"fields": ["pressure"]},
        {"face_csv": True},
        {"fields": ["pressure"], "list_fields": True, "zones": ["outlet"]},
        {"fields": ["pressure"], "zones": ["outlet"], "source": "c1"},
        {"zones": ["outlet"], "fields": ["temperature"]},
    ],
)
def test_missing_or_ambiguous_request_is_not_fabricated(tmp_path, options):
    with pytest.raises(ValueError):
        probe.query(*pair(tmp_path), **options)


def test_sample_interruption_has_no_accepted_csv(tmp_path, monkeypatch):
    c, d = pair(tmp_path)
    current = surfaces.sample_zones

    def fail(*args, **kwargs):
        current(*args, **kwargs)
        raise ValueError("rejected after reading")

    monkeypatch.setattr(surfaces, "sample_zones", fail)
    out = tmp_path / "report"
    with pytest.raises(ValueError, match="rejected after reading"):
        probe.query(c, d, fields=["pressure"], zones=["outlet"], face_csv=True, output=out)
    assert not list(out.iterdir())


def test_multi_zone_queries_open_each_hdf_pair_once_and_reuse_checked_connectivity(tmp_path, monkeypatch):
    c, d = pair(tmp_path)
    visits = []
    for name in ("_Reader", "_geometry_index", "_offset"):
        fn = getattr(surfaces, name)

        def observe(*args, call=fn, label=name, **kwargs):
            visits.append(label)
            return call(*args, **kwargs)

        monkeypatch.setattr(surfaces, name, observe)
    result = probe.query(c, d, zones=["inlet", "outlet", "walls"], fields=["pressure", "mass_flow"])
    assert [s["sample"] for s in result["samples"]] == list(range(1, 7))
    assert visits == ["_Reader", "_geometry_index", "_offset"]


def test_catalog_filters_before_field_checks_and_preserves_actual_units(tmp_path, monkeypatch):
    c, d = pair(tmp_path)
    checked = []
    base = surfaces._Reader.status

    def trace(self, zone, *args):
        checked.append(zone.name)
        return base(self, zone, *args)

    monkeypatch.setattr(surfaces._Reader, "status", trace)
    result = probe.query(c, d, zones=["outlet"], list_fields=True)
    assert set(checked) == {"outlet"}
    assert result["face_fields"]["units"]["pressure"] == "Pa"


def test_zone_preflight_limits_total_records_and_validates_all_zones_before_callbacks(
    tmp_path, monkeypatch
):
    c, d = pair(tmp_path)
    info = caseio.metadata(c, d)["case"]
    for bad in ([], "inlet", ["inlet", "inlet"], ["inlet", "unknown"]):
        with pytest.raises(ValueError):
            surfaces.sample_zones(c, d, info, bad, ["pressure"], on_rows=lambda *a: pytest.fail())
    monkeypatch.setattr(surfaces, "_MAX_ROWS", 2)
    with pytest.raises(ValueError, match="Per-face JSON"):
        surfaces.sample_zones(c, d, info, ["inlet", "walls"], ["pressure"], include_values=True)
    groups = surfaces.sample_zones(c, d, info, ["walls", "inlet"], ["pressure"])
    assert groups["inlet"]["pressure"] == surfaces.sample(c, d, info, "inlet", "pressure")


def test_explicit_pairing_and_consistent_input_stamps(tmp_path, monkeypatch):
    c, d = pair(tmp_path)
    renamed = c.rename(tmp_path / "alternate.cas.h5")
    with pytest.raises(ValueError, match="another Case"):
        probe.query(renamed, d)
    assert probe.query(renamed, d, allow_renamed=True)["renamed_pair"]
    count = iter(range(5))
    monkeypatch.setattr(probe, "_stamp", lambda p: next(count))
    with pytest.raises(ValueError, match="changed"):
        probe.query(renamed, d, allow_renamed=True)


def test_inventory_spans_preserve_all_covered_fluid_and_allow_solid_gaps():
    n = 10**10
    # Complexity depends on zone and dataset counts, never on the highest cell ID.
    caseio._cover([(1, 6), (10, n)], [(10, n), (0, 2), (2, 6)], "P")
    caseio._cover([(0, 9), (10, 14)], [(0, 20)], "X")
    with pytest.raises(ValueError, match="Missing"):
        caseio._cover([(0, 9)], [(0, 2), (3, 9)], "X")
    with pytest.raises(ValueError, match="Incompatible"):
        caseio._cover([(0, 9)], [(3, 9), (0, 5)], "X")


def test_cff_invalid_ranges_rejected_without_values(tmp_path):
    c, d = pair(tmp_path)
    with h5py.File(d, "r+") as f:
        _vector(f["results/1/phase-1/cells"], "SV_P/7", [233.0])
    for load in (caseio.metadata, caseio.inspect):
        with pytest.raises(ValueError, match="Incompatible Data"):
            load(c, d)


def test_source_and_portable_have_same_new_options():
    for cmd in (
        ["probe", "--case", "duct.cas.h5", "--strict"],
        [
            "probe",
            "--case",
            "a.cas.h5",
            "--data",
            "a.dat.h5",
            "--zone",
            "mid",
            "--field",
            "pressure",
            "--source",
            "c1",
        ],
        ["step-compare", "left", "right", "--output", "diff"],
        ["step-compare", "left", "right", "--verify", "diff/step-comparison.json"],
    ):
        assert vars(parser().parse_args(["case", *cmd])) == vars(portable().parse_args(["case", *cmd]))


def test_comparison_cli_roundtrip_and_nonoverwriting(tmp_path, monkeypatch, capsys):
    from fluent_cfd.casework import stepcheck

    def check(first, second, **checks):
        assert (first, second) == (Path("a"), Path("b"))
        assert checks == dict(expected_first="a" * 64, expected_second="b" * 64)
        return dict(
            schema=stepcheck.SCHEMA,
            classification="reproduction",
            comparable=True,
            review_required=True,
            solver_started=False,
        )

    monkeypatch.setattr(stepcheck, "compare", check)
    cli = ["case", "step-compare", "a", "b", "--first-sha256", "a" * 64, "--second-sha256", "b" * 64]
    out = tmp_path / "comparison"
    assert main(cli + ["--output", str(out)]) == 0
    r = json.loads(capsys.readouterr().out)
    saved = out / "step-comparison.json"
    assert r["saved"]["sha256"] == signature(saved)
    assert main(cli + ["--verify", str(saved)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    assert main(cli + ["--output", str(out)]) == 1
