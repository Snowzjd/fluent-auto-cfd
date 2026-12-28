"""One workbook for original monitor samples and verified analysis tables."""

from __future__ import annotations

import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

h5py = pytest.importorskip("h5py")

import test_casework_archive as factory
from fluent_cfd.casework import review_tables, workbook
from fluent_cfd.casework.storage import signature
from test_casework_review import cli, source


def contents(path):
    result = {}
    with ZipFile(path) as z:
        assert not z.testzip()
        names = ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
        for j, tag in enumerate(names, 1):
            doc = ET.fromstring(z.read(f"xl/worksheets/sheet{j}.xml"))
            assert not doc.findall(".//{*}f")
            rows = doc.findall(".//{*}row")
            result[tag.attrib["name"]] = [" ".join(r.itertext()) for r in rows]
    return result


def test_full_workbook_replays_once_and_matches_the_checked_csv_controls(tmp_path, monkeypatch):
    root, _ = source(tmp_path, monkeypatch)
    out = tmp_path / "book"
    r = cli(root, "--output", out, "--no-plots", "--full-workbook", "--every", 7)
    expected = ["检查点", "求解参数", "场值范围"]
    assert r["summary"]["additional_sheets"] == expected
    book = json.loads((out / "workbook/workbook.json").read_bytes())
    sheets = contents(out / "workbook/monitors.xlsx")
    assert set(book["rows"]) == set(sheets)
    assert [d["sheet"] for d in book["review_tables"]] == expected
    assert "检查点、求解参数、场值范围" in (out / "index.html").read_text("utf8")
    for item in book["review_tables"]:
        assert item["sha256"] == signature(out / item["file"])
        assert len(sheets[item["sheet"]]) == book["rows"][item["sheet"]] + 2
    assert "压力松弛系数" in sheets["求解参数"][1] and "part-0001" in sheets["求解参数"][2]
    verify = ["--verify", out, "--review-sha256", r["review_sha256"]]
    assert cli(root, *verify)["verified"]
    (out / "report/controls.csv").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        cli(root, *verify)


def test_two_zones_share_one_sheet_without_losing_identity_or_direction(tmp_path, monkeypatch):
    generate = factory.dat

    def with_rates(*args, **kwargs):
        data = generate(*args, **kwargs)
        with h5py.File(data, "r+") as f:
            group = f.require_group("results/1/phase-1/faces")
            factory._vector(group, "SV_FLUX/1", [-0.25, 0.25, 0.0, 0.0])
        return data

    monkeypatch.setattr(factory, "dat", with_rates)
    root, _ = source(tmp_path, monkeypatch)
    out = tmp_path / "out"
    opts = [
        "--zone",
        "inlet",
        "--zone",
        "outlet",
        "--field",
        "mass_flow",
        "--track-faces",
        "--full-workbook",
        "--no-plots",
        "--statistics",
    ]
    result = cli(root, *opts, "--output", out)
    assert result["summary"]["history_frames"] == 2
    tabs = contents(out / "workbook/monitors.xlsx")
    assert all(k in tabs for k in ["面区历史", "面区统计", "逐面流向", "分向流量"])
    assert "逐面流向" in " ".join(tabs["说明"])
    tracked = tabs["逐面流向"]
    assert len(tracked) == 4 and "正向次数" in tracked[1] and "负向次数" in tracked[1]
    assert "inlet" in tracked[2] and "outlet" in tracked[3]
    assert "流入为正" in tracked[3] and "负向流量大小" in tabs["分向流量"][1]
    assert cli(root, "--verify", out)["verified"]
    with pytest.raises(ValueError, match="selection differs"):
        cli(root, "--verify", out, "--no-plots")


def test_plain_workbook_unaffected_and_noncanonical_option_rejected(tmp_path, monkeypatch):
    root, _ = source(tmp_path, monkeypatch)
    out = tmp_path / "standard"
    cli(root, "--no-plots", "--output", out)
    meta = json.loads((out / "review.json").read_bytes())
    assert "full_workbook" not in meta["selection"]
    assert "检查点" not in contents(out / "workbook/monitors.xlsx")
    meta["selection"]["full_workbook"] = False
    (out / "review.json").write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(ValueError, match="Noncanonical"):
        cli(root, "--verify", out)


def test_frozen_tables_preserve_identifiers_spellings_and_reject_changed_files(tmp_path):
    path = tmp_path / "face.csv"
    path.write_text(
        "zone,zone_id,metric,value\n0004,8000000000000007,sum,0.05\n=1+1,4,sum,\n", encoding="utf8"
    )
    table = review_tables.Table(path, "面区历史", signature(path))
    head = table.header()
    rows = list(table.rows(head))
    assert rows == [["0004", "8000000000000007", "逐面流率合计", 0.05], ["=1+1", 4, "逐面流率合计", None]]
    assert 't="inlineStr"' in workbook._cell("B3", rows[1][0], False)
    path.write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        table.header()


def test_iteration_window_terms_and_missing_values_are_not_relabelled_as_zero():
    assert review_tables._value("step", "") is None
    assert review_tables._value("step", "0") == 0
    assert review_tables._value("source", "c1") == "C1 邻元"
    assert review_tables._value("field", "001") == "001"
    assert review_tables._label("端口流向", "net_outward_kg_s") == "净流出 (kg/s)"
    with pytest.raises(ValueError, match="Nonfinite"):
        review_tables._value("value", "1e600")
