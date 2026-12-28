"""Offline section picking must use the exact saved polygons and field values."""

from __future__ import annotations

import base64
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from fluent_cfd.casework import section_view
from fluent_cfd.casework.storage import signature
from test_casework_cell_zones import two
from test_casework_probe import pair
from test_casework_slice_comparison import run
from test_casework_slices import _brick, _csv


def decode(string, dtype="<f8"):
    return np.frombuffer(base64.b64decode(string, validate=True), dtype=dtype)


def page(path):
    text = path.read_text(encoding="utf8")
    assert "%%SECTION%%" not in text and "connect-src 'none'" in text
    assert not re.search(r"<[^>]*\s(?:src|href)=|innerHTML|document\.write|eval\(|fetch\(", text)
    (content,) = re.findall(r'id="payload">([^<]+)</script>', text)
    return json.loads(content)


def test_viewer_values_topology_and_content_are_bound_to_pin(tmp_path):
    files = pair(tmp_path)
    target = tmp_path / "case"
    flags = ["--viewer", "--field", "pressure", "--field", "speed", "--csv"]
    result = run(files, *flags, "--output", target)
    name = result["sections"][0]["viewer"]
    assert name == "plane-001-view.html" and name in (target / "index.html").read_text("utf8")
    data = page(target / name)
    assert data["axes"] == ["X", "Y"] and data["bounds"] == [0, 0, 1, 1]
    assert data["fixed"] is data["position"] is data["reference"] is None
    assert data["count"] == 1 and data["clock"].startswith("iteration")
    assert data["zones"][str(int(decode(data["zoneIds"])[0]))] == "duct"
    assert decode(data["ids"]).tolist() == [1]
    assert decode(data["offset"], "<u4").tolist() == [0, 4]
    assert sorted(decode(data["points"]).reshape(-1, 2).tolist()) == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert decode(data["centers"]).tolist() == [0.5, 0.5] and decode(data["areas"]).tolist() == [1]
    pressure, speed = data["fields"]
    assert pressure["unit"] == "Pa" and pressure["original"]["flat"]
    assert speed["unit"] == "m/s" and all("delta" not in e for e in data["fields"])
    (row,) = _csv(target / "section-values.csv")
    for item in data["fields"]:
        values = item["current"]
        assert values["high"] == values["low"] == values["masked"] == 0
        assert decode(values["values"]).item() == values["min"] == values["max"] == float(row[item["key"]])
        assert len(decode(data["palettes"][item["original"]["palette"]], "u1")) == 768
    verify = [*flags, "--verify", target, "--slice-sha256", result["slice_sha256"]]
    assert run(files, *verify)["verified"]
    (target / name).write_bytes(b"stale")
    with pytest.raises(ValueError, match="SHA-256"):
        run(files, *verify)


def test_comparison_shared_scale_and_fixed_change_only(tmp_path):
    a, b = two(tmp_path)
    pins = list(map(signature, [*a, *b]))
    out = tmp_path / "compare"
    run(a, "--field", "pressure", "--viewer", "--reference", *b, "--range", -1, 3, "--output", out)
    data = page(out / "plane-001-view.html")
    assert data["reference"] and {"RdBu_r", "viridis"} <= data["palettes"].keys()
    (field,) = data["fields"]
    assert field["original"]["limits"] == [12, 14.5]
    assert field["difference"]["limits"] == [-1, 3]
    assert [decode(field[k]["values"]).item() for k in ("current", "reference", "delta")] == [
        12,
        14.5,
        -2.5,
    ]
    assert list(map(signature, [*a, *b])) == pins


def test_each_cut_has_independent_geometry_and_no_false_zero_range(tmp_path):
    files = _brick(tmp_path)
    out = tmp_path / "self"
    report = run(
        files,
        "--viewer",
        "--field",
        "speed",
        "--axis",
        "x",
        "--fraction",
        0.25,
        "--fraction",
        0.75,
        "--reference",
        *files,
        "--output",
        out,
    )
    for plane, x in zip(report["sections"], [12.75, 14.25], strict=True):
        data = page(out / plane["viewer"])
        assert data["fixed"] == "X" and data["position"] == pytest.approx(x)
        assert data["axes"] == ["Y", "Z"] and decode(data["areas"]).item() == pytest.approx(32)
        (entry,) = data["fields"]
        assert entry["difference"]["flat"] and entry["difference"]["limits"] == [0, 0]
        assert decode(entry["delta"]["values"]).item() == 0


def test_masked_and_untrusted_labels_are_not_html_or_interpolated(tmp_path):
    zone = SimpleNamespace(id=7, name="</script><img src=unsafe>&")
    poly = np.array([[0, 0], [2, 0], [1, 1], [0, 1]], dtype=float)
    cut = {
        "polygons": [poly, poly + 4],
        "cell_indices": np.array([10, 17]),
        "plane_axes": (2, 0),
        "zone_ids": np.array([7, 7]),
        "axis": 1,
        "position_m": 3,
    }
    path = tmp_path / "offline.html"
    section_view.write(
        path,
        cut,
        [zone],
        np.array([1.5, 1.5]),
        np.array([[0.7, 0.5], [4.7, 4.5]]),
        {"vof": np.array([np.nan, 0.31])},
        {"fields": ["vof"], "streamlines": False, "range": None},
        "mix",
        "step 1",
        None,
    )
    data = page(path)
    assert data["zones"]["7"] == zone.name and zone.name not in path.read_text("utf8")
    assert decode(data["ids"]).tolist() == [11, 18]
    (item,) = data["fields"]
    assert item["original"]["limits"] == [0, 1] and item["current"]["masked"] == 1
    assert item["current"]["low"] == item["current"]["high"] == 1
    assert np.isnan(decode(item["current"]["values"])[0])


def test_streamline_source_includes_speed_and_no_implicit_phase_change(tmp_path):
    files = pair(tmp_path)
    target = tmp_path / "stream"
    run(files, "--viewer", "--streamlines", "--output", target)
    data = page(target / "plane-001-view.html")
    assert [e["key"] for e in data["fields"]] == ["speed"]
    assert "phase-1" in data["domain"]


def test_viewer_validation_and_memory_budget_leave_no_partial_report(tmp_path, monkeypatch):
    files = pair(tmp_path)
    assert run(files, "--list-fields", "--strict")["input_check"] == "full"
    with pytest.raises(ValueError, match="list-fields"):
        run(files, "--viewer", "--list-fields")
    target = tmp_path / "budget"
    args = ["--viewer", "--field", "u", "--output", target]
    with pytest.raises(ValueError, match="viewer requires"):
        run(files, *args, "--no-plots")
    monkeypatch.setattr(section_view, "_MAX_BYTES", 64)
    monkeypatch.setattr(section_view, "_encode", lambda *_: pytest.fail("encoding over budget"))
    with pytest.raises(ValueError, match="128 MiB"):
        run(files, *args)
    assert not target.exists()


@pytest.mark.parametrize("values", [[np.nan, np.nan], [3, np.inf], [-np.inf, 8]])
def test_invalid_fields_cannot_be_colored(values):
    with pytest.raises(ValueError, match="finite field"):
        section_view._field(np.array(values))
