"""Offline Excel exports use the accepted clock and keep non-completion visible."""

from __future__ import annotations

import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
from auto_cfd import main
from auto_cfd_case import parser
from fluent_cfd.casework import replay, workbook
from fluent_cfd.casework.storage import signature


def run_data(mode="transient", status="completed", outlet="out"):
    info = {
        "zones": [
            {"id": 5, "kind": "velocity-inlet", "name": "in"},
            {"id": 9, "kind": "pressure-outlet", "name": outlet},
        ]
    }
    receipt = {"status": status, "manifest_sha256": "d" * 64}
    if status == "review_required":
        receipt["review"] = "mass storage"
    rows = [
        {
            "iteration": 100 + i * 3,
            "step": 40 + i,
            "time_s": 0.4 + 0.01 * i,
            "dt": 0.01,
            "inner_iterations": 3,
            "residual_max_ratio": 0.06,
            "residuals": {"continuity": 0.6e-7 * i, **({"energy": 2e-9} if i > 2 else {})},
            "mass_kg_s": {"Net": 0.0, "in": 1.0, outlet: -1.0},
            "pressure_pa": {"in": 800.0, outlet: 50.0},
            "temperature_k": {"in": 343.17},
            "net_fraction": 0.0,
        }
        for i in range(1, 6)
    ]
    return {
        "receipt": receipt,
        "bundle": {"plan": {"mode": mode}, "source": {"case": info}},
        "parts": [
            {"initial": {"iteration": 100, "step": 40}, "records": rows[:2]},
            {"initial": {"iteration": 106, "step": 42}, "records": rows[2:]},
        ],
    }


def parse(out, every=2, check=False, extra=()):
    return parser().parse_args(
        [
            "case",
            "workbook",
            "sample",
            "--every",
            str(every),
            "--verify" if check else "--output",
            str(out),
            *extra,
        ]
    )


def page(out, idx):
    with ZipFile(out / workbook.FILE) as ar:
        assert ar.testzip() is None
        for name in ar.namelist():
            ET.fromstring(ar.read(name))
        sheet = ET.fromstring(ar.read(f"xl/worksheets/sheet{idx}.xml"))
        assert sheet.find(".//{*}pane").get("state") == "frozen"
        assert not sheet.findall(".//{*}f")

    def parse_cell(c):
        if c.get("t") == "inlineStr":
            return c.findtext("{*}is/{*}t")
        return float(c.findtext("{*}v"))

    return [
        {c.get("r").rstrip("0123456789"): parse_cell(c) for c in row} for row in sheet.findall(".//{*}row")
    ]


def test_transient_sampling_written_with_headers_and_measured_endpoint(tmp_path):
    path = tmp_path / "表 格"
    meta = workbook.run(run_data(), parse(path))
    assert meta["axis"] == "step" and meta["source_status"] == "completed"
    assert {k: v for k, v in meta["rows"].items() if k != "说明"} == {"监测": 3, "面区": 6, "残差": 3}
    m = page(path, 2)
    assert m[1]["C"] == "本步步长 (s)"
    assert [r["A"] for r in m[2:]] == [42, 44, 45]
    assert m[-1]["C"] == 0.01 and m[-1]["D"] == 115 and m[-1]["H"] == 750
    rows = page(path, 3)
    assert rows[1]["I"] == "面积加权静压 (Pa)" and rows[1]["J"] == "质量加权静温 (K)"
    assert rows[2]["J"] == 343.17 and "J" not in rows[3]
    assert rows[-1]["F"] == "out" and rows[-1]["H"] == -1
    residual = page(path, 4)
    assert residual[1]["F"] == "energy" and "F" not in residual[2] and residual[-1]["F"] == 2e-9
    assert not meta["solver_started"] and meta["engineering_acceptance"] is None
    assert meta["workbook_sha256"] == signature(path / workbook.RECEIPT)
    assert meta["xlsx_sha256"] == signature(path / workbook.FILE)


@pytest.mark.parametrize(
    ("interval", "iterations"),
    [(1, [103, 106, 109, 112, 115]), (5, [106, 112, 115]), (15, [115]), (90, [115])],
)
def test_steady_sparse_monitors_are_not_fabricated(tmp_path, interval, iterations):
    path = tmp_path / "book"
    result = workbook.run(run_data("steady", status="paused"), parse(path, interval))
    assert result["source_status"] == "paused" and result["axis"] == "iteration"
    m = page(path, 2)
    assert "步长" not in str(m[1]) and "时间" not in str(m[1])
    assert [r["A"] for r in m[2:]] == iterations
    assert page(path, 3)[1]["B"] == "面区编号"


def test_phase_flow_net_reversal_is_blank_and_positive_quality_is_numeric(tmp_path):
    path = tmp_path / "book"
    run = run_data()
    for part in run["parts"]:
        for row in part["records"]:
            row.update(vapor_kg_s={"out": -0.2}, liquid_kg_s={"out": -0.8})
    run["parts"][-1]["records"][-1]["liquid_kg_s"]["out"] = 0.1
    workbook.run(run, parse(path))
    m = page(path, 2)
    assert m[1]["I"] == "出口净质量含汽率" and m[2]["I"] == 0.2 and "I" not in m[-1]


def test_unprinted_peaks_are_called_out_and_ambiguous_pressure_is_not_inferred(tmp_path):
    data = run_data()
    data["parts"][0]["records"][0]["residual_max_ratio"] = 7.65781
    info = data["bundle"]["source"]["case"]
    info["zones"].append({"id": 15, "name": "another", "kind": "pressure-outlet"})
    p = tmp_path / "book"
    workbook.run(data, parse(p))
    text = str(page(p, 1))
    assert "7.65781" in text and "物理步号 41" in text and "1 个监测点超过目标" in text
    assert "7.65781" not in str(page(p, 2)) and "入口减出口" not in str(page(p, 2))


def test_names_cannot_create_formulas_or_xml(tmp_path):
    path = tmp_path / "book"
    hostile = "=1+2 & </t><f>X</f>_x0012_"
    workbook.run(run_data(outlet=hostile), parse(path))
    assert page(path, 3)[3]["F"] == hostile.replace("_x0012_", "_x005F_x0012_")
    for bad in ("\x01", "界" * 32768):
        with pytest.raises(ValueError, match="Excel cell"):
            workbook._text(bad)
    assert workbook._col(27) == "AA" and workbook._col(16384) == "XFD"


def test_records_split_across_sheets_keep_headers_and_no_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(workbook, "_ROW_LIMIT", 2)
    p = tmp_path / "book"
    meta = workbook.run(run_data(), parse(p))
    assert meta["rows"]["监测"] == 2 and meta["rows"]["监测 2"] == 1
    assert meta["rows"]["面区 3"] == 2 and "面区 4" not in meta["rows"]
    with ZipFile(p / workbook.FILE) as ar:
        ids = {
            s.get("name"): int(s.get("sheetId"))
            for s in ET.fromstring(ar.read("xl/workbook.xml")).findall(".//{*}sheet")
        }
    a, b = page(p, ids["监测"]), page(p, ids["监测 2"])
    assert a[1] == b[1] and [x["A"] for x in a[2:] + b[2:]] == [42, 44, 45]


def test_verification_reconstructs_workbook_with_manifest_and_interval(tmp_path):
    p = tmp_path / "book"
    data = run_data()
    result = workbook.run(data, parse(p))
    pin = ["--workbook-sha256", result["workbook_sha256"]]
    checked = workbook.run(data, parse(p, check=True, extra=pin))
    assert checked["verified"] and checked["integrity"] == "pinned"
    with pytest.raises(ValueError, match="requires"):
        workbook.run(data, parse(tmp_path / "other", extra=pin))
    with pytest.raises(ValueError, match="mismatch"):
        workbook.run(data, parse(p, check=True, extra=["--workbook-sha256", "1" * 64]))
    with pytest.raises(ValueError, match="reproduced"):
        workbook.run(data, parse(p, 3, check=True))
    data["parts"][0]["records"][1]["pressure_pa"]["out"] = 0.75
    with pytest.raises(ValueError, match="reproduced"):
        workbook.run(data, parse(p, check=True))
    (p / workbook.FILE).write_bytes(b"malformed")
    with pytest.raises(ValueError, match="mismatch"):
        workbook.run(data, parse(p, check=True))
    meta = json.loads((p / workbook.RECEIPT).read_bytes())
    meta["xlsx_sha256"] = signature(p / workbook.FILE)
    (p / workbook.RECEIPT).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="reproduced"):
        workbook.run(data, parse(p, check=True))
    (p / "unlisted").write_bytes(b"extra")
    with pytest.raises(ValueError, match="inventory"):
        workbook.run(data, parse(p, check=True))


@pytest.mark.parametrize("failure", ["duplicate", "nonfinite", "bad_interval", "negative", "missing"])
def test_invalid_records_or_interval_never_leave_partial_exports(tmp_path, failure):
    p = tmp_path / "book"
    data = run_data()
    r = data["parts"][0]["records"][1]
    if failure == "duplicate":
        r["step"] = 41
    elif failure == "nonfinite":
        r["residuals"]["x"] = float("nan")
    elif failure == "missing":
        for part in data["parts"]:
            for row in part["records"]:
                row["residuals"].clear()
    with pytest.raises(ValueError):
        workbook.run(data, parse(p, {"bad_interval": 0, "negative": -1}.get(failure, 2)))
    assert not p.exists()


def test_dispatch_propagates_review_and_bound_digest_without_solving(tmp_path, monkeypatch, capsys):
    dest = tmp_path / "book"

    def verify(path, *, expected):
        assert expected == "d" * 64 and path.name == "archive"
        return run_data(status="review_required")

    monkeypatch.setattr(replay, "replay", verify)
    args = ["case", "workbook", "archive", "--strict", "--manifest-sha256", "d" * 64]
    assert main([*args, "--output", str(dest)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"] and result["source_pinned"]
    assert "mass storage" in str(page(dest, 1))
    assert main([*args, "--verify", str(dest)]) == 1
    assert json.loads(capsys.readouterr().out)["verified"]
    with pytest.raises(ValueError, match="new output"):
        workbook.run(run_data(), parse(dest))
    (tmp_path / "case-manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="inside"):
        workbook.run(run_data(), parse(tmp_path / "nested"))


def test_physical_clock_stride_anchors_at_restart_and_keeps_overshoot_once(tmp_path):
    checked = run_data()
    parts = checked["parts"]
    parts[0]["initial"]["time_s"] = 0.1
    parts[1]["initial"]["time_s"] = 0.3
    rows = [r for p in parts for r in p["records"]]
    for r, at, dt in zip(rows, [0.21, 0.3, 0.76, 0.9, 0.91], [0.11, 0.09, 0.46, 0.14, 0.01], strict=True):
        r.update(time_s=at, dt=dt)
    rows[0]["residual_max_ratio"] = 6.0
    out = tmp_path / "timed"

    def options(check=False, interval="0.2"):
        return parser().parse_args(
            [
                "case",
                "workbook",
                "run",
                "--every-seconds",
                interval,
                "--verify" if check else "--output",
                str(out),
            ]
        )

    rec = workbook.run(checked, options())
    assert rec["axis"] == "time_s" and rec["every_seconds"] == 0.2 and rec["every"] is None
    monitors = page(out, 2)[2:]
    assert [r["B"] for r in monitors] == pytest.approx([0.3, 0.76, 0.9, 0.91])
    assert [r["C"] for r in monitors] == pytest.approx([0.09, 0.46, 0.14, 0.01])
    assert [r["A"] for r in page(out, 4)[2:]] == [42, 43, 44, 45]
    assert "1 个监测点超过目标" in str(page(out, 1))
    assert workbook.run(checked, options(True))["verified"]
    with pytest.raises(ValueError, match="reproduced"):
        workbook.run(checked, options(True, "0.3"))


@pytest.mark.parametrize(
    ("mode", "seconds"),
    [("steady", 0.1), ("transient", 0), ("transient", float("inf")), ("transient", float("nan"))],
)
def test_clock_stride_does_not_invent_time_or_allow_invalid_intervals(tmp_path, mode, seconds):
    out = tmp_path / "invalid"
    args = parser().parse_args(
        ["case", "workbook", "run", "--every-seconds", str(seconds), "--output", str(out)]
    )
    with pytest.raises(ValueError, match="every-seconds"):
        workbook.run(run_data(mode), args)
    assert not out.exists()


def test_clock_sampling_validates_all_records_even_skipped_samples():
    parts = [{"initial": {"time_s": 0.1}, "records": [{"time_s": 0.11}, {"time_s": 0.11}]}]
    with pytest.raises(ValueError, match="Repeated"):
        list(workbook._sample_by_time(parts, 0.8))
