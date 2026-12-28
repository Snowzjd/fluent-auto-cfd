"""Presentation assets are optional, reproducible exports with the same source checks."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("h5py")
pytest.importorskip("matplotlib")
from auto_cfd_case import parser
from fluent_cfd.casework import report
from fluent_cfd.casework.commands import invoke
from fluent_cfd.casework.storage import signature
from test_casework_archive import fixture_run
from test_casework_history import fixture, raw
from test_casework_probe import pair

_STYLE = ["--figure-format", "pdf", "--format", "svg", "--format", "pdf", "--dpi", "103"]


def _go(*args):
    return invoke(parser().parse_args(["case", *map(str, args)]))


def _verify_files(out, manifest, stems, *, key="files"):
    meta = json.loads((out / manifest).read_bytes())
    files = meta[key]
    for stem in stems:
        for ext in ("png", "svg", "pdf"):
            name = f"{stem}.{ext}"
            assert files[name] == signature(out / name)
            if (out / "index.html").is_file():
                assert f'href="{name}"' in (out / "index.html").read_text("utf-8")
    return meta


def test_publication_report_checks_more_than_its_manifest(tmp_path, monkeypatch):
    root, _ = fixture_run(tmp_path, monkeypatch)
    out = tmp_path / "结果 1"
    result = _go("report", root, "--output", out, "--plots", "--cell-csv", *_STYLE)
    assert result["figure_export"] == {"dpi": 103, "formats": ["svg", "pdf"]}
    images = [n[:-4] for n in result["images"]]
    assert "residuals" in images
    meta = _verify_files(out, "report-manifest.json", images)
    with pytest.raises(ValueError, match="archive"):
        _go("verify-report", out, "--regenerate-plots")
    # Simulate a noncanonical temporary parent even on hosts without 8.3 names.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(report, "gettempdir", lambda: str(scratch / ".." / "scratch"))
    make_temp = report.TemporaryDirectory

    def check_temp(*args, **kwargs):
        assert kwargs["dir"] == scratch.resolve(strict=True)
        return make_temp(*args, **kwargs)

    monkeypatch.setattr(report, "TemporaryDirectory", check_temp)
    audit = ["verify-report", out, "--archive", root, "--regenerate-plots"]
    r = _go(*audit, "--report-sha256", result["report_sha256"])
    assert r["image_check"] == "regenerated" and r["tables_recomputed"]
    assert _go("verify-report", out)["image_check"] == "hashes_only"
    # A self-consistent file list cannot substitute for reproducing the actual plot.
    pdf = out / "residuals.pdf"
    pdf.write_bytes(pdf.read_bytes() + b"\n% extra comment\n")
    meta["files"][pdf.name] = signature(pdf)
    (out / "report-manifest.json").write_text(json.dumps(meta), "utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        _go(*audit)


def test_partial_or_failed_render_is_not_published(tmp_path, monkeypatch):
    root, _ = fixture_run(tmp_path, monkeypatch)
    out = tmp_path / "partial"

    def fail(*a, **kw):
        (a[1] / "unfinished.png").write_bytes(b"X")
        raise report.ExportError("Requested plot exceeds budget")

    monkeypatch.setattr(report, "_draw_report", fail)
    with pytest.raises(ValueError, match="budget"):
        _go("report", root, "--output", out, "--plots")
    assert not out.exists()
    with pytest.raises(ValueError, match="require plotting"):
        _go("report", root, "--output", out, "--format", "pdf")
    assert not out.exists()


def test_history_plots_group_only_comparable_quantities(tmp_path):
    f1 = fixture(tmp_path, "one", 1, step=1, time=0.0001, value=0.5)
    f2 = fixture(tmp_path, "two", 4, step=3, time=0.0005, value=1.0)
    f3 = fixture(tmp_path, "three", 10, step=8, time=0.0008, value=3.1)
    out = tmp_path / "history"
    params = [
        "history",
        *raw(f1, f2, f3),
        "--zone",
        "inlet",
        "--zone",
        "outlet",
        "--field",
        "pressure",
        "--field",
        "mass_flow",
        "--plots",
        *_STYLE,
    ]
    r = _go(*params, "--output", out)
    assert r["frames"] == 3 and r["series"] == 4 and len(r["images"]) == 2
    meta = _verify_files(out, "history.json", [s[:-4] for s in r["images"]])
    assert meta["axis"] == "time_s" and meta["figure_export"]["dpi"] == 103
    assert [r["time_s"] for r in meta["frames"]] == [0.0001, 0.0005, 0.0008]
    assert _go(*params, "--verify", out, "--history-sha256", r["history_sha256"])["verified"]
    (out / r["images"][0]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="SHA-256"):
        _go(*params, "--verify", out)


def test_raw_log_export_uses_the_same_formats(tmp_path):
    log = tmp_path / "solver.log"
    log.write_text("iter continuity energy time/iter\n1 1E-4 0 0:00:01 9\n2 2e-5 0 0:00:01 8\n")
    out = tmp_path / "log"
    r = _go("log", log, "--output", out, "--plots", *_STYLE)
    meta = _verify_files(out, "log.json", ["residuals-01"], key="exports")
    assert r["figure_export"] == meta["figure_export"]
    with pytest.raises(ValueError, match="require plotting"):
        _go("log", log, "--format", "pdf")


def test_direct_sections_multiple_formats_use_one_geometry(tmp_path):
    case, data = pair(tmp_path)
    params = ["slice", "--case", case, "--data", data, "--field", "pressure", "--field", "speed", *_STYLE]
    out = tmp_path / "slice"
    r = _go(*params, "--output", out)
    meta = _verify_files(out, "slice.json", ["plane-001-pressure", "plane-001-speed"])
    assert len(meta["sections"]) == 1 and len(meta["sections"][0]["images"]) == 2
    assert _go(*params, "--verify", out, "--slice-sha256", r["slice_sha256"])["verified"]
    with pytest.raises(ValueError, match="same"):
        _go(*params, "--verify", out, "--dpi", 140)
    with pytest.raises(ValueError):
        _go(*params, "--no-plots", "--output", tmp_path / "bad")
