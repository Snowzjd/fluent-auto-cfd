from dataclasses import replace
import json
import os
from pathlib import Path
import re

import pytest

from fluent_cfd.post import report
from fluent_cfd.post.report import generate, _wrap, _note, _rejected_residuals
from fluent_cfd.results import digest


def archive(variable):
    key = "FLUENT_CFD_"+variable
    if not os.getenv(key):
        pytest.skip("Provide "+key)
    return Path(os.environ[key])


def test_no_markup_in_user_strings():
    body = _wrap('a<t>', _note('<script>alert("text")</script>'))
    assert "<script>" not in body and "a&lt;t&gt;" in body


def test_rejected_transient_distinguishes_short_inner_window_from_low_peaks():
    html = _rejected_residuals({"mode": "transient", "step": 2, "time_s": .002, "residual_window": 5,
                                "residual_limits": {"energy": .001}, "residual_peaks": {"energy": .0001},
                                "inner_windows": [{"step": 1, "tail_size": 3, "residuals_passed": False},
                                                  {"step": 2, "tail_size": 5, "residuals_passed": True}]})
    assert "0.002 s" in html and "各外步末段窗口的最大值" in html
    assert "<td>energy</td><td>0.0001</td><td>0.001</td><td>窗口不足</td>" in html
    assert "<td>1</td><td>3</td><td>5</td><td>窗口不足</td>" in html


def test_accepted_report_suppresses_engineering_when_transcript_is_unbound(tmp_path, monkeypatch):
    source = archive("DP_RUN")
    history = report.outlet_history

    def incomplete_history(run):
        hashes = {key: value for key, value in run.manifest["evidence"].items() if key != "solve/fluent.trn"}
        return history(replace(run, manifest={**run.manifest, "evidence": hashes}))

    monkeypatch.setattr(report, "outlet_history", incomplete_history)
    out = tmp_path / "incomplete"
    receipt = generate(source, out)
    analysis = json.loads((out / "analysis.json").read_bytes())
    assert receipt["accepted"] and not receipt["steady_metrics_available"]
    assert "engineering" not in analysis and analysis["has_outlet_reversal"] is None
    assert "unavailable_bound_transcript" in analysis["outlet_history"]["reasons"]
    assert "出口回流日志证据不完整" in (out / "report.html").read_text(encoding="utf-8")
    assert (out / "native-reports.json").is_file()


@pytest.mark.parametrize("key", ["DP_RUN","MC_RUN","TR_RUN","TR_FAIL","TPMS_RUN","RESUMED_RUN"])
def test_portable_report_consistent_with_outcome(key, tmp_path):
    folder = archive(key)
    out = tmp_path / "report"
    receipt = generate(folder, out)
    manifest = json.loads((out/"report-manifest.json").read_bytes())
    assert manifest["run_id"] == folder.name and receipt["accepted"] is manifest["accepted"]
    html = (out/"report.html").read_text(encoding="utf-8")
    for name in re.findall(r'(?:src|href)="([^"]+)"', html):
        assert name in manifest["files"] and (out/name).is_file()
    for name, expected in manifest["files"].items():
        assert digest(out/name) == expected
        text = (out/name).read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:[\\/]", text) and "License Server Path" not in text
    if key in ("TR_FAIL","TPMS_RUN"):
        assert not receipt["accepted"] and "未签发工程性能指标" in html and "已重放" in html
        assert not (out/"analysis.json").exists() and not (out/"metrics.csv").exists()
        with pytest.raises(ValueError,match="G4"):
            generate(folder,tmp_path / "bad",plots=True)
    else:
        data = json.loads((out/"analysis.json").read_bytes())
        assert receipt["accepted"] and data["verified_gates"][-1] == "G4"
        assert (out/"native-reports.json").is_file() and (out/"metrics.csv").is_file()
        if key == "TR_RUN":
            assert "engineering" not in data and not data["statistical_convergence_claimed"]
            assert "短时推进" in html
        else:
            assert data["engineering"] and "联合收敛判定" in html
            if key == "MC_RUN":
                assert "现有报告未单独测出导热分量" in html
                assert data["engineering"]["cold"]["darcy_apparent"] is None
    with pytest.raises(FileExistsError):
        generate(folder,out)
    with pytest.raises(ValueError,match="sealed"):
        generate(folder,folder/"reopen")


def test_report_with_verified_figures(tmp_path):
    source = archive("DP_RUN")
    report = generate(source, tmp_path/"plots", plots=True)
    assert report["accepted"] and report["plots"] and report["artifacts"] == 10
    data = json.loads((tmp_path/"plots/analysis.json").read_bytes())
    assert set(data["fields"]["summary"]) == {"hot","cold","solid"}
    assert len(data["fields"]["profiles"]["cold"]) == 17
    for figure in data["fields"]["figures"].values():
        assert digest(tmp_path/"plots/figures"/figure["file"]) == figure["sha256"]
