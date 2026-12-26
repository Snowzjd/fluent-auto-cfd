# Local change (2026-12-15): exercise equal-count zone and native-field consistency checks.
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


def test_equal_census_requires_verified_distinct_fields(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from fluent_cfd.post import cell_audit
    from fluent_cfd.post.field_reader import cell_field_fingerprint
    names = {"cold": "cold_water", "solid": "plate", "hot": "hot_water"}
    zones = {role: {"cell": name} for role, name in names.items()}
    zones["solid"] = "plate"
    mesh = {"cell_count": 5, "zones": {
        name: {"kind": "cell", "type": "solid" if role == "solid" else "fluid",
               "count": 1 if role == "solid" else 2}
        for role, name in names.items()}}
    run = SimpleNamespace(mesh=mesh, zones=zones, folder=Path("unused"),
                          case=SimpleNamespace(sha256="case", mesh=SimpleNamespace(sha256="mesh")),
                          g3={"iteration": 500, "files": {"pair": "expected"}},
                          manifest={"solver_sha256": "solver"})
    audit = {"source_status": "passed", "case_sha256": "case", "mesh_sha256": "mesh",
             "iteration": 500, "native_files": run.g3["files"], "solver_sha256": "solver",
             "domains": {r: {"cell_ids": bounds, "zone": names[r]} for r, bounds in
                         zip(names, [(1, 2), (3, 3), (4, 5)])}}
    arrays = {"temperature_k": np.array([293., 295., 303., 310., 313.]),
              "density": np.array([998., 998., 2719., 998., 998.])}
    monkeypatch.setattr(cell_audit, "_audited_cells", lambda _: (audit, arrays, {}))
    keys = report._report_field_options(run)["cell_fingerprints"]
    assert keys["hot"] == cell_field_fingerprint(np, [310., 313.], [998., 998.])
    assert keys["cold"] == cell_field_fingerprint(np, [293., 295.], [998., 998.])
    audit["native_files"] = {"pair": "changed"}
    with pytest.raises(ValueError, match="does not match"):
        report._report_field_options(run)
    audit["native_files"] = run.g3["files"]
    arrays["temperature_k"][-2:] = arrays["temperature_k"][:2]
    with pytest.raises(ValueError, match="Ambiguous"):
        report._report_field_options(run)


def test_segmented_flow_checks_order_and_geometry():
    from types import SimpleNamespace
    import numpy as np
    from fluent_cfd.post.field_reader import _bind_audited_flow
    centers = np.array([[0., 0., 1.], [1., 0., 1.]])
    grid = SimpleNamespace(n_cells=2, celltypes=np.array([12, 12]), bounds=(0, 1, 0, 1, 0, 1),
                           cell_data={"temperature_k": np.array([310., 311.]),
                                      "density_kg_m3": np.array([998., 998.]),
                                      "volume_m3": np.ones(2)},
                           cell_centers=lambda: SimpleNamespace(points=centers))
    audit = {"domains": {"hot": {"cell_ids": [3, 4]}}}
    arrays = {"temperature_k": np.array([293, 300, 310, 311]), "density": np.array([998, 2719, 998, 998]),
              "gauge_pa": np.array([0, np.nan, 2, 1]), "u": np.array([-1, np.nan, 1, 2]),
              "v": np.zeros(4), "w": np.zeros(4)}
    geo = {"volumes_m3": np.ones(4), "centers_m": np.vstack([np.zeros((2, 3)), centers])}
    cells = audit, arrays, geo
    _bind_audited_flow({"hot": grid}, cells)
    np.testing.assert_array_equal(grid.cell_data["pressure_pa"], [2, 1])
    np.testing.assert_array_equal(grid.cell_data["velocity_m_s"][:, 0], [1, 2])
    centers[0, 2] = .99
    with pytest.raises(ValueError, match="geometry mismatch"):
        _bind_audited_flow({"hot": grid}, cells)
    centers[0, 2] = 1
    arrays["temperature_k"][-2:] = [311, 310]
    with pytest.raises(ValueError, match="scalar order"):
        _bind_audited_flow({"hot": grid}, cells)


def test_recover_exact_native_points_and_reject_quantized_collisions():
    import numpy as np
    from fluent_cfd.post.field_reader import _restore_coordinates
    pv = pytest.importorskip("pyvista")
    grid = pv.ImageData(dimensions=(2, 2, 2), spacing=(.04 / 192, .001 / 24, .001 / 24),
                        origin=(.039, 0., .001)).cast_to_unstructured_grid()
    exact = grid.points.copy()
    grid.points = exact.astype(np.float32)
    _restore_coordinates({"hot": grid}, np.vstack([exact[::-1], exact[:2]]))
    assert np.array_equal(grid.points, exact)
    assert grid.cell_data["volume_m3"][0] == pytest.approx(.04/192*(.001/24)**2, rel=1e-11, abs=0)
    with pytest.raises(ValueError, match="Ambiguous native coordinates"):
        _restore_coordinates({"hot": grid}, np.vstack([exact, exact[:1]+[1e-14,0.,0.]]))
