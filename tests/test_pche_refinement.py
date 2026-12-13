"""Exercise the blind fourth-grid contract with explicitly constructed evidence."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import pytest

from fluent_cfd.integrations.refinement import _GRID_ARTIFACTS
from fluent_cfd.results import digest

from test_pche_gci import bundle, _export, _test_run, _write_json, _write_test_mesh

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(_TOOLS))
import pche_refinement as tool


def _read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def four_grid(bundle, tmp_path, monkeypatch):
    """Bind synthetic data through the real mesh/manifest/forecast and replay logic."""
    old = _export(bundle)
    common = ["--triad", str(bundle.triad), "--handoff", str(bundle.output),
              "--observations-sha256", old["observations_sha256"]]
    for level, path in bundle.runs.items():
        common.extend(("--" + level, str(path)))
    analysis = tmp_path / "original-analysis"
    assert tool.pche_gci.main(["analyze", *common, "--output", str(analysis)]) == 0
    common += ["--analysis", str(analysis / "analysis.json"),
               "--analysis-sha256", digest(analysis / "analysis.json")]

    root = bundle.triad.parent
    refined_folder = root / "refined"
    icad = bundle.measured["icad"]
    artifacts = _write_test_mesh(refined_folder, "refined", 18, 9, 13, icad["native_sha256"], icad["domain_volume_m3"])
    (refined_folder / "SHA256SUMS").write_text("".join(f"{value}  {_GRID_ARTIFACTS[key]}\n"
                                                      for key, value in artifacts.items()), encoding="ascii")
    refined = _read(refined_folder / "inspection.json")
    fine = _read(root / "fine/inspection.json")

    def surfaces(row):
        return {key: {"face_count": detail["face_count"], "area_m2": 1e-6, "extents_m": row["extents_m"]}
                for key, detail in row["face_zones"].items()}

    original = root / "mesh-handoff.json"
    original_sha = _write_json(original, {"schema": "pche-external-mesh-handoff/v1", "status": "pass",
                                          "icad_sha256": icad["native_sha256"],
                                          "cases": {"fine": {"named_surfaces": surfaces(fine),
                                                              "mesh_sha256": fine["fluent_mesh_sha256"]}}})
    handoff = refined_folder / "refined-handoff.json"
    handoff_data = {"schema": "pche-external-refined-handoff/v1", "status": "pass",
                    "original_triad_sha256": digest(bundle.triad), "original_handoff_sha256": original_sha,
                    "icad_sha256": icad["native_sha256"], "icad_verification_sha256": icad["verification_sha256"],
                    "inspection_sha256": artifacts["inspection_sha256"],
                    "fluent_mesh": "fluent-bridge.msh", "fluent_mesh_sha256": artifacts["mesh_sha256"],
                    "gmsh_mesh_sha256": artifacts["gmsh_sha256"], "cell_family": "Hex8",
                    "coordinate_unit": "m", "periodic_pairs": {}, "named_surfaces": surfaces(refined),
                    "cell_count": refined["cells"], "node_count": refined["nodes"], "face_count": refined["faces"],
                    "cell_count_by_domain": {key: row["cell_count"] for key, row in refined["domain_zones"].items()},
                    "domain_volumes_m3": refined["volumes_m3"],
                    "fine_to_refined_ratio": fine["volume_equivalent_h_m"] / refined["volume_equivalent_h_m"],
                    **{key: refined[key] for key in ("extents_m", "native_spacing", "first_hex_wall_normal_thickness_m",
                                                    "total_volume_m3", "volume_equivalent_h_m", "quality", "interfaces")}}
    _write_json(handoff, handoff_data)
    data, _, _ = tool._measure_refined(bundle.triad, handoff, digest(handoff), _read(analysis / "analysis.json"))
    when = datetime.now(timezone.utc) + timedelta(seconds=10)
    run_id = f"{when:%Y%m%dT%H%M%SZ}-aaaaaaaaaaaa"
    actual = _test_run(tmp_path / run_id, data)
    case = tmp_path / "case.json"
    _write_json(case, actual.case.model_dump(mode="json"))
    from fluent_cfd.optimization.verification import _filetime

    start = _filetime(when)
    actual.identities[:] = [(80 + i, start + i * 100) for i in (1, 2, 3)]
    bundle.records[run_id] = actual
    monkeypatch.setattr(tool, "validate_v221", lambda case: None)  # Only this fixture uses manufactured material tables.
    shared = [*common, "--refined-handoff", str(handoff), "--refined-sha256", digest(handoff), "--case", str(case)]
    return {"shared": shared, "case": case, "actual": actual, "handoff": handoff, "output": tmp_path / "forecast"}


def _forecast(fixture):
    target = fixture["output"]
    assert tool.main(["forecast", *fixture["shared"], "--output", str(target)]) == 0
    return _read(target / "forecast.json"), digest(target / "forecast.json")


def _compare_args(fixture, signature):
    return [*fixture["shared"], "--forecast", str(fixture["output"]), "--forecast-sha256", signature,
            "--actual", str(fixture["actual"].folder)]


def test_sealed_blind_forecast_independent_fourth_run_and_verify(four_grid, tmp_path):
    forecast, signature = _forecast(four_grid)
    row = forecast["metrics"]["hot_dp_pa"]
    exact = four_grid["actual"].g3["metrics"]["hot_dp_pa"]
    assert forecast["refined_solver_data_used"] is False
    assert row["prediction"] == pytest.approx(exact, abs=1e-10)
    assert row["apparent_order_p"] == pytest.approx(2.)
    assert tool.main(["forecast", *four_grid["shared"], "--output", str(four_grid["output"])]) == 1
    assert digest(four_grid["output"] / "forecast.json") == signature

    path = tmp_path / "comparison"
    shared = _compare_args(four_grid, signature)
    assert tool.main(["compare", *shared, "--output", str(path)]) == 0
    report = _read(path / "comparison.json")
    result = report["metrics"]["hot_dp_pa"]
    assert result["prediction_error"]["absolute"] == pytest.approx(0., abs=1e-10)
    assert result["prediction_error"]["within_original_fine_grid_gci"]
    assert result["second_triplet"]["apparent_order_p"] == pytest.approx(2.)
    assert result["second_triplet"]["refined_grid_gci_absolute"] > 0
    assert report["mesh_independence_claimed"] is False
    assert report["second_triplet"]["r21"] != pytest.approx(report["second_triplet"]["r32"])
    pin = digest(path / "comparison.json")
    verify = ["verify", *shared, "--comparison", str(path), "--comparison-sha256", pin]
    assert tool.main(verify) == 0
    (path / "report.html").write_text("changed")
    assert tool.main(verify) == 1


@pytest.mark.parametrize("damage", ["old_analysis", "changed_refined_mesh", "changed_case", "forged_forecast", "early_g4", "g4_failed"])
def test_refuses_inconsistent_evidence(four_grid, tmp_path, capsys, damage):
    if damage in ("old_analysis", "changed_refined_mesh", "changed_case"):
        if damage == "old_analysis":
            key = four_grid["shared"].index("--analysis-sha256") + 1
            four_grid["shared"][key] = "9" * 64
            expected = "original analysis differs from the bound"
        elif damage == "changed_refined_mesh":
            (four_grid["handoff"].parent / "fluent-bridge.msh").write_bytes(b"damaged")
            expected = "disagree with the bound SHA-256"
        else:
            path = four_grid["case"]
            data = _read(path)
            data["hot"]["inlet_temperature_k"] += 1
            _write_json(path, data)
            expected = "preserve the common physics"
        out = four_grid["output"]
        assert tool.main(["forecast", *four_grid["shared"], "--output", str(out)]) == 1
    else:
        sealed, signature = _forecast(four_grid)
        if damage == "forged_forecast":
            sealed["metrics"]["hot_dp_pa"]["prediction"] += 2
            signature = _write_json(four_grid["output"] / "forecast.json", sealed)
            expected = "Sealed forecast differs"
        elif damage == "early_g4":
            actual = four_grid["actual"]
            from fluent_cfd.optimization.verification import _filetime

            time = _filetime(datetime.fromisoformat(sealed["recorded_utc"])) - 4_000_000
            actual.identities[:] = [(80 + i, time + i * 100) for i in (1, 2, 3)]
            expected = "after recording the forecast"
        else:
            four_grid["actual"].g4["passed"] = False
            expected = "independent cold-start G4"
        out = tmp_path / "comparison"
        assert tool.main(["compare", *_compare_args(four_grid, signature), "--output", str(out)]) == 1
    assert expected in capsys.readouterr().err
    assert not out.exists()


def test_refuses_forecast_for_oscillatory_signal():
    row = {"classification": "oscillatory", "difference_sign_pattern": "alternating_sign", "unit": "K"}
    assert tool._predict_row(row, .67) == {"status": "not_forecast", "reason": "oscillatory", "unit": "K"}


def test_fourth_grid_temperature_differences_are_absolute():
    noise = {key: 0. for key in ("display_rounding_abs", "tail_variation_from_final_abs", "g4_difference_abs")}
    original = {"unit": "K", "classification": "computed", "difference_sign_pattern": "same_sign",
                "apparent_order_p": 2., "richardson_extrapolated": 170., "gci_fine_21_fraction": 1.25 / 171.,
                "values": {"fine": 171., "medium": 172.25, "coarse": 175.0625},
                "resolution": {level: noise for level in ("fine", "medium", "coarse")}}
    name = "cold_t_out_k"
    baseline = {"method": {"r21": 1.5}, "grids": {"fine": {}, "medium": {}}, "metrics": {name: original}}
    forecast = {"recorded_utc": "2030-12-13T10:00:00Z", "source": {"original_analysis_sha256": "a" * 64},
                "refined_grid": {}, "method": {"refinement_pair": {"r_h": 1.5}},
                "metrics": {name: tool._predict_row(original, 1 / 1.5)}}
    result = tool._compare(forecast, baseline, {name: 170.5}, {name: noise}, {}, "b" * 64)["metrics"][name]
    assert result["temperature_difference_k"] == pytest.approx({
        "refined_vs_prediction_absolute": abs(170.5 - (170. + 1 / 2.25)),
        "refined_vs_original_fine_absolute": .5, "original_fine_vs_medium_absolute": 1.25,
    })

