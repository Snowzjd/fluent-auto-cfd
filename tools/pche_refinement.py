"""Seal a blind PCHE fourth-grid forecast and independently compare the later V221 G4 run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

_root = Path(__file__).resolve().parents[1]
_skill = _root / "fluent-auto-cfd" if (_root / "fluent-auto-cfd/scripts").is_dir() else _root
sys.path.insert(0, str(_skill / "scripts"))

if __package__:
    from . import pche_gci
else:
    import pche_gci
from fluent_cfd import verification
from fluent_cfd.config.loader import load_config
from fluent_cfd.config.physics_rules import validate_v221
from fluent_cfd.integrations.gci import (
    _LEVELS, _bound_object, _canonical, _checked_path, _common, _number, _resolution, _sha,
)
from fluent_cfd.integrations.refinement import (
    _GRID_ARTIFACTS, _Snapshot, _grid, _matches_values, _pair, native_quality,
)
from fluent_cfd.optimization.verification import _candidate_times, _filetime_utc, _utc
from fluent_cfd.results import digest


_FORECAST = "pche-blind-refinement-forecast/v1"
_COMPARISON = "pche-blind-refinement-comparison/v1"
_TIME_BASIS = "Local UTC seal, run allocation and native Windows process creation times."
_SCOPES = [
    "The prediction extrapolates a single signed power error term fitted to the original three grids.",
    "Directional ratios vary by CAD interval. The scalar h uses the full-domain cell count and volume.",
    "The original fine-grid GCI band is a conditional discretization indicator, not a prediction interval.",
    "The second triplet overlaps the first and supplies a sensitivity check. Neither fit establishes mesh independence.",
]


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _digest(path):
    return digest(_checked_path(path))


def _scope(case):
    data = case.model_dump(mode="json")
    data.pop("name")
    for key in ("sha256", "cell_count"):
        data["mesh"].pop(key)
    return data


def _baseline(args, runs):
    signature = _sha(args.analysis_sha256, "original analysis")
    saved = _bound_object(args.analysis, signature, "original analysis")
    replay = pche_gci.report(args.triad, runs, args.handoff, args.observations_sha256)
    _require(_canonical(replay) == _canonical(saved), "Original three-grid GCI analysis differs from replay")
    html_signature = _digest(args.analysis.parent / "report.html")
    _require((args.analysis.parent / "report.html").read_bytes() == pche_gci.render_html(replay).encode("utf-8"),
             "Original three-grid GCI HTML differs from replay")
    return replay, html_signature


def _surface_matches(current, before, mesh):
    _require(current.keys() == before.keys(), "Refined CAD surface inventory differs")
    for key, found in current.items():
        expected = before[key]
        _require(found["face_count"] == mesh["faces_by_zone"][key] > expected["face_count"]
                 and isclose(_number(found["area_m2"], key, positive=True),
                             _number(expected["area_m2"], key, positive=True), rel_tol=1e-9),
                 f"Refined named surface {key} has incompatible measure")
        for axis in "xyz":
            x, y = found["extents_m"][axis], expected["extents_m"][axis]
            _require(len(x) == len(y) == 2 and all(isclose(_number(a, key), _number(b, key), abs_tol=1e-11)
                                                  for a, b in zip(x, y)),
                     f"Refined named surface {key} differs in {axis}")


def _measure_refined(triad, path, signature, baseline):
    root = _checked_path(triad).parent
    link = _checked_path(path)
    _require(link == root / "refined/refined-handoff.json", "Refined handoff must be beside the frozen ICAD triad")
    expected = _sha(signature, "refined handoff")
    refined = _bound_object(link, expected, "refined handoff")
    icad = baseline["source"]["icad"]
    _require(refined["schema"] == "pche-external-refined-handoff/v1" and refined["status"] == "pass"
             and refined["original_triad_sha256"] == baseline["source"]["triad_manifest_sha256"]
             and refined["icad_sha256"] == icad["native_sha256"]
             and refined["icad_verification_sha256"] == icad["verification_sha256"]
             and refined["fluent_mesh"] == "fluent-bridge.msh" and refined["cell_family"] == "Hex8"
             and refined["coordinate_unit"] == "m" and refined["periodic_pairs"] == {},
             "Refined handoff's geometry, triad or mesh-family identity differs")
    snapshot = _Snapshot(root, {link: expected})
    original = snapshot.bind("mesh-handoff.json", refined["original_handoff_sha256"], as_object=True)
    _require(original["schema"] == "pche-external-mesh-handoff/v1" and original["status"] == "pass"
             and original["icad_sha256"] == icad["native_sha256"], "Original geometry handoff disagrees with ICAD")
    sums_path = link.parent / "SHA256SUMS"
    sums_signature = _digest(sums_path)
    snapshot.bind("refined/SHA256SUMS", sums_signature)
    lines = sums_path.read_text(encoding="ascii").splitlines()
    pairs = [row.split() for row in lines]
    _require(len(pairs) == len(_GRID_ARTIFACTS) and all(len(parts) == 2 for parts in pairs),
             "Incomplete refined file manifest")
    sums = {name: _sha(value, name) for value, name in pairs}
    _require(sums.keys() == set(_GRID_ARTIFACTS.values()), "Refined artifact inventory differs")
    arts = {key: sums[name] for key, name in _GRID_ARTIFACTS.items()}
    for key, wanted in {"inspection_sha256": "inspection_sha256", "mesh_sha256": "fluent_mesh_sha256",
                        "gmsh_sha256": "gmsh_mesh_sha256"}.items():
        _require(arts[key] == _sha(refined[wanted], wanted), f"Refined receipt differs for {wanted}")
    grid = _grid(snapshot, "refined", arts, icad)
    old_fine = baseline["grids"]["fine"]
    _require(original["cases"]["fine"]["mesh_sha256"] == old_fine["mesh_sha256"]
             and grid["mesh_sha256"] not in {row["mesh_sha256"] for row in baseline["grids"].values()},
             "The extra refinement must have a distinct mesh identity")
    for key in ("cell_count", "node_count", "face_count", "interfaces"):
        _require(refined[key] == grid[key], f"Refined handoff {key} differs from replay")
    _require(refined["cell_count_by_domain"] == grid["cells_by_domain"]
             and refined["quality"] == grid["gmsh_quality"]
             and _matches_values(refined["domain_volumes_m3"], grid["domain_volumes_m3"])
             and isclose(_number(refined["total_volume_m3"], "refined volume"), grid["domain_volume_m3"], rel_tol=1e-9)
             and isclose(_number(refined["volume_equivalent_h_m"], "refined h"), grid["h_m"], rel_tol=1e-9),
             "Refined handoff domain counts, quality or volume differ from independent mesh measurements")
    inspection = snapshot.bind("refined/inspection.json", arts["inspection_sha256"], as_object=True)
    for key in ("extents_m", "native_spacing", "first_hex_wall_normal_thickness_m"):
        _require(refined[key] == inspection[key], f"Refined handoff differs from the sealed mesh inspection for {key}")
    _surface_matches(refined["named_surfaces"], original["cases"]["fine"]["named_surfaces"], grid)
    pair = _pair(grid, old_fine)
    _require(isclose(pair["r_h"], _number(refined["fine_to_refined_ratio"], "refined ratio"), rel_tol=1e-9),
             "Refined handoff ratio differs from independently measured h")
    snapshot.confirm()
    return grid, pair, {"handoff_sha256": expected, "file_inventory_sha256": sums_signature,
                        "original_geometry_handoff_sha256": refined["original_handoff_sha256"]}


def _predict_row(metric, h_ratio):
    outcome = {"status": "not_forecast", "reason": metric["classification"], "unit": metric["unit"]}
    if metric["classification"] != "computed" or metric["difference_sign_pattern"] != "same_sign":
        return outcome
    p = _number(metric["apparent_order_p"], "original p", positive=True)
    fine = _number(metric["values"]["fine"], "original fine")
    limit = _number(metric["richardson_extrapolated"], "original Richardson limit")
    gci = _number(metric["gci_fine_21_fraction"], "original fine GCI", positive=True)
    width = abs(fine) * gci
    return {"status": "predicted", "unit": metric["unit"], "apparent_order_p": p, "original_fine": fine,
            "original_richardson_extrapolation": limit, "prediction": limit + (fine - limit) * h_ratio**p,
            "fine_grid_gci_fraction": gci, "fine_grid_gci_absolute": width,
            "original_fine_gci_band": [fine - width, fine + width]}


def _prepare(args, runs, *, recorded=None):
    baseline, html_signature = _baseline(args, runs)
    grid, pair, handoff = _measure_refined(args.triad, args.refined_handoff, args.refined_sha256, baseline)
    case_path = _checked_path(args.case)
    source_sha = _digest(case_path)
    case = load_config(case_path)
    validate_v221(case)
    _require(_scope(case) == baseline["source"]["configuration"]
             and case.mesh.sha256 == grid["mesh_sha256"] and case.mesh.cell_count == grid["cell_count"],
             "Refined case must preserve the common physics, materials, controls, zones and case criteria")
    _require(_digest(case_path) == source_sha and _digest(args.analysis) == args.analysis_sha256.lower()
             and _digest(args.analysis.parent / "report.html") == html_signature,
             "Original analysis or refined case changed while preparing the forecast")
    ratio = grid["h_m"] / baseline["grids"]["fine"]["h_m"]
    stamp = datetime.now(timezone.utc).isoformat(timespec="microseconds") if recorded is None else recorded
    _utc(stamp, "forecast")
    document = {
        "schema": _FORECAST, "status": "sealed_prediction",
        "recorded_utc": stamp, "time_basis": _TIME_BASIS, "independent_timestamp": False,
        "solver_started": False, "refined_solver_data_used": False, "mesh_independence_claimed": False,
        "source": {
            "original_analysis_sha256": _sha(args.analysis_sha256, "original analysis"),
            "original_analysis_html_sha256": html_signature,
            "original_observations_sha256": baseline["source"]["observations_sha256"],
            "original_triad_sha256": baseline["source"]["triad_manifest_sha256"],
            "original_runs": {level: row["run_id"] for level, row in baseline["source"]["native_run_evidence"].items()},
            "icad": baseline["source"]["icad"], "version": baseline["source"]["solver_version"],
            "solver_sha256": baseline["source"]["solver_sha256"],
            "refined_case_source_sha256": source_sha, "refined_case_sha256": case.sha256,
            "refined_files": handoff,
        },
        "method": {"prediction": "phi_ext + (phi_f - phi_ext) * (h_ref / h_f)^p",
                   "h_ref_over_h_f": ratio, "refinement_pair": pair,
                   "original_r21": baseline["method"]["r21"], "original_r32": baseline["method"]["r32"]},
        "refined_grid": grid,
        "metrics": {key: _predict_row(row, ratio) for key, row in baseline["metrics"].items()},
        "limitations": _SCOPES,
    }
    return document, baseline


def _audit_refined_run(path, forecast, baseline):
    folder = _checked_path(path, directory=True)
    manifest = folder / "run-manifest.json"
    signature = _digest(manifest)
    observed = verification.verified_run(folder)
    grid = forecast["refined_grid"]
    sources = forecast["source"]
    _require(observed.folder == folder and observed.folder.name not in sources["original_runs"].values()
             and observed.manifest.get("resumed_from") is None and observed.case.control.mode == "steady"
             and observed.g3["status"] == "steady_converged" and observed.g3["passed"] is True
             and observed.g4["passed"] is True, "Refined result requires an independent cold-start G4 replay")
    common = _common(observed)
    _require(common["configuration"] == baseline["source"]["configuration"]
             and common["solver_version"] == sources["version"] and common["solver_sha256"] == sources["solver_sha256"]
             and observed.case.sha256 == sources["refined_case_sha256"]
             and observed.case.mesh.sha256 == grid["mesh_sha256"]
             and observed.manifest["mesh_sha256"] == grid["mesh_sha256"]
             and observed.mesh["cell_count"] == observed.case.mesh.cell_count == grid["cell_count"],
             "Refined Solver geometry, material, operating case, or control differs from the sealed forecast")
    issued = _utc(forecast["recorded_utc"], "forecast")
    allocated, stage_times = _candidate_times(folder.name, observed.identities, issued, whole_seconds=False)
    quality = native_quality(observed, grid)
    _require(_digest(manifest) == signature, "Refined run manifest changed during replay")
    data = {"run_id": folder.name, "run_manifest_sha256": signature,
            "allocation_utc": allocated.isoformat(), "stage_creation_utc": [_filetime_utc(x) for x in stage_times],
            "fluent_quality": quality, "case_sha256": observed.case.sha256, "mesh_sha256": grid["mesh_sha256"],
            "g3_iteration": observed.g3["iteration"],
            "evidence_sha256": {key: _sha(observed.manifest["evidence"][key], key) for key in (
                "results/g3.json", "results/g4.json", "results/final.cas.h5", "results/final.dat.h5",
                "mesh-audit.json", "setup/setup-readback.json")}}
    return observed, data


def _compare(forecast, baseline, values, resolution, native, signature):
    comparison = {}
    fine_ratio = forecast["method"]["refinement_pair"]["r_h"]
    coarse_ratio = baseline["method"]["r21"]
    for key, native_value in values.items():
        old = baseline["metrics"][key]
        prediction = forecast["metrics"][key]
        row = {"unit": old["unit"], "observed": native_value, "forecast": prediction, "prediction_error": None,
               "absolute_difference_from_original_fine": abs(native_value - old["values"]["fine"])}
        if prediction["status"] == "predicted":
            delta = native_value - prediction["prediction"]
            lo, hi = prediction["original_fine_gci_band"]
            row["prediction_error"] = {
                "signed_observed_minus_predicted": delta, "absolute": abs(delta),
                "relative_to_observed_fraction": abs(delta) / abs(native_value) if native_value else None,
                "within_original_fine_grid_gci": lo <= native_value <= hi,
                "observed_minus_original_fine": native_value - prediction["original_fine"],
                "observed_minus_original_extrapolation": native_value - prediction["original_richardson_extrapolation"],
            }
        old_values, old_bounds = old["values"], old["resolution"]
        fresh = pche_gci.sensitivity(
            {"fine": native_value, "medium": old_values["fine"], "coarse": old_values["medium"]},
            {"fine": resolution[key], "medium": old_bounds["fine"], "coarse": old_bounds["medium"]},
            fine_ratio, coarse_ratio,
        )
        gci = fresh["gci_fine_21_fraction"]
        row["second_triplet"] = {**fresh, "refined_grid_gci_absolute": None if gci is None else abs(native_value) * gci}
        if old["unit"] == "K":
            row["temperature_difference_k"] = {
                "refined_vs_original_fine_absolute": abs(native_value - old_values["fine"]),
                "refined_vs_prediction_absolute": None if row["prediction_error"] is None else row["prediction_error"]["absolute"],
                "original_fine_vs_medium_absolute": abs(old_values["fine"] - old_values["medium"]),
            }
        comparison[key] = row
    return {"schema": _COMPARISON, "status": "refined_g4_compared",
            "forecast_sha256": signature, "forecast_recorded_utc": forecast["recorded_utc"],
            "original_analysis_sha256": forecast["source"]["original_analysis_sha256"],
            "time_basis": _TIME_BASIS, "independent_timestamp": False, "source": native,
            "grids": {"fine": forecast["refined_grid"], "medium": baseline["grids"]["fine"],
                      "coarse": baseline["grids"]["medium"]},
            "second_triplet": {"fine": "refined", "medium": "old_fine", "coarse": "old_medium",
                               "r21": fine_ratio, "r32": coarse_ratio},
            "metrics": comparison, "mesh_independence_claimed": False, "solver_started": False, "limitations": _SCOPES}


def _shown(value):
    return "—" if value is None else escape(f"{value:.8g}")


def _html(data):
    forecast = data["schema"] == _FORECAST
    lines = []
    if forecast:
        title = "PCHE 补细档事前预测"
        lead = "原粗、中、细三档用于拟合。预测在补细算例启动前封存，只使用补细网格和工况配置。"
        columns = ("观测量", "单位", "原细格", "观测阶 p", "补细预测", "原细格 GCI 下界", "原细格 GCI 上界")
        for name, row in data["metrics"].items():
            lo, hi = row.get("original_fine_gci_band", (None, None))
            lines.append((name, row["unit"], *(_shown(x) for x in (
                row.get("original_fine"), row.get("apparent_order_p"), row.get("prediction"), lo, hi))))
        identity = data["source"]["refined_case_sha256"]
        stamp = data["recorded_utc"]
    else:
        title = "PCHE 补细档盲预测复核"
        lead = "补细结果通过独立 G4 回放。第二套拟合使用原中、原细和补细三档。"
        columns = ("观测量", "单位", "预测", "补细实算", "绝对预测差", "与原细格绝对差", "原细格 GCI 带内",
                   "新观测阶 p", "补细 GCI (%)", "补细 GCI (原单位)", "新拟合状态")
        for name, row in data["metrics"].items():
            error, fit = row["prediction_error"], row["second_triplet"]
            gci = fit["gci_fine_21_fraction"]
            lines.append((name, row["unit"], _shown(row["forecast"].get("prediction")), _shown(row["observed"]),
                          _shown(error["absolute"] if error else None),
                          _shown(row["absolute_difference_from_original_fine"]),
                          ("是" if error["within_original_fine_grid_gci"] else "否") if error else "—",
                          _shown(fit["apparent_order_p"]), _shown(100 * gci if gci is not None else None),
                          _shown(fit["refined_grid_gci_absolute"]), pche_gci._STATUS[fit["classification"]]))
        identity = data["forecast_sha256"]
        stamp = data["forecast_recorded_utc"]
    header = "".join(f"<th>{escape(label)}</th>" for label in columns)
    rows = "".join("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in lines)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#182633}}
div{{overflow:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;text-align:left;
white-space:nowrap;border-bottom:1px solid #cfdae0}}th{{background:#e9f2f8}}code{{overflow-wrap:anywhere}}</style>
<h1>{title}</h1><p>{lead}</p><p>预测封存时间 {escape(stamp)}，身份 <code>{escape(identity)}</code>。</p>
<div><table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div>
<p>原细格 GCI 带为原细格值加减其 GCI 绝对量。该带用于离散敏感性对照，预测置信度需要独立估计。
两套拟合共享原中、细档。局部细化比随 CAD 分区变化，计算采用全域等效 h。温度的绝对差以 K 表示。
日期顺序由本机 UTC 和原生进程创建时间核查。</p></html>
"""


def _publish(target, payloads):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pche-refined-", dir=target.parent) as temp:
        staging = Path(temp) / "new"
        staging.mkdir()
        for name, raw in payloads.items():
            (staging / name).write_bytes(raw)
        staging.rename(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("forecast", "compare", "verify"):
        cmd = commands.add_parser(name)
        for option in ("triad", *_LEVELS, "handoff", "analysis", "refined-handoff", "case"):
            cmd.add_argument("--" + option, type=Path, required=True)
        for option in ("observations-sha256", "analysis-sha256", "refined-sha256"):
            cmd.add_argument("--" + option, required=True)
        if name != "forecast":
            cmd.add_argument("--forecast", type=Path, required=True)
            cmd.add_argument("--forecast-sha256", required=True)
            cmd.add_argument("--actual", type=Path, required=True)
        if name == "verify":
            cmd.add_argument("--comparison", type=Path, required=True)
            cmd.add_argument("--comparison-sha256", required=True)
        else:
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        runs = {level: getattr(args, level) for level in _LEVELS}
        sources = [args.triad.parent, args.handoff, args.analysis.parent, *runs.values()]
        if args.action != "forecast":
            sources += [args.forecast, args.actual]
        if args.action == "verify":
            target = _checked_path(args.comparison, directory=True)
        else:
            target = pche_gci._output_target(args.output, sources)
        _require(not any(target.resolve().is_relative_to(source.resolve()) for source in sources),
                 "Output must stay outside all frozen sources")
        if args.action == "forecast":
            data, _ = _prepare(args, runs)
            filename = "forecast.json"
        else:
            pin = _sha(args.forecast_sha256, "forecast")
            root = _checked_path(args.forecast, directory=True)
            forecast_path = root / "forecast.json"
            frozen = _bound_object(forecast_path, pin, "sealed forecast")
            forecast, baseline = _prepare(args, runs, recorded=frozen["recorded_utc"])
            _require(_canonical(frozen) == _canonical(forecast), "Sealed forecast differs from independent replay")
            _require(_checked_path(root / "report.html").read_bytes() == _html(forecast).encode("utf-8"),
                     "Sealed forecast HTML differs from independent replay")
            run, proof = _audit_refined_run(args.actual, forecast, baseline)
            values = {key: _number(run.g3["metrics"][key], key) for key in forecast["metrics"]}
            data = _compare(forecast, baseline, values, _resolution(run, values), proof, pin)
            _require(_digest(forecast_path) == pin and _digest(run.folder / "run-manifest.json") == proof["run_manifest_sha256"],
                     "Forecast or actual run manifest changed during comparison")
            filename = "comparison.json"
        payloads = {filename: pche_gci._json_bytes(data), "report.html": _html(data).encode("utf-8")}
        signature = sha256(payloads[filename]).hexdigest()
        if args.action == "verify":
            _require(_sha(args.comparison_sha256, "comparison") == signature
                     and {item.name for item in target.iterdir()} == payloads.keys()
                     and all(_checked_path(target / name).read_bytes() == raw for name, raw in payloads.items()),
                     "Saved comparison differs from its pinned independent replay")
        else:
            _publish(target, payloads)
        print(json.dumps({"status": "verified" if args.action == "verify" else data["status"],
                          "path": str(target / filename), "sha256": signature,
                          "report_html": str(target / "report.html"),
                          "html_sha256": sha256(payloads["report.html"]).hexdigest(),
                          "solver_started": False}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, OverflowError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

