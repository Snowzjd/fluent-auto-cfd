"""Export G4-replayed steady observations for qualified three-grid handoffs.

The triad producer certifies geometric similarity and first-layer measurements.
This adapter checks identities, the common CFD setup and the binding contract.
It does not calculate GCI or certify mesh independence.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .. import verification
from ..monitoring.conservation import _rounding, sensible_qualified
from ..results import digest, document


_LEVELS = ("fine", "medium", "coarse")
_DEFAULT = ("hot_dp_pa", "cold_dp_pa", "hot_duty_w", "cold_duty_w", "hot_t_out_k", "cold_t_out_k")
_PCHE_METRICS = {*_DEFAULT, "hot_q_wall_w", "cold_q_wall_w"}
_UNITS = {f"{side}_{key}": unit for side in ("hot", "cold") for key, unit in {
    "dp_pa": "Pa", "m_in_kg_s": "kg/s", "m_out_kg_s": "kg/s",
    "t_in_k": "K", "t_out_k": "K", "t_wall_k": "K", "t_bulk_k": "K",
    "duty_w": "W", "q_adv_w": "W", "q_ports_w": "W", "q_wall_w": "W",
}.items()}
_UNITS["solid_t_bulk_k"] = "K"
_SENSIBLE = {"hot_q_adv_w", "cold_q_adv_w"}
_OBSERVATIONS = "observations.json"
_AM09_OBSERVATIONS = "am09-gci-observations/v1"
_AM09_RECEIPT = "am09-solver-metrics/v1"


def _unique(items):
    result = {}
    for key, item in items:
        if key in result:
            raise ValueError(f"Duplicate GCI evidence key: {key}")
        result[key] = item
    return result


def _invalid(token):
    raise ValueError(f"Invalid GCI evidence number: {token}")


def _number(value, label, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"Invalid numeric {label}")
    return value


def _sha(value, label):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise ValueError(f"Invalid SHA-256 for {label}")
    return value.lower()


def _checked_path(path, *, directory=False):
    path = Path(path).absolute()
    if (".." in path.parts or path.is_symlink() or path.resolve(strict=True) != path
            or getattr(path, "is_junction", lambda: False)()):
        raise ValueError("Linked or redirected GCI evidence is unsupported")
    if directory:
        if not path.is_dir():
            raise ValueError("Expected a GCI archive directory")
    elif not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected an unlinked GCI evidence file")
    return path


def _object(data, label):
    value = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=_invalid)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object for {label}")
    return value


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _mesh_path(root, name):
    if (not isinstance(name, str) or not name or name != name.strip()
            or any(c in name for c in ("\\", ":", "\0"))
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Expected a safe relative triad mesh_file")
    path = root / name
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("Triad mesh_file escapes the manifest directory")
    return _checked_path(path)


def _read_triad(path, data=None):
    data = path.read_bytes() if data is None else data
    triad = _object(data, "triad")
    if (triad.get("schema") != "am09-triad-manifest/v1"
            or triad.get("status") != "pass" or not isinstance(triad.get("grids"), dict)
            or set(triad["grids"]) != set(_LEVELS)):
        raise ValueError("Require an accepted AM-09 fine, medium, coarse triad")
    rows = triad["grids"]
    identities, heights, counts, volumes, contracts = {}, [], [], set(), set()
    for level in _LEVELS:
        row = rows[level]
        if not isinstance(row, dict) or row.get("status", "pass") != "pass":
            raise ValueError(f"Rejected {level} grid")
        label = row.get("label")
        if (not isinstance(label, str) or not label.strip()
                or any(ord(c) < 32 or ord(c) == 127 for c in label)):
            raise ValueError(f"Invalid {level} grid label")
        for dimension in (triad.get("dimension", 3), row.get("dimension", 3)):
            if type(dimension) is not int or dimension != 3:
                raise ValueError("This CFD adapter requires a three-dimensional triad")
        count = row.get("cell_count")
        if type(count) is not int or count <= 0:
            raise ValueError(f"Invalid {level} cell_count")
        counts.append(count)
        heights.append(_number(row.get("first_cell_height_m"), "first_cell_height_m", positive=True))
        volumes.add(_number(row["domain_volume_m3"], "domain_volume_m3", positive=True)
                    if "domain_volume_m3" in row else None)
        contracts.add(_sha(row["contract_sha256"], "contract") if "contract_sha256" in row else None)
        expected = _sha(row.get("mesh_sha256"), level)
        mesh_path = _mesh_path(path.parent, row.get("mesh_file"))
        if digest(mesh_path) != expected:
            raise ValueError(f"{level} triad mesh bytes disagree with mesh_sha256")
        identities[level] = expected
    if len(set(identities.values())) != 3 or not counts[0] > counts[1] > counts[2]:
        raise ValueError("Require distinct meshes and fine > medium > coarse cell counts")
    if len(contracts) != 1 or len(volumes) != 1 or max(heights) / min(heights) > 1.01:
        raise ValueError("Triad domain contract, volume or first layer is inconsistent")
    return rows, identities, hashlib.sha256(data).hexdigest()


def _common(run):
    # Keep the entire physical and numerical contract, including convergence
    # thresholds and inlet pressure treatment. Only the grid identity may vary.
    config = run.case.model_dump(mode="json")
    config.pop("name")
    for key in ("sha256", "cell_count"):
        config["mesh"].pop(key)
    return {"configuration": config, "resolved_zones": run.zones,
            "native_extents_m": run.mesh["extents_m"], "solver_version": run.manifest["version"],
            "solver_sha256": _sha(run.manifest["solver_sha256"], "solver")}


def _receipt(run, level, mesh_sha, count, names, triad_sha, *, uniform=None):
    case, info = run.case, run.manifest
    if (case.control.mode != "steady" or run.g3.get("status") != "steady_converged"
            or run.g3.get("passed") is not True or run.g4.get("passed") is not True):
        raise ValueError(f"{level}: a converged steady G3 and accepted G4 are required")
    if uniform is None:
        case.materials.fluid.constants()
        case.materials.solid.constants()
    elif (case.materials.fluid.fluent_name, case.materials.solid.fluent_name) != ("scn2", "ss316"):
        raise ValueError(f"{level}: PCHE requires the replay-qualified scn2 and ss316 material pair")
    if case.mesh.sha256 != mesh_sha or info["mesh_sha256"] != mesh_sha:
        raise ValueError(f"{level}: solver mesh identity differs from triad")
    if case.mesh.cell_count != count or run.mesh["cell_count"] != count:
        raise ValueError(f"{level}: solver cell_count differs from triad")
    if _SENSIBLE.intersection(names) and not sensible_qualified(run.g3, run.g4):
        raise ValueError(f"{level}: sensible heat is not qualified for GCI observations")
    evidence = info["evidence"]
    filenames = ("results/g3.json", "results/g4.json", "results/final.cas.h5", "results/final.dat.h5")
    if uniform is not None:
        filenames += ("mesh-audit.json", "setup/setup-readback.json")
    files = {name: _sha(evidence[name], name) for name in filenames}
    values = {name: _number(run.g3["metrics"].get(name), name) for name in names}
    receipt = {"schema": _AM09_RECEIPT, "status": "pass", "mesh_sha256": mesh_sha,
               "metrics": values, "units": {name: _UNITS[name] for name in names},
               "provenance": {"level": level, "run_id": info["run_id"], "case_name": case.name,
                              "case_sha256": case.sha256, "cell_count": count,
                              "triad_manifest_sha256": triad_sha, "iteration": run.g3["iteration"],
                              "run_manifest_sha256": digest(run.folder / "run-manifest.json"),
                              "evidence_sha256": files, "source": "steady G3 native reports, G4 replayed",
                              "power_sign": "q_wall and q_ports positive inward. duty and q_adv positive for "
                                            "hot-side loss and cold-side gain.",
                              **_common(run)}}
    if uniform is not None:
        from .refinement import RECEIPT_SCHEMA, native_quality

        receipt["schema"] = RECEIPT_SCHEMA
        receipt["grid_measurements"] = uniform["grids"][level]
        receipt["provenance"]["icad"] = uniform["icad"]
        receipt["provenance"]["refinement_pairs"] = uniform["pairs"]
        receipt["fluent_mesh_readback"] = native_quality(run, uniform["grids"][level])
        receipt["metric_resolution"] = _resolution(run, values)
    return receipt


def _printed_precision(run, metric):
    side, key = metric.split("_", 1)
    terms = {
        "dp_pa": ("p_in", "p_out"),
        "q_wall_w": ("q_wall",),
        "duty_w": ("q_wall",),
        "t_out_k": ("t_out",),
    }[key]
    return max(math.fsum(_rounding(_number(sample[f"{side}_{term}"], metric)) for term in terms)
               for sample in (run.samples[-1], run.g4["sample"]))


def _resolution(run, values):
    window = run.g3["window"]
    if (len(window) != run.case.criteria.stability_samples or not run.samples
            or window[-1]["iteration"] != run.g3["iteration"]):
        raise ValueError("PCHE needs the complete replayed G3 stability window")
    result = {}
    for name, value in values.items():
        series = [_number(row["metrics"][name], name) for row in window]
        reopened = _number(run.g4["metrics"][name], name)
        if series[-1] != value:
            raise ValueError(f"{name}: G3 steady window differs from the final observation")
        rounding = _number(_printed_precision(run, name), name)
        if rounding < 0:
            raise ValueError(f"{name}: invalid native report precision")
        result[name] = {"display_rounding_abs": rounding,
                        "tail_variation_from_final_abs": max(abs(x - value) for x in series),
                        "g4_difference_abs": abs(reopened - value), "g4_value": reopened,
                        "window": [{"iteration": row["iteration"], "value": observed}
                                   for row, observed in zip(window, series)]}
    return result


def _metrics(metrics):
    names = list(_DEFAULT) if metrics is None else metrics
    if (not isinstance(names, list) or not names or any(not isinstance(k, str) or k not in _UNITS for k in names)
            or len(set(names)) != len(names)):
        raise ValueError("Provide distinct supported native G3 metric names")
    return list(names)


def _replay_receipts(triad_path, runs, target, names):
    if not isinstance(runs, dict) or set(runs) != set(_LEVELS):
        raise ValueError("Exactly fine, medium and coarse runs are required")
    path = _checked_path(triad_path)
    data = path.read_bytes()
    from .refinement import OBSERVATION_SCHEMA, TRIAD_SCHEMA, read_uniform_triad

    schema = _object(data, "triad").get("schema")
    uniform, confirm = None, None
    observations_schema = _AM09_OBSERVATIONS
    if schema == TRIAD_SCHEMA:
        if not _PCHE_METRICS.issuperset(names):
            raise ValueError("PCHE GCI supports replay-qualified pressure drop, wall heat, and outlet temperature")
        if target.resolve().is_relative_to(path.parent):
            raise ValueError("Output must be outside the PCHE triad source directory")
        uniform, confirm = read_uniform_triad(path, data)
        rows, triad_sha = uniform["grids"], uniform["triad_sha256"]
        identities = {level: rows[level]["mesh_sha256"] for level in _LEVELS}
        observations_schema = OBSERVATION_SCHEMA
    else:
        rows, identities, triad_sha = _read_triad(path, data)
    receipts, manifests, process_identities, common = {}, {}, set(), None
    for level in _LEVELS:
        folder = _checked_path(runs[level], directory=True)
        if target.resolve().is_relative_to(folder):
            raise ValueError("Output must be outside the source runs")
        manifest = _checked_path(folder / "run-manifest.json")
        before = digest(manifest)
        manifests[level] = manifest, before
        run = verification.verified_run(folder)
        if run.folder != folder:
            raise ValueError(f"{level}: replayed run path differs from the supplied archive")
        if uniform is not None:
            if (run.manifest.get("resumed_from") or not run.identities
                    or process_identities.intersection(run.identities)):
                raise ValueError(f"{level}: PCHE requires three independently initialized and reopened runs")
            process_identities.update(run.identities)
        receipts[level] = _receipt(run, level, identities[level], rows[level]["cell_count"], names, triad_sha,
                                   uniform=uniform)
        if receipts[level]["provenance"]["run_manifest_sha256"] != before:
            raise ValueError(f"{level}: native run manifest changed during replay")
        comparison = _common(run)
        if common is not None and comparison != common:
            raise ValueError(f"{level}: incompatible geometry, physics, zones, solver or numerical settings")
        common = comparison
    if uniform is not None:
        confirm()
    elif digest(path) != triad_sha or any(
            digest(_mesh_path(path.parent, rows[level]["mesh_file"])) != identities[level] for level in _LEVELS):
        raise ValueError("Triad changed during run verification")
    if any(digest(_checked_path(manifest)) != signature for manifest, signature in manifests.values()):
        raise ValueError("Native run manifest changed during triad replay")
    return receipts, identities, triad_sha, observations_schema


def export_gci(triad_path: Path, runs: dict[str, Path], output_dir: Path,
               *, metrics: list[str] | None = None) -> dict:
    """Publish observations and three receipts in a new, append-only directory."""
    target = Path(output_dir).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Output already exists: {target}")
    names = _metrics(metrics)
    receipts, identities, triad_sha, schema = _replay_receipts(triad_path, runs, target, names)
    observations = {"schema": schema, "metric_origin": "solver_verified", "grids": {}}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gci-", dir=target.parent) as temp:
        staging = Path(temp) / "export"
        staging.mkdir()
        for level in _LEVELS:
            name = f"solver-{level}.json"
            document(staging / name, receipts[level])
            observations["grids"][level] = {"mesh_sha256": identities[level],
                "solver_receipt": {"path": name, "sha256": digest(staging / name)}}
        document(staging / _OBSERVATIONS, observations)
        obs_sha = digest(staging / _OBSERVATIONS)
        staging.rename(target)
    return {"status": "exported", "observations_file": str(target / _OBSERVATIONS),
            "observations_sha256": obs_sha, "triad_manifest_sha256": triad_sha,
            "metric_names": names, "grids": observations["grids"], "gci_calculated": False}


def _bound_object(path, signature, label):
    data = _checked_path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != signature:
        raise ValueError(f"{label} differs from the bound SHA-256")
    return _object(data, label)


def _inventory(folder):
    if {path.name for path in folder.iterdir()} != {_OBSERVATIONS, *(f"solver-{level}.json" for level in _LEVELS)}:
        raise ValueError("Expected observations.json and exactly three GCI solver receipts")


def _verify_gci(triad_path, runs, output_dir, *, expected_sha256):
    from .refinement import OBSERVATION_SCHEMA, RECEIPT_SCHEMA

    schemas = {_AM09_OBSERVATIONS: _AM09_RECEIPT, OBSERVATION_SCHEMA: RECEIPT_SCHEMA}
    signature = _sha(expected_sha256, "expected observations")
    folder = _checked_path(output_dir, directory=True)
    _inventory(folder)
    observations_path = folder / _OBSERVATIONS
    observations = _bound_object(observations_path, signature, _OBSERVATIONS)
    grids = observations.get("grids")
    schema = observations.get("schema")
    if (observations.keys() != {"schema", "metric_origin", "grids"}
            or not isinstance(schema, str) or schema not in schemas
            or observations["metric_origin"] != "solver_verified"
            or not isinstance(grids, dict) or set(grids) != set(_LEVELS)):
        raise ValueError("Expected sealed AM-09 v1 or PCHE uniform solver observations")

    stored, names = {}, None
    for level in _LEVELS:
        row = grids[level]
        filename = f"solver-{level}.json"
        if not isinstance(row, dict) or row.keys() != {"mesh_sha256", "solver_receipt"}:
            raise ValueError(f"{level}: invalid observations grid record")
        _sha(row["mesh_sha256"], level)
        reference = row["solver_receipt"]
        if not isinstance(reference, dict) or reference.keys() != {"path", "sha256"} or reference["path"] != filename:
            raise ValueError(f"{level}: invalid solver receipt path")
        receipt = _bound_object(folder / filename, _sha(reference["sha256"], level), filename)
        metrics = receipt.get("metrics")
        units = receipt.get("units")
        if receipt.get("schema") != schemas[schema] or not isinstance(metrics, dict) or not isinstance(units, dict):
            raise ValueError(f"{level}: invalid v1 solver receipt or metric inventory")
        selected = _metrics(list(metrics))
        if list(units) != selected or (names is not None and names != selected):
            raise ValueError(f"{level}: inconsistent solver receipt metric order")
        names = selected
        stored[level] = receipt

    receipts, identities, triad_sha, replay_schema = _replay_receipts(triad_path, runs, folder, names)
    if replay_schema != schema:
        raise ValueError("Observations schema differs from the verified triad")
    for level in _LEVELS:
        if grids[level]["mesh_sha256"] != identities[level] or _canonical(stored[level]) != _canonical(receipts[level]):
            raise ValueError(f"{level}: observations or solver receipt differ from independent replay")
    _inventory(folder)
    if (digest(_checked_path(observations_path)) != signature or any(
        digest(_checked_path(folder / f"solver-{level}.json")) != _sha(grids[level]["solver_receipt"]["sha256"], level)
        for level in _LEVELS
    )):
        raise ValueError("GCI export changed during verification")
    result = {"status": "verified", "verified": True, "observations_sha256": signature,
              "triad_manifest_sha256": triad_sha, "metric_names": names, "grids": grids,
              "gci_calculated": False, "solver_started": False}
    return result, receipts


def verify_gci(triad_path: Path, runs: dict[str, Path], output_dir: Path, *, expected_sha256: str) -> dict:
    """Verify pinned observations without writing or calculating GCI."""
    report, _ = _verify_gci(triad_path, runs, output_dir, expected_sha256=expected_sha256)
    return report


def verified_uniform_observations(triad_path: Path, runs: dict[str, Path], output_dir: Path,
                                  *, expected_sha256: str) -> tuple[dict, dict]:
    """Return independently replayed receipts for the offline PCHE analysis."""
    from .refinement import RECEIPT_SCHEMA

    report, receipts = _verify_gci(triad_path, runs, output_dir, expected_sha256=expected_sha256)
    if any(row["schema"] != RECEIPT_SCHEMA for row in receipts.values()):
        raise ValueError("Expected a PCHE whole-domain observations export")
    return report, receipts
