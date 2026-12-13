"""Independent nitrogen face/cell diagnostics on a replayed V221 steady archive."""
from __future__ import annotations

import json
from math import fsum
from pathlib import Path
import subprocess
import sys

from ..config.models import SIDES
from ..results import digest, hashes, read_bound
from ..verification import Verified, verified_run
from ._hdf_worker import DLL_SHA256
from ._nitrogen_worker import _limits
from .cff_arrays import _bound
from .native_reports import native_reports
from .port_flux import _compare, _relative, _specs

# Screening limits for this specific isobaric regression, independent of G3.
_PRESSURE_PA = 5_000_000.
_MAX_GAUGE_PA = 1_000.
_DENSITY_RTOL = 1e-4
_DATUM_SPREAD_J_KG = .1
_ROLES = ("inlet", "outlet")
_SOURCES = ("resolved-case.json", "zones.json", "mesh-audit.json", "solve/fluent.trn",
            "reopen/fluent.trn", "results/g3.json", "results/g4.json", "setup/setup-readback.json")


def _worker(request, fluids):
    worker = Path(__file__).resolve().with_name("_nitrogen_worker.py")
    if worker.is_symlink() or not worker.is_file():
        raise ValueError("Missing or linked nitrogen worker")
    try:
        process = subprocess.run([sys.executable, "-I", "-B", str(worker)], cwd=worker.parent,
                                 input=json.dumps(request, allow_nan=False), capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=60, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Isolated nitrogen reader exceeded 60 seconds") from exc
    if process.returncode:
        raise ValueError(f"Isolated nitrogen reader failed ({process.returncode}): {process.stderr.strip()[:400]}")
    result = json.loads(process.stdout)
    if (not isinstance(result, dict) or result.get("backend_sha256") != DLL_SHA256
            or result.get("files") != request["files"] or not isinstance(result.get("zones"), dict)
            or not isinstance(result.get("cells"), dict) or set(result["cells"]) != fluids
            or result["zones"].keys() != request["zones"].keys()):
        raise ValueError("Unexpected nitrogen reader identity or zone inventory")
    for name, spec in request["zones"].items():
        row = result["zones"][name]
        if (row["zone"], row["zone_id"], row["face_count"]) != (name, spec["id"], spec["count"]):
            raise ValueError("Inconsistent nitrogen face identity")
    return result


def _side(side, z, rows, states, reports, datum):
    ports = [rows[z[k]] for k in _ROLES]
    for row, suffix in zip(ports, ("in", "out")):
        for key, prefix in (("mass_inward_kg_s", "m"), ("heat_inward_w", "e"),
                            ("owner_enthalpy_inward_w", "h"), ("t_abs_k", "t")):
            _compare(row, key, reports[f"{side}_{prefix}_{suffix}"])
    cells = {"zone": z["cell"], **states[z["cell"]]}
    for prefix, field, unit in (("t", "temperature", "k"), ("p", "pressure_gauge", "pa")):
        for end in ("min", "max"):
            _compare(cells, f"{field}_{end}_{unit}", reports[f"{side}_{prefix}_{end}"])
    wall, shadow = (rows[z[k]] for k in ("wall", "shadow"))
    for row, role in ((wall, "wall"), (shadow, "shadow")):
        _compare(row, "heat_inward_w", reports[f"{side}_q_{role}"])
    sign = 1 if side == "hot" else -1
    net = fsum(row["mass_inward_kg_s"] for row in ports)
    total = fsum(row["heat_inward_w"] for row in ports)
    native = fsum(row["enthalpy_inward_w"] for row in ports)
    owner = fsum(row["owner_enthalpy_inward_w"] for row in ports)
    sensible = fsum(row["sensible_inward_w"] for row in ports)
    duty = -sign * wall["heat_inward_w"]
    return {
        "inlet": ports[0], "outlet": ports[1], "wall": wall, "shadow": shadow, "cells": cells,
        "mass_net_inward_kg_s": net, "ports_inward_w": total, "ports_remainder_w": total-native,
        "duty_w": duty, "q_adv_signed_w": sign*native, "q_sensible_signed_w": sign*sensible,
        "q_owner_signed_w": sign*owner, "owner_minus_face_signed_w": sign*(owner-native),
        "mass_imbalance": abs(net)/max(abs(p["mass_inward_kg_s"]) for p in ports),
        "datum_mass_term_signed_w": sign*net*datum,
        "datum_corrected_difference_signed_w": sign*(native-sensible-net*datum),
        "signed_wall_mismatch": _relative(sign*native, duty),
        "sensible_wall_mismatch": _relative(sign*sensible, duty),
        "wall_shadow_residual_w": wall["heat_inward_w"] + shadow["heat_inward_w"],
        "ports_plus_wall_w": total + wall["heat_inward_w"],
    }


def _terminal_fields(run, native):
    """Require all twelve SCN2 measurements in both the verified sample and source rows."""
    terminal = run.samples[-1]
    fields = native["solve"]["fields"]
    for side in SIDES:
        for suffix, role, unit in (("h_in", "inlet", "W"), ("h_out", "outlet", "W"),
                                   ("t_min", "cell", "K"), ("t_max", "cell", "K"),
                                   ("p_min", "cell", "Pa"), ("p_max", "cell", "Pa")):
            key = f"{side}_{suffix}"
            if key not in terminal or key not in fields:
                raise ValueError(f"Missing native nitrogen measurement: {key}")
            record = fields[key]
            if (record["value"] != terminal[key] or record["zone"] != run.zones[side][role]
                    or record["unit"] != unit or record["source"] != "solve/fluent.trn"
                    or type(record["line"]) is not int or record["line"] <= 0):
                raise ValueError(f"Changed native nitrogen measurement: {key}")
    return fields


def _diagnose(run, data, reports):
    rows, states = data["zones"], data["cells"]
    ports = [rows[run.zones[s][r]] for s in SIDES for r in _ROLES]
    samples = [*ports, *states.values()]
    lo = min(p["enthalpy_datum_min_j_kg"] for p in samples)
    hi = max(p["enthalpy_datum_max_j_kg"] for p in samples)
    datum = (lo+hi)/2
    sides = {s: _side(s, run.zones[s], rows, states, reports, datum) for s in SIDES}
    insulated = {name: rows[name] for name in run.zones["insulated"]}
    for name, row in insulated.items():
        _compare(row, "heat_inward_w", reports[f"insulated:{name}"])
    signed = _relative(*(sides[s]["q_adv_signed_w"] for s in SIDES))
    sensible = _relative(*(sides[s]["q_sensible_signed_w"] for s in SIDES))
    wall = _relative(*(sides[s]["duty_w"] for s in SIDES))
    criteria = run.case.criteria
    checks = {
        "native_enthalpy_common_datum": hi-lo <= _DATUM_SPREAD_J_KG,
        "density_matches_table": all(c["density_max_relative_error"] <= _DENSITY_RTOL for c in states.values()),
        "supercritical_cells_and_port_temperatures": (
            all(c["temperature_min_k"] > 126.192 and c["pressure_abs_min_pa"] > 3_395_800. for c in states.values())
            and all(p["temperature_min_k"] > 126.192 for p in ports)),
        "isobaric_range": all(max(abs(c["pressure_gauge_min_pa"]), abs(c["pressure_gauge_max_pa"]))
                              <= _MAX_GAUGE_PA for c in states.values()),
        "no_reverse_flow": all(p["reverse_faces"] == 0 for p in ports),
        "signed_advective_balance": signed is not None and signed <= criteria.energy_imbalance,
        "sensible_balance": sensible is not None and sensible <= criteria.energy_imbalance,
        "coupled_wall_balance": wall is not None and wall <= criteria.energy_imbalance,
        "adiabatic_exterior": all(row["heat_inward_w"] == 0 for row in insulated.values()),
    }
    for side, row in sides.items():
        checks[side+"_heat_direction"] = min(row["q_adv_signed_w"], row["q_sensible_signed_w"], row["duty_w"]) > 0
        checks[side+"_mass"] = row["mass_imbalance"] <= criteria.mass_imbalance
        for key in ("ports_plus_wall_w", "wall_shadow_residual_w"):
            checks[side+"_"+key] = abs(row[key]) <= abs(row["duty_w"])*criteria.energy_imbalance
        for key in ("signed_wall_mismatch", "sensible_wall_mismatch"):
            checks[side+"_"+key] = row[key] is not None and row[key] <= criteria.wall_duty_mismatch
    return {
        **sides, "insulated": insulated, "signed_advective_imbalance": signed,
        "sensible_imbalance": sensible, "wall_imbalance": wall, "checks": checks,
        "enthalpy_datum_midrange_j_kg": datum, "enthalpy_datum_spread_j_kg": hi-lo,
        "limits": {"density_relative": _DENSITY_RTOL, "datum_spread_j_kg": _DATUM_SPREAD_J_KG,
                   "gauge_magnitude_pa": _MAX_GAUGE_PA, "energy_imbalance": criteria.energy_imbalance,
                   "wall_duty_mismatch": criteria.wall_duty_mismatch, "mass_imbalance": criteria.mass_imbalance},
    }


def nitrogen_ports_for_run(run: Verified) -> dict:
    """Use an already replayed Verified instance. Use nitrogen_ports for an arbitrary path."""
    if (not isinstance(run, Verified) or run.manifest.get("status") != "passed"
            or run.manifest.get("version") != "V221" or run.case.control.mode != "steady"
            or run.case.physics.operating_pressure_pa != _PRESSURE_PA or run.zones["periodic"]
            or run.manifest["case_sha256"] != run.case.sha256 or not run.g3["passed"] or not run.g4["passed"]):
        raise ValueError("Expected a replayed, non-periodic steady 5 MPa V221 archive")
    material = run.case.materials.fluid
    bounds = _limits(material)
    folder = run.folder
    manifest_sha = digest(folder/"run-manifest.json")
    if json.loads(read_bound(folder/"run-manifest.json", manifest_sha)) != run.manifest:
        raise ValueError("Changed nitrogen run manifest")
    pinned = {name: run.manifest["evidence"][name] for name in _SOURCES}
    files = run.g3["files"]
    if (any(run.manifest["evidence"]["results/"+k] != v for k, v in files.items())
            or any((folder/name).resolve(strict=True) != folder/name for name in pinned)
            or hashes(folder, *pinned) != pinned):
        raise ValueError("Changed nitrogen evidence")
    reports = native_reports(run)
    results = folder/"results"
    _bound(results, files, "arrays")
    cells = {name: {"id": z["id"], "count": z["count"]} for name, z in run.mesh["zones"].items()
             if z["kind"] == "cell"}
    request = {
        "folder": str(results), "files": files, "cells": cells, "operating_pa": _PRESSURE_PA,
        "material": material.model_dump(mode="json"), "zones": _specs(run.mesh, run.zones, run.setup["owners"]),
    }
    data = _worker(request, {run.zones[s]["cell"] for s in SIDES})
    _bound(results, files, "arrays")
    if hashes(folder, *pinned) != pinned or digest(folder/"run-manifest.json") != manifest_sha:
        raise ValueError("Nitrogen archive changed during diagnostic")
    result = {
        "schema": "fluent-auto-cfd/nitrogen-ports-v1", "run_id": folder.name, "source_status": "passed",
        "diagnostic_only": True, "verdict_changed": False, "iteration": run.g3["iteration"],
        "case_sha256": run.case.sha256, "mesh_sha256": run.case.mesh.sha256, "native_files": files,
        "solver_sha256": run.manifest["solver_sha256"], "backend_sha256": DLL_SHA256,
        "evidence_sha256": {**pinned, "run-manifest.json": manifest_sha},
        "operating_pressure_pa": _PRESSURE_PA, "table_interval_k": list(bounds), "sensible_zero_k": bounds[0],
        "native_reopen_comparison": reports["passed"], **_diagnose(run, data, _terminal_fields(run, reports)),
        "definitions": [
            "Final saved V221 state only. Cell absolute pressure = operating pressure + SV_P.",
            "Inward mass = -sum(SV_FLUX). Inward native heat = sum(SV_HEAT_FLUX).",
            "Inward static enthalpy = -sum(SV_FLUX*SV_H). Remainder = native heat minus static enthalpy.",
            "Inward sensible flux integrates piecewise-linear cp to each face temperature at fixed pressure.",
            "Datum is the midrange of SV_H minus integrated sensible enthalpy over four ports and both fluid domains.",
            "Native Flow Rate Enthalpy is compared with -sum(SV_FLUX*SV_H[c0]) using owner-cell enthalpy.",
            "Owner-cell heat is diagnostic. The two advective checks use port-face SV_H and integrated cp.",
            "q_adv_signed_w and q_sensible_signed_w are positive for hot loss and cold gain.",
            "Area uniformity = 1 - area-weighted mean absolute deviation/(2*area mean in K).",
            "T_abs uses absolute mass flow. T_signed uses net flux. Reverse mass divides by absolute flux.",
        ],
        "limitations": [
            "Final cell and port samples only. Iteration history and all boundary pressure extrema are not certified.",
            "A nonzero mass residual makes net enthalpy datum-dependent. The remainder need not be conduction alone.",
            "Density is sampled against the configured table. This does not verify a pressure-dependent equation of state.",
        ],
    }
    cp_grid = material.specific_heat_j_kg_k.temperature_k
    result["cp_sample_interval_k"] = [cp_grid[0], cp_grid[-1]]
    result["checks"]["native_reopen_comparison"] = reports["passed"]
    result["failed_checks"] = [key for key, passed in result["checks"].items() if not passed]
    result["qualified"] = not result["failed_checks"]
    json.dumps(result, allow_nan=False)
    return result


def nitrogen_ports(folder: Path) -> dict:
    """Replay an accepted run, then check its final CFF fields without starting Fluent."""
    return nitrogen_ports_for_run(verified_run(folder))
