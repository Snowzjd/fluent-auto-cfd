"""Read-only V221 boundary flux diagnosis for accepted and fully replayed rejected steady runs.

No new verdict is assigned. A failed G3 remains failed even if the alternative
signed decomposition agrees with the fluid-side wall heat.
"""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

from ..config.loader import load_config
from ..config.models import SIDES
from ..monitoring.collector import collect
from ..monitoring.conservation import _rounding
from ..monitoring.diagnosis import backflow_summary
from ..physics.nitrogen import is_nitrogen
from ..results import hashes, read
from ..verification import replay_rejection, verified_run
from ._hdf_worker import DLL_SHA256
from .field_reader import _verified_files
from .native_reports import _field_specs, _snapshot


_TIMEOUT = 60
_NITROGEN_SCHEMA = "fluent-auto-cfd/nitrogen-ports-v1"
_SOURCES = ("run-manifest.json", "resolved-case.json", "zones.json", "mesh-audit.json",
            "solve/readback.json", "solve/fluent.trn", "results/g3.json")


def _worker(folder, files, specs, *, temperature=False):
    worker = Path(__file__).resolve().with_name(
        "_port_temperature_worker.py" if temperature else "_hdf_worker.py"
    )
    expected = {k for k, v in specs.items() if v["zoneType"] in (5, 10)} if temperature else set(specs)
    if worker.is_symlink() or not worker.is_file():
        raise ValueError("Missing or linked HDF5 worker")
    request = json.dumps({"folder": str(folder), "files": files, "zones": specs}, allow_nan=False)
    try:
        proc = subprocess.run([sys.executable, "-I", "-B", str(worker)], input=request, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=_TIMEOUT, check=False,
                              cwd=worker.parent)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Isolated HDF5 reader exceeded {_TIMEOUT} seconds") from exc
    if proc.returncode:
        reason = proc.stderr.strip().splitlines()
        detail = reason[-1][:300] if reason else "native worker exited unexpectedly"
        raise ValueError(f"Isolated HDF5 reader failed ({proc.returncode}): {detail}")
    result = json.loads(proc.stdout)
    if (not isinstance(result, dict) or result.get("backend_sha256") != DLL_SHA256
            or not isinstance(result.get("zones"), dict) or set(result["zones"]) != expected):
        raise ValueError("Unexpected HDF5 worker identity or zone inventory")
    return result["zones"]


def _specs(mesh, zones, owners):
    inventory = mesh["zones"]
    specs = {}

    def add(name, kind, pair=None):
        native = inventory[name]
        adjacent = [inventory[cell]["id"] for cell in owners[name]]
        if native["kind"] != "face" or len(adjacent) not in (1, 2):
            raise ValueError("Inconsistent native boundary owners")
        # Fluent's mesh census omits shadow counts on conformal pairs.
        count = native.get("count") or (inventory[pair]["count"] if pair else None)
        if type(count) is not int or count <= 0:
            raise ValueError("Missing native face count")
        specs[name] = {"id": native["id"], "count": count, "zoneType": kind,
                       "c0": adjacent[0], "c1": adjacent[1] if len(adjacent) == 2 else 0,
                       "shadowZoneId": inventory[pair]["id"] if pair else 0}

    for side in SIDES:
        z = zones[side]
        add(z["inlet"], 10)
        add(z["outlet"], 5)
        add(z["wall"], 3, z["shadow"])
        add(z["shadow"], 3, z["wall"])
    for name in zones["insulated"]:
        add(name, 3)
    return specs


def _compare(row, key, report):
    value = row[key]
    expected = report["value"]
    tolerance = max(1e-12, _rounding(expected) * 1.00001)
    if (row["zone"] != report["zone"] or type(value) not in (float, int)
            or not isfinite(value) or abs(value-expected) > tolerance):
        raise ValueError(f"CFF {key} disagrees with native report for {report['zone']}")
    row.setdefault("native", {})[key] = {
        "value": expected, "unit": report["unit"], "line": report["line"],
        "source": report["source"], "absolute_error": abs(value-expected), "tolerance": tolerance,
    }


def _relative(a, b):
    scale = max(abs(a), abs(b))
    return abs(a-b) / scale if scale else None


def _side(side, zones, owners, rows, reports, g3, warnings):
    z = zones[side]
    inlet, outlet, wall, shadow = (rows[z[key]] for key in ("inlet", "outlet", "wall", "shadow"))
    for port, suffix in ((inlet, "in"), (outlet, "out")):
        for key, prefix in (("mass_inward_kg_s", "m"), ("heat_inward_w", "e"), ("t_abs_k", "t")):
            _compare(port, key, reports[f"{side}_{prefix}_{suffix}"])
    for row, role in ((wall, "wall"), (shadow, "shadow")):
        _compare(row, "heat_inward_w", reports[f"{side}_q_{role}"])
    outlet["last_backflow_warning"] = warnings["outlets"].get(str(outlet["zone_id"]), {}).get("last")
    sign = 1 if side == "hot" else -1
    wall_w, shadow_w = wall["heat_inward_w"], shadow["heat_inward_w"]
    ports = inlet["heat_inward_w"] + outlet["heat_inward_w"]
    enthalpy = inlet["enthalpy_inward_w"] + outlet["enthalpy_inward_w"]
    external = sum(rows[key]["heat_inward_w"] for key in zones["insulated"] if owners[key] == [z["cell"]])
    return {
        "inlet": inlet, "outlet": outlet, "wall": wall, "shadow": shadow,
        "wall_w": wall_w, "shadow_w": shadow_w, "wall_shadow_residual_w": wall_w + shadow_w,
        "duty_w": -sign * wall_w, "ports_inward_w": ports, "ports_remainder_w": ports - enthalpy,
        "residual_w": ports + wall_w + external, "q_adv_signed_w": sign * enthalpy,
        "q_adv_report_w": g3["metrics"][side + "_q_adv_w"],
        "reported_wall_mismatch": g3["balance"]["wall_mismatch"][side],
        "signed_wall_mismatch": _relative(enthalpy, -wall_w),
    }


def _require_nitrogen_ports(flux):
    """Only publish derived nitrogen reports for a qualified terminal G4 field audit."""
    if (flux.get("schema") != _NITROGEN_SCHEMA or flux.get("source_status") != "passed"
            or flux.get("diagnostic_only") is not True or flux.get("verdict_changed") is not False
            or flux.get("qualified") is not True or flux.get("failed_checks") != []
            or not flux.get("checks") or not all(ok is True for ok in flux["checks"].values())):
        raise ValueError("A qualified nitrogen G4 port audit is required")


def port_balance(directory: Path) -> dict:
    """Diagnose a complete steady run without touching its original CFF pair."""
    folder = Path(directory).absolute()
    if folder.resolve(strict=True) != folder or any(
        (folder / name).resolve(strict=True) != folder / name for name in
        (*_SOURCES, "results/final.cas.h5", "results/final.dat.h5")
    ):
        raise ValueError("Linked or redirected archive path")
    pinned = hashes(folder, *_SOURCES)
    record = json.loads(read(folder / "run-manifest.json"))
    if record.get("version") != "V221" or record.get("mode") != "steady":
        raise ValueError("V221 steady archives only")
    if record.get("status") == "passed":
        run = verified_run(folder)
        if is_nitrogen(run.case):
            from .nitrogen_ports import nitrogen_ports_for_run
            result = nitrogen_ports_for_run(run)
            if hashes(folder, *_SOURCES) != pinned:
                raise ValueError("Archive changed during nitrogen port diagnosis")
            return result
        case, mesh, zones, g3, sample = run.case, run.mesh, run.zones, run.g3, run.samples[-1]
    elif record.get("status") == "failed":
        case = load_config(folder / "resolved-case.json")
        if is_nitrogen(case):
            raise ValueError("Nitrogen port diagnostics require an accepted G4 archive")
        proof = replay_rejection(folder)
        if proof["verified_rejection"] is not True or any(
            pinned[key] != value for key, value in proof["raw_evidence_sha256"].items() if key in pinned
        ):
            raise ValueError("Incomplete or changed rejected run evidence")
        mesh = json.loads(read(folder / "mesh-audit.json"))["mesh"]
        zones = json.loads(read(folder / "zones.json"))
        g3 = json.loads(read(folder / "results/g3.json"))
        sample = collect(read(folder / "solve/fluent.trn"), case, zones)[1][-1]
    else:
        raise ValueError("A completed verified run or replayed G3 rejection is required")
    if sample["iteration"] != g3["iteration"] or case.control.mode != "steady":
        raise ValueError("Inconsistent terminal report iteration")
    files = g3["files"]
    _verified_files(folder / "results", files)
    owners = json.loads(read(folder / "solve/readback.json"))["owners"]
    text = read(folder / "solve/fluent.trn")
    reports = _snapshot(text, "solve/fluent.trn", sample, _field_specs(zones))["fields"]
    warnings = backflow_summary(text)
    rows = _worker(folder / "results", files, _specs(mesh, zones, owners))
    _verified_files(folder / "results", files)
    if hashes(folder, *_SOURCES) != pinned:
        raise ValueError("Archive changed during isolated port diagnosis")
    for name in zones["insulated"]:
        _compare(rows[name], "heat_inward_w", reports[f"insulated:{name}"])
    sides = {side: _side(side, zones, owners, rows, reports, g3, warnings) for side in SIDES}
    result = {
        "schema": "fluent-auto-cfd/port-balance-v1", "run_id": folder.name, "source_status": record["status"],
        "diagnostic_only": True, "verdict_changed": False, "iteration": g3["iteration"],
        "case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256, "solver_sha256": record["solver_sha256"],
        "native_files": files, "evidence_sha256": pinned, "backend_sha256": DLL_SHA256, **sides,
        "insulated": [rows[key] for key in zones["insulated"]], "internal_periodic": zones["periodic"],
        "signed_advective_imbalance": _relative(*(sides[s]["q_adv_signed_w"] for s in SIDES)),
        "reported_advective_imbalance": g3["balance"]["advective_error"],
        "failed_checks": [name for name, ok in g3["checks"].items() if not ok],
        "definitions": [
            "V221 face SV_FLUX is outward-positive. Native mass and SV_HEAT_FLUX are inward-positive.",
            "Forward means into the fluid at an inlet and out at an outlet. Reverse fraction = reverse/(forward+reverse).",
            "T_abs uses |SV_FLUX|. T_signed uses signed flux. Directional means use the corresponding faces only.",
            "Enthalpy inward = -sum(SV_FLUX * SV_H). Water SV_H checked against 4182*(SV_T-298.15) J/kg.",
            "Remainder = sum(SV_HEAT_FLUX + SV_FLUX * SV_H) W. Duty and q_adv are positive for hot loss/cold gain.",
        ],
        "limitations": [
            "Alternative decomposition only. No substitution for original G3/G4 checks or efficiency qualification.",
            "The remainder does not isolate conduction. Nonzero mass residuals also make net enthalpy datum-sensitive.",
            "Outlet warnings describe area at an iteration. Saved face counts and reverse mass fractions can differ.",
            "Transverse periodic faces are internal and excluded from external port accounting.",
        ],
    }
    json.dumps(result, allow_nan=False)
    return result
