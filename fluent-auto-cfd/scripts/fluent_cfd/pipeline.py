"""One serial, cold-start Fluent regression. No CAD, mesh repair, or solver retries."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import sys

from . import acceptance
from .adapters import v221
from .checks import mesh_gate, setup_gate, verify_read_pair
from .environment import select_fluent
from .mesh_input import bind_mesh, validate_identity
from .physics.case import load_case, reference_values
from .results import (csv_table, digest, document, execute, hashes, native_files,
                      new_directory, read)
from .runtime import check_resources
from .setup_audit import audit_setup

FINAL = ("final.cas.h5", "final.dat.h5")
PROOF = ("resolved-case.json", "mesh-binding.json", "mesh-audit.json", "setup/setup-readback.json",
         "setup/initial.cas.h5", "setup/initial.dat.h5", "setup/setup.cas.h5",
         "solve/residuals.csv", "solve/monitors.csv", "results/g3.json", "results/g4.json",
         "results/final.cas.h5", "results/final.dat.h5") + tuple(
             f"{stage}/{name}" for stage in ("setup", "solve", "reopen") for name in
             (f"{stage}.jou", "fluent.trn", "state.set", "execution.json", "console.log", "resources.jsonl"))


def preflight(mesh, root, *, exe=None, version="V221", case=None, metadata=None,
              expected_sha256=None, regression=True):
    if version.upper() != "V221":
        raise ValueError("Only the V221 Journal adapter has been qualified for this workflow")
    launcher = select_fluent(exe, version)
    baseline = load_case(case)
    binding = bind_mesh(mesh, expected_sha256=expected_sha256, metadata=metadata)
    matches = binding["sha256"] == baseline["mesh_sha256"]
    if (case is not None or regression) and not matches:
        raise ValueError("This case requires the exact DOUBLE-PIPE-CHT mesh. Use validate-mesh for other grids.")
    if matches and binding["unit"] not in (None, "m"):
        raise ValueError("Double-pipe coordinates are already in metres")
    if matches:
        binding["unit"] = "m"
    resources = check_resources(Path(root), double_pipe=matches)
    if not resources["ok"]:
        raise RuntimeError("Insufficient resources: " + ", ".join(resources["failed"]))
    return {"executable": str(launcher), "solver_sha256": digest(launcher), "version": "V221",
            "python": sys.executable, "python_version": platform.python_version(),
            "resources": resources, "license": "not_checked_offline", "mesh": binding,
            "case": baseline if matches else None,
            "reference": reference_values() if matches else None}


def _stage_input(folder, binding):
    suffix = "msh.h5" if binding["format"] == "fluent_msh_h5" else "msh"
    dest = folder / ("input." + suffix)
    with Path(binding["path"]).open("rb") as source, dest.open("xb") as stream:
        shutil.copyfileobj(source, stream, length=1024*1024)
    validate_identity(binding)
    validate_identity(dict(binding, path=str(dest)))
    return dest


def _check_inputs(info, staged):
    mesh = info["mesh"]
    validate_identity(mesh)
    if digest(staged) != mesh["sha256"] or digest(Path(info["executable"])) != info["solver_sha256"]:
        raise ValueError("Solver executable or staged mesh changed during the run")


def _solve(folder, exe, limits, setup):
    if hashes(folder / "setup", *setup["files"]) != setup["files"]:
        raise ValueError("Setup case or initial fields changed")
    dest = folder / "solve"
    results = folder / "results"
    results.mkdir()
    text = execute(dest, exe, v221.solve_journal(), limits)
    verify_read_pair(folder, "solve", text)
    if hashes(folder / "setup", *setup["files"]) != setup["files"]:
        raise ValueError("Setup inputs changed while solving")
    from .monitor import parse_solve
    state = audit_setup(text, second_order=True, settings=read(dest / "state.set"))
    document(dest / "second-order.json", state)
    residuals, monitors = parse_solve(text)
    csv_table(dest / "residuals.csv", residuals)
    csv_table(dest / "monitors.csv", monitors)
    verdict = acceptance.evaluate(residuals, monitors)
    verdict["files"] = native_files(results, *FINAL)
    document(results / "g3.json", verdict)
    if not verdict["passed"]:
        raise ValueError("G3 rejected: " + ", ".join(k for k, ok in verdict["checks"].items() if not ok))
    return verdict


def _reopen(folder, exe, limits, g3):
    from .monitor import parse_reopen
    dest = folder / "reopen"
    results = folder / "results"
    if native_files(results, *FINAL) != g3["files"]:
        raise ValueError("Final output changed before reopen")
    text = execute(dest, exe, v221.reopen_journal(), limits)
    state = audit_setup(text, second_order=True, settings=read(dest / "state.set"))
    verify_read_pair(folder, "reopen", text)
    sample = parse_reopen(text, expected=g3["iteration"])
    observed = acceptance.sample_metrics(sample)
    report = acceptance.compare_metrics(g3["metrics"], observed)
    report.update(readback=state, sample=sample, metrics=observed)
    first, second = (json.loads(read(folder / stage / "execution.json"))["root_identity"]
                     for stage in ("solve", "reopen"))
    if first == second or native_files(results, *FINAL) != g3["files"]:
        raise ValueError("Reopen requires a fresh process and immutable Case/Data")
    document(results / "g4.json", report)
    if not report["passed"]:
        raise ValueError("G4 rejected: independent native reports differ from the solved state")
    return report


def run(mesh, root, *, validate_only=False, force=False, limits=None, on_run=None, **kwargs):
    root = Path(root)
    folder = new_directory(root)
    if on_run is not None:
        on_run(folder)
    current = "G0"
    passed = []
    limits = limits or {}
    manifest = {"run_id": folder.name, "directory": str(folder), "passed_gates": passed,
                "command": "validate-mesh" if validate_only else "run"}
    try:
        info = preflight(mesh, root, regression=not validate_only, **kwargs)
        launcher = Path(info["executable"])
        binding = info["mesh"]
        limits = dict(limits, double_pipe=info["case"] is not None)
        document(folder / "preflight.json", info)
        document(folder / "mesh-binding.json", binding)
        if info["case"]:
            document(folder / "resolved-case.json", info["case"])
        staged = _stage_input(folder, binding)
        manifest.update(mesh_sha256=binding["sha256"], solver_sha256=info["solver_sha256"],
                        version=info["version"], license="not_checked_offline")
        current = "G1"
        g1 = mesh_gate(folder, launcher, binding, limits, force=force)
        _check_inputs(info, staged)
        document(folder / "mesh-audit.json", g1)
        manifest.update(mesh_profile=g1["key"]["profile"], mesh_evidence=g1["evidence_run"],
                        mesh_reused=g1["reused"])
        if not g1["reused"]:
            manifest["license"] = "solver_execution_observed"
        if not validate_only:
            current = "G2"
            setup = setup_gate(folder, launcher, limits, g1)
            manifest["license"] = "solver_execution_observed"
            passed.extend(["G0", "G1", "G2"])
            _check_inputs(info, staged)
            current = "G3"
            g3 = _solve(folder, launcher, limits, setup)
            passed.append("G3")
            current = "G4"
            _reopen(folder, launcher, limits, g3)
            _check_inputs(info, staged)
            passed.append("G4")
            manifest.update(metrics=g3["metrics"], iteration=g3["iteration"], evidence=hashes(folder, *PROOF))
        else:
            if not g1["reused"]:
                passed.append("G0")
            if info["case"]:
                passed.append("G1")
            manifest["inspection"] = g1["mesh"]
        manifest["status"] = "passed"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", failed_stage=current,
                        error=str(exc) or type(exc).__name__, exception=type(exc).__name__)
        document(folder / "failure.json", manifest)
    document(folder / "run-manifest.json", manifest)
    return manifest


def _verified_run(directory):
    """Recompute G3/G4 from immutable raw reports before comparing independent runs."""
    from .monitor import parse_reopen, parse_solve
    from .results import transcript
    from .checks import audit_initial, _inspect
    folder = Path(directory).resolve(strict=True)
    record = json.loads(read(folder / "run-manifest.json"))
    if (record["run_id"] != folder.name or record["status"] != "passed"
            or record["command"] != "run" or record["passed_gates"] != ["G0", "G1", "G2", "G3", "G4"]):
        raise ValueError(f"Expected a completed cold solve through G4: {folder}")
    if hashes(folder, *PROOF) != record["evidence"]:
        raise ValueError(f"Modified run evidence: {folder}")
    case = load_case(folder / "resolved-case.json")
    mesh = json.loads(read(folder / "mesh-audit.json"))
    if (case["mesh_sha256"] != record["mesh_sha256"] or digest(folder / "input.msh") != record["mesh_sha256"]
            or mesh["key"]["solver_sha256"] != record["solver_sha256"]
            or mesh["key"]["mesh_sha256"] != record["mesh_sha256"]):
        raise ValueError("Run inputs no longer match the regression")
    mesh_dir = (folder.parent / mesh["evidence_run"] / "mesh").resolve()
    if (mesh_dir.parent.parent != folder.parent or mesh_dir.name != "mesh"
            or hashes(mesh_dir, "mesh.jou", "execution.json", "fluent.trn", "console.log", "resources.jsonl") != mesh["evidence"]
            or _inspect(transcript(mesh_dir), True) != mesh["mesh"]):
        raise ValueError("Missing or inconsistent mesh acceptance evidence")
    identities = []
    texts = {}
    for stage, journal in (("setup", v221.setup_journal()), ("solve", v221.solve_journal()),
                           ("reopen", v221.reopen_journal())):
        path = folder / stage
        if read(path / (stage + ".jou")) != journal:
            raise ValueError(f"Unexpected {stage} journal")
        texts[stage] = transcript(path)
        if stage != "setup":
            verify_read_pair(folder, stage, texts[stage])
        audit_setup(texts[stage], second_order=stage != "setup", settings=read(path / "state.set"))
        identity = json.loads(read(path / "execution.json"))["root_identity"]
        identities.append((identity["pid"], identity["creation_time_100ns"]))
    audit_initial(texts["setup"])
    g3 = acceptance.evaluate(*parse_solve(texts["solve"]))
    g3["files"] = native_files(folder / "results", *FINAL)
    reopened = parse_reopen(texts["reopen"])
    g4 = acceptance.compare_metrics(g3["metrics"], acceptance.sample_metrics(reopened))
    if (not g3["passed"] or not g4["passed"] or g3 != json.loads(read(folder / "results/g3.json"))
            or g3["metrics"] != record["metrics"]):
        raise ValueError("Raw reports do not confirm G3/G4")
    return record, identities


def compare(first, second):
    if Path(first).resolve() == Path(second).resolve():
        raise ValueError("G5 requires two distinct cold runs")
    a, ids_a = _verified_run(first)
    b, ids_b = _verified_run(second)
    if (len(set(ids_a + ids_b)) != 6 or a["run_id"] == b["run_id"]
            or a["solver_sha256"] != b["solver_sha256"]):
        raise ValueError("G5 requires two independent V221 solves with the same solver")
    result = acceptance.compare_metrics(a["metrics"], b["metrics"], relative=0.005)
    return {"gate": "G5", "runs": [a["run_id"], b["run_id"]], **result}

