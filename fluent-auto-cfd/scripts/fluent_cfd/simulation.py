"""Standalone v2 workflow. One native process per verifiable solver state."""
from __future__ import annotations

from .physics.case import uses_pinned_grid

import json
from pathlib import Path
import platform
import sys

from .adapters import v221_cht as adapter
from .checks import mesh_gate, verify_read_pair, verify_mesh_read
from .config.loader import load_source
from .config.models import CaseConfig, TransientControl
from .config.physics_rules import validate_v221
from .environment import select_fluent
from .mesh_check import parse_mesh
from .mesh_input import bind_mesh
from .monitoring import collector, reopen, steady
from .monitoring.diagnosis import diagnose
from .physics.cht_audit import audit_cht
from .physics.initialization import audit_initialization
from .physics.solution_plan import bind_inventory, is_second_order, segments
from .pipeline import FINAL, _stage_input, _check_inputs
from .results import (csv_table, digest, document, execute, hashes, native_files, new_directory, read)
from .runtime import check_resources

_INITIAL = ("setup.cas.h5", "initial.cas.h5", "initial.dat.h5")
_STAGE_FILES = ("fluent.trn", "execution.json", "resources.jsonl", "console.log", "state.set")


def _json(file):
    return json.loads(read(file))


def _preflight(mesh, root, case, *, exe, metadata, expected_sha256, version):
    if version.upper() != "V221":
        raise ValueError("V2 execution is qualified for V221 only")
    validate_v221(case)
    binding = bind_mesh(mesh, metadata=metadata, expected_sha256=expected_sha256 or case.mesh.sha256)
    if binding["sha256"] != case.mesh.sha256:
        raise ValueError("Mesh identity differs from the resolved configuration")
    if binding["format"] == "fluent_msh" and binding["unit"] not in (None, "m"):
        raise ValueError("This ASCII mesh requires explicit SI input; no automatic scaling")
    launcher = select_fluent(exe, version)
    resources = check_resources(Path(root), double_pipe=uses_pinned_grid(case.mesh.sha256))
    if not resources["ok"]:
        raise RuntimeError("Insufficient resources: " + ", ".join(resources["failed"]))
    return {"executable": str(launcher), "solver_sha256": digest(launcher), "version": "V221",
            "python": sys.executable, "python_version": platform.python_version(),
            "resources": resources, "license": "not_checked_offline",
            "mesh": binding, "case_sha256": case.sha256}


def configured_preflight(mesh, root, *, case, exe=None, metadata=None, expected_sha256=None, version="V221"):
    """Offline configured G0. Never creates a run or checks out a solver seat."""
    config, _, signature = load_source(case)
    result = _preflight(mesh, root, config, exe=exe, metadata=metadata,
                        expected_sha256=expected_sha256, version=version)
    control = config.control
    return {**result, "name":config.name, "purpose":config.purpose, "mode":control.mode,
            "source_sha256":signature, "schema_version":config.schema_version,
            "operation":"offline_preflight", "solver_started":False, "native_validation_pending":True,
            "requested_zones":config.zones.model_dump(mode="json"),
            "control":control.model_dump(mode="json")}


def _identity(stage):
    ident = _json(stage / "execution.json")["root_identity"]
    return (ident["pid"], ident["creation_time_100ns"])


def _pair(folder, stem):
    path = folder / stem
    return native_files(path.parent, path.name + ".cas.h5", path.name + ".dat.h5")


def _audit_setup(text, settings, case, g1, zones):
    observed = parse_mesh(text, double_pipe=False)
    mesh = g1["mesh"]
    if any(mesh.get(key) != value for key, value in observed.items()) or bind_inventory(case, observed) != zones:
        raise ValueError("Setup mesh does not match G1")
    readback = audit_cht(text, settings, case, zones, second_order=is_second_order(case))
    readback["geometry"] = audit_initialization(text, case, zones, observed)
    return readback


def _inputs(folder, info, staged, case, source):
    _check_inputs(info, staged)
    if digest(folder / source["file"]) != source["sha256"]:
        raise ValueError("Configuration source snapshot changed")
    if CaseConfig.model_validate(_json(folder / "resolved-case.json")).sha256 != case.sha256:
        raise ValueError("Resolved case changed")


def _setup(folder, launcher, case, zones, g1, limits):
    dest = folder / "setup"
    journal = adapter.setup(case, zones, g1["key"]["format"])
    text = execute(dest, launcher, journal, limits, allow_repartition=True)
    verify_mesh_read(dest, text, g1["key"]["format"])
    data = _audit_setup(text, read(dest / "state.set"), case, g1, zones)
    data["files"] = native_files(dest, *_INITIAL)
    document(dest / "setup-readback.json", data)
    return data


def _checked_segment(folder, text, case, zones, part, previous_iteration, setup):
    stage = folder / part.directory
    transient = isinstance(case.control, TransientControl)
    verify_read_pair(folder, part.directory, text, source=part.source, transient=transient)
    audit = audit_cht(text, read(stage / "state.set"), case, zones, second_order=is_second_order(case, part.stop))
    residuals, samples = collector.collect(text, case, zones, start=part.start, stop=part.stop,
                                           previous_iteration=previous_iteration if transient and part.start else None,
                                           volumes_m3=setup["geometry"]["volumes_m3"])
    return audit, residuals, samples


def _judge(residuals, samples, case, zones, setup):
    if isinstance(case.control, TransientControl):
        from .monitoring.transient import evaluate
    else:
        evaluate = steady.evaluate
    return evaluate(residuals, samples, case, zones, owners=setup["owners"], geometry=setup["geometry"])


def _solve(folder, launcher, limits, case, zones, setup, manifest, *, prefix=None, pause_after=None):
    if not prefix and native_files(folder / "setup", *_INITIAL) != setup["files"]:
        raise ValueError("Initial case or data has changed")
    (folder / "results").mkdir()
    plan = segments(case)
    if len(plan) > 1:
        (folder / "checkpoints").mkdir()
    all_residuals = list(prefix.residuals) if prefix else []
    all_samples = list(prefix.samples) if prefix else []
    source_files = {k: v for k, v in setup["files"].items() if k.startswith("initial.")}
    if prefix:
        source_files = prefix.stage_pair(folder)
    for part in plan:
        if prefix and part.stop <= prefix.completed:
            continue
        dest = folder / part.directory
        if _pair(folder, part.source) != source_files:
            raise ValueError(f"Input CFF pair changed before {part.directory}")
        text = execute(dest, launcher, adapter.solve(case, zones, part), limits, allow_repartition=True)
        if _pair(folder, part.source) != source_files:
            raise ValueError(f"Input CFF pair changed during {part.directory}")
        audit, residuals, samples = _checked_segment(
            folder, text, case, zones, part, all_residuals[-1]["iteration"] if all_residuals else None, setup)
        if audit["owners"] != setup["owners"]:
            raise ValueError("Zone ownership changed during solve")
        document(dest / "readback.json", audit)
        csv_table(dest / "residuals.csv", residuals)
        csv_table(dest / "monitors.csv", samples)
        all_residuals.extend(residuals)
        all_samples.extend(samples)
        source_files = _pair(folder, part.target)
        if not part.terminal:
            receipt = {"case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256,
                       "solver_sha256": digest(launcher), "iteration": residuals[-1]["iteration"],
                       "completed": part.stop, "files": source_files, "input": part.source,
                       "evidence": hashes(dest, *_STAGE_FILES, dest.name + ".jou",
                                          "residuals.csv", "monitors.csv", "readback.json")}
            receipt["prefix_hashes"] = hashes(folder, "resolved-case.json", "mesh-audit.json",
                                               "zones.json", "mesh-binding.json", "preflight.json")
            receipt["run_id"] = folder.name
            receipt["source"] = manifest["source"]
            receipt["resumed_from"] = manifest.get("resumed_from")
            document(folder / (part.target + ".json"), receipt)
            manifest.setdefault("checkpoints", []).append(part.stop)
            if pause_after == part.stop:
                manifest.update(status="paused", iteration=residuals[-1]["iteration"],
                                checkpoint=part.target + ".json")
                return None, all_samples
    if len(plan) > 1:
        csv_table(folder / "results/residuals.csv", all_residuals)
        csv_table(folder / "results/monitors.csv", all_samples)
    verdict = _judge(all_residuals, all_samples, case, zones, setup)
    verdict["files"] = source_files
    analysis = diagnose(all_residuals, all_samples, case, transcript=read(folder / "solve/fluent.trn"), verdict=verdict)
    document(folder / "results/diagnosis.json", analysis)
    manifest["diagnostic_codes"] = [item["code"] for item in analysis["findings"]]
    document(folder / "results/g3.json", verdict)
    manifest.update(iteration=verdict["iteration"], outcome=verdict["status"])
    if "time_s" in verdict:
        manifest.update(time_s=verdict["time_s"], step=verdict["step"])
    if not verdict["passed"]:
        raise ValueError("G3 rejected: " + ", ".join(k for k, ok in verdict["checks"].items() if not ok))
    return verdict, all_samples


def _reopened(folder, text, case, zones, setup, samples):
    dest = folder / "reopen"
    verify_read_pair(folder, "reopen", text)
    audit = audit_cht(text, read(dest / "state.set"), case, zones, second_order=True)
    if audit["owners"] != setup["owners"]:
        raise ValueError("Independent reopen changed zone ownership")
    observed = collector.reopened(text, case, zones, volumes_m3=setup["geometry"]["volumes_m3"])
    previous = samples[-2] if case.control.mode == "transient" and len(samples) > 1 else None
    report = reopen.compare(samples[-1], observed, case, zones=zones, owners=audit["owners"],
                            geometry=setup["geometry"], previous=previous)
    report["readback"] = audit
    return report


def _reopen(folder, launcher, limits, case, zones, setup, g3, samples, *, prefix=None):
    if native_files(folder / "results", *FINAL) != g3["files"]:
        raise ValueError("Final results changed before reopen")
    text = execute(folder / "reopen", launcher, adapter.reopen(case, zones), limits, allow_repartition=True)
    report = _reopened(folder, text, case, zones, setup, samples)
    if native_files(folder / "results", *FINAL) != g3["files"]:
        raise ValueError("Final results changed during reopen")
    ids = list(prefix.identities) if prefix else [_identity(folder / "setup")]
    ids += [_identity(folder / p.directory) for p in segments(case) if not prefix or p.stop > prefix.completed]
    ids.append(_identity(folder / "reopen"))
    if len(set(ids)) != len(ids):
        raise ValueError("Separate native sessions required for all stages")
    document(folder / "results/g4.json", report)
    if not report["passed"]:
        raise ValueError("G4 rejected: " + ", ".join(k for k, ok in report["checks"].items() if not ok))


def _proof(case, source, prefix=None):
    files = [source["file"], "resolved-case.json", "preflight.json", "mesh-binding.json",
             "mesh-audit.json", "zones.json", "setup/setup-readback.json", "results/g3.json", "results/g4.json",
             *("setup/" + f for f in _INITIAL), *("results/" + f for f in FINAL)]
    parts = segments(case)
    resumed = prefix.completed if prefix else 0
    if prefix:
        files = [f for f in files if not f.startswith("setup/")]
        files.extend([prefix.part.target + s for s in (".cas.h5", ".dat.h5")])
        files.append("lineage.json")
    stage_names = [] if prefix else ["setup"]
    stage_names.extend(p.directory for p in parts if p.stop > resumed)
    for name in [*stage_names, "reopen"]:
        files += [f"{name}/{f}" for f in (*_STAGE_FILES, name + ".jou")]
    for p in parts:
        if p.stop <= resumed:
            continue
        files += [f"{p.directory}/{f}" for f in ("residuals.csv", "monitors.csv", "readback.json")]
        if not p.terminal:
            files += [p.target + ext for ext in (".cas.h5", ".dat.h5", ".json")]
    if len(parts) > 1:
        files += ["results/residuals.csv", "results/monitors.csv"]
    return files


def simulate(mesh, root, *, case, exe=None, metadata=None, expected_sha256=None, version="V221",
             limits=None, force=False, resume_from=None, pause_after=None,
             expected_solver_sha256=None, expected_case_sha256=None, reserved_run_id=None, on_run=None):
    folder = new_directory(Path(root), run_id=reserved_run_id)
    if on_run is not None:
        on_run(folder)
    passed = []
    current = "G0"
    manifest = {"run_id": folder.name, "directory": str(folder), "passed_gates": passed,
                "command": "simulate", "license": "not_checked_offline"}
    try:
        config, raw, signature = load_source(case)
        source = {"file": "source" + Path(case).suffix.lower(), "sha256": signature}
        with (folder / source["file"]).open("xb") as stream:
            stream.write(raw)
        document(folder / "resolved-case.json", config.model_dump(mode="json"))
        manifest.update(case_sha256=config.sha256, name=config.name, purpose=config.purpose,
                        mode=config.control.mode, source=source)
        if pause_after is not None and (type(pause_after) is not int or
                                        pause_after not in [p.stop for p in segments(config) if not p.terminal]):
            raise ValueError("A controlled stop must be an intermediate configured checkpoint")
        info = _preflight(mesh, root, config, exe=exe, metadata=metadata,
                          expected_sha256=expected_sha256, version=version)
        if expected_case_sha256 is not None and config.sha256 != expected_case_sha256:
            raise ValueError("Resolved configuration differs from the authorized case")
        if expected_solver_sha256 is not None and info["solver_sha256"] != expected_solver_sha256:
            raise ValueError("Solver differs from the authorized executable")
        document(folder / "preflight.json", info)
        binding = info["mesh"]
        document(folder / "mesh-binding.json", binding)
        staged = _stage_input(folder, binding)
        launcher = Path(info["executable"])
        limits = dict(limits or {}, double_pipe=uses_pinned_grid(config.mesh.sha256))
        manifest.update(mesh_sha256=binding["sha256"], solver_sha256=info["solver_sha256"], version=info["version"])
        current = "G1"
        g1 = mesh_gate(folder, launcher, binding, limits, force=force)
        _inputs(folder, info, staged, config, source)
        evidence_dir = folder.parent / g1["evidence_run"] / "mesh"
        verify_mesh_read(evidence_dir, read(evidence_dir / "fluent.trn"), binding["format"])
        document(folder / "mesh-audit.json", g1)
        if not g1["reused"]:
            manifest["license"] = "solver_execution_observed"
        manifest.update(mesh_reused=g1["reused"], mesh_evidence=g1["evidence_run"])
        zones = bind_inventory(config, g1["mesh"])
        document(folder / "zones.json", zones)
        current = "G2"
        prefix = None
        if resume_from:
            from .monitoring.checkpoint import load_checkpoint
            prefix = load_checkpoint(resume_from, root=folder.parent, case=config, info=info, zones=zones)
            if pause_after is not None and pause_after <= prefix.completed:
                raise ValueError("Stop must be later than the imported checkpoint")
            setup = prefix.setup
            manifest["resumed_from"] = prefix.reference
            document(folder / "lineage.json", prefix.reference)
        else:
            setup = _setup(folder, launcher, config, zones, g1, limits)
        _inputs(folder, info, staged, config, source)
        manifest["license"] = "solver_execution_observed"
        passed.extend(["G0", "G1", "G2"])
        current = "G3"
        g3, samples = _solve(folder, launcher, limits, config, zones, setup, manifest,
                             prefix=prefix, pause_after=pause_after)
        if g3 is None:
            _inputs(folder, info, staged, config, source)
            document(folder / "run-manifest.json", manifest)
            return manifest
        _inputs(folder, info, staged, config, source)
        passed.append("G3")
        current = "G4"
        _reopen(folder, launcher, limits, config, zones, setup, g3, samples, prefix=prefix)
        _inputs(folder, info, staged, config, source)
        manifest.update(metrics=g3["metrics"], evidence=hashes(folder, *_proof(config, source, prefix)))
        passed.append("G4")
        manifest["status"] = "passed"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", failed_stage=current, error=str(exc) or type(exc).__name__,
                        exception=type(exc).__name__)
        document(folder / "failure.json", manifest)
    document(folder / "run-manifest.json", manifest)
    return manifest
