"""Independent replay of successful v2 runs before analysis, reuse or comparison."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from pathlib import Path

from .adapters import v221, v221_cht as adapter
from .checks import _inspect, verify_mesh_read
from .config.loader import load_config
from .config.models import CaseConfig
from .config.physics_rules import validate_v221
from .monitoring import reopen
from .physics.solution_plan import bind_inventory, segments
from .results import digest, hashes, native_files, read, transcript
from .simulation import (_INITIAL, _audit_setup, _checked_segment, _identity, _judge, _pair,
                         _proof, _reopened)

_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")


@dataclass(frozen=True)
class Verified:
    folder: Path
    manifest: dict
    case: CaseConfig
    mesh: dict
    zones: dict
    setup: dict
    residuals: list[dict]
    samples: list[dict]
    g3: dict
    g4: dict
    identities: list[tuple]


def _load(path):
    return json.loads(read(path))


def _require(ok, label):
    if not ok:
        raise ValueError(f"Evidence replay failed: {label}")


def _within(folder, name):
    path = folder / name
    if path.is_symlink() or path.resolve().parent != folder:
        raise ValueError(f"Unsafe evidence path {name!r}")
    return path


def _g1(folder, info, case):
    receipt = _load(folder / "mesh-audit.json")
    key = receipt["key"]
    binding = _load(folder / "mesh-binding.json")
    _require(info["mesh"] == binding and info["case_sha256"] == case.sha256, "preflight inputs")
    _require(case.mesh.sha256 == key["mesh_sha256"] == binding["sha256"]
             and key["solver_sha256"] == info["solver_sha256"]
             and key["version"] == info["version"] == "V221"
             and key["format"] == binding["format"], "G1 identities")
    suffix = {"fluent_msh": ".msh", "fluent_msh_h5": ".msh.h5"}[key["format"]]
    _require(digest(folder / ("input" + suffix)) == case.mesh.sha256, "staged mesh")
    source = receipt["evidence_run"]
    _require(_RUN.fullmatch(source), "mesh evidence run id")
    directory = _within(_within(folder.parent, source), "mesh")
    from .physics.case import load_case
    baseline = key["mesh_sha256"] == load_case()["mesh_sha256"]
    expected = "DOUBLE-PIPE-CHT" if baseline else "native-read-only"
    _require(key["profile"] == expected, "mesh profile")
    evidence = hashes(directory, "mesh.jou", "execution.json", "fluent.trn", "console.log", "resources.jsonl")
    _require(evidence == receipt["evidence"], "mesh report hashes")
    _require(read(directory / "mesh.jou") == v221.mesh_journal(key["format"], double_pipe=baseline), "mesh Journal")
    native = transcript(directory)
    verify_mesh_read(directory, native, key["format"])
    _require(_inspect(native, baseline) == receipt["mesh"], "mesh readback")
    zones = bind_inventory(case, receipt["mesh"])
    _require(zones == _load(folder / "zones.json"), "resolved zone assignment")
    return receipt, zones


def _stage(folder, name, journal):
    directory = _within(folder, name)
    _require(read(directory / (name + ".jou")) == journal, name + " Journal")
    return transcript(directory, allow_repartition=True)


def _prefix(folder, case, info):
    g1, zones = _g1(folder, info, case)
    text = _stage(folder, "setup", adapter.setup(case, zones, g1["key"]["format"]))
    verify_mesh_read(folder / "setup", text, g1["key"]["format"])
    setup = _audit_setup(text, read(folder / "setup/state.set"), case, g1, zones)
    setup["files"] = native_files(folder / "setup", *_INITIAL)
    _require(setup == _load(folder / "setup/setup-readback.json"), "G2 settings and initial fields")
    return g1, zones, setup


def verified_run(directory: Path) -> Verified:
    folder = Path(directory).resolve(strict=True)
    record = _load(folder / "run-manifest.json")
    _require(record["status"] == "passed" and record["command"] == "simulate"
             and _RUN.fullmatch(folder.name) and record["run_id"] == folder.name
             and record["passed_gates"] == ["G0", "G1", "G2", "G3", "G4"], "complete v2 G4 run required")
    source = record["source"]
    _require(source["file"] in ("source.json", "source.yaml", "source.yml"), "source extension")
    case = load_config(folder / "resolved-case.json")
    validate_v221(case)
    _require(digest(folder / source["file"]) == source["sha256"]
             and case.sha256 == record["case_sha256"] and case.mesh.sha256 == record["mesh_sha256"]
             and case.purpose == record["purpose"] and case.name == record["name"]
             and case.control.mode == record["mode"], "configuration identity")
    _require(load_config(folder / source["file"]).canonical() == case.canonical(), "source/resolved configuration")
    info = _load(folder / "preflight.json")
    _require(record["solver_sha256"] == info["solver_sha256"], "solver identity")
    prefix = None
    if "resumed_from" in record:
        from .monitoring.checkpoint import from_reference
        g1, zones = _g1(folder, info, case)
        lineage = _load(folder / "lineage.json")
        _require(lineage == record["resumed_from"], "resume provenance")
        prefix = from_reference(lineage, root=folder.parent, case=case, info=info, zones=zones)
        _require(_pair(folder, prefix.part.target) == prefix.files, "staged checkpoint changed")
    proof = _proof(case, source, prefix)
    _require(all((folder / name).resolve().is_relative_to(folder) for name in proof),
             "path outside run directory")
    _require(hashes(folder, *proof) == record["evidence"], "changed run artifacts")
    if prefix:
        setup = prefix.setup
        identities = list(prefix.identities)
        residuals, samples = list(prefix.residuals), list(prefix.samples)
    else:
        g1, zones, setup = _prefix(folder, case, info)
        identities = [_identity(folder / "setup")]
        residuals, samples = [], []
    for part in segments(case):
        if prefix and part.stop <= prefix.completed:
            continue
        text = _stage(folder, part.directory, adapter.solve(case, zones, part))
        audit, rows, reports = _checked_segment(
            folder, text, case, zones, part, residuals[-1]["iteration"] if residuals else None, setup)
        _require(audit == _load(folder / part.directory / "readback.json")
                 and audit["owners"] == setup["owners"], "solver readback")
        identities.append(_identity(folder / part.directory))
        residuals.extend(rows)
        samples.extend(reports)
        if not part.terminal:
            receipt = _load(folder / (part.target + ".json"))
            _require(receipt["files"] == _pair(folder, part.target) and receipt["case_sha256"] == case.sha256
                     and receipt["completed"] == part.stop and receipt["iteration"] == rows[-1]["iteration"],
                     "checkpoint")
    g3 = _judge(residuals, samples, case, zones, setup)
    g3["files"] = _pair(folder, "results/final")
    _require(g3["passed"] and g3 == _load(folder / "results/g3.json")
             and g3["iteration"] == record["iteration"] and g3["metrics"] == record["metrics"]
             and g3["status"] == record["outcome"], "G3 verdict")
    text = _stage(folder, "reopen", adapter.reopen(case, zones))
    g4 = _reopened(folder, text, case, zones, setup, samples)
    identities.append(_identity(folder / "reopen"))
    _require(g4["passed"] and g4 == _load(folder / "results/g4.json"), "G4 readback")
    _require(len(set(identities)) == len(identities), "repeated process identity")
    return Verified(folder, record, case, g1["mesh"], zones, setup, residuals, samples, g3, g4, identities)


def summary(run: Verified) -> dict:
    return {"passed": True, "run_id": run.folder.name, "name": run.case.name,
            "case_sha256": run.case.sha256, "mesh_sha256": run.case.mesh.sha256,
            "verified_gates": run.manifest["passed_gates"], "mode": run.case.control.mode,
            "purpose": run.case.purpose, "sample_count": len(run.samples), "iteration": run.g3["iteration"],
            "outcome": run.g3["status"], "metrics": run.g3["metrics"],
            "conservation": {k: run.g3["balance"][k] for k in
                             ("mass_error", "energy_error", "wall_mismatch", "advective_required")},
            "native_files": run.g3["files"]}


def compare(first, second):
    a, b = verified_run(first), verified_run(second)
    _require(a.folder != b.folder and not set(a.identities).intersection(b.identities)
             and not any(r.manifest.get("resumed_from") for r in (a, b)), "independent cold runs")
    _require(a.case.sha256 == b.case.sha256
             and a.manifest["solver_sha256"] == b.manifest["solver_sha256"], "same configuration and solver")
    if b.case.control.mode == "transient":
        from .monitoring.transient_repeat import compare_histories
        result = compare_histories(a, b)
    else:
        result = reopen.compare(a.samples[-1], b.samples[-1], b.case, zones=b.zones, owners=b.setup["owners"],
                                geometry=b.setup["geometry"], previous=None, relative=.005)
        result.pop("sample")
        result.pop("balance")
    return {**result, "gate": "G5", "runs": [a.folder.name, b.folder.name], "case_sha256": a.case.sha256}


def _rejection_windows(g3, case):
    """Use the exact equation peaks in every G3 acceptance window, not step-end trends."""
    if case.control.mode == "steady":
        return {"residual_peaks": g3["residual_peaks"],
                "residual_window": case.criteria.residual_window}
    steps = g3["step_details"]
    if not steps or len(steps) != case.control.steps:
        raise ValueError("Missing transient acceptance windows")
    from .monitoring.energy_diagnosis import energy_issues
    issues = energy_issues(g3, case.criteria.energy_imbalance) if "checks" in g3 else None
    return {**({"energy_rejection": issues} if issues else {}),
            "residual_peaks": {key: max(row["residual_max"][key] for row in steps)
                               for key in g3["residual_limits"]},
            "residual_window": g3["residual_window"],
            "inner_windows": [{key: row[key] for key in ("step", "tail_size", "residuals_passed")}
                              for row in steps],
            **{key: g3[key] for key in ("step", "time_s", "physical_time_completed",
                                        "statistical_convergence_claimed")}}


def replay_rejection(directory: Path) -> dict:
    """Independently recompute one complete, rejected G3 from native logs.

    Return only diagnostic evidence, never a Verified object or engineering metrics.
    Partial transcripts, setup errors and multi-segment runs remain diagnostics only.
    """
    from .monitoring.diagnosis import diagnose
    folder = Path(directory).resolve(strict=True)
    record = _load(folder / "run-manifest.json")
    _require(_RUN.fullmatch(folder.name) and record["run_id"] == folder.name
             and record["command"] == "simulate" and record["status"] == "failed"
             and record["failed_stage"] == "G3" and record.get("outcome") == "acceptance_failed"
             and record["passed_gates"] == ["G0", "G1", "G2"] and "resumed_from" not in record
             and record == _load(folder / "failure.json"), "complete cold G3 rejection required")
    case = load_config(folder / "resolved-case.json")
    validate_v221(case)
    source = record["source"]
    _require(source["file"] in ("source.json", "source.yaml", "source.yml"), "source extension")
    path = _within(folder, source["file"])
    _require(digest(path) == source["sha256"] and load_config(path).canonical() == case.canonical()
             and case.sha256 == record["case_sha256"] and case.mesh.sha256 == record["mesh_sha256"],
             "rejected configuration")
    info = _load(folder / "preflight.json")
    _require(info["solver_sha256"] == record["solver_sha256"], "solver identity")
    parts = segments(case)
    _require(len(parts) == 1, "single solve segment required")
    _, zones, setup = _prefix(folder, case, info)
    text = _stage(folder, "solve", adapter.solve(case, zones, parts[0]))
    audit, rows, reports = _checked_segment(folder, text, case, zones, parts[0], None, setup)
    _require(audit == _load(folder / "solve/readback.json") and audit["owners"] == setup["owners"],
             "rejected solve settings")
    _require(_identity(folder / "setup") != _identity(folder / "solve"), "repeated process identity")
    g3 = _judge(rows, reports, case, zones, setup)
    g3["files"] = _pair(folder, "results/final")
    _require(not g3["passed"] and g3 == _load(folder / "results/g3.json")
             and g3["iteration"] == record["iteration"], "rejected verdict")
    report = diagnose(rows, reports, case, transcript=text, verdict=g3)
    # Early v2 archives predate the persisted diagnosis. Always re-derive it.
    raw_paths = ["run-manifest.json", "setup/fluent.trn", "solve/fluent.trn", "results/g3.json"]
    if "diagnostic_codes" in record or (folder / "results/diagnosis.json").exists():
        _require(report == _load(folder / "results/diagnosis.json")
                 and [f["code"] for f in report["findings"]] == record.get("diagnostic_codes"),
                 "rejected findings")
        raw_paths.append("results/diagnosis.json")
    return {"run_id": folder.name, "accepted": False, "failed_stage": "G3",
            "verified_rejection": True, "name": case.name, "mode": case.control.mode,
            "mesh_sha256": case.mesh.sha256, "case_sha256": case.sha256,
            "solver_sha256": info["solver_sha256"], "iteration": g3["iteration"],
            "sample_count": len(reports), "failed_checks": report["summary"]["g3_failed_checks"],
            "diagnostic_codes": [f["code"] for f in report["findings"]],
            **_rejection_windows(g3, case),
            "residual_limits": case.criteria.residuals.model_dump(),
            "wall_mismatch": g3["balance"].get("wall_mismatch"),
            "sensible_heat": {k: g3["balance"][k] for k in
                             ("advective_required", "advective_error", "advective_status",
                              "wall_mismatch", "wall_mismatch_status")},
            "sensible_limits": {"advective_error": case.criteria.energy_imbalance,
                                "wall_mismatch": case.criteria.wall_duty_mismatch},
            "outlets": report["summary"]["backflow"]["outlets"],
            "raw_evidence_sha256": hashes(folder, *raw_paths)}
