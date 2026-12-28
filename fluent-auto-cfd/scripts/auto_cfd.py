"""Fluent Auto CFD command line."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

# Isolated or safe-path Python omits the script directory. Add only the
# installed, absolute sibling directory, never a caller-controlled working directory.
if __name__ == "__main__" and getattr(sys.flags, "safe_path", False) and not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def parser(*, case_only=False):
    from fluent_cfd import __version__
    app = argparse.ArgumentParser(description="Fluent Solver automation and offline evidence checks")
    app.add_argument("--version", action="version", version=f"fluent-auto-cfd {__version__}")
    actions = app.add_subparsers(dest="command", required=True)
    actions.add_parser("discover", help="list verified launchers without starting Fluent")
    from fluent_cfd.casework import commands as case_commands
    case_commands.register(actions)
    if case_only:
        return app
    from fluent_cfd.config import commands
    commands.register(actions)
    from fluent_cfd.batch import commands as batch_commands
    batch_commands.register(actions)
    from fluent_cfd.diagnostics import commands as diagnostic_commands
    diagnostic_commands.register(actions)
    study = actions.add_parser("study",help="verified dataset, grouped holdout, optional finite candidate ranking")
    study.add_argument("batch",type=Path)
    study.add_argument("--output",type=Path,required=True)
    study.add_argument("--objectives",nargs="+",required=True)
    study.add_argument("--holdout-fraction",type=float,default=.2)
    study.add_argument("--separation",type=float,default=.05)
    study.add_argument("--seed",type=int,default=0)
    study.add_argument("--candidates",type=Path)
    study.add_argument("--budget",type=int)
    study.add_argument("--directions",nargs="+",choices=("min","max"))
    study.add_argument("--reference",nargs=2,type=float)
    replay = actions.add_parser("verify-study", help="replay frozen targets, grouped holdout, predictions and HTML offline")
    replay.add_argument("batch", type=Path)
    replay.add_argument("--study", type=Path, required=True)
    replay.add_argument("--study-sha256", required=True)
    replay.add_argument("--candidates", type=Path)
    replay.add_argument("--output", type=Path, help="optional fresh JSON file outside the sources")
    candidate = actions.add_parser("candidate-check",help="compare a sealed forecast with a later independent CFD archive")
    for source in ("batch","study","candidates","case","actual"):
        candidate.add_argument("--"+source,type=Path,required=True)
    candidate.add_argument("--study-sha256",required=True)
    candidate.add_argument("--output",type=Path,required=True)
    for name, desc in (("preflight", "offline environment and input checks"),
                       ("validate-mesh", "native Solver inspection or evidence reuse"),
                       ("simulate", "V221 CHT from a validated v2 YAML or JSON configuration"),
                       ("run", "cold-start double-pipe CHT through independent reopen")):
        cmd = actions.add_parser(name, help=desc)
        cmd.add_argument("--mesh", required=True, type=Path, help="Fluent mesh or portable AM13 directory")
        cmd.add_argument("--metadata", type=Path)
        cmd.add_argument("--sha256", dest="expected_sha256")
        cmd.add_argument("--case", type=Path, required=name == "simulate",
                         help="v2 YAML/JSON for simulate or preflight. Legacy run takes only the fixed double-pipe JSON")
        cmd.add_argument("--fluent-exe", dest="exe", type=Path)
        cmd.add_argument("--version", default="V221")
        cmd.add_argument("--out-root", type=Path, default=Path("runs"))
        if name == "simulate":
            cmd.add_argument("--resume-from", type=Path, help="verified checkpoint receipt under the same output root")
            cmd.add_argument("--pause-after", type=int, help="stop cleanly at a configured intermediate checkpoint")
            cmd.add_argument("--recovery-attempts", choices=(0,1,2), type=int, default=0,
                             help="optional bounded SIMPLE relaxation retries after numerical rejection")
        if name != "preflight":
            cmd.add_argument("--fresh-mesh-check", action="store_true")
            cmd.add_argument("--timeout", type=float, default=3600, help="seconds per native session")
            cmd.add_argument("--startup-timeout", type=float, default=180)
            cmd.add_argument("--stall-timeout", type=float, default=600)
    saved_settings = actions.add_parser("case-settings", help="verify stored V221 inlet pressure extrapolation offline")
    saved_settings.add_argument("directory", type=Path)
    maps = actions.add_parser("cell-map", help="cut verified CFF cells, optionally check area and fields in V221")
    maps.add_argument("directory", type=Path)
    maps.add_argument("--axis", required=True, choices=("x","y","z"))
    maps.add_argument("--fractions", required=True, type=float, nargs="+")
    maps.add_argument("--output", type=Path, required=True)
    maps.add_argument("--native", action="store_true", help="start a read-only Solver for native slice reductions")
    maps.add_argument("--fluent-exe", type=Path, dest="exe")
    verify_map = actions.add_parser("verify-cell-map", help="replay all map artifacts and optional native checks offline")
    verify_map.add_argument("directory", type=Path)
    verify_map.add_argument("--report", type=Path, required=True)
    verify_map.add_argument("--map-sha256")
    temperature = actions.add_parser("port-temperature-reference", help="read four ports in a separate V221 Solver")
    temperature.add_argument("directory", type=Path)
    temperature.add_argument("--output", type=Path, required=True)
    temperature.add_argument("--fluent-exe", dest="exe", type=Path)
    native_cells = actions.add_parser("cell-reference", help="start a read-only V221 session for independent cell checks")
    native_cells.add_argument("directory", type=Path)
    native_cells.add_argument("--output", type=Path, required=True)
    native_cells.add_argument("--fluent-exe", dest="exe", type=Path)
    check_cells = actions.add_parser("verify-cell-reference", help="offline replay of native cell checks")
    check_cells.add_argument("directory", type=Path)
    check_cells.add_argument("--comparison", type=Path, required=True)
    section = actions.add_parser("sections", help="open a separate read-only V221 session for CFF section checks")
    section.add_argument("directory", type=Path)
    section.add_argument("--output", type=Path, required=True)
    section.add_argument("--fractions", nargs="+", type=float, required=True)
    section.add_argument("--fluent-exe", dest="exe", type=Path)
    for name in ("verify-rejection", "verify-recovery"):
        actions.add_parser(name, help="recompute diagnostic evidence without certifying a solution").add_argument(
            "directory", type=Path)
    audit_report = actions.add_parser("verify-report", help="recreate a report offline and verify its artifacts")
    audit_report.add_argument("directory", type=Path)
    audit_report.add_argument("--report",type=Path,required=True)
    audit_report.add_argument("--report-sha256",help="optional trusted SHA-256 of report-manifest.json")
    ref = actions.add_parser("reference-check", help="verify a native G4 against a hash-bound manual worksheet or independent G4 transcript")
    ref.add_argument("directory", type=Path)
    ref.add_argument("--source", type=Path, required=True, help="manual JSON worksheet or independent run's solve/reopen fluent.trn")
    ref.add_argument("--method", choices=("manual-extraction", "native-report"), required=True)
    ref.add_argument("--sha256", required=True, help="trusted SHA-256 of the exact reference file")
    ref.add_argument("--description", required=True, help="extraction method and provenance, without personal or host details")
    ref.add_argument("--output", type=Path, help="new comparison JSON outside both archives")
    report = actions.add_parser("report", help="replay an archive and write a portable engineering or failure report")
    report.add_argument("directory",type=Path)
    report.add_argument("--output",type=Path,required=True,help="new report directory outside the run")
    report.add_argument("--cells", action="store_true",help="include CFF cell integrity and directional diagnostics, also for replayable G3 rejections")
    report.add_argument("--ports", action="store_true",help="optional verified V221 face-level enthalpy audit")
    report.add_argument("--fields", action="store_true",help="verify and sample supported CFF volume fields")
    report.add_argument("--plots", action="store_true",help="also generate engineering figures")
    diagnostic = actions.add_parser("diagnose", help="read an accepted or failed v2 run without launching Fluent")
    diagnostic.add_argument("directory", type=Path)
    verify = actions.add_parser("verify", help="offline replay of a completed v2 run from raw native reports")
    verify.add_argument("directory", type=Path)
    compare = actions.add_parser("compare", help="verify two accepted independent runs (G5)")
    compare.add_argument("--v2", action="store_true", help="compare two v2 cold runs")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    return app


def invoke(args, *, on_run=None):
    if args.command == "case":
        from fluent_cfd.casework import commands as case_commands
        return case_commands.invoke(args, on_run=on_run)
    if args.command == "discover":
        from fluent_cfd import environment
        return {"installations": environment.discover()}
    from fluent_cfd import pipeline
    from fluent_cfd.diagnostics import commands as diagnostic_commands
    if args.command in diagnostic_commands.COMMANDS:
        return diagnostic_commands.invoke(args)
    if args.command == "reference-check":
        from fluent_cfd.post.reference_check import check
        from fluent_cfd.results import document
        if args.output is not None:
            target = args.output.resolve()
            if (args.output.exists() or args.output.is_symlink() or target.is_relative_to(args.directory.resolve())
                    or (args.method == "native-report" and target.is_relative_to(args.source.resolve().parent.parent))
                    or any((p / "run-manifest.json").exists() for p in target.parents)):
                raise ValueError("Choose a fresh comparison file outside the native archives")
        result = check(args.directory, args.source, method=args.method, sha256=args.sha256,
                       description=args.description)
        if args.output is not None:
            document(args.output, result)
        return result
    if args.command == "verify-study":
        from fluent_cfd.optimization.verification import verify_study
        from fluent_cfd.results import document
        if args.output and any(args.output.resolve().is_relative_to(p.resolve()) for p in (args.batch,args.study)):
            raise ValueError("Choose an output outside the batch and original study")
        result = verify_study(args.batch, args.study, candidates=args.candidates, study_sha256=args.study_sha256)
        if args.output:
            document(args.output, result)
        return result
    if args.command == "candidate-check":
        from fluent_cfd.optimization.verification import reconcile
        from fluent_cfd.results import document
        if any(args.output.resolve().is_relative_to(p.resolve()) for p in (args.batch,args.study,args.actual)):
            raise ValueError("Store the comparison outside the study, training batch and original run")
        result = reconcile(args.batch,args.study,args.candidates,args.case,args.actual,study_sha256=args.study_sha256)
        document(args.output,result)
        return {"output":str(args.output), **result}
    if args.command == "study":
        from fluent_cfd.optimization.study import study
        return study(args.batch,args.output,objectives=args.objectives,holdout_fraction=args.holdout_fraction,
                     separation=args.separation,seed=args.seed,candidates=args.candidates,budget=args.budget,
                     directions=args.directions,reference=args.reference)
    if args.command == "batch":
        from fluent_cfd.batch import commands
        return commands.invoke(args)
    if args.command == "config":
        from fluent_cfd.config import commands
        return commands.invoke(args)
    if args.command == "case-settings":
        from fluent_cfd.post.case_settings import audit_settings
        return audit_settings(args.directory)
    if args.command == "cell-map":
        from fluent_cfd.post.cell_map import create
        result = create(args.directory,args.output,axis=args.axis,fractions=args.fractions,
                        native=args.native,exe=args.exe)
        return {**result, "passed":result["agreement"] is not False}
    if args.command == "verify-cell-map":
        from fluent_cfd.post.cell_map import verify
        return verify(args.directory,args.report,expected_sha256=args.map_sha256)
    if args.command == "port-temperature-reference":
        from fluent_cfd.post.port_temperature import compare_temperature
        return compare_temperature(args.directory, args.output, exe=args.exe)
    if args.command == "cell-reference":
        from fluent_cfd.post.cell_reference import compare_cells
        return compare_cells(args.directory, args.output, exe=args.exe)
    if args.command == "verify-cell-reference":
        from fluent_cfd.post.cell_reference import replay_cells
        return replay_cells(args.directory, args.comparison)
    if args.command == "sections":
        from fluent_cfd.post.sections import compare_sections
        return compare_sections(args.directory, args.output, fractions=args.fractions, exe=args.exe)
    if args.command == "verify-rejection":
        from fluent_cfd.verification import replay_rejection
        return replay_rejection(args.directory)
    if args.command == "verify-recovery":
        from fluent_cfd.monitoring.retry import verify_recovery
        return verify_recovery(args.directory)
    if args.command == "verify-report":
        from fluent_cfd.post.report_verification import verify_report
        return verify_report(args.directory, args.report, expected_sha256=args.report_sha256)
    if args.command == "report":
        from fluent_cfd.post.report import generate
        return generate(args.directory,args.output,fields=args.fields,plots=args.plots,ports=args.ports,cells=args.cells)
    if args.command == "diagnose":
        from fluent_cfd.monitoring.assessment import inspect_run
        return inspect_run(args.directory)
    if args.command == "verify":
        from fluent_cfd.verification import summary, verified_run
        run = verified_run(args.directory)
        result = summary(run)
        if run.case.control.mode == "transient":
            result.update(step=run.g3["step"], time_s=run.g3["time_s"],
                          physical_time_completed=run.g3["physical_time_completed"],
                          statistical_stability=run.g3["statistical_stability"]["status"],
                          statistical_convergence_claimed=run.g3["statistical_convergence_claimed"])
        return result
    if args.command == "compare":
        if args.v2:
            from fluent_cfd.verification import compare
            return compare(args.first, args.second)
        return pipeline.compare(args.first, args.second)
    options = dict(exe=args.exe, case=args.case, version=args.version,
                   metadata=args.metadata, expected_sha256=args.expected_sha256)
    if args.command == "preflight":
        if args.case is not None:
            suffix = args.case.suffix.lower()
            if suffix not in (".yaml",".yml",".json"):
                raise ValueError("Use a YAML or JSON configuration")
            from fluent_cfd.config.loader import parse_document
            with args.case.open("rb") as stream:
                source = parse_document(stream.read(1024*1024+1), suffix)
            if suffix != ".json" or "schema_version" in source:
                from fluent_cfd.simulation import configured_preflight
                return configured_preflight(args.mesh,args.out_root,**options)
        return pipeline.preflight(args.mesh, args.out_root, regression=False, **options)
    limits = dict(timeout_s=args.timeout, startup_s=args.startup_timeout, stall_s=args.stall_timeout)
    if not all(math.isfinite(value) and value > 0 for value in limits.values()):
        raise ValueError("Timeouts must be positive finite seconds")
    if on_run is not None:
        options["on_run"] = on_run
    if args.command == "simulate":
        from fluent_cfd.simulation import simulate
        if args.recovery_attempts:
            from functools import partial
            from fluent_cfd.monitoring.retry import run_with_retries
            simulate = partial(run_with_retries, attempts=args.recovery_attempts)
        return simulate(args.mesh, args.out_root, force=args.fresh_mesh_check, limits=limits,
                        resume_from=args.resume_from, pause_after=args.pause_after, **options)
    return pipeline.run(args.mesh, args.out_root, validate_only=args.command == "validate-mesh",
                        force=args.fresh_mesh_check, limits=limits, **options)


def main(argv=None):
    # Avoid loading unrelated mesh, optimization and diagnostics models for read-only lookups.
    argv = sys.argv[1:] if argv is None else list(argv)
    case_only = bool(argv) and argv[0] in ("case", "discover", "--version")
    return dispatch(parser(case_only=case_only).parse_args(argv))


def dispatch(args, *, on_run=None):
    try:
        out = invoke(args) if on_run is None else invoke(args, on_run=on_run)
        if getattr(args, "case_action", None) == "status" and getattr(args,"watch", False):
            last = {}
            try:
                for last in out:
                    print(json.dumps(last,ensure_ascii=True,allow_nan=False,separators=(",",":")),flush=True)
            except KeyboardInterrupt:
                return 130
            return int(last.get("heartbeat_stale") is True or last.get("status") in ("failed", "stopped", "review_required"))
        if "evidence" in out and args.command in ("simulate", "run", "validate-mesh"):
            out = {key: val for key, val in out.items() if key != "evidence"}
        print(json.dumps(out, ensure_ascii=True, allow_nan=False, indent=2))
        if args.command in ("verify-recovery", "case-settings"):
            return int(out.get("verified") is not True)
        return int(out.get("status") in ("failed", "blocked", "recovery_required") or out.get("passed") is False)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
