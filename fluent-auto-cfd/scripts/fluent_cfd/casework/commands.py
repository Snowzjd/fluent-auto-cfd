"""Offline and native existing-Case CLI. Imports optional readers on demand."""

from __future__ import annotations

from pathlib import Path


def _source(cmd):
    cmd.add_argument("--case", type=Path, required=True, help="trusted .cas or .cas.h5")
    cmd.add_argument("--data", type=Path, help="matched .dat or .dat.h5 restart")
    cmd.add_argument("--sha256", dest="sha256_case")
    cmd.add_argument("--data-sha256", dest="sha256_data")
    cmd.add_argument(
        "--allow-renamed-pair",
        action="store_true",
        help="confirm pairing when a Data file refers to a previous Case filename",
    )


def _numerics(cmd):
    from .support import cores

    cmd.add_argument("--mode", choices=("inherit", "steady", "transient"), default="inherit")
    cmd.add_argument("--iterations", type=int)
    cmd.add_argument("--steps", type=int)
    cmd.add_argument(
        "--auto-time",
        action="store_true",
        help="infer an active transient target or a labelled short trial; enable bounded adjustment",
    )
    cmd.add_argument("--dt", type=float, help="nominal physical time-step in seconds")
    cmd.add_argument(
        "--duration", type=float, dest="duration_s", help="target additional physical time in seconds"
    )
    cmd.add_argument(
        "--end-time",
        type=float,
        dest="end_time_s",
        help="absolute target flow time in seconds, excluding restart time already elapsed",
    )
    cmd.add_argument("--min-dt", type=float, help="minimum allowed step size in seconds")
    cmd.add_argument("--max-dt", type=float, help="maximum allowed step size in seconds")
    cmd.add_argument(
        "--max-steps", type=int, default=800_000, help="hard physical step cap including subdivisions"
    )
    cmd.add_argument(
        "--storage-limit", type=float, default=0.05, help="boiling checkpoint storage mismatch review limit"
    )
    cmd.add_argument(
        "--max-courant", type=float, help="optional global Courant trigger for adaptive stepping"
    )
    cmd.add_argument("--inner", type=int, help="maximum iterations per physical step")
    cmd.add_argument("--every", type=int, help="steady iterations per report; always one step in transient")
    cmd.add_argument("--checkpoint", type=int, help="nominal steps or iterations per saved session")
    cmd.add_argument(
        "--adaptive",
        action="store_true",
        help="adjust eligible SIMPLE relaxation, V221 automatic Coupled pseudo-time scale or transient controls",
    )
    cmd.add_argument(
        "--retries", type=int, help="0..3 retries per segment; default 1 with --auto-time, 0 otherwise"
    )
    cmd.add_argument("--pressure-relaxation", type=float)
    cmd.add_argument("--momentum-relaxation", type=float)
    cmd.add_argument("--residual-limit", type=float, default=1e-3)
    cmd.add_argument("--energy-limit", type=float, default=1e-6)
    cmd.add_argument("--mass-limit", type=float, default=1e-3)
    cmd.add_argument("--stop-on-target", action="store_true")
    cmd.add_argument("--initialize", choices=("hybrid", "standard"), help="Case only, no Data")
    cmd.add_argument(
        "--boiling", action="store_true", help="existing transient phase-change Case/Data pair"
    )
    cmd.add_argument("--max-alpha-jump", type=float, default=0.25)
    cmd.add_argument(
        "--trusted-udf-dir",
        dest="udf_dir",
        type=Path,
        help="audit and authorize the Case's exact C sources, including native hooks",
    )
    cmd.add_argument(
        "--cores", type=cores, default=1, help="positive count, or auto to reserve one physical core"
    )
    cmd.add_argument("--version", dest="release", default="auto", help="auto matches Case, or V221 etc.")
    cmd.add_argument("--experimental", action="store_true", help="allow unvalidated release/build")
    cmd.add_argument("--timeout", dest="timeout_s", type=float, default=3600)
    cmd.add_argument("--startup-timeout", dest="startup_s", type=float, default=180)
    cmd.add_argument("--stall-timeout", dest="stall_s", type=float, default=600)


def register(actions):
    app = actions.add_parser("case", help="inspect or solve a protected existing Fluent Case")
    subs = app.add_subparsers(dest="case_action", required=True)
    log = subs.add_parser("log", help="read a Fluent transcript without requiring an archive or a solver")
    log.add_argument("path", type=Path)
    scope = log.add_mutually_exclusive_group()
    scope.add_argument("--tail-mib", type=int, help="analyze the last N MiB (default 4)")
    scope.add_argument("--full", action="store_true", help="stream the complete snapshot")
    log.add_argument("--output", type=Path, help="new output folder for log.json and observed CSVs")
    log.add_argument(
        "--plots", action="store_true", help="include residual plots for the latest continuous window"
    )
    probe = subs.add_parser(
        "probe", help="look up metadata, named faces or selected surface statistics without starting Fluent"
    )
    _source(probe)
    probe.add_argument(
        "--strict", action="store_true", help="also verify complete input files and CFF geometry"
    )
    probe.add_argument(
        "--list-fields", action="store_true", help="available face fields by phase and location"
    )
    probe.add_argument(
        "--zone", action="append", default=[], help="exact zone name, repeat for more than one"
    )
    probe.add_argument(
        "--field",
        action="append",
        default=[],
        help="quantity from --list-fields, repeat to sample several together",
    )
    probe.add_argument("--phase", help="phase-N, liquid or vapor, as available")
    probe.add_argument(
        "--source", choices=("native", "c0", "c1"), help="native face or adjacent cell projection"
    )
    probe.add_argument("--output", type=Path, help="new folder for probe.json, implies --strict")
    shape = probe.add_mutually_exclusive_group()
    shape.add_argument(
        "--face-csv", action="store_true", help="face-values.csv with one row per face and field"
    )
    shape.add_argument(
        "--face-wide",
        action="store_true",
        help="face-values.csv with one row per face, one column per field",
    )
    history = subs.add_parser(
        "history", help="sample named faces over a replayed archive or ordered CFF pairs"
    )
    history.add_argument("archive", type=Path, nargs="?", help="verified existing-Case archive")
    history.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        metavar=("CASE", "DATA"),
        action="append",
        help="ordered CFF pair, repeat for every saved time instead of an archive",
    )
    history.add_argument("--manifest-sha256", help="trusted SHA-256 of the archive manifest")
    history.add_argument(
        "--allow-renamed-pair",
        action="store_true",
        help="confirm that renamed --pair inputs belong together",
    )
    history.add_argument(
        "--saved-only", action="store_true", help="omit initial field from a verified archive"
    )
    history.add_argument("--zone", action="append", required=True, help="face zone name, repeatable")
    history.add_argument("--field", action="append", required=True, help="field key from probe, repeatable")
    history.add_argument("--source", choices=("native", "c0", "c1"), default="native")
    history.add_argument("--phase", default="phase-1", help="phase-N or an available phase alias")
    history.add_argument(
        "--metric",
        default="auto",
        choices=("auto", "surface", "mass", "positive-mass", "negative-mass", "sum", "min", "max"),
        help="trend metric, auto sums integrated rates or averages by face area/length",
    )
    target = history.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="fresh directory for CSV, HTML and manifest")
    target.add_argument(
        "--verify", type=Path, help="rebuild an existing history with the same sources and selectors"
    )
    history.add_argument("--history-sha256", help="trusted SHA-256 of history.json for --verify")
    history.add_argument("--strict", action="store_true", help="exit 1 on review status or missing values")
    step = subs.add_parser(
        "step-compare", help="replay and compare two transient Case archives at a common physical time"
    )
    step.add_argument("first", type=Path)
    step.add_argument("second", type=Path)
    step.add_argument("--first-sha256", help="trusted first case-manifest.json SHA-256")
    step.add_argument("--second-sha256", help="trusted second case-manifest.json SHA-256")
    target = step.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, help="new directory for step-comparison.json")
    target.add_argument(
        "--verify", type=Path, help="recompute and verify a previously saved step-comparison.json"
    )
    verify = subs.add_parser(
        "verify-report", help="audit an offline report and optionally replay its source"
    )
    verify.add_argument("directory", type=Path)
    verify.add_argument("--report-sha256", help="trusted SHA-256 of report-manifest.json")
    verify.add_argument("--archive", type=Path, help="original Case archive to recompute all report tables")
    verify.add_argument("--manifest-sha256", help="trusted SHA-256 of case-manifest.json")
    phase = subs.add_parser("phase-audit", help="offline 3D VOF/Lee cell source and boundary face checks")
    _source(phase)
    phase.add_argument("--readback-case", type=Path, help="independently saved zero-step CFF Case")
    phase.add_argument("--readback-data", type=Path, help="matching zero-step CFF Data")
    phase.add_argument("--readback-sha256")
    phase.add_argument("--readback-data-sha256")
    phase.add_argument("--output", type=Path, help="fresh directory for face and source CSVs plus JSON")
    phase.add_argument("--cell-csv", action="store_true", help="write all fluid cells instead of outliers")
    phase.add_argument("--strict", action="store_true", help="return exit code 1 on review findings")
    for name, help_text in (
        ("inspect", "offline Case identity, settings and phase diagnostics"),
        ("preflight", "check installed solver, inputs, resources and plan offline"),
        ("plan", "copy inputs and preview the first journal offline"),
        ("solve", "run protected numerical continuation and independent reopen"),
    ):
        cmd = subs.add_parser(name, help=help_text)
        _source(cmd)
        if name == "inspect":
            cmd.add_argument(
                "--fields", action="store_true", help="reduce CFF data, including phase inventory"
            )
        else:
            _numerics(cmd)
            if name == "preflight":
                cmd.add_argument("--out-root", type=Path)
            elif name == "plan":
                target = cmd.add_mutually_exclusive_group(required=True)
                target.add_argument(
                    "--output", type=Path, help="new directory for inputs and first journal"
                )
                target.add_argument(
                    "--dry-run",
                    action="store_true",
                    help="check the same inputs without copying or writing them",
                )
                cmd.add_argument(
                    "--show-journal", action="store_true", help="include first journal text in the response"
                )
            else:
                cmd.add_argument("--output", type=Path, required=True)
                cmd.add_argument(
                    "--plan-sha256", help="require a previously reviewed plan digest before creating a run"
                )
            if name in ("solve", "preflight"):
                cmd.add_argument("--fluent-exe", dest="exe", type=Path)
    for name, help_text in (
        ("status", "read live state"),
        ("pause", "save at a report boundary and exit"),
        ("diagnose", "classify failures and warnings without launching Fluent"),
        ("stop", "terminate the owned Job without saving the current segment"),
        ("resume", "continue a verified pause into a fresh directory"),
        ("verify", "replay a complete or paused archive offline"),
        ("report", "replay and export offline engineering diagnostics"),
        ("workbook", "export sampled monitors from a replayed Case archive to Excel"),
    ):
        cmd = subs.add_parser(name, help=help_text)
        cmd.add_argument("directory", type=Path)
        if name in ("verify", "resume", "report", "workbook"):
            cmd.add_argument("--manifest-sha256")
        if name == "verify":
            cmd.add_argument(
                "--plan-sha256",
                help="check the archived request and first journal against the reviewed plan",
            )
        if name in ("resume", "report"):
            cmd.add_argument("--output", type=Path, required=True)
        if name == "resume":
            from .support import cores

            cmd.add_argument("--fluent-exe", dest="exe", type=Path)
            cmd.add_argument("--cores", type=cores, help="positive count, or auto for this host")
            cmd.add_argument("--trust-archived-udf", action="store_true")
        if name == "workbook":
            cmd.add_argument(
                "--every", type=int, default=1, help="physical steps or steady iterations per sample"
            )
            target = cmd.add_mutually_exclusive_group(required=True)
            target.add_argument(
                "--output", type=Path, help="new directory for monitors.xlsx and workbook.json"
            )
            target.add_argument("--verify", type=Path, help="rebuild with the same archive and --every")
            cmd.add_argument("--workbook-sha256", help="trusted SHA-256 of workbook.json for --verify")
            cmd.add_argument("--strict", action="store_true", help="exit 1 if the source needs review")
        if name == "report":
            cmd.add_argument("--plots", action="store_true", help="render residual, monitor and field PNGs")
            cmd.add_argument("--axis", choices=("auto", "x", "y", "z"), default="auto")
            cmd.add_argument("--fraction", type=float, default=0.503)
            cmd.add_argument("--cell-csv", action="store_true")


def invoke(args, *, on_run=None):
    action = args.case_action
    if action == "log":
        from .logscan import scan

        return scan(args.path, tail_mib=args.tail_mib, full=args.full, output=args.output, plots=args.plots)
    if action == "probe":
        from .probe import query

        return query(
            args.case,
            args.data,
            fields=args.field,
            zones=args.zone,
            list_fields=args.list_fields,
            source=args.source,
            phase=args.phase,
            output=args.output,
            face_csv=args.face_csv,
            face_wide=args.face_wide,
            strict=args.strict,
            sha256_case=args.sha256_case,
            sha256_data=args.sha256_data,
            allow_renamed=args.allow_renamed_pair,
        )
    if action == "history":
        from .history import run as sample_history

        return sample_history(args)
    if action == "step-compare":
        from ..results import document
        from . import stepcheck
        from .storage import fresh, read_json, signature

        checks = dict(expected_first=args.first_sha256, expected_second=args.second_sha256)
        if args.verify:
            return stepcheck.verify(args.first, args.second, read_json(args.verify), **checks)
        result = stepcheck.compare(args.first, args.second, **checks)
        if args.output:
            root = fresh(args.output)
            dest = root / "step-comparison.json"
            document(dest, result)
            result["saved"] = {"directory": str(root), "sha256": signature(dest)}
        return result
    if action == "phase-audit":
        from .phase_audit import run as audit_phases

        return audit_phases(args)
    if action == "verify-report":
        from .report import verify_report

        return verify_report(
            args.directory,
            expected=args.report_sha256,
            archive=args.archive,
            case_expected=args.manifest_sha256,
        )
    if action in ("status", "diagnose"):
        from . import support

        return support.status(args.directory) if action == "status" else support.diagnose(args.directory)
    if action in ("pause", "stop"):
        from .storage import SCHEMA, directory, read_json

        root = directory(args.directory.resolve())
        status = read_json(root / "case-status.json")
        if status.get("schema") != SCHEMA:
            raise ValueError("Unrecognized Case archive")
        if status["status"] not in ("running", "saving") or (
            action == "pause" and status["phase"] == "reopening"
        ):
            raise ValueError("The run is not at a controllable solve stage")
        signal = root / (action + ".req")
        with signal.open("x", encoding="ascii") as f:
            f.write(action + "\n")
        return {"status": "requested", "action": action, "current": status}
    if action == "inspect":
        from .caseio import inspect

        result = inspect(
            args.case,
            args.data,
            sha256_case=args.sha256_case,
            sha256_data=args.sha256_data,
            allow_renamed=args.allow_renamed_pair,
            clock_details=True,
        )
        if args.fields:
            if result["case"]["format"] != "cff" or not args.data:
                raise ValueError("--fields requires CFF Case and Data")
            phases = result["case"]["phases"]
            if phases and phases["mechanism"] not in ("vof-lee", "eulerian-boiling"):
                raise ValueError("Cannot infer liquid and vapor fields from an unsupported phase model")
            from . import lee_audit, phase_audit
            from .fields import audit

            if lee_audit.supported(result["case"]):
                result["fields"], result["phase_audit"] = phase_audit.inspect_fields(
                    args.case, args.data, result
                )
            else:
                result["fields"] = audit(args.case, args.data, result["case"])
        return {"status": "inspected", "launched": False, **result}
    if action in ("plan", "solve", "preflight"):
        from .model import Request
        from .runner import preview, run

        req = Request(
            **{
                k: getattr(args, k)
                for k in Request.model_fields
                if k not in ("initial_subdivisions", "pseudo_resume", "time_resume")
                and not (k == "retries" and args.retries is None)
            }
        )
        common = {
            "case": args.case,
            "data": args.data,
            "req": req,
            "udf_dir": args.udf_dir,
            "sha256_case": args.sha256_case,
            "sha256_data": args.sha256_data,
        }
        if action == "preflight":
            from .support import preflight

            return preflight(**common, exe=args.exe, out_root=args.out_root)
        common["output"] = args.output
        if action == "plan":
            return preview(**common, dry_run=args.dry_run, show_journal=args.show_journal)
        return run(**common, exe=args.exe, on_run=on_run, plan_sha256=args.plan_sha256)
    from .replay import replay, resume

    pins = (
        {"plan_expected": args.plan_sha256} if action == "verify" and args.plan_sha256 is not None else {}
    )
    checked = replay(args.directory, expected=args.manifest_sha256, **pins)
    if action == "resume":
        return resume(
            checked, args.output, exe=args.exe, cores=args.cores, trust_udf=args.trust_archived_udf
        )
    if action == "workbook":
        from .workbook import run as export_workbook

        return export_workbook(checked, args)
    if action == "report":
        from .report import export

        return export(
            checked,
            args.output,
            plots=args.plots,
            axis=args.axis,
            fraction=args.fraction,
            cell_csv=args.cell_csv,
        )
    return checked["receipt"]
