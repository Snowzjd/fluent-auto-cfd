"""Bounded batch CLI. Planning, execution and analysis are separate operations."""
from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path

from ..config.loader import load_config, parse_document
from ..config.physics_rules import validate_v221
from ..results import digest, document
from .parameters import _parameters, expand_cases, parse_parameter_table


def register(actions):
    app = actions.add_parser("batch", help="design, freeze, run, resume or inspect a serial V221 queue")
    commands = app.add_subparsers(dest="batch_action", required=True)
    design = commands.add_parser("design", help="offline SI design of experiments, including native configuration validation")
    design.add_argument("--case", type=Path, required=True)
    design.add_argument("--space", type=Path, required=True, help="JSON object with the parameters array")
    design.add_argument("--method", choices=("grid", "lhs", "sobol", "morris"), required=True)
    design.add_argument("--levels", nargs="+", type=int, help="grid levels per variable, or one even Morris level count")
    design.add_argument("--count", type=int, help="LHS/Sobol rows or Morris trajectory count")
    design.add_argument("--seed", type=int)
    design.add_argument("--output", type=Path, required=True)
    create = commands.add_parser("create", help="freeze one new batch without starting Fluent")
    create.add_argument("--case", type=Path, required=True)
    create.add_argument("--table", type=Path, required=True)
    create.add_argument("--mesh", type=Path, required=True)
    create.add_argument("--metadata", type=Path)
    create.add_argument("--fluent-exe", type=Path, dest="exe")
    create.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("verify-analysis", help="replay comparison or sensitivity outputs without Solver")
    replay.add_argument("directory",type=Path)
    replay.add_argument("--report",type=Path,required=True)
    replay.add_argument("--design",type=Path,help="original design.json for Morris response reports")
    replay.add_argument("--expected-sha256",help="trusted SHA-256 of comparison.json or sensitivity.json")
    pause = commands.add_parser("pause",help="request a pause after the active attempt; never kill Solver")
    pause.add_argument("directory",type=Path)
    for name in ("run", "status", "compare", "sensitivity"):
        cmd = commands.add_parser(name, help={"run":"run or continue a frozen batch, sequentially",
            "status":"verify recorded attempts offline", "compare":"replay comparable accepted steady runs",
            "sensitivity":"replay a complete Morris design and compute elementary effects"}[name])
        cmd.add_argument("directory", type=Path)
        if name == "run":
            cmd.add_argument("--max-cases", type=int, help="stop after this many new attempts")
            cmd.add_argument("--retry-failed", type=int, default=0, help="per-case lifetime retry limit after failure (0–5)")
            cmd.add_argument("--timeout", type=float, default=3600)
            cmd.add_argument("--startup-timeout", type=float, default=180)
            cmd.add_argument("--stall-timeout", type=float, default=600)
        if name in ("compare", "sensitivity"):
            cmd.add_argument("--output", type=Path, required=True, help="new folder outside the batch")
        if name == "compare":
            cmd.add_argument("--reference-row", type=int, default=1, help="original 1-based batch row")
        if name == "sensitivity":
            cmd.add_argument("--design", type=Path, required=True, help="Morris design.json")
            cmd.add_argument("--metric", required=True, help="SI quantity, for example hot.dp_pa")


def _bytes(path):
    with path.open("rb") as stream:
        return stream.read(1024 * 1024 + 1)


def _design(args):
    from .doe import design, regular_grid
    from .sensitivity import morris_design
    base = load_config(args.case)
    validate_v221(base)
    obj = parse_document(_bytes(args.space), ".json")
    if obj.keys() != {"parameters"}:
        raise ValueError("The design space must contain exactly one parameters array")
    pars = _parameters(obj["parameters"])
    columns = [p.model_dump(mode="json") for p in pars]
    metadata = {"method":args.method, "parameters":columns}
    if args.method == "grid":
        if (not args.levels or len(args.levels) not in (1, len(pars))
                or args.count is not None or args.seed is not None):
            raise ValueError("Grid requires --levels once or per variable, with no count or seed")
        levels = args.levels[0] if len(args.levels) == 1 else dict(zip((p.field for p in pars), args.levels))
        rows = regular_grid(pars, levels)
        metadata["levels"] = levels
    elif args.method == "morris":
        if not args.levels or len(args.levels) != 1:
            raise ValueError("Morris requires one even level count")
        metadata = morris_design(pars, trajectories=args.count, levels=args.levels[0], seed=args.seed)
        rows = [point["parameters"] for point in metadata["points"]]
    else:
        if args.levels is not None:
            raise ValueError("LHS and Sobol require only --count and --seed")
        rows = design(pars, args.method, args.count, args.seed)
        from scipy import __version__
        metadata.update(seed=args.seed, count=args.count, scipy=__version__)
    cases = expand_cases(base, pars, rows)
    table = {"parameters": columns, "rows": rows}
    # Validate the serialized table against the same strict contract before publishing.
    import json
    raw = json.dumps(table, indent=2, ensure_ascii=False, allow_nan=False)
    parse_parameter_table(raw)
    if len(json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8")) >= 1024*1024:
        raise ValueError("This design exceeds the 1 MiB input contract; reduce the sample count")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    document(out / "design.json", metadata)
    document(out / "table.json", table)
    receipt = {"method":args.method, "count":len(rows), "base_sha256":base.sha256, "units":"SI",
               "case_sha256":[case.sha256 for case in cases],
               "table_sha256":digest(out / "table.json"), "design_sha256":digest(out / "design.json")}
    document(out / "design-receipt.json", receipt)
    return {"status":"designed","count":len(rows),"table":str(out / "table.json"),
            "method":args.method,"solver_started":False}


def _concise(result):
    keys = ("directory","plan_sha256","status","reason","error","mesh_sha256","solver_sha256",
            "reporting","supervisor_activity","active_attempt")
    rows = result.get("cases", [])
    return {**{k:result[k] for k in keys if k in result}, "total":len(rows),
            "counts":dict(Counter(row["status"] for row in rows)),
            "attempts":sum(len(row["attempts"]) for row in rows),
            "elapsed_s":round(sum(row["elapsed_s"] for row in rows), 3),
            "cases":[{k:row[k] for k in ("row","id","case_sha256","parameters","status","elapsed_s",
                                         "run_directory")} for row in rows]}


def _analysis(args):
    import json
    from .runner import inspect_batch
    from .compare import Comparison, check_outlets
    from ..verification import verified_run
    from ..results import read_bound
    folder = args.directory.resolve(strict=True)
    output = args.output.resolve()
    if output == folder or output.is_relative_to(folder) or output.exists():
        raise ValueError("Write analysis into a new directory outside the sealed batch")
    batch = inspect_batch(folder)
    if batch["status"] not in ("passed", "failed"):
        raise ValueError("Only a closed batch may be compared")
    plan = json.loads(read_bound(folder / "batch.json", batch["plan_sha256"]))
    accepted = [r for r in batch["cases"] if r["status"] == "passed"]
    excluded = [{"row":r["row"],"id":r["id"],"status":r["status"],"elapsed_s":r["elapsed_s"]}
                for r in batch["cases"] if r["status"] != "passed"]
    index = [r["row"] for r in accepted]
    if args.batch_action == "sensitivity" and excluded:
        raise ValueError("Morris requires every planned run to be accepted")
    anchor = args.reference_row if args.batch_action == "compare" else 1
    if anchor not in index:
        raise ValueError("The selected reference row is not an accepted run")
    series = Comparison(plan["parameters"])
    for r in accepted:
        resolved = folder / r["run_directory"]
        run = verified_run(resolved)
        receipt = r["attempts"][-1]["detail"]
        if (run.case.sha256 != r["case_sha256"] or run.folder != resolved
                or run.case.mesh.sha256 != batch["mesh_sha256"]
                or run.manifest["solver_sha256"] != batch["solver_sha256"]
                or run.g3["files"] != receipt["native_files"]
                or digest(resolved / "run-manifest.json") != receipt["manifest_sha256"]):
            raise ValueError("Accepted run identity changed during analysis")
        check_outlets(run)
        series.add(run)
    report = series.result(reference=index.index(anchor))
    report.update(plan_sha256=batch["plan_sha256"], excluded=excluded, reference_row=anchor,
                  scope="Comparable accepted runs only. Regression data do not establish predictive performance.")
    for r, info in zip(report["runs"], accepted):
        r.pop("directory")
        r.update(row=info["row"], elapsed_s=info["elapsed_s"], attempts=len(info["attempts"]))
    if args.batch_action == "sensitivity":
        from .sensitivity import morris_analysis, _checked_design
        design, _ = _checked_design(parse_document(_bytes(args.design), ".json"))
        if plan["parameters"] != design["parameters"] or len(accepted) != len(design["points"]):
            raise ValueError("Morris space and batch do not match")
        observations = []
        for r, point in zip(report["runs"], design["points"]):
            if r["inputs"] != point["parameters"]:
                raise ValueError("Morris order differs from batch input rows")
            value = r["metrics"].get(args.metric)
            if value is None or value["value"] is None or value.get("unavailable_reason") is not None:
                raise ValueError("The requested response is not defined for every run")
            observations.append({"trajectory": point["trajectory"], "point": point["point"],
                                 "parameters": r["inputs"], "value": value["value"]})
        effects = morris_analysis(design, observations, output_unit=value["unit"])
        effects.update(metric=args.metric, plan_sha256=batch["plan_sha256"],
                       run_ids=[r["run_id"] for r in report["runs"]])
        from .morris_report import render_sensitivity
        html = render_sensitivity(effects)
        output.mkdir(parents=True)
        document(output / "sensitivity.json", effects)
        with (output / "report.html").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(html)
        return {"status":"analyzed", "count":len(accepted), "report":str(output / "report.html"),
                "data":str(output / "sensitivity.json")}
    from .report import render_comparison
    html = render_comparison(report)
    output.mkdir(parents=True)
    document(output / "comparison.json", report)
    with (output / "report.html").open("x",encoding="utf-8") as stream:
        stream.write(html)
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row","run_id","elapsed_s",*report["runs"][0]["inputs"],"metric","unit","value",
                         "delta","relative_delta","availability"])
        for row in report["runs"]:
            for key, item in row["metrics"].items():
                writer.writerow([row["row"],row["run_id"],row["elapsed_s"],*row["inputs"].values(),key,
                                 item["unit"],item["value"],item["delta"],item["relative_delta"],
                                 item["relative_status"]])
    return {"status":"compared","count":len(accepted),"excluded":len(excluded),"reference_row":anchor,
            "report":str(output / "report.html"),"data":str(output / "comparison.json")}


def invoke(args):
    if args.batch_action == "verify-analysis":
        from .analysis_verify import verify_analysis
        return verify_analysis(args.directory,args.report,design=args.design,expected_sha256=args.expected_sha256)
    if args.batch_action == "design":
        return _design(args)
    if args.batch_action in ("compare","sensitivity"):
        return _analysis(args)
    from .runner import create_batch, run_batch, inspect_batch
    if args.batch_action == "create":
        parameters, rows = parse_parameter_table(_bytes(args.table))
        return _concise(create_batch(args.output, base=load_config(args.case), parameters=parameters, rows=rows,
                                     mesh=args.mesh, metadata=args.metadata, exe=args.exe))
    if args.batch_action == "pause":
        from .runner import request_pause
        return request_pause(args.directory)
    if args.batch_action == "status":
        return _concise(inspect_batch(args.directory))
    return _concise(run_batch(args.directory, max_cases=args.max_cases, retry_failed=args.retry_failed,
                              limits={"timeout_s":args.timeout, "startup_s":args.startup_timeout,
                                      "stall_s":args.stall_timeout}))
