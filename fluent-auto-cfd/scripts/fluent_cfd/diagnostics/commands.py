"""Read-only archive inspection and evidence exports. No Solver entry point."""
from __future__ import annotations

from pathlib import Path

from ..results import document


def register(actions):
    for name, help_text in (
        ("port-temperature","reconstruct steady port temperature distributions from native CFF faces"),
        ("verify-port-temperature","offline replay of an independent native temperature comparison"),
        ("time-compare","compare two or three verified fixed-step transients at common physical times"),
        ("audit","screen a verified v2 run against physical applicability rules"),
        ("regions","locate connected hot, low-speed and reverse-flow volumes from verified CFF data"),
        ("advise","local Chinese evidence-based suggestions, including failure archives"),
        ("cell-regions","locate face-connected regions in replayable V221 hexahedral and polyhedral archives"),
        ("cell-audit","verify V221 cell geometry, field ranges and volume profiles without VTK interpolation"),
        ("energy-budget","decompose steady wall and sensible heat differences using verified V221 face groups"),
        ("nitrogen-window","audit every retained SCN2 terminal-window face sample from verified checkpoints"),
        ("port-balance","diagnose signed V221 face enthalpy and backflow without changing G3"),
        ("review-context","prepare a sanitized, read-only diagnostic review for the Skill"),
        ("review-check","validate a ranked list of suggestions against original evidence"),
        ("history","rank a named set of compatible archived runs, isolating failures"),
        ("verify-sections","replay an existing section comparison without starting Fluent"),
        ("gci-export","export a verified three-grid handoff without claiming GCI"),
        ("verify-gci","replay three source runs and verify the sealed external GCI handoff offline"),
    ):
        cmd = actions.add_parser(name, help=help_text)
        if name == "time-compare":
            cmd.add_argument("directories",type=Path,nargs="+")
        elif name == "history":
            cmd.add_argument("--case",type=Path,required=True)
            cmd.add_argument("directories",type=Path,nargs="+")
            cmd.add_argument("--limit",type=int,default=10)
        elif name in ("gci-export","verify-gci"):
            cmd.add_argument("--triad",type=Path,required=True)
            for level in ("fine","medium","coarse"):
                cmd.add_argument("--"+level,type=Path,required=True)
            if name == "verify-gci":
                cmd.add_argument("--handoff",type=Path,required=True)
                cmd.add_argument("--observations-sha256",required=True)
                continue
            cmd.add_argument("--metrics",nargs="+")
        else:
            cmd.add_argument("directory",type=Path)
        if name == "review-check":
            cmd.add_argument("--draft",type=Path,required=True)
        if name in ("regions","cell-regions"):
            cmd.add_argument("--hotspot-k",type=float)
            cmd.add_argument("--low-speed-m-s",type=float)
            cmd.add_argument("--reverse-speed-m-s",type=float)
            cmd.add_argument("--min-cells",type=int,default=1)
            cmd.add_argument("--max-regions",type=int,default=100)
        if name in ("cell-regions","energy-budget","nitrogen-window","time-compare","port-temperature"):
            cmd.add_argument("--html",type=Path,help="optional new offline HTML report outside the run")
        if name in ("verify-sections","verify-port-temperature","port-temperature"):
            cmd.add_argument("--comparison",type=Path,required=name!="port-temperature")
        cmd.add_argument("--output",type=Path,required=name=="gci-export",
                         help="new JSON file, or a new output directory for gci-export")


COMMANDS = {"port-temperature","verify-port-temperature","time-compare","audit","regions","advise","history","verify-sections","gci-export","verify-gci",
            "port-balance","energy-budget","nitrogen-window","cell-audit","cell-regions","review-context","review-check"}


def invoke(args):
    from ..verification import verified_run
    if args.command in ("gci-export","verify-gci"):
        from ..integrations.gci import export_gci, verify_gci
        runs = {level:getattr(args,level) for level in ("fine","medium","coarse")}
        if args.command == "verify-gci":
            return verify_gci(args.triad,runs,args.handoff,expected_sha256=args.observations_sha256)
        return export_gci(args.triad,runs,args.output,metrics=args.metrics)
    sources = args.directories if args.command in ("history","time-compare") else [args.directory]
    if getattr(args,"comparison",None) is not None:
        sources = [*sources,args.comparison]
    html = getattr(args,"html",None)
    targets = [dest.resolve() for dest in (args.output,html) if dest]
    if len(targets)!=len(set(targets)):
        raise ValueError("JSON and HTML require distinct new files")
    for target in targets:
        if (any(target.is_relative_to(p.resolve()) for p in sources)
                or any((p/"run-manifest.json").is_file() for p in target.parents)):
            raise ValueError("Write outside all original evidence directories")
        if target.exists() or not target.parent.is_dir():
            raise ValueError("Choose a new output file in an existing directory")
    if args.command == "verify-port-temperature":
        from ..post.port_temperature import replay_temperature
        data = replay_temperature(args.directory,args.comparison)
    elif args.command == "port-temperature":
        from ..post.port_temperature import temperature_report
        data, reference = temperature_report(args.directory,args.comparison)
        if reference is not None:
            data = {**data, "comparison":reference, "passed":reference["passed"]}
    elif args.command == "time-compare":
        from ..post.temporal import compare_time
        data = compare_time(args.directories)
    elif args.command == "history":
        from .history import search_history
        from ..config.loader import load_config
        data = search_history(load_config(args.case), args.directories, limit=args.limit)
    elif args.command == "advise":
        from .assistant import advise
        data = advise(args.directory)
    elif args.command == "verify-sections":
        from ..post.sections import replay_sections
        data = replay_sections(args.directory,args.comparison)
    elif args.command == "cell-regions":
        from .cell_regions import cell_regions
        data = cell_regions(args.directory, hotspot_k=args.hotspot_k, low_speed_m_s=args.low_speed_m_s,
                            reverse_speed_m_s=args.reverse_speed_m_s,
                            min_cells=args.min_cells, max_regions=args.max_regions)
    elif args.command == "cell-audit":
        from ..post.cell_audit import cell_audit
        data = cell_audit(args.directory)
    elif args.command == "energy-budget":
        from ..post.energy_budget import energy_budget
        data = energy_budget(args.directory)
    elif args.command == "nitrogen-window":
        from ..post.nitrogen_window import window_balance
        data = window_balance(args.directory)
    elif args.command == "port-balance":
        from ..post.port_flux import port_balance
        data = port_balance(args.directory)
    elif args.command == "review-context":
        from .review import review_context
        data = review_context(args.directory)
    elif args.command == "review-check":
        from .review import validate_review
        from ..config.loader import parse_document
        with args.draft.open("rb") as source:
            draft = parse_document(source.read(1024*1024+1), ".json")
        data = validate_review(args.directory,draft)
    elif args.command == "audit":
        from .rules import audit_run
        data = audit_run(verified_run(args.directory))
    elif args.command == "regions":
        from .spatial import locate_regions
        from ..post.field_reader import read_fields
        if all(v is None for v in (args.hotspot_k,args.low_speed_m_s,args.reverse_speed_m_s)):
            raise ValueError("Select at least one explicit threshold in SI units")
        run = verified_run(args.directory)
        grids = read_fields(run.folder / "results",files=run.g3["files"],mesh=run.mesh,
                            zones=run.zones,reference=run.g3["metrics"])
        data = locate_regions(run, grids, hotspot_k=args.hotspot_k, low_speed_m_s=args.low_speed_m_s,
                              reverse_speed_m_s=args.reverse_speed_m_s,
                              min_cells=args.min_cells,max_regions=args.max_regions)
        data["native_files"] = run.g3["files"]
    else:
        raise ValueError("Unrecognized archive analysis")
    if html:
        if args.command == "time-compare":
            from ..post.temporal import render_time as render
        elif args.command == "port-temperature":
            from ..post.port_temperature_view import render_temperature as render
        elif args.command == "cell-regions":
            from .region_view import render_regions as render
        elif args.command == "nitrogen-window":
            from ..post.nitrogen_window import render_window as render
        elif args.command == "energy-budget":
            from ..post.energy_budget import render_budget as render
        else:
            raise ValueError("Unsupported diagnostic report")
        content = render(data,reference) if args.command=="port-temperature" else render(data)
        with html.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(content)
    if args.output:
        document(args.output, data)
    if args.output or html:
        summary_keys = ("run_id","triggered","counts","passed","method")
        if args.command == "nitrogen-window":
            summary_keys += ("qualified",)
        return {**({"output":str(args.output)} if args.output else {}),**({"html":str(html)} if html else {}),
                "command":args.command, "solver_started":False,
                **{k:data[k] for k in summary_keys if k in data}}
    return data
