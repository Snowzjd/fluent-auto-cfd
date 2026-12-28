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


def _statistics(cmd):
    cmd.add_argument(
        "--statistics",
        action="store_true",
        help="summarize all measured values, with time weights for transient data",
    )
    cmd.add_argument(
        "--stats-window-s",
        nargs=2,
        type=float,
        metavar=("FROM", "TO"),
        help="summarize observations within this time window in seconds, keeping all original rows",
    )


def _sample_args(cmd):
    _statistics(cmd)
    stride = cmd.add_mutually_exclusive_group()
    stride.add_argument(
        "--every", type=int, default=1, help="physical steps or steady iterations per workbook sample"
    )
    stride.add_argument(
        "--every-seconds", type=float, help="transient workbook interval in seconds, relative to restart"
    )


def _figure_args(cmd):
    cmd.add_argument("--dpi", type=int, help="PNG and raster density, 96 to 600 (default 160)")
    cmd.add_argument(
        "--figure-format",
        "--format",
        dest="formats",
        choices=("svg", "pdf"),
        action="append",
        default=[],
        help="also save SVG or PDF alongside each PNG, repeatable",
    )


def _reference(cmd):
    cmd.add_argument(
        "--reference",
        nargs=2,
        type=Path,
        metavar=("CASE", "DATA"),
        help="report current minus reference on an identical mesh and model",
    )
    cmd.add_argument("--reference-sha256", nargs=2, metavar=("CASE_HASH", "DATA_HASH"))


def _sequence_inputs(cmd):
    _statistics(cmd)
    cmd.add_argument("archive", type=Path, nargs="?", help="verified existing-Case archive")
    cmd.add_argument(
        "--series-dir", type=Path, help="folder of paired CFF files. Sort by saved time or iteration"
    )
    cmd.add_argument("--data-pattern", help="local filename glob for --series-dir, default *.dat.h5")
    cmd.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        metavar=("CASE", "DATA"),
        action="append",
        help="ordered CFF pair, repeat for every saved time instead of an archive",
    )
    cmd.add_argument("--manifest-sha256", help="trusted SHA-256 of the archive manifest")
    cmd.add_argument(
        "--allow-renamed-pair",
        action="store_true",
        help="confirm that renamed --pair inputs belong together",
    )


def _history_selectors(cmd, *, required):
    cmd.add_argument(
        "--directions",
        action="store_true",
        help="split native positive and negative mass rates, geometric shares and signed net over saved frames",
    )
    cmd.add_argument(
        "--track-faces",
        action="store_true",
        help="also track direction frequency and sign changes per native face ID (implies --directions)",
    )
    cmd.add_argument(
        "--saved-only", action="store_true", help="omit initial field from a verified face history"
    )
    cmd.add_argument(
        "--zone", action="append", required=required, default=[], help="face zone name, repeatable"
    )
    cmd.add_argument(
        "--field", action="append", required=required, default=[], help="field key from probe, repeatable"
    )
    cmd.add_argument("--source", choices=("native", "c0", "c1"), default="native")
    cmd.add_argument("--phase", default="phase-1", help="phase-N or an available phase alias")
    cmd.add_argument(
        "--metric",
        default="auto",
        choices=("auto", "surface", "mass", "positive-mass", "negative-mass", "sum", "min", "max"),
        help="trend metric, auto sums integrated rates or averages by face area/length",
    )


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
    _figure_args(log)
    chart = subs.add_parser(
        "plot", help="plot selected columns from a named CSV, TSV or a whitespace Fluent monitor table"
    )
    chart.add_argument("table", type=Path)
    target = chart.add_mutually_exclusive_group(required=True)
    target.add_argument("--list-columns", action="store_true", help="read the table header only")
    target.add_argument("--output", type=Path, help="new local gallery and measurements")
    target.add_argument("--verify", type=Path, help="recreate with the same source and options")
    chart.add_argument("--sha256", help="expected table file SHA-256")
    chart.add_argument("--plot-sha256", help="expected plot.json SHA-256 for --verify")
    chart.add_argument(
        "--encoding", choices=("auto", "utf-8", "utf-16", "gb18030", "cp1252"), default="auto"
    )
    chart.add_argument(
        "--delimiter", choices=("auto", "comma", "semicolon", "tab", "space"), default="auto"
    )
    chart.add_argument("--title", help="plain-text figure title, up to 40 display columns")
    chart.add_argument("--x-label", help="horizontal axis label including units. No rescaling")
    chart.add_argument("--y-label", help="vertical axis label including units. No rescaling")
    chart.add_argument("--x", help="strictly increasing numeric column name")
    chart.add_argument("--y", action="append", default=[], help="numeric series column, repeatable")
    chart.add_argument(
        "--where",
        action="append",
        nargs=2,
        default=[],
        metavar=("COLUMN", "VALUE"),
        help="exact row filter, repeat on distinct columns",
    )
    chart.add_argument(
        "--group-by",
        action="append",
        default=[],
        metavar="COLUMN",
        help="plot one trace per distinct label on its own X samples, repeat to use multiple labels",
    )
    chart.add_argument(
        "--combine",
        action="store_true",
        help="share a scale only for comparable quantities in the same unit",
    )
    chart.add_argument("--time-s", action="store_true", help="treat X as a physical clock in seconds")
    chart.add_argument(
        "--stats-window-s",
        type=float,
        nargs=2,
        metavar=("FROM", "TO"),
        help="restrict --time-s statistics only, preserving the full chart and CSV",
    )
    chart.add_argument("--log-y", action="store_true", help="logarithmic value axis, mark zeros separately")
    chart.add_argument(
        "--viewer",
        action="store_true",
        help="add an offline inspector with original row numbers, local extrema and zoom",
    )
    chart.add_argument(
        "--strict", action="store_true", help="exit 1 for missing values or empty group windows"
    )
    _figure_args(chart)
    chart.set_defaults(plots=True)
    catalog = subs.add_parser("catalog", help="index local CFF saves by Data references and solver clocks")
    catalog.add_argument("directory", type=Path)
    catalog.add_argument("--data-pattern", help="filter Data basenames, e.g. 'cold-*.dat.h5'")
    catalog.add_argument(
        "--strict", action="store_true", help="exit 1 on unpaired files or incompatible clocks"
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
    face = subs.add_parser(
        "faces", help="map named CFF face zones and measure local flow and weighted distributions"
    )
    _source(face)
    _figure_args(face)
    face.set_defaults(plots=True)
    face.add_argument("--zone", action="append", required=True, help="named face zone, repeatable")
    face.add_argument(
        "--field",
        action="append",
        required=True,
        help="field listed by case probe --list-fields, repeatable",
    )
    face.add_argument("--phase", default="phase-1", help="phase-N or verified phase alias")
    face.add_argument("--source", choices=("native", "c0", "c1"), default="native")
    face.add_argument(
        "--range",
        dest="limits",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="common color scale for one field",
    )
    face.add_argument(
        "--distribution", action="store_true", help="add cumulative length or area distributions"
    )
    face.add_argument(
        "--viewer", action="store_true", help="add interactive centroid inspection pages for offline use"
    )
    face.add_argument("--csv", action="store_true", help="include face values, owners and coordinates")
    target = face.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="new folder for the gallery and tables")
    target.add_argument("--verify", type=Path, help="reproduce with the same inputs and settings")
    face.add_argument("--faces-sha256", help="trusted faces.json digest for --verify")

    cells = subs.add_parser(
        "cells", help="measure whole cell zones, spatial bins and optional same-mesh differences"
    )
    _source(cells)
    _figure_args(cells)
    cells.add_argument("--zone", action="append", default=[], help="one or more cell zones by exact name")
    cells.add_argument("--field", action="append", default=[], help="one or more saved cell fields")
    cells.add_argument("--phase", help="saved phase name or supported alias, default phase-1")
    cells.add_argument(
        "--axis",
        choices=("x", "y", "z"),
        action="append",
        default=[],
        help="profile by cell centroid position, repeatable",
    )
    cells.add_argument(
        "--bins", type=int, help="equal-width bins over the mesh extent, default 32 on each requested axis"
    )
    cells.add_argument(
        "--bounds",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="quantify measured amounts outside an inclusive band, for one field",
    )
    _reference(cells)
    cells.add_argument(
        "--no-plots",
        action="store_false",
        dest="plots",
        help="write only related statistics, tables and HTML",
    )
    detail = cells.add_mutually_exclusive_group()
    detail.add_argument(
        "--csv", action="store_true", help="include native cell IDs, centroids, measures and field values"
    )
    detail.add_argument(
        "--exceptions",
        action="store_true",
        help="include only cells outside --bounds in detailed CSV files",
    )
    target = cells.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--list-fields",
        action="store_true",
        help="list saved fields by zone and phase without reading geometry",
    )
    target.add_argument("--output", type=Path, help="new export folder for statistics and profiles")
    target.add_argument("--verify", type=Path, help="replay an export with the same files and selections")
    cells.add_argument("--cells-sha256", help="trusted digest of cells.json used with --verify")
    cells.add_argument(
        "--strict", action="store_true", help="exit 1 for values outside bounds or needing review"
    )

    plane = subs.add_parser("slice", help="inspect CFF cell fields or render native 2-D and 3-D sections")
    _source(plane)
    _reference(plane)
    _figure_args(plane)
    plane.add_argument(
        "--list-fields",
        action="store_true",
        help="list fields by phase and cell zone without loading geometry",
    )
    plane.add_argument("--field", action="append", help="cell quantity from --list-fields, repeatable")
    plane.add_argument("--zone", action="append", help="cell zone name, repeatable")
    plane.add_argument("--phase", help="phase-N or a listed phase alias, default phase-1")
    plane.add_argument("--axis", choices=("auto", "x", "y", "z"), default="auto")
    location = plane.add_mutually_exclusive_group()
    location.add_argument(
        "--fraction",
        type=float,
        action="append",
        help="3-D plane between 0 and 1 of the full mesh extent, repeatable",
    )
    location.add_argument(
        "--position-m",
        type=float,
        action="append",
        help="absolute plane position in metres on a specified axis, repeatable",
    )
    plane.add_argument(
        "--profile-at",
        action="append",
        metavar="AXIS=METRES",
        help="line profile on each plane at a fixed coordinate, e.g. y=0.002 or z=auto. Repeatable",
    )
    plane.add_argument(
        "--streamlines", action="store_true", help="render a separate speed plot with projected streamlines"
    )
    plane.add_argument(
        "--overlay",
        action="store_true",
        help="overlay projected streamlines on each selected scalar instead of a separate plot",
    )
    plane.add_argument(
        "--velocity-phase",
        help="use this explicit velocity domain for --overlay (default is the scalar phase)",
    )
    plane.add_argument(
        "--range",
        nargs=2,
        type=float,
        dest="limits",
        metavar=("LOW", "HIGH"),
        help="fixed color limits for one quantity",
    )
    plane.add_argument(
        "--viewer",
        action="store_true",
        help="add offline native cell picking and true-scale zoom per plane",
    )
    plane.add_argument(
        "--csv",
        action="store_true",
        help="save per-polygon centroids, areas, native cell IDs and selected values",
    )
    plane.add_argument(
        "--no-plots", action="store_false", dest="plots", help="prepare only tables and summaries"
    )
    target = plane.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path, help="new report directory")
    target.add_argument("--verify", type=Path, help="regenerate a report using the same pair and selectors")
    plane.add_argument("--slice-sha256", help="trusted SHA-256 of slice.json for --verify")
    plane.add_argument(
        "--strict",
        action="store_true",
        help="fully inspect --list-fields input or return 1 for findings requiring review",
    )
    frame = subs.add_parser(
        "frames", help="compare native CFF sections over saved times with one color scale"
    )
    _sequence_inputs(frame)
    _figure_args(frame)
    frame.set_defaults(plots=True)
    frame.add_argument("--saved-only", action="store_true", help="archive only, skip the initial field")
    frame.add_argument("--field", required=True, help="one cell quantity from case slice --list-fields")
    frame.add_argument("--zone", action="append", help="cell zone, repeatable")
    frame.add_argument("--phase", default="phase-1", help="scalar phase or alias")
    frame.add_argument("--axis", choices=("auto", "x", "y", "z"), default="auto")
    cut = frame.add_mutually_exclusive_group()
    cut.add_argument("--fraction", type=float, help="3-D cut coordinate as a fraction of the full extent")
    cut.add_argument("--position-m", type=float, help="absolute coordinate in metres on the chosen axis")
    frame.add_argument(
        "--streamlines", action="store_true", help="overlay projected velocity on the scalar map"
    )
    frame.add_argument(
        "--velocity-phase", help="explicit phase for velocity only, default is the selected scalar phase"
    )
    scale = frame.add_mutually_exclusive_group()
    scale.add_argument(
        "--range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        dest="limits",
        help="use the same fixed color limits for every image",
    )
    scale.add_argument(
        "--data-range",
        action="store_true",
        help="use saved min/max even for volume fractions and signed components",
    )
    frame.add_argument(
        "--every", type=int, default=1, help="select every Nth saved frame, always include first and last"
    )
    frame.add_argument("--csv", action="store_true", help="also export per-frame cell values")
    target = frame.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--output", type=Path, help="new folder for a local slider, images, CSVs and manifest"
    )
    target.add_argument(
        "--verify", type=Path, help="rebuild and compare using the same sources and selectors"
    )
    frame.add_argument("--frames-sha256", help="trusted digest of frames.json for --verify")
    frame.add_argument("--strict", action="store_true", help="exit 1 for findings requiring review")
    history = subs.add_parser(
        "history", help="sample named faces over a replayed archive or ordered CFF pairs"
    )
    _sequence_inputs(history)
    _history_selectors(history, required=True)
    history.add_argument(
        "--plots", action="store_true", help="save multi-zone comparison charts for each requested field"
    )
    _figure_args(history)
    target = history.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="fresh directory for CSV, HTML and manifest")
    target.add_argument(
        "--verify", type=Path, help="rebuild an existing history with the same sources and selectors"
    )
    history.add_argument("--history-sha256", help="trusted SHA-256 of history.json for --verify")
    history.add_argument("--strict", action="store_true", help="exit 1 on review status or missing values")
    review = subs.add_parser(
        "review", help="replay once for a report, Excel workbook and optional face histories"
    )
    review.add_argument("directory", type=Path, help="existing-Case run archive")
    review.add_argument("--manifest-sha256", help="trusted case-manifest.json digest")
    target = review.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="new combined review folder")
    target.add_argument(
        "--verify", type=Path, help="verify an existing review using its recorded selection"
    )
    review.add_argument("--review-sha256", help="trusted review.json digest for --verify")
    review.add_argument(
        "--regenerate-plots", action="store_true", help="reproduce report images too during --verify"
    )
    review.add_argument(
        "--strict", action="store_true", help="exit 1 for pause, review or incomplete observations"
    )
    _sample_args(review)
    _history_selectors(review, required=False)
    _figure_args(review)
    review.add_argument(
        "--no-plots", action="store_false", dest="plots", help="omit the report and history plot files"
    )
    review.add_argument("--axis", choices=("auto", "x", "y", "z"), default="auto")
    review.add_argument("--fraction", type=float, default=0.503)
    review.add_argument("--cell-csv", action="store_true")
    review.add_argument(
        "--full-workbook",
        action="store_true",
        help="add checkpoint, solver settings, field range and available phase and face tables to monitors.xlsx",
    )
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
    verify.add_argument(
        "--regenerate-plots",
        action="store_true",
        help="reproduce plot bytes with the original --archive and the same plotting environment",
    )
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
        if name == "status":
            cmd.add_argument(
                "--watch", action="store_true", help="stream JSON lines until exit or stale heartbeat"
            )
            cmd.add_argument("--interval", type=float, help="watch period in seconds, default 1")
            cmd.add_argument("--samples", type=int, help="stop watching after at most N observations")
            cmd.add_argument(
                "--dashboard",
                type=Path,
                help="new directory for a read-only local HTML dashboard and JSONL",
            )
        if name == "verify":
            cmd.add_argument(
                "--plan-sha256",
                help="check the archived request and first journal against the reviewed plan",
            )
            cmd.add_argument(
                "--parent",
                type=Path,
                help="replay and check the original paused archive for this continuation",
            )
        if name == "report":
            cmd.add_argument("--output", type=Path, required=True)
        if name == "resume":
            from .support import cores

            dest = cmd.add_mutually_exclusive_group(required=True)
            dest.add_argument(
                "--dry-run",
                action="store_true",
                help="preview resumed settings without copying files or launching a solver",
            )
            dest.add_argument("--output", type=Path, help="new continuation directory")
            cmd.add_argument(
                "--show-journal", action="store_true", help="include the first journal in a dry run"
            )
            cmd.add_argument(
                "--plan-sha256", help="pin the first continuation journal and settings to the preview"
            )
            target = cmd.add_mutually_exclusive_group()
            target.add_argument(
                "--end-time", type=float, dest="end_time_s", help="new absolute transient target in seconds"
            )
            target.add_argument(
                "--duration",
                type=float,
                dest="duration_s",
                help="new interval measured from the saved clock, in seconds",
            )
            cmd.add_argument(
                "--dt", type=float, help="new nominal transient step in seconds, within the original bounds"
            )
            cmd.add_argument("--fluent-exe", dest="exe", type=Path)
            cmd.add_argument("--cores", type=cores, help="positive count, or auto for this host")
            cmd.add_argument("--trust-archived-udf", action="store_true")
        if name == "workbook":
            _sample_args(cmd)
            target = cmd.add_mutually_exclusive_group(required=True)
            target.add_argument(
                "--output", type=Path, help="new directory for monitors.xlsx and workbook.json"
            )
            target.add_argument(
                "--verify", type=Path, help="rebuild with the same archive and sampling interval"
            )
            cmd.add_argument("--workbook-sha256", help="trusted SHA-256 of workbook.json for --verify")
            cmd.add_argument("--strict", action="store_true", help="exit 1 if the source needs review")
        if name == "report":
            _figure_args(cmd)
            cmd.add_argument("--plots", action="store_true", help="render residual, monitor and field PNGs")
            cmd.add_argument("--axis", choices=("auto", "x", "y", "z"), default="auto")
            cmd.add_argument("--fraction", type=float, default=0.503)
            cmd.add_argument("--cell-csv", action="store_true")


def invoke(args, *, on_run=None):
    action = args.case_action
    if action == "log":
        from .logscan import scan

        return scan(
            args.path,
            tail_mib=args.tail_mib,
            full=args.full,
            output=args.output,
            plots=args.plots,
            dpi=args.dpi,
            formats=args.formats,
        )
    if action == "plot":
        from .table_plots import run as plot_table

        return plot_table(args)
    if action == "catalog":
        from .catalog import scan

        return scan(args.directory, args.data_pattern, strict=args.strict)
    if action == "faces":
        from .face_maps import run as face_maps

        return face_maps(args)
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
    if action == "cells":
        from .cell_zones import run as export_cells

        return export_cells(args)
    if action == "slice":
        from .slices import run as export_slices

        return export_slices(args)
    if action == "frames":
        from .frames import run as export_frames

        return export_frames(args)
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
            regenerate_plots=args.regenerate_plots,
        )
    if action in ("status", "diagnose"):
        from . import support

        if action == "diagnose":
            return support.diagnose(args.directory)
        if args.watch:
            from .watch import stream

            return stream(
                args.directory, interval=args.interval, samples=args.samples, dashboard=args.dashboard
            )
        if any(v is not None for v in (args.interval, args.samples, args.dashboard)):
            raise ValueError("--interval, --samples and --dashboard require --watch")
        return support.status(args.directory)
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
                if k not in ("initial_subdivisions", "pseudo_resume", "time_resume", "continuation")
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
            checked,
            args.output,
            exe=args.exe,
            cores=args.cores,
            trust_udf=args.trust_archived_udf,
            dt=args.dt,
            duration_s=args.duration_s,
            end_time_s=args.end_time_s,
            dry_run=args.dry_run,
            show_journal=args.show_journal,
            plan_sha256=args.plan_sha256,
            on_run=on_run,
        )
    if action == "verify" and args.parent is not None:
        from .replay import verify_parent

        return verify_parent(checked, args.parent)
    if action == "review":
        from .review import run as review_archive

        return review_archive(checked, args)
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
            dpi=args.dpi,
            formats=args.formats,
        )
    return checked["receipt"]
