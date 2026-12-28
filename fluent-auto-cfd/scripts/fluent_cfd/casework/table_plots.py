"""Reproducible offline data charts with explicit axes and measured-only statistics."""

from __future__ import annotations

import csv
import unicodedata
from contextlib import ExitStack
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..results import document
from . import probe, table_data, time_stats
from .figure_export import export_options, plain_text_fonts, settings
from .storage import (
    bound,
    canonical,
    directory,
    read_json,
    regular,
    signature,
    staged_output,
)

_RECEIPT = "plot.json"
_SCHEMA = "fluent-table-plot/v1"


def _selection(args):
    if args.plot_sha256 and not args.verify:
        raise ValueError("--plot-sha256 requires --verify")
    if args.list_columns:
        if any(
            (
                args.x,
                args.title,
                args.x_label,
                args.y_label,
                args.y,
                args.where,
                args.group_by,
                args.viewer,
                args.combine,
                args.time_s,
                args.stats_window_s,
                args.log_y,
                args.strict,
                args.dpi is not None,
                args.formats,
            )
        ):
            raise ValueError("--list-columns reads the header only. Omit plot options or use --output.")
        return None
    if not args.x or not args.y or len(set([args.x, *args.y])) != 1 + len(args.y):
        raise ValueError("Choose --x and at least one distinct --y from --list-columns")
    if args.group_by:
        if args.combine:
            raise ValueError("--group-by compares each Y separately. Omit --combine")
        if len(set(args.group_by)) != len(args.group_by) or set(args.group_by).intersection(
            [args.x, *args.y, *dict(args.where)]
        ):
            raise ValueError("--group-by needs distinct label columns, separate from X, Y and --where")
    if args.combine and len(args.y) < 2:
        raise ValueError("--combine needs at least two --y columns with the same units")
    if len(dict(args.where)) != len(args.where):
        raise ValueError("Specify each --where column only once")
    if args.stats_window_s and not args.time_s:
        raise ValueError("--stats-window-s needs a physical time column marked by --time-s")
    for label, size, flag in (
        (args.title, 40, "title"),
        (args.x_label, 52, "x-label"),
        (args.y_label, 34, "y-label"),
    ):
        if label is not None and (not label.strip() or not label.isprintable() or _width(label) > size):
            raise ValueError(f"--{flag} needs a plain label within {size} display columns")
    return {
        "title": args.title,
        "x_label": args.x_label,
        "y_label": args.y_label,
        "x": args.x,
        "y": args.y,
        "where": dict(args.where),
        **({"group_by": args.group_by} if args.group_by else {}),
        "combine": args.combine,
        **({"viewer": True} if args.viewer else {}),
        "log_y": args.log_y,
        "time_s": args.time_s,
        "statistics": time_stats.request(args) or {"window_s": None},
        "figure_export": settings(True, args.dpi, args.formats),
    }


def _width(text):
    return sum(2 if unicodedata.east_asian_width(c) in {"W", "F"} else 1 for c in text)


def _typography(options, extra=()):
    from matplotlib import font_manager as fm

    required = [v for v in (options["title"], options["x_label"], options["y_label"]) if v]
    chars = {ord(c) for s in [*required, options["x"], *options["y"], *extra] for c in s if ord(c) > 127}
    names = ["DejaVu Sans"]
    missing = chars.copy()
    if missing:
        installed = {font.name for font in fm.fontManager.ttflist}
        for family in (
            "DejaVu Sans",
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "SimHei",
            "SimSun",
            "PingFang SC",
        ):
            if family not in installed:
                continue
            try:
                file = fm.findfont(fm.FontProperties(family=[family]), fallback_to_default=False)
                face = fm.get_font(file)
                covered = {idx for idx in missing if face.get_char_index(idx)}
            except (OSError, RuntimeError, ValueError):
                continue
            if covered and family not in names:
                names.append(family)
            missing -= covered
            if not missing:
                break
    if any(ord(c) in missing for s in required for c in s):
        raise ValueError("A chart label needs a font not installed here. Use a supported label.")
    return names, missing


def _supported(name, limit, missing):
    return _width(name) <= limit and not any(ord(c) in missing for c in name)


def _plots(stage, values, meta, missing):
    from .trends import _pages

    opts = meta["selection"]
    x = opts["x"]
    xlabel = opts["x_label"] or (
        "Physical time [s]" if opts["time_s"] else (x if _supported(x, 46, missing) else "X")
    )
    groups = [opts["y"]] if opts["combine"] else [[name] for name in opts["y"]]
    images = []
    for i, group in enumerate(groups, 1):
        series = {meta["series"][k]["key"]: values[k] for k in group}
        subtitle = (
            "Original order, using selected rows." if opts["where"] else "Original order, using all rows."
        )
        if opts["statistics"]["window_s"] is not None:
            subtitle += " The statistics window does not truncate the chart."
        files = list(
            _pages(
                stage,
                f"plot-{i:03d}",
                opts["title"] or "Monitor observations",
                subtitle,
                values[x],
                series,
                xlabel=xlabel,
                ylabel=opts["y_label"]
                or (group[0] if len(group) == 1 and _supported(group[0], 34, missing) else "Value"),
                log=opts["log_y"],
                contiguous=False,
            )
        )
        images.append({"fields": group, "files": files})
    return images


def _html(path, meta):
    def fmt(v):
        return "—" if v is None else f"{v:.9g}"

    opts = meta["selection"]
    data = meta["table"]
    src = escape(meta["source"]["file"])
    with path.open("x", encoding="utf-8", newline="\n") as out:
        emit = out.write
        emit("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>监测表曲线</title><style>
body{margin:0 auto;padding:16px;max-width:1140px;background:#f2f6f8;color:#153449;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;overflow-wrap:anywhere}
header,article{padding:1.2em 1.5em;border-radius:12px;background:white;margin:1em auto}
header{border-top:4px solid #087065}a{color:#00685e}h1,h2{font-size:1.42em;margin:0}
h2{font-size:1.08em}img{width:100%;display:block;margin:4px auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:12px}footer{font-size:14px;color:#456274;padding:4px 12px}
p{margin:.48em 0}.key{color:#0b6764}.warn{background:#fff1db;color:#714410;padding:.7em}
section{margin-top:8px;padding:9px 15px;background:#f3f8fa;border-radius:6px}
@media(max-width:640px){body{padding:4px;font-size:14px}header,article{padding:12px 9px}}
</style><header><h1>监测表曲线</h1>""")
        emit(
            f"<p>{src}　取用 {data['selected_rows']:,} / {data['total_rows']:,} 行　横轴 <b>{escape(opts['x'])}</b></p>"
        )
        if opts["title"]:
            emit(f"<h2>{escape(opts['title'])}</h2>")
        if opts["where"]:
            emit(
                "<p>行筛选　"
                + "　".join(f"{escape(k)} = {escape(v)}" for k, v in opts["where"].items())
                + "</p>"
            )
        grouped = opts.get("group_by")
        if grouped:
            keys = " / ".join(escape(k) for k in grouped)
            emit(
                f'<p><a href="statistics.csv">统计表</a>　按 <b>{keys}</b> 分成 {len(data["groups"])} 组。各组保留原始横坐标和采样间隔，曲线末值不一定来自同一时刻。</p>'
            )
            if opts["time_s"]:
                emit("<p>" + time_stats.DETAILS + " 未指定窗口时，各组以各自的观测起止时刻计算覆盖率。</p>")
        elif opts["time_s"]:
            emit(time_stats.caption(meta["statistics"]))
        else:
            emit('<p><a href="statistics.csv">统计表</a>　按实际观测点统计，横轴沿用原表数值。</p>')
        emit(
            '<p><a href="observations.csv">选定数据与原表行号</a>　<a href="plot.json">来源和校验清单</a></p>'
        )
        if "viewer" in meta:
            emit(f'<p><a href="{meta["viewer"]}">交互曲线 · 放大局部、定位峰值和原表行号</a></p>')
        if opts["statistics"]["window_s"]:
            emit(
                "<p>统计窗口 "
                + " – ".join(fmt(v) for v in opts["statistics"]["window_s"])
                + " s。图与数据表保留全部选定记录。</p>"
            )
        if meta["status"] == "review_required":
            if any(s["missing"] for s in meta["series"].values()):
                emit('<p class="warn">选定列存在缺测值。曲线保留断点，空白不计为零。</p>')
            if grouped and any(not s["statistics"]["observations"] for s in meta["series"].values()):
                emit('<p class="warn">部分组在指定统计窗口内没有观测点，请检查各组的实际时间范围。</p>')
        emit("</header>")
        for group in meta["plots"]:
            emit("<article>")
            if grouped:
                emit(f"<h2>{escape(group['column'])}</h2>")
            for filename in group["files"]:
                emit(
                    f'<a href="{filename}"><img src="{filename}" alt="打开原尺寸曲线图" loading="lazy"></a><p>下载　'
                )
                stem = Path(filename).stem
                for ext in ["png", *opts["figure_export"]["formats"]]:
                    emit(f'<a href="{stem}.{ext}">{ext.upper()}</a>　')
                emit("</p>")
            emit('<div class="grid">')
            for k in group["fields"]:
                item = meta["series"][k]
                r = item["statistics"]
                key = escape(item["key"])
                if grouped:
                    description = "　".join(escape(c) + " = " + escape(item["group"][c]) for c in grouped)
                    emit(
                        f'<section><h2><span class="key">{escape(item["group_id"])}</span>　{description}</h2>'
                    )
                    emit(
                        f"<p>组内共 {item['samples']:,} 点　统计范围 {fmt(r['first_x'])} – {fmt(r['last_x'])}</p>"
                    )
                else:
                    emit(
                        f'<section><h2><span class="key">{key}</span>　{escape(k) if not item["key"].endswith(" · " + k) else ""}</h2>'
                    )
                emit(
                    f"<p>最小 {fmt(r['minimum'])} （X = {fmt(r['min_x'])}）　最大 {fmt(r['maximum'])} （X = {fmt(r['max_x'])}）　全列缺测 {item['missing']:,}</p>"
                )
                emit(time_stats.summary(r, "1"))
                emit("</section>")
            emit("</div></article>")
        emit("<footer>仅反映输入表。自定义标注不换算单位，请核对算例与记录来源。</footer></html>")


def _wide(stage, data, source, options, lines, values):
    x = values[options["x"]]
    stats = time_stats.Statistics("time_s" if options["time_s"] else "coordinate", x, options["statistics"])
    families, missing = _typography(options)
    series = {}
    for idx, key in enumerate(options["y"], 1):
        y = values[key]
        name = f"S{idx}" + (" · " + key if _supported(key, 62, missing) else "")
        series[key] = {
            "key": name,
            "missing": int(np.isnan(y).sum()),
            "statistics": stats.row(y),
        }
    meta = {
        "schema": _SCHEMA,
        "source": source,
        "table": data,
        "selection": options,
        "series": series,
        "status": "review_required" if any(r["missing"] for r in series.values()) else "recorded",
        "statistics": stats.metadata(),
        "solver_started": False,
        "engineering_acceptance": None,
    }
    with (stage / "observations.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        field = "source_line"
        labels = [probe._label(k) for k in values]
        while field in labels:
            field = "_" + field
        writer.writerow([field, *labels])
        for line, *row in zip(lines, *values.values(), strict=True):
            writer.writerow([line, *(None if v != v else float(v) for v in row)])
    time_stats.export(stage, stats, ["column"], (((k,), item["statistics"]) for k, item in series.items()))
    with export_options(**options["figure_export"]), plain_text_fonts(families):
        meta["plots"] = _plots(stage, values, meta, missing)
    return meta


def _group_observations(stage, columns, groups, lines, codes, values, identities):
    with (stage / "observations.csv").open("x", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        headers = [probe._label(k) for k in [*columns, *values]]
        line_label = "source_line"
        group_label = "group_id"
        while line_label in headers:
            line_label = "_" + line_label
        while group_label in headers:
            group_label = "_" + group_label
        out.writerow([line_label, group_label, *headers])
        escaped = [[probe._label(g[k]) for k in columns] for g in groups]
        for line, code, *row in zip(lines, codes, *values.values(), strict=True):
            out.writerow(
                [line, identities[code], *escaped[code], *(None if v != v else float(v) for v in row)]
            )


def _grouped(stage, data, source, options, lines, values, codes):
    """Pivot for display only. Independent clocks and input order remain intact in all exports."""
    from .trends import _pages

    fields = options["y"]
    columns = options["group_by"]
    groups = data["groups"]
    labels = [" / ".join(g[k] for k in columns) for g in groups]
    families, missing = _typography(options, labels)
    xname = options["x"]
    x = values[xname]
    axis = "time_s" if options["time_s"] else "coordinate"
    # Stable order preserves the original clocks, even for interleaved groups.
    grouped = np.argsort(codes, kind="stable")
    indices = np.split(grouped, np.cumsum(np.bincount(codes))[:-1])
    clocks = [x[i] for i in indices]
    contexts = [time_stats.Statistics(axis, t, options["statistics"], allow_empty=True) for t in clocks]
    if not any(len(s.x) for s in contexts):
        raise ValueError("No saved observations within the requested statistics window")
    identities = [f"G{i}" for i in range(1, len(groups) + 1)]
    names = [
        key + (" · " + label if _supported(label, 62, missing) else "")
        for key, label in zip(identities, labels, strict=True)
    ]
    timeline = np.unique(x)
    traces = dict(zip(names, clocks, strict=True))
    series = {}
    images = []
    rows = []
    xlabel = options["x_label"] or (
        "Physical time [s]" if options["time_s"] else (xname if _supported(xname, 46, missing) else "X")
    )
    with export_options(**options["figure_export"]), plain_text_fonts(families):
        for i, column in enumerate(fields, 1):
            items = {}
            keys = []
            for j, (name, idx, clock) in enumerate(zip(names, indices, contexts, strict=True)):
                y = values[column][idx]
                key = f"Y{i}-{identities[j]}"
                item = {
                    "key": name,
                    "column": column,
                    "group_id": identities[j],
                    "group": groups[j],
                    "samples": len(y),
                    "missing": int(np.isnan(y).sum()),
                    "axis": clock.metadata(),
                    "statistics": clock.row(y),
                }
                items[name] = y
                series[key] = item
                keys.append(key)
                rows.append(
                    ((column, identities[j], *(groups[j][k] for k in columns)), clock, item["statistics"])
                )
            subtitle = "Each trace uses its own recorded X values. No resampling."
            if options["statistics"]["window_s"] is not None:
                subtitle += " The statistics window does not truncate the chart."
            figures = list(
                _pages(
                    stage,
                    f"plot-{i:03d}",
                    options["title"] or "Grouped observations",
                    subtitle,
                    timeline,
                    items,
                    clocks=traces,
                    xlabel=xlabel,
                    ylabel=options["y_label"]
                    or (column if _supported(column, 34, missing) else f"Value Y{i}"),
                    log=options["log_y"],
                    contiguous=False,
                )
            )
            images.append({"column": column, "fields": keys, "files": figures})
    time_stats.export_scoped(stage, ["column", "group_id", *("group:" + c for c in columns)], rows)
    _group_observations(stage, columns, groups, lines, codes, values, identities)
    status = (
        "review_required"
        if any(s["missing"] or not s["statistics"]["observations"] for s in series.values())
        else "recorded"
    )
    return {
        "schema": _SCHEMA,
        "source": source,
        "table": data,
        "selection": options,
        "series": series,
        "status": status,
        "statistics": {"axis": axis, "scope": "per_group", "window_s": options["statistics"]["window_s"]},
        "plots": images,
        "solver_started": False,
        "engineering_acceptance": None,
    }


def _build(stage, data, source, options, lines, values, codes=None):
    if codes is None:
        meta = _wide(stage, data, source, options, lines, values)
    else:
        meta = _grouped(stage, data, source, options, lines, values, codes)
    if options.get("viewer"):
        from . import table_view

        meta["viewer"] = "chart-view.html"
        table_view.write(stage / meta["viewer"], meta, lines, values, codes)
    _html(stage / "index.html", meta)
    meta["files"] = {p.name: signature(p) for p in sorted(stage.iterdir())}
    document(stage / _RECEIPT, meta)
    return meta


def run(args):
    options = _selection(args)
    table = regular(args.table)
    before = probe._stamp(table)
    digest = signature(table, args.sha256) if options or args.sha256 else None
    data, selected = table_data.read(table, args.encoding, args.delimiter, options)
    if before != probe._stamp(table):
        raise ValueError("Table changed during reading")
    if options is None:
        return {"status": "header_only", "solver_started": False, "sha256": digest, **data}
    source = {"file": table.name, "sha256": digest}
    verifying = args.verify is not None
    with ExitStack() as stack:
        if verifying:
            root = directory(args.verify.resolve())
            manifest = bound(root, _RECEIPT)
            expected = signature(manifest, args.plot_sha256)
            original = read_json(manifest)
            if original.get("schema") != _SCHEMA or canonical(original.get("selection")) != canonical(
                options
            ):
                raise ValueError("Choose the original chart options and selectors")
            stage = Path(stack.enter_context(TemporaryDirectory(prefix="cfd-table-")))
        else:
            root = args.output.resolve()
            stage = stack.enter_context(staged_output(args.output, _RECEIPT))
        meta = _build(stage, data, source, options, *selected)
        if before != probe._stamp(table):
            raise ValueError("Table changed during plotting")
        if verifying:
            if canonical(meta) != canonical(original) or {p.name for p in root.iterdir()} != {
                _RECEIPT,
                *meta["files"],
            }:
                raise ValueError("Cannot reproduce the data selection and chart inventory")
            for name, sha in meta["files"].items():
                signature(bound(root, name), sha)
            signature(manifest, expected)
        else:
            expected = signature(stage / _RECEIPT)
    return {
        "status": meta["status"],
        "verified": verifying,
        "solver_started": False,
        "engineering_acceptance": None,
        "source": source,
        "output": str(root),
        "plot_sha256": expected,
        "integrity": "pinned" if args.plot_sha256 else "self_consistency",
        "series": meta["series"],
        **({"viewer": meta["viewer"]} if "viewer" in meta else {}),
        "rows": data["selected_rows"],
        "plots": meta["plots"],
        **({"passed": meta["status"] != "review_required"} if args.strict else {}),
    }
