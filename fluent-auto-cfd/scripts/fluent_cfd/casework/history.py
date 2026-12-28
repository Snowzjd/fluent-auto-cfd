"""Offline named-face histories from accepted checkpoints or ordered CFF pairs."""

from __future__ import annotations

import csv
import math
from array import array
from contextlib import ExitStack
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from ..results import document
from . import probe
from .figure_export import export_options, settings
from .storage import (
    bound,
    canonical,
    directory,
    identity,
    read_json,
    signature,
    staged_output,
)

SCHEMA = "fluent-face-history/v1"
METRICS = {
    "auto": None,
    "surface": None,
    "mass": "mass_weighted_mean",
    "positive-mass": "positive_mass_weighted_mean",
    "negative-mass": "negative_mass_weighted_mean",
    "sum": "sum",
    "min": "min",
    "max": "max",
}
_LABELS = {
    "sum": "逐面流率合计",
    "min": "面上最小值",
    "max": "面上最大值",
    "mass_weighted_mean": "质量加权平均（流率绝对值）",
    "positive_mass_weighted_mean": "正向质量加权平均",
    "negative_mass_weighted_mean": "负向质量加权平均",
    "area_weighted_mean": "面积加权平均",
    "length_weighted_mean": "长度加权平均",
}
_FIELDS = {
    "pressure": "静压（表压）",
    "temperature": "静温",
    "density": "密度",
    "vof": "相体积分数",
    "speed": "速度大小",
    "u": "速度 U",
    "v": "速度 V",
    "w": "速度 W",
    "viscosity": "分子动力黏度",
    "mass_flow": "质量流量",
    "mass_flux": "质量通量",
    "heat_flow": "热流量",
    "heat_flux": "热流密度",
    "yplus": "壁面 y⁺",
    "mach": "马赫数",
    "tke": "湍动能",
    "epsilon": "湍动能耗散率",
    "omega": "比耗散率",
}
_IDENTITY = ("geometry_sha256", "boundary_sha256", "physics_sha256")
_CONSTANT = (
    "dimension",
    "cellCount",
    "nodeCount",
    "faceCount",
    "release",
    "build",
    "mode",
    "energy",
    "phases",
    "udf",
)
_PRODUCTS = ("history.csv", "index.html")
_COLUMNS = (
    "frame",
    "iteration",
    "step",
    "time_s",
    "interval_s",
    "observed_dt_s",
    "zone_id",
    "zone",
    "phase",
    "source",
    "field",
    "unit",
    "metric",
    "value",
    "count",
    "area_m2",
    "length_m",
    *probe._STATS,
    *("flow_" + name for name in probe._FLOW),
    "positive_measure_fraction",
    "negative_measure_fraction",
)


def _archive(path, expected, saved_only, checked=None):
    # Replay the original controls before choosing checkpoints. File names are
    # constructed from the validated sequence, never by globbing a live folder.
    from .replay import replay

    run = replay(path, expected=expected) if checked is None else checked
    if checked is not None and (
        run["root"] != Path(path).resolve()
        or expected
        and run["receipt"]["manifest_sha256"] != expected.lower()
    ):
        raise ValueError("Replayed archive does not match history source")
    receipt = run["receipt"]
    manifest = run["manifest"]
    accepted = [entry["name"] for entry in manifest["attempts"] if entry["verdict"] == "saved"]
    if not accepted or len(accepted) != len(run["parts"]):
        raise ValueError("Invalid accepted checkpoint inventory")
    keys = [f"{name}/final" for name in accepted]
    if not saved_only:
        keys.insert(0, f"{accepted[0]}/initial")
    frames = []
    for key in keys:
        c, d = key + ".cas.h5", key + ".dat.h5"
        frames.append(
            (
                bound(run["root"], c),
                bound(run["root"], d),
                (manifest["files"][c], manifest["files"][d]),
                key,
            )
        )
    meta = {
        "type": "archive",
        "status": receipt["status"],
        "manifest_sha256": receipt["manifest_sha256"],
        "review": receipt.get("review"),
        "skipped_attempts": len(manifest["attempts"]) - len(accepted),
        "saved_only": saved_only,
    }
    return frames, meta, {k: manifest[k] for k in _IDENTITY}


def _inputs(args, checked=None):
    folder = getattr(args, "series_dir", None)
    pattern = getattr(args, "data_pattern", None)
    if sum(map(bool, (args.archive, args.pair, folder))) != 1:
        raise ValueError(
            "Supply one verified archive, --series-dir, or repeat --pair CASE DATA for ordered snapshots"
        )
    if pattern is not None and not folder:
        raise ValueError("--data-pattern requires --series-dir")
    if args.archive:
        if args.allow_renamed_pair:
            raise ValueError("Archive pair identity is bound by replay, omit --allow-renamed-pair")
        return _archive(args.archive, args.manifest_sha256, args.saved_only, checked)
    if args.manifest_sha256 or args.saved_only:
        raise ValueError("--manifest-sha256 and --saved-only are archive options")
    if folder:
        from .catalog import selection

        if args.allow_renamed_pair:
            raise ValueError(
                "--series-dir requires matching Case references. Use explicit --pair for renamed inputs"
            )
        return selection(folder, pattern)
    if len(args.pair) < 2:
        raise ValueError("Supply at least two --pair inputs or use case probe for a single snapshot")
    frames = [(c, d, None, f"pair-{i:04d}") for i, (c, d) in enumerate(args.pair, 1)]
    return (
        frames,
        {
            "type": "ordered_pairs",
            "status": "snapshots_only",
            "allow_renamed_pair": args.allow_renamed_pair,
        },
        None,
    )


def _clock(clock, prior, mode):
    transient = mode == "transient"
    iteration, step, at = clock["iteration"], clock["step"], clock["time_s"]
    if type(iteration) is not int or not 0 <= iteration < 2**63:
        raise ValueError("Invalid saved iteration")
    if transient and (type(step) is not int or not 0 <= step < 2**63 or not math.isfinite(at) or at < 0):
        raise ValueError("Invalid transient clock")
    interval = observed = None
    if prior is not None:
        if transient:
            if step <= prior["step"] or at <= prior["time_s"]:
                raise ValueError("Transient step and physical time must increase in supplied order")
            interval = at - prior["time_s"]
            if step == prior["step"] + 1:
                observed = interval
        elif iteration <= prior["iteration"]:
            raise ValueError("Steady iterations must increase in supplied order")
    return {
        "iteration": iteration,
        "step": step if transient else None,
        "time_s": at if transient else None,
        "interval_s": interval,
        "observed_dt_s": observed,
    }


def _select(s, metric):
    if metric == "auto" and "sum" in s["stats"]:
        key = "sum"
    elif metric in ("surface", "auto"):
        key = "area_weighted_mean" if "area_m2" in s else "length_weighted_mean"
    else:
        key = METRICS[metric]
    if key not in s["stats"]:
        raise ValueError(f"Metric {metric} does not apply to {s['field']}")
    return key, s["stats"][key]


def _snapshot(frame, lock, allow_renamed, cases, reused, read):
    case, data, pinned, label = frame
    try:
        # Replay validates archive geometry. For raw series a single fixed mesh
        # sometimes serves many saves. Only reuse it within this immutable batch.
        prior = cases.get(case) if pinned is None else None
        result = read(case, data, strict=pinned is None and prior is None, allow_renamed=allow_renamed)
        if pinned:
            csha, dsha = signature(case, pinned[0]), signature(data, pinned[1])
            fingerprint = lock
        elif prior is not None:
            csha, fingerprint = prior
            dsha = signature(data)
            reused.add(case)
        else:
            csha, dsha = result["files"]["source.cas.h5"], result["files"]["source.dat.h5"]
            fingerprint = {k: result["case"][k] for k in _IDENTITY}
            cases[case] = (csha, fingerprint)
        info = result["case"]
        meta = {**fingerprint, **{k: info.get(k) for k in _CONSTANT}}
        meta["zones_sha256"] = identity(info["zones"])
        return (
            result,
            meta,
            {
                "frame": label,
                "case_sha256": csha,
                "data_sha256": dsha,
                "renamed_pair": result["renamed_pair"],
            },
        )
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _read(frame, selection, lock, allow_renamed, cases, reused, on_flow=None):
    def reader(case, data, **opts):
        return probe.query(
            case,
            data,
            **opts,
            **{k: selection[k] for k in ("zones", "fields", "phase", "source")},
            **({"on_flow": on_flow} if on_flow is not None else {}),
        )

    return _snapshot(frame, lock, allow_renamed, cases, reused, reader)


def _row(frame, clock, item, metric, value):
    flow = item.get("flow") or {}
    return (
        frame,
        *clock.values(),
        item["id"],
        probe._label(item["zone"]),
        item["phase"],
        item["source"],
        item["field"],
        item["unit"],
        metric,
        value,
        item["count"],
        item.get("area_m2"),
        item.get("length_m"),
        *(item["stats"].get(k) for k in probe._STATS),
        *(flow.get(k) for k in probe._FLOW),
        flow.get("positive_measure_fraction"),
        flow.get("negative_measure_fraction"),
    )


def _series(item, metric):
    return {
        "zone_id": item["id"],
        "zone": item["zone"],
        "phase": item["phase"],
        "source": item["source"],
        "field": item["field"],
        "unit": item["unit"],
        "metric": metric,
        "faces": item["count"],
        "side": item["side"],
        "model": item["model"],
    }


def _figures(stage, meta, points):
    from .trends import _pages

    transient = meta["axis"] == "time_s"
    ticks = [f[meta["axis"]] for f in meta["frames"]]
    groups = {}
    for info, values in zip(meta["series"], points, strict=True):
        key = tuple(info[k] for k in ("field", "unit", "metric", "phase", "source"))
        # Keep native IDs in every legend so changing fonts or long zone names
        # cannot make equally named traces appear to be interchangeable.
        name = f"{info['zone_id']}  {info['zone']}"
        groups.setdefault(key, {})[name] = values
    images = []
    for i, ((field, unit, metric, phase, source), values) in enumerate(groups.items(), 1):
        caption = field.replace("_", " ").capitalize()
        kind = {"native": "native face", "c0": "C0 cell", "c1": "C1 cell"}[source]
        basis = {
            "mass_weighted_mean": "absolute mass-flow weighted mean",
            "positive_mass_weighted_mean": "positive mass-flow weighted mean",
            "negative_mass_weighted_mean": "negative mass-flow weighted mean",
            "sum": "sum of face rates",
        }.get(metric, metric.replace("_", " "))
        note = f"{phase}   |   {kind}   |   {basis}. Lines connect saved samples only."
        if field == "pressure":
            caption = "Static gauge pressure"
        if field == "vof":
            caption = "Volume fraction"
        if field == "temperature":
            caption = "Static temperature"
        images.extend(
            _pages(
                stage,
                f"history-{i:03d}-{field}",
                caption,
                note,
                ticks,
                values,
                xlabel="Physical time [s]" if transient else "Solver iteration",
                ylabel=unit,
                contiguous=False,
            )
        )
    return images


def _collect(args, stage, checked=None):
    publication = settings(args.plots, args.dpi, args.formats)
    zones = list(dict.fromkeys(args.zone))
    fields = list(dict.fromkeys(args.field))
    selection = {
        "zones": zones,
        "fields": fields,
        "phase": args.phase,
        "source": args.source,
        "metric": args.metric,
    }
    directional = None
    track = getattr(args, "track_faces", False)
    if getattr(args, "directions", False) or track:
        from .flow_history import Directions

        selection.update(directions=True, track_faces=track)
        directional = Directions(track, args.plots)
    frames, source, lock = _inputs(args, checked)
    before = {p: probe._stamp(p) for c, d, _, _ in frames for p in (c, d)}
    cases, reused = {}, set()
    columns = []
    points = []
    observed = []
    baseline = previous = None
    blocked = set()
    with (stage / "history.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_COLUMNS)
        for index, frame in enumerate(frames):
            result, meta, stamp = _read(
                frame,
                selection,
                lock,
                args.allow_renamed_pair,
                cases,
                reused,
                **({"on_flow": directional.sink} if track else {}),
            )
            blocked.update(result["case"].get("blocked", ()))
            if baseline is None:
                baseline = meta
            elif baseline != meta:
                delta = ", ".join(k for k, v in baseline.items() if meta[k] != v)
                raise ValueError(f"{stamp['frame']}: incompatible snapshot ({delta})")
            clock = _clock(result["restart"], previous, meta["mode"])
            previous = clock
            observed.append({**stamp, **clock})
            if len(result["samples"]) != len(zones) * len(fields):
                raise ValueError("Incomplete observation grid")
            if directional:
                directional.observe(result["samples"])
            for pos, s in enumerate(result["samples"]):
                metric, value = _select(s, args.metric)
                info = _series(s, metric)
                if not index:
                    columns.append(info)
                    points.append(array("d"))
                elif info != columns[pos]:
                    raise ValueError("Surface definition, phase or units changed across saved frames")
                points[pos].append(math.nan if value is None else value)
                writer.writerow(_row(stamp["frame"], clock, s, metric, value))
    for case in reused:
        signature(case, cases[case][0])
    if any(probe._stamp(p) != stamp for p, stamp in before.items()):
        raise ValueError("Input changed during sampling. Use stationary Case and Data files.")
    if args.archive:
        signature(bound(Path(args.archive).resolve(), "case-manifest.json"), source["manifest_sha256"])
    if source["type"] == "directory":
        from .catalog import check_selection

        check_selection(args.series_dir, source)
    for info, values in zip(columns, points, strict=True):
        info.update(
            missing=sum(math.isnan(x) for x in values),
            first=None if math.isnan(values[0]) else values[0],
            last=None if math.isnan(values[-1]) else values[-1],
        )
    chart_axis = "time_s" if baseline["mode"] == "transient" else "iteration"
    review = source["status"] == "review_required"
    missing = sum(item["missing"] for item in columns)
    meta = {
        "schema": SCHEMA,
        "status": "review_required" if review or missing else "recorded",
        "source": source,
        "source_restrictions": sorted(blocked),
        "axis": chart_axis,
        "common": baseline,
        "selection": selection,
        "frames": observed,
        "series": columns,
        "missing_values": missing,
        "solver_started": False,
        "engineering_acceptance": None,
        "limits": [
            "Only saved frames are sampled. The zero-step readback, retries and unrecorded steps are excluded.",
            "A gap between saved frames is not a solver step. The physical dt is shown for adjacent steps only.",
            "Input agreement does not prove common restart lineage, convergence or physical accuracy.",
        ],
    }
    from . import time_stats

    if opts := time_stats.request(args):
        stats = time_stats.Statistics(chart_axis, [f[chart_axis] for f in observed], opts)
        identifiers = ("zone_id", "zone", "field", "unit", "metric", "phase", "source")
        for item, values in zip(columns, points, strict=True):
            item["statistics"] = stats.row(values)
        meta["statistics"] = stats.metadata()
        time_stats.export(
            stage,
            stats,
            identifiers,
            ((tuple(item[k] for k in identifiers), item["statistics"]) for item in columns),
        )
    if publication:
        meta["figure_export"] = publication
        with export_options(**publication):
            meta["images"] = _figures(stage, meta, points)
            if directional:
                meta["directions"] = directional.export(stage, meta, opts)
    elif directional:
        meta["directions"] = directional.export(stage, meta, opts)
    _html(stage / "index.html", meta, points)
    meta["files"] = {p.name: signature(p) for p in sorted(stage.iterdir())}
    document(stage / "history.json", meta)
    return meta


def _num(x):
    if isinstance(x, int):
        return str(x)
    return "—" if x is None or math.isnan(x) else f"{x:.9g}"


def _graph(ticks, ys, unit=""):
    """Use actual clocks with gaps for undefined values. No resampling or fitted curves."""
    usable = [v for v in ys if math.isfinite(v)]
    if not usable:
        return '<p class="warn">所有保存点均缺少所选权重，未生成曲线。请查 CSV 中的原始统计。</p>'
    lo, hi = min(usable), max(usable)
    left, right = ticks[0], ticks[-1]
    # If the ordinary tick labels coincide, plotting them on opposite sides
    # exaggerates a small oscillation. Display the change and state its reference.
    ref = usable[0]
    detail = ""
    if lo != hi and (f"{lo:.5g}" == f"{hi:.5g}" or (hi - lo) / max(abs(lo), abs(hi)) < 1e-4):
        detail = (
            f'<p class="scale">纵轴放大显示相对首个有效值的差量。基准 <span>{ref:.14g} {escape(unit)}</span>'
            f"，极差 <span>{hi - lo:.5g} {escape(unit)}</span>。</p>"
        )
        ys = [v - ref for v in ys]
        lo, hi = lo - ref, hi - ref
    if left != right and _num(left) == _num(right):
        detail += f'<p class="scale">横轴为相对首个时刻 {left:.15g} s 的经过时间。</p>'
        ticks = [t - left for t in ticks]
        right, left = right - left, 0
    coords = []
    dots = []
    move = True
    # Scaling first avoids overflow when two finite values span both signs.
    size = max(abs(lo), abs(hi)) or 1
    span = hi / size - lo / size
    for t, v in zip(ticks, ys, strict=True):
        if not math.isfinite(v):
            move = True
            continue
        x = 365 if left == right else 100 + 550 * ((t - left) / (right - left))
        y = 102 if not span else 175 - 146 * ((v / size - lo / size) / span)
        coords.append(f"{'M' if move else 'L'}{x:.3f},{y:.3f}")
        if len(ticks) <= 120 or move:
            dots.append(
                f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3"><title>{_num(t)} · {_num(v)}</title></circle>'
            )
        move = False
    labels = [(lo, 102)] if lo == hi else [(hi, 29), (lo, 175)]
    ordinate = "".join(f'<text x="91" y="{y + 4}" text-anchor="end">{v:.5g}</text>' for v, y in labels)
    return (
        detail + '<svg viewBox="0 0 678 211" aria-label="保存点趋势" role="img">'
        '<path d="M100 29H650 M100 102H650 M100 175H650" stroke="#d9e5ea"/>'
        f'<path d="{" ".join(coords)}" fill="none" stroke="#007b70" stroke-width="2.8"/>'
        f'<g fill="#007b70">{"".join(dots)}</g>{ordinate}'
        f'<text x="100" y="201">{_num(left)}</text>'
        f'<text x="650" y="201" text-anchor="end">{_num(right)}</text></svg>'
    )


def _recent(frames, values, transient):
    count = min(len(frames), 12)
    header = "<th>步号</th><th>时间 / s</th><th>观察步长 / s</th>" if transient else ""
    parts = [
        f"<details><summary>最近 {count} 个保存点</summary><div><table><thead><tr>"
        f"<th>迭代</th>{header}<th>读数</th></tr></thead><tbody>"
    ]
    for frame, v in zip(frames[-count:], values[-count:], strict=True):
        row = [frame["iteration"]]
        if transient:
            row.extend((frame["step"], frame["time_s"], frame["observed_dt_s"]))
        cells = "".join(f"<td>{_num(s)}</td>" for s in row)
        parts.append(f"<tr>{cells}<td>{'—' if math.isnan(v) else f'{v:.14g}'}</td></tr>")
    return "".join(parts) + "</tbody></table></div></details>"


def _html(path, meta, points):
    transient = meta["axis"] == "time_s"
    axis = "流动时间 / s" if transient else "迭代号"
    frames = meta["frames"]
    ticks = [f[meta["axis"]] for f in frames]
    source = meta["source"]
    kind = {
        "archive": "受管归档已重放",
        "ordered_pairs": "按给定顺序核对独立文件对",
        "directory": "按原生保存时钟排列目录中的文件对",
    }[source["type"]]
    mode = "瞬态" if transient else "稳态"
    with path.open("x", encoding="utf8", newline="\n") as out:
        out.write("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fluent · 面区历史</title>
<style>
body{font:16px/1.6 'Segoe UI','Microsoft YaHei',sans-serif;color:#13344a;background:#f0f6f7;margin:0}
main{max-width:1150px;margin:auto;padding:26px 4%}a{color:#00685f;text-underline-offset:3px}
h1,h2,p{margin:0 0 .5em}h1{font-size:28px}h2{font-size:19px}article,header{padding:20px;background:white;border:1px solid #d9e5ea;border-radius:9px;overflow-wrap:anywhere}
header{border-top:4px solid #0c8275}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(495px,100%),1fr));gap:16px;margin-top:16px}
svg{display:block;width:100%;max-height:285px;font-size:15px;fill:#37546a}
.scale span{white-space:nowrap}.scale{font-size:14px;padding:8px;background:#eef6f8;border-radius:4px;margin:10px 0}
details{margin-top:10px;border-top:1px solid #dde8ec;padding-top:7px}summary{cursor:pointer;color:#00685f}
details div{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
td,th{padding:5px;white-space:nowrap;border-bottom:1px solid #dde8ec}th{background:#f1f6f8}small,p{color:#496272}b{font-variant-numeric:tabular-nums}
.warn{color:#813d08;background:#fff4da;padding:10px 14px;border-left:3px solid #c48513}
@media print{article{break-inside:avoid}section{display:block}article{margin-top:16px}svg{max-height:200px}}
</style><main><header><h1>面区历史</h1>""")
        out.write(f"<p>{mode} · {kind} · {len(frames)} 个保存点 · 横轴为{axis}</p>")
        out.write(
            f'<p>输入状态 <b>{escape(source["status"])}</b>　<a href="history.csv">逐帧数据</a>　<a href="history.json">输入与校验清单</a></p>'
        )
        if "statistics" in meta:
            from . import time_stats

            out.write(time_stats.caption(meta["statistics"]))
        if source["status"] == "review_required":
            out.write(f'<p class="warn">原归档仍需复核。{escape(str(source["review"]))}</p>')
        if meta["source_restrictions"]:
            out.write('<p class="warn">原件有续算限制，详见输入清单。此处仅离线读取。</p>')
        if meta["missing_values"]:
            out.write(
                f'<p class="warn">{meta["missing_values"]} 个观测值无有效权重。表格留空，曲线断开。</p>'
            )
        out.write(
            "<p>只显示保存点。连线用于观察趋势，不补算中间数据。缺步时不推算步长。仅凭曲线无法判定收敛。"
        )
        out.write(
            "边界质量流量正向为流入，负向为流出。内部面与热流沿用文件方向。质量加权使用同相流量。</p></header><section>"
        )
        if "directions" in meta:
            from . import flow_history

            flow_history.html(out.write, meta)
        if "images" in meta:
            out.write('<article style="grid-column:1/-1"><h2>同一物理量的面区对比</h2>')
            for name in meta["images"]:
                links = "　".join(
                    f'<a href="{name[:-3]}{ext}" download>{ext.upper()}</a>'
                    for ext in ["png", *meta["figure_export"]["formats"]]
                )
                out.write(
                    f'<p>{links}</p><a href="{name}"><img style="width:100%" src="{name}" loading="lazy" alt="面区对比"></a>'
                )
            out.write("</article>")
        for info, values in zip(meta["series"], points, strict=True):
            name = escape(info["zone"])
            label = _LABELS[info["metric"]]
            where = {"native": "原生面值", "c0": "C0 邻元投影", "c1": "C1 邻元投影"}[info["source"]]
            field = escape(info["field"])
            title = _FIELDS.get(info["field"], field)
            unit = escape(info["unit"])
            suffix = f" ({unit})" if unit != "1" else ""
            out.write(f"<article><h2>{name} · {title}{suffix}</h2>")
            out.write(f"<p>{label}　{escape(info['phase'])} · {where} · {field}</p>")
            out.write(f"<b>首值 {_num(info['first'])}　末值 {_num(info['last'])}</b>")
            if "statistics" in info:
                out.write(time_stats.summary(info["statistics"], info["unit"]))
            out.write(_graph(ticks, values, info["unit"]))
            out.write(
                f"<small>{axis}　·　面区 {info['zone_id']}　·　{info['faces']} 个面　·　缺失 {info['missing']} 个保存点</small>"
            )
            out.write(_recent(frames, values, transient))
            out.write("</article>")
        out.write("</section></main></html>\n")


def run(args, *, checked=None):
    """Rebuild the same report on verification. Never follow an input path from the report."""
    checking = args.verify is not None
    if args.history_sha256 and not checking:
        raise ValueError("--history-sha256 requires --verify")
    with ExitStack() as stack:
        if checking:
            root = directory(args.verify.resolve())
            manifest = bound(root, "history.json")
            digest = signature(manifest, args.history_sha256)
            original = read_json(manifest)
            if original.get("schema") != SCHEMA:
                raise ValueError("Expected a face-history report")
            if not isinstance(original.get("files"), dict) or not set(_PRODUCTS) <= set(original["files"]):
                raise ValueError("Unexpected or missing history artifact")
            if {p.name for p in root.iterdir()} != {*original["files"], "history.json"}:
                raise ValueError("Unexpected or missing history artifact")
            for key in _PRODUCTS:
                signature(bound(root, key), original["files"][key])
            stage = Path(stack.enter_context(TemporaryDirectory(prefix="cfd-history-")))
        else:
            if args.archive and args.output.resolve().is_relative_to(args.archive.resolve()):
                raise ValueError("Do not write inside a run archive")
            root = args.output.resolve()
            stage = stack.enter_context(staged_output(args.output, "history.json"))
        meta = _collect(args, stage, checked)
        if checking:
            if canonical(meta) != canonical(original):
                raise ValueError("History cannot be reproduced from these inputs and selectors")
            for key, sha in meta["files"].items():
                signature(bound(root, key), sha)
            signature(manifest, digest)
        else:
            digest = signature(stage / "history.json")
    return {
        "status": meta["status"],
        "source_status": meta["source"]["status"],
        "solver_started": False,
        "frames": len(meta["frames"]),
        "series": len(meta["series"]),
        "axis": meta["axis"],
        "missing_values": meta["missing_values"],
        **({"statistics": meta["statistics"]} if "statistics" in meta else {}),
        "history_sha256": digest,
        **({"directions": meta["directions"]} if "directions" in meta else {}),
        **(
            {"images": [*meta["images"], *meta.get("directions", {}).get("images", [])]}
            if "images" in meta
            else {}
        ),
        "output": str(root),
        "verified": checking,
        "integrity": "pinned" if args.history_sha256 else "self_consistency",
        "source_pinned": bool(args.manifest_sha256),
        **({"passed": meta["status"] != "review_required"} if args.strict else {}),
        "engineering_acceptance": None,
    }
