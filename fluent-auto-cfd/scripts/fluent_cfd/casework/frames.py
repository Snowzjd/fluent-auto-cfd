"""Offline, fixed-geometry field histories with comparable time and color axes."""

from __future__ import annotations

import csv
import math
from contextlib import ExitStack
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..results import document
from . import caseio, fields, history, probe, section, slices, surfaces
from .figure_export import ExportError, export_options, settings
from .storage import bound, canonical, directory, read_json, signature, staged_output

SCHEMA = "fluent-section-history/v1"
MANIFEST = "frames.json"


def _options(args):
    if args.frames_sha256 and not args.verify:
        raise ValueError("--frames-sha256 requires --verify")
    if args.every < 1:
        raise ValueError("Choose a positive saved-frame stride")
    if args.fraction is not None and not 0 < args.fraction < 1:
        raise ValueError("Choose a fraction between zero and one")
    if args.position_m is not None and (args.axis == "auto" or not math.isfinite(args.position_m)):
        raise ValueError("--position-m requires a finite position and a specified --axis")
    if args.limits and (
        not all(math.isfinite(v) for v in args.limits)
        or args.limits[0] >= args.limits[1]
        or not math.isfinite(args.limits[1] - args.limits[0])
    ):
        raise ValueError("Choose finite increasing bounds for --range")
    if args.velocity_phase is not None and (not args.streamlines or not args.velocity_phase):
        raise ValueError("--velocity-phase requires --streamlines")
    if args.field not in section.FIELDS:
        raise ValueError("Choose one native cell field from case slice --list-fields")
    return {
        "phase": args.phase,
        "zones": list(dict.fromkeys(args.zone or [])),
        "field": args.field,
        "velocity_phase": (args.velocity_phase or args.phase) if args.streamlines else None,
        "axis": args.axis,
        "fraction": args.fraction,
        "position_m": args.position_m,
        "csv": args.csv,
        "every": args.every,
        "range": args.limits,
        "data_range": args.data_range,
        "figure_export": settings(True, args.dpi, args.formats),
    }


def _source(case, data, *, strict, allow_renamed):
    if not case.name.lower().endswith(".cas.h5") or not data.name.lower().endswith(".dat.h5"):
        raise ValueError("Each frame needs a matching .cas.h5 / .dat.h5 pair")
    if strict:
        return caseio.inspect(case, data, clock_details=True, allow_renamed=allow_renamed)
    return caseio.metadata(case, data, allow_renamed=allow_renamed)


def _selection(reader, opts):
    key = opts["field"]
    phase = section.phase_name(reader, opts["phase"])
    zones = section.cell_zones(reader, opts["zones"])
    primary = section.active_zones(reader, phase, zones, [key], bool(opts["zones"]))
    velocity, moving = section.overlay_zones(reader, opts["velocity_phase"], zones, primary)
    return zones, {
        "phase": phase,
        "velocity_phase": velocity,
        "phase_label": section.phase_label(phase, reader.aliases),
        "velocity_label": section.phase_label(velocity, reader.aliases),
        "scalar_zones": sorted(primary[key]),
        "velocity_zones": sorted(moving),
        "components": list(reader.components),
        "model": reader.model,
        "zones": [[z.id, z.name, z.kind, z.lo, z.hi] for z in zones],
    }


def _geometry(case, info, reader, selected, opts):
    arrays = fields.geometry(case, info)
    active = {opts["field"]: set(selected["scalar_zones"])}
    if selected["velocity_phase"]:
        active["overlay_velocity"] = set(selected["velocity_zones"])
    (cut,) = section.sections(
        arrays,
        reader,
        active,
        axis=opts["axis"],
        positions=[] if opts["position_m"] is None else [opts["position_m"]],
        fractions=[] if opts["fraction"] is None else [opts["fraction"]],
    )
    if selected["velocity_phase"]:
        cut["neighbors"] = section.neighbors(arrays, cut)
    areas, centers = section.polygon_measures(cut)
    return cut, areas, centers


def _read_values(reader, key, cut, selected):
    speed_phase = selected["velocity_phase"]
    phase = selected["phase"]
    active = {key: set(selected["scalar_zones"])}
    same = phase == speed_phase
    if same:
        active["speed"] = set(selected["velocity_zones"])
    scalars, velocity = section.sample(reader, phase, cut, active, same)
    if speed_phase and not same:
        _, velocity = section.sample(
            reader, speed_phase, cut, {"speed": set(selected["velocity_zones"])}, True
        )
    return scalars[key], velocity


def _limits(entries, opts):
    lo = min(e["summary"]["min"] for e in entries)
    hi = max(e["summary"]["max"] for e in entries)
    if opts["range"]:
        span = opts["range"]
        kind = "specified"
    elif opts["field"] == "vof" and not opts["data_range"]:
        span = [0.0, 1.0]
        kind = "fraction"
    elif hi == lo or (
        not opts["data_range"] and hi - lo <= 128 * np.finfo(float).eps * max(abs(lo), abs(hi))
    ):
        # Each field is uniform within roundoff. There is no meaningful
        # color difference to show. Preserve the original extrema in tables.
        span = None
        kind = "constant" if lo == hi else "roundoff"
    elif not opts["data_range"] and section.label(opts["field"])[2] == "coolwarm" and lo < 0 < hi:
        v = max(-lo, hi)
        span = [-v, v]
        kind = "zero_centered"
    else:
        span = [lo, hi]
        kind = "data"
    return {"kind": kind, "range": span, "min": lo, "max": hi}


def _render(stage, cache, meta, cut):
    from .cloud import _field
    from .trends import _line_plot

    opts = meta["selection"]
    key = opts["field"]
    chosen = meta["coverage"]
    labels = section.label(key)
    unit = section.unit(key)
    entries = meta["frames"]
    transient = meta["axis"] == "time_s"
    view = slices._view(cut)
    where = f"{meta['normal']} = {meta['position_m']:.9g} m" if meta["normal"] != "xy" else "native 2-D"
    for i, s in enumerate(entries, 1):
        payload = np.load(cache / f"{i}.npy", allow_pickle=False)
        vector = payload[:, 1:] if chosen["velocity_phase"] else None
        clock = (
            f"t = {s['time_s']:.10g} s, step {s['step']}" if transient else f"iteration {s['iteration']}"
        )
        note = f"{chosen['phase_label']}   |   {clock}   |   {where}"
        arguments = (stage, f"frame-{i:04d}", labels[1], unit, labels[2], view, payload[:, 0])
        extra = (
            f". In-plane velocity from {chosen['velocity_label']}."
            if vector is not None
            else ". Native cell values."
        )
        limits = meta["scale"]["range"]
        try:
            name = _field(*arguments, note + extra, vector=vector, limits=limits)
        except ExportError:
            raise
        except ValueError as exc:
            if vector is None or not str(exc).startswith(("No in-plane flow", "No streamlines resolved")):
                raise
            s["warnings"].append("此时刻未解析到可绘制的面内流动，仅显示标量。")
            name = _field(*arguments, note + ". No projected flow resolved.", limits=limits)
            vector = None
        s.update(image=name, streamlines=vector is not None)
    quantities = {"Area-weighted mean": "area_weighted_mean", "Minimum": "min", "Maximum": "max"}
    meta["trend"] = _line_plot(
        stage / "section-history.png",
        labels[1] + " on the selected section",
        f"{chosen['phase_label']}   |   {where}. Only selected saved samples are shown. Lines are visual guides.",
        [e[meta["axis"]] for e in entries],
        {label: [e["summary"][k] for e in entries] for label, k in quantities.items()},
        xlabel="Physical time [s]" if transient else "Solver iteration",
        ylabel=unit,
        contiguous=False,
    )


def _build(stage, args, opts):
    all_frames, source, lock = history._inputs(args)
    key = opts["field"]
    cases, reused = {}, set()
    before = {p: probe._stamp(p) for c, d, _, _ in all_frames for p in (c, d)}
    baseline = coverage = last_clock = None
    restrictions = set()
    entries = []
    inventory = []
    with ExitStack() as stack:
        cache = Path(stack.enter_context(TemporaryDirectory(prefix=".section-", dir=stage)))

        def table(name, header):
            dest = stack.enter_context((stage / name).open("x", encoding="utf-8-sig", newline=""))
            writer = csv.writer(dest)
            writer.writerow(header)
            return writer

        times = ["frame", "iteration", "step", "time_s"]
        summary = table("frame-summary.csv", [*times, "phase", *slices._STATS])
        cells = (
            table(
                "frame-values.csv",
                [
                    *times,
                    "polygon_id",
                    "native_cell_id",
                    "zone_id",
                    "zone",
                    "x_m",
                    "y_m",
                    "z_m",
                    "area_m2",
                    key,
                ],
            )
            if opts["csv"]
            else None
        )
        for index, frame in enumerate(all_frames):
            case, data, _, label = frame
            result, common, stamp = history._snapshot(
                frame, lock, args.allow_renamed_pair, cases, reused, _source
            )
            info = result["case"]
            if baseline is None:
                baseline = common
            elif baseline != common:
                changed = ", ".join(k for k in baseline if baseline[k] != common[k])
                raise ValueError(f"{label}: incompatible snapshot ({changed})")
            restrictions.update(info.get("blocked", ()))
            clock = history._clock(result["restart"], last_clock, info["mode"])
            last_clock = clock
            chosen = index % opts["every"] == 0 or index + 1 == len(all_frames)
            inventory.append({**stamp, **clock, "selected": chosen})
            if not chosen:
                continue
            with surfaces._reading(case, data, info) as reader:
                zones, observed = _selection(reader, opts)
                if coverage is None:
                    coverage = observed
                    cut, areas, centers = _geometry(case, info, reader, coverage, opts)
                elif observed != coverage:
                    raise ValueError(f"{label}: cell inventory, field coverage or velocity domain changed")
                values, vel = _read_values(reader, key, cut, coverage)
            subset = {key: values}
            rows = list(slices._numbers(cut, zones, subset, areas))
            frame_number = len(entries) + 1
            tags = (clock["iteration"], clock["step"], clock["time_s"])
            for row in rows:
                summary.writerow(
                    [
                        frame_number,
                        *tags,
                        coverage["phase"],
                        *(
                            probe._label(row[k]) if k == "zone" and row[k] else row[k]
                            for k in slices._STATS
                        ),
                    ]
                )
            if cells:
                slices._cells(cells, frame_number, cut, zones, subset, areas, centers, tags=tags)
            payload = values[:, None] if vel is None else np.column_stack([values, vel])
            with (cache / f"{frame_number}.npy").open("xb") as dest:
                np.save(dest, payload, allow_pickle=False)
            entries.append(
                {
                    "frame": frame_number,
                    "source_frame": label,
                    "iteration": clock["iteration"],
                    "step": clock["step"],
                    "time_s": clock["time_s"],
                    "summary": rows[0],
                    "measurements_sha256": slices._digest(cut, subset, areas, centers),
                    "warnings": list(slices._warnings(rows)),
                }
            )
            del payload, subset, values, vel
        meta = {
            "schema": SCHEMA,
            "source": source,
            "source_restrictions": sorted(restrictions),
            "selection": opts,
            "coverage": coverage,
            "inventory": inventory,
            "frames": entries,
            "common": baseline,
            "solver_started": False,
            "engineering_acceptance": None,
            "axis": "time_s" if baseline["mode"] == "transient" else "iteration",
            "normal": "xyz"[cut["axis"]] if "axis" in cut else "xy",
            "position_m": cut.get("position_m"),
            "polygons": len(areas),
            "unique_cells": len(np.unique(cut["cell_indices"])),
            "scale": _limits(entries, opts),
            "limits": [
                "One fixed geometry, one scalar phase and one plane. Native values without nodal smoothing.",
                "Only saved frames, no time interpolation. A frame interval is not the solver step size.",
                "Agreement of independent files does not establish restart lineage or engineering accuracy.",
            ],
        }
        from . import time_stats

        if request := time_stats.request(args):
            stats = time_stats.Statistics(meta["axis"], [e[meta["axis"]] for e in entries], request)
            rows = {
                m: stats.row([e["summary"][m] for e in entries])
                for m in ("area_weighted_mean", "min", "max")
            }
            meta["statistics"] = {**stats.metadata(), "values": rows}
            time_stats.export(
                stage,
                stats,
                ["field", "unit", "metric", "phase"],
                (((key, section.unit(key), m, coverage["phase"]), r) for m, r in rows.items()),
            )
        with export_options(**opts["figure_export"]):
            _render(stage, cache, meta, cut)
    for case in reused:
        signature(case, cases[case][0])
    if any(probe._stamp(p) != stamp for p, stamp in before.items()):
        raise ValueError("Input changed while sampling the field series")
    if args.archive:
        signature(bound(args.archive.resolve(), "case-manifest.json"), source["manifest_sha256"])
    if source["type"] == "directory":
        from .catalog import check_selection

        check_selection(args.series_dir, source)
    if source["status"] == "review_required" or any(e["warnings"] for e in entries):
        meta["status"] = "review_required"
    else:
        meta["status"] = "recorded"
    _html(stage / "index.html", meta)
    meta["files"] = {p.name: signature(p) for p in sorted(stage.iterdir())}
    document(stage / MANIFEST, meta)
    return meta


def run(args):
    opts = _options(args)
    checking = args.verify is not None
    with ExitStack() as stack:
        if checking:
            root = directory(args.verify.resolve())
            proof = bound(root, MANIFEST)
            digest = signature(proof, args.frames_sha256)
            original = read_json(proof)
            if original.get("schema") != SCHEMA or original.get("selection") != opts:
                raise ValueError("Verify with the same section selection, phase and plot settings")
            stage = Path(stack.enter_context(TemporaryDirectory(prefix="cfd-frames-")))
        else:
            root = args.output.resolve()
            if args.archive and root.is_relative_to(args.archive.resolve()):
                raise ValueError("Choose a new field history folder outside the run archive")
            stage = stack.enter_context(staged_output(args.output, MANIFEST))
        meta = _build(stage, args, opts)
        if checking:
            if canonical(meta) != canonical(original):
                raise ValueError(
                    "Field series cannot be reproduced with these sources and plot environment"
                )
            if {p.name for p in root.iterdir()} != {MANIFEST, *meta["files"]}:
                raise ValueError("Unexpected field history inventory")
            for name, sha in meta["files"].items():
                signature(bound(root, name), sha)
            signature(proof, digest)
        else:
            digest = signature(stage / MANIFEST)
    return {
        "status": meta["status"],
        "solver_started": False,
        "engineering_acceptance": None,
        "verified": checking,
        "frames_sha256": digest,
        "source_status": meta["source"]["status"],
        "source_pinned": bool(args.manifest_sha256),
        "integrity": "pinned" if args.frames_sha256 else "self_consistency",
        "field": opts["field"],
        "phase": meta["coverage"]["phase"],
        "axis": meta["axis"],
        "normal": meta["normal"],
        "position_m": meta["position_m"],
        "selected_frames": len(meta["frames"]),
        **({"statistics": meta["statistics"]} if "statistics" in meta else {}),
        "available_frames": len(meta["inventory"]),
        "scale": meta["scale"],
        "output": str(root),
        "index": str(root / "index.html"),
        **({"passed": meta["status"] != "review_required"} if args.strict else {}),
    }


_LAYOUT = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fluent · 截面随时间变化</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;color:#14314a;background:#eff4f6;margin:0}
main{width:min(1120px,95%);margin:20px auto}header,article,section,nav{background:white;border-radius:12px;border:1px solid #d5e2e7;padding:16px 22px;margin-bottom:12px}
header{border-top:4px solid #08796f}h1{font-size:24px}h2{font-size:18px}h1,h2,p{margin:0 0 5px}p{color:#485f73}
img{display:block;width:100%;height:auto;object-fit:contain;max-height:68vh}a{color:#00695f;text-underline-offset:3px}
nav:not([hidden]){display:flex;align-items:center;gap:12px;flex-wrap:wrap;position:sticky;top:0;z-index:1;border-color:#b1cdd1;padding:10px 20px}
button{font:inherit;border:1px solid #a4c4ce;cursor:pointer;background:white;border-radius:6px;padding:4px 11px;color:#095d61}
button:disabled{color:#899aa5;cursor:default}button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid #da8438;outline-offset:3px}
input{accent-color:#00796b;flex:1;min-width:min(210px,100%)}output{font-variant-numeric:tabular-nums;font-weight:600}
#play{color:white;background:#00756d;border-color:#00756d}.warn{color:#863d11;background:#fff4de;padding:6px 9px;border-left:4px solid #bf6b19}
.links{display:flex;flex-wrap:wrap;gap:8px 17px;font-size:15px}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(175px,100%),1fr));margin:8px auto;gap:9px}
dt{color:#476075;font-size:14px}dd{font-size:18px;font-weight:600;font-variant-numeric:tabular-nums;margin:0}
@media(max-width:580px){main{width:96%;margin:8px auto}header,article,section,nav:not([hidden]){padding:11px 13px}h1{font-size:21px}nav:not([hidden]){gap:7px}button{font-size:14px;padding:4px 6px}dl{grid-template-columns:1fr 1fr}dd{font-size:15px}input{order:5;flex-basis:100%}}
@media print{nav:not([hidden]){display:none}article[hidden]{display:block}article,section{break-inside:avoid}body{background:white}}
</style><main>"""
_CONTROLS = """<script>
(() => {
  const byId = id => document.getElementById(id);
  const slides = Array.from(document.querySelectorAll('article'));
  if (slides.length < 2) return;
  const bar = byId('seek'), back = byId('prev'), next = byId('next'), play = byId('play');
  const last = slides.length - 1;
  let index = 0, timer = null;
  const stop = () => {
    window.clearInterval(timer);
    timer = null;
    play.textContent = '等间隔浏览';
    play.setAttribute('aria-pressed', 'false');
  };
  const show = i => {
    index = Math.min(last, Math.max(0, i));
    slides.forEach((slide, n) => {slide.hidden = n !== index;});
    const image = slides[index].querySelector('img');
    image.loading = 'eager';
    bar.value = index;
    back.disabled = index === 0;
    next.disabled = index === last;
    byId('position').textContent = (index + 1) + ' / ' + slides.length;
    bar.setAttribute('aria-valuetext', slides[index].querySelector('h2').textContent);
    if (index === last) stop();
  };
  bar.max = last;
  bar.oninput = () => {stop(); show(Number(bar.value));};
  next.onclick = () => {stop(); show(index + 1);};
  back.onclick = () => {stop(); show(index - 1);};
  play.onclick = () => {
    if (timer !== null) {stop(); return;}
    if (index === last) show(0);
    play.textContent = '暂停浏览';
    play.setAttribute('aria-pressed', 'true');
    timer = window.setInterval(() => show(index + 1), 950);
  };
  document.addEventListener('visibilitychange', () => {if (document.hidden) stop();});
  byId('tools').hidden = false;
  show(0);
})();
</script></main></html>
"""


def _html(path, meta):
    opts = meta["selection"]
    key = opts["field"]
    scalar = section.label(key)[0]
    unit = "原始值" if section.unit(key) == "raw" else escape(section.unit(key))
    transient = meta["axis"] == "time_s"
    rows = meta["frames"]
    scale = meta["scale"]
    limits = scale["range"]
    phase = escape(meta["coverage"]["phase_label"])
    where = (
        "二维原始平面"
        if meta["normal"] == "xy"
        else f"{meta['normal'].upper()} = {meta['position_m']:.10g} m"
    )

    def links(img):
        return "".join(
            f'<a href="{img[:-3]}{ext}" download>{ext.upper()}</a>'
            for ext in ["png", *opts["figure_export"]["formats"]]
        )

    with path.open("x", encoding="utf-8", newline="\n") as dest:
        emit = dest.write
        emit(_LAYOUT)
        emit(f"<header><h1>{scalar} · {'瞬态保存时刻' if transient else '稳态迭代进程'}</h1>")
        emit(
            f"<p>{phase}　{where}　从 {len(meta['inventory'])} 个保存点选取 {len(rows)} 个　{meta['unique_cells']:,} 个原生单元</p>"
        )
        if limits:
            emit(f"<p>统一色阶 {limits[0]:.8g} 至 {limits[1]:.8g} {unit}。表中数值保留原始范围。</p>")
        else:
            emit("<p>整体变化为零或仅达到浮点舍入量级，使用单色显示。</p>")
        if "statistics" in meta:
            from . import time_stats

            emit(
                "<p>以下统计只采用所选帧的截面面积加权平均。原生单元最小值、最大值的逐帧统计也收入表内。</p>"
            )
            emit(time_stats.caption(meta["statistics"]))
            emit(time_stats.summary(meta["statistics"]["values"]["area_weighted_mean"], section.unit(key)))
        if meta["coverage"]["velocity_phase"]:
            emit(
                f"<p>面内流线取自 {escape(meta['coverage']['velocity_label'])}。颜色始终表示{scalar}。</p>"
            )
        if key == "mass_transfer_raw":
            emit('<p class="warn">原始传质场未经模型、单位和相间方向复核，不能直接解释成净相变速率。</p>')
        if meta["source"]["status"] in ("review_required", "paused"):
            flag = "需要复核" if meta["source"]["status"] == "review_required" else "已暂停"
            emit(f'<p class="warn">原始归档{flag}。此页只包括已保存的记录。</p>')
        elif meta["source"]["type"] == "directory":
            emit("<p>目录中的独立文件按保存时钟排列。已核对模型、网格与边界，续算关系需另核实。</p>")
        elif meta["source"]["type"] == "ordered_pairs":
            emit("<p>按所给文件顺序核对。相同的模型、网格与边界无法单独证明续算关系。</p>")
        emit("<p>只显示保存点，不补算中间时刻。浏览间隔与物理时间无关。面积加权使用实际截面面积。</p>")
        emit(
            '<div class="links"><a href="frame-summary.csv">逐帧统计</a><a href="frames.json">输入与校验清单</a><a href="#history">截面趋势</a>'
        )
        if opts["csv"]:
            emit('<a href="frame-values.csv">原始单元明细</a>')
        emit(
            '</div></header><nav hidden id="tools" aria-label="切换保存点"><button id="prev">前一帧</button><button id="next">后一帧</button>'
        )
        emit(
            '<input aria-label="选择保存点" type="range" min="0" step="1" id="seek"><output id="position" aria-live="polite"></output><button id="play" aria-pressed="false">等间隔浏览</button></nav>'
        )
        for row in rows:
            s = row["summary"]
            caption = f"迭代号 {row['iteration']:,}"
            if transient:
                caption = f"流动时间 {row['time_s']:.12g} s · 第 {row['step']:,} 步　" + caption
            emit(f"<article><h2>{caption}</h2>")
            for note in row["warnings"]:
                emit(f'<p class="warn">{escape(note)}</p>')
            emit("<dl>")
            for label, k in [
                ("面积加权平均", "area_weighted_mean"),
                ("最小", "min"),
                ("最大", "max"),
                ("有效面积", "area_m2"),
            ]:
                emit(f"<div><dt>{label}</dt><dd>{s[k]:.8g} {'m²' if k == 'area_m2' else unit}</dd></div>")
            img = row["image"]
            emit(
                f'</dl><a href="{img}"><img src="{img}" alt="{scalar} {caption}" loading="lazy"></a><div class="links">{links(img)}</div></article>'
            )
        img = meta["trend"]
        emit(
            f'<section id="history"><h2>截面极值与面积加权平均</h2><a href="{img}"><img src="{img}" loading="lazy" alt="截面统计随保存点变化"></a><div class="links">{links(img)}</div></section>'
        )
        emit(_CONTROLS)
