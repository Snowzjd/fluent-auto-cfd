"""Offline scalar maps and in-plane streamlines from one trusted CFF Case/Data pair."""

from __future__ import annotations

import csv
import math
from contextlib import ExitStack
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..results import document
from . import caseio, cell_stats, field_pair, fields, probe, profiles, section, surfaces
from .figure_export import ExportError, export_options, settings
from .storage import bound, canonical, directory, read_json, signature, staged_output

SCHEMA = "fluent-cell-sections/v1"
MANIFEST = "slice.json"
_DELTA_STATS = ("area_weighted_mean_abs", "area_weighted_rms", "max_abs", "max_abs_cell_id")
_STATS = (
    "field",
    "unit",
    "scope",
    "zone_id",
    "zone",
    "polygons",
    "area_m2",
    "min",
    "min_cell_id",
    "area_weighted_mean",
    "max",
    "max_cell_id",
)


def _settings(args):
    names = list(dict.fromkeys(args.zone or []))
    keys = list(dict.fromkeys(args.field or []))
    fractions = args.fraction or []
    positions = args.position_m or []
    if args.list_fields:
        if (
            keys
            or args.output
            or args.verify
            or args.csv
            or args.streamlines
            or args.profile_at
            or args.overlay
            or args.velocity_phase is not None
            or fractions
            or positions
            or args.axis != "auto"
            or args.limits
            or args.slice_sha256
            or args.viewer
            or args.reference
            or args.reference_sha256
            or args.dpi is not None
            or args.formats
            or not args.plots
        ):
            raise ValueError("--list-fields is read-only. Select only a phase or cell zones for discovery")
        return names, None
    if not (args.output or args.verify):
        raise ValueError("Use --list-fields, a new --output folder or --verify")
    if args.slice_sha256 and not args.verify:
        raise ValueError("--slice-sha256 requires --verify")
    if args.reference_sha256 and not args.reference:
        raise ValueError("--reference-sha256 requires --reference")
    if args.reference and args.streamlines:
        raise ValueError(
            "Use --field speed for speed changes or --overlay for current flow on the difference"
        )
    if not keys and not args.streamlines:
        raise ValueError("Choose at least one --field or --streamlines. See --list-fields")
    if args.viewer and not args.plots:
        raise ValueError("--viewer requires plotting")
    if args.overlay and (args.streamlines or not args.plots):
        raise ValueError("--overlay requires plots and replaces the separate --streamlines image")
    if args.velocity_phase is not None and (not args.overlay or not args.velocity_phase):
        raise ValueError("--velocity-phase requires --overlay and a valid phase")
    if args.streamlines and not args.plots:
        raise ValueError("--streamlines requires plotting")
    if any(not math.isfinite(v) or not 0 < v < 1 for v in fractions):
        raise ValueError("Choose fractions strictly between zero and one")
    if any(not math.isfinite(v) for v in positions):
        raise ValueError("Cut positions must be finite")
    if len(set(fractions + positions)) != len(fractions + positions):
        raise ValueError("Duplicate section positions")
    selected = keys or ["speed"]
    if args.limits and (
        not args.plots
        or len(selected) != 1
        or not all(math.isfinite(v) for v in args.limits)
        or args.limits[0] >= args.limits[1]
        or not math.isfinite(args.limits[1] - args.limits[0])
    ):
        raise ValueError("--range needs one plotted field and finite increasing bounds")
    return names, {
        "zones": names,
        "phase": args.phase or "phase-1",
        "fields": keys,
        "axis": args.axis,
        "fractions": fractions,
        "positions_m": positions,
        "plots": args.plots,
        "figure_export": settings(args.plots, args.dpi, args.formats),
        "streamlines": args.streamlines,
        "overlay": args.overlay,
        "velocity_phase": (args.velocity_phase or args.phase or "phase-1") if args.overlay else None,
        "profiles": profiles.parse(args.profile_at),
        "range": args.limits,
        "csv": args.csv,
        **({"comparison": True} if args.reference else {}),
        **({"viewer": True} if args.viewer else {}),
    }


def _row(key, z, cut, values, areas, valid):
    idx = np.flatnonzero(valid)
    v = values[idx]
    ids = cut["cell_indices"][idx] + 1
    area = areas[idx]
    lo, hi = int(np.argmin(v)), int(np.argmax(v))
    total = math.fsum(area)
    # Normalize both weights and values before reduction, including translated
    # meshes and scalars with a very large or a very small absolute scale.
    scale = float(np.max(np.abs(v))) or 1.0
    mean = scale * math.fsum((v / scale) * (area / total))
    if not math.isfinite(mean) or not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid section measurement")
    result = dict(
        zip(
            _STATS,
            [
                key,
                section.unit(key),
                "zone" if z else "combined",
                z.id if z else None,
                z.name if z else None,
                len(idx),
                total,
                float(v[lo]),
                int(ids[lo]),
                float(mean),
                float(v[hi]),
                int(ids[hi]),
            ],
            strict=True,
        )
    )
    if key.startswith("delta_"):
        stats = cell_stats.moments(v, area)
        extreme = int(np.argmax(np.abs(v)))
        result.update(
            area_weighted_mean_abs=stats["weighted_mean_abs"],
            area_weighted_rms=stats["weighted_rms"],
            max_abs=abs(float(v[extreme])),
            max_abs_cell_id=int(ids[extreme]),
        )
    return result


def _numbers(cut, zones, values, areas):
    for key, vector in values.items():
        valid = np.isfinite(vector)
        yield _row(key, None, cut, vector, areas, valid)
        for z in zones:
            inside = valid & (cut["zone_ids"] == z.id)
            if inside.any():
                yield _row(key, z, cut, vector, areas, inside)


def _cells(writer, index, cut, zones, values, areas, centers, *, tags=()):
    names = {z.id: probe._label(z.name) for z in zones}
    xyz = [None, None, None]
    for k, (cell, z) in enumerate(zip(cut["cell_indices"], cut["zone_ids"], strict=True)):
        for i, a in enumerate(cut["plane_axes"]):
            xyz[a] = centers[k, i]
        if "axis" in cut:
            xyz[cut["axis"]] = cut["position_m"]
        writer.writerow(
            [
                index,
                *tags,
                k + 1,
                int(cell) + 1,
                int(z),
                names[z],
                *xyz,
                areas[k],
                *(v[k] if np.isfinite(v[k]) else "" for v in values.values()),
            ]
        )


def _digest(cut, values, areas, centers):
    digest = sha256()
    for column, kind in [
        (cut["cell_indices"], "<i8"),
        (cut["zone_ids"], "<i8"),
        (areas, "<f8"),
        (centers, "<f8"),
    ]:
        digest.update(np.ascontiguousarray(column, dtype=kind).tobytes())
    for name, column in values.items():
        digest.update(name.encode("ascii") + b"\0")
        valid = np.isfinite(column)
        digest.update(np.packbits(valid).tobytes())
        digest.update(np.ascontiguousarray(column[valid], dtype="<f8").tobytes())
    return digest.hexdigest()


def _view(cut):
    return {
        "cell_indices": np.arange(len(cut["polygons"])),
        "polygons": cut["polygons"],
        "plane_axes": cut["plane_axes"],
        "native_indices": cut["cell_indices"],
        "neighbors": cut.get("neighbors"),
    }


def _draw(root, idx, cut, values, vector, options, phase, velocity=None, *, aliases=None, clock=""):
    from .graphics import _field

    images = []
    notices = []
    view = _view(cut)
    where = f"{'xyz'[cut['axis']]} = {cut['position_m']:.9g} m" if "axis" in cut else "Native 2-D plane"
    requested = options["fields"]
    domain = section.phase_label(phase, aliases or {})
    flow = section.phase_label(velocity, aliases or {})
    where = f"{clock}   |   {where}" if clock else where

    def plot(key, arrows=False, overlay=False):
        title = section.label(key)[1] if not arrows else "Projected streamlines"
        name = f"plane-{idx:03d}-" + ("streamlines" if arrows else key)
        note = f"{domain}   |   {where}. " + (
            "In-plane velocity, seeded on a masked grid." if arrows else "Cell values, no nodal averaging."
        )
        if overlay:
            note = f"{domain}   |   {where}. In-plane velocity from {flow}."
        limits = options["range"] if key == (requested or ["speed"])[0] else None
        if key.startswith("delta_"):
            if overlay:
                note = f"{domain}   |   {where}. Current in-plane flow from {flow}."
            if limits is None:
                largest = float(np.nanmax(np.abs(values[key])))
                if largest:
                    limits = (-largest, largest)
        if limits is None and key == "vof":
            limits = (0.0, 1.0)
        if limits is not None:
            note += " Fixed color scale."
        units = section.unit(key)
        if arrows:
            units = "Total speed [m/s]"
        path = _field(
            root,
            name,
            title,
            units,
            section.label(key)[2],
            view,
            values[key],
            note,
            vector=vector if arrows or overlay else None,
            limits=limits,
        )
        images.append(
            {
                "field": key,
                "streamlines": arrows or overlay,
                "velocity_phase": velocity if overlay else phase if arrows else None,
                "file": path,
                "color_range": list(limits) if limits else None,
            }
        )

    def trace(key, separate):
        try:
            plot(key, arrows=separate, overlay=not separate)
        except ExportError:
            raise
        except ValueError as exc:
            if not str(exc).startswith(("No in-plane flow", "No streamlines resolved")):
                raise
            notices.append(
                f"{section.label(key)[0]}图中未解析到可绘制的速度方向，已省略流线。请检查速度覆盖范围与切面法向。"
            )
            if not separate or key not in requested:
                plot(key)

    for key in requested:
        if velocity:
            trace(key, False)
        else:
            plot(key)
    if options["streamlines"]:
        trace("speed", True)
    return images, notices


def _warnings(rows):
    for row in rows:
        if row["scope"] != "combined":
            continue
        k = row["field"]
        if k == "vof" and (row["min"] < -1e-8 or row["max"] > 1 + 1e-8):
            yield "相体积分数超出物理范围。表中保留原始数值，固定色阶可能掩盖超限。"
        elif k in ("density", "temperature", "saturation_temperature") and row["min"] <= 0:
            yield f"{section.label(k)[0]}出现非正值，请确认模型、材料、有效区域与原生数据。"


def _compare_cut(ref, phase, active, cut, current):
    reference, _ = section.sample(ref, phase, cut, active, False)
    deltas = {}
    columns = {}
    warnings = []
    for key, values in current.items():
        other = reference[key]
        name = "delta_" + key
        deltas[name] = field_pair.difference(values, other)
        columns.update({"current_" + key: values, "reference_" + key: other, name: deltas[name]})
        for side, v in (("当前场", values), ("参考场", other)):
            record = {
                "scope": "combined",
                "field": key,
                "min": float(np.nanmin(v)),
                "max": float(np.nanmax(v)),
            }
            warnings.extend(side + " · " + note for note in _warnings([record]))
    return deltas, columns, warnings


def _build(root, case, data, bundle, options, args):
    info = bundle["case"]
    start = probe._stamp(case), probe._stamp(data)
    keys = list(options["fields"])
    if options["streamlines"] and "speed" not in keys:
        keys.append("speed")
    records = []
    with surfaces._reading(case, data, info) as reader, ExitStack() as stack:
        if options["plots"]:
            stack.enter_context(export_options(**options["figure_export"]))
        phase = section.phase_name(reader, options["phase"])
        domain = section.phase_label(phase, reader.aliases)
        state = bundle["restart"]
        clock = (
            f"t = {state['time_s']:.10g} s, step {state['step']}"
            if info["mode"] == "transient"
            else f"iteration {state['iteration']}"
        )
        zones = section.cell_zones(reader, options["zones"])
        active = section.active_zones(reader, phase, zones, keys, bool(options["zones"]))
        ref, reference = stack.enter_context(
            field_pair.compare(args, bundle, reader, phase, active, options["zones"])
        )
        summary_keys = _STATS
        plot_settings = options
        field_names = keys
        columns = keys
        if reference:
            clock += " minus " + reference["clock"]
            summary_keys = (*_STATS, *_DELTA_STATS)
            field_names = ["delta_" + key for key in keys]
            plot_settings = {**options, "fields": field_names}
            columns = [prefix + key for key in keys for prefix in ("current_", "reference_", "delta_")]
        velocity, moving = section.overlay_zones(reader, options["velocity_phase"], zones, active)
        ranks = dict(active)
        if moving:
            ranks["overlay_velocity"] = moving
        arrays = fields.geometry(case, info)

        def table(name, header):
            file = stack.enter_context((root / name).open("x", encoding="utf-8-sig", newline=""))
            writer = csv.writer(file)
            writer.writerow(header)
            return writer

        summary = table("section-summary.csv", ["section", "axis", "position_m", "phase", *summary_keys])
        cells = (
            table(
                "section-values.csv",
                [
                    "section",
                    "polygon_id",
                    "native_cell_id",
                    "zone_id",
                    "zone",
                    "x_m",
                    "y_m",
                    "z_m",
                    "area_m2",
                    *columns,
                ],
            )
            if options["csv"]
            else None
        )
        if options["profiles"]:
            writers = (
                table("profile-summary.csv", profiles.STATS),
                table("profile-values.csv", [*profiles.COLUMNS, *field_names]),
            )
        cuts = section.sections(
            arrays,
            reader,
            ranks,
            axis=options["axis"],
            fractions=options["fractions"],
            positions=options["positions_m"],
            profile_axes={v["axis"] for v in options["profiles"]},
        )
        for i, cut in enumerate(cuts, 1):
            axis = "xyz"[cut["axis"]] if "axis" in cut else "xy"
            point = cut.get("position_m")
            areas, centers = section.polygon_measures(cut)
            reuse = velocity == phase and active.get("speed") == moving
            values, vector = section.sample(reader, phase, cut, active, options["streamlines"] or reuse)
            if velocity and not reuse:
                _, vector = section.sample(reader, velocity, cut, {"speed": moving}, True)
            if ref is not None:
                values, details, initial_warnings = _compare_cut(ref, phase, active, cut, values)
            else:
                details, initial_warnings = values, []
            rows = list(_numbers(cut, zones, values, areas))
            for row in rows:
                summary.writerow(
                    [
                        i,
                        axis,
                        point,
                        phase,
                        *(probe._label(row[k]) if k == "zone" and row[k] else row[k] for k in summary_keys),
                    ]
                )
            if cells:
                _cells(cells, i, cut, zones, details, areas, centers)
            viewer = None
            if options.get("viewer"):
                from . import section_view

                viewer = f"plane-{i:03d}-view.html"
                section_view.write(
                    root / viewer,
                    cut,
                    zones,
                    areas,
                    centers,
                    details,
                    options,
                    domain,
                    field_pair.clock(bundle),
                    reference,
                )
            del details
            if options["streamlines"] or velocity or (options["profiles"] and options["plots"]):
                cut["neighbors"] = section.neighbors(arrays, cut)
            images, notes = (
                _draw(
                    root,
                    i,
                    cut,
                    values,
                    vector,
                    plot_settings,
                    phase,
                    velocity,
                    aliases=reader.aliases,
                    clock=clock,
                )
                if options["plots"]
                else ([], [])
            )
            notes.extend(initial_warnings)
            notes.extend(_warnings(rows))
            lines = []
            if options["profiles"]:
                lines, issues = profiles.export(
                    root, i, cut, zones, values, domain + "   |   " + clock, options, writers
                )
                notes.extend(issues)
            records.append(
                {
                    "section": i,
                    "axis": axis,
                    "position_m": point,
                    "polygons": len(areas),
                    "unique_cells": len(np.unique(cut["cell_indices"])),
                    **({"viewer": viewer} if viewer else {}),
                    "summary": rows,
                    "images": images,
                    "profiles": lines,
                    "warnings": notes,
                    "measurements_sha256": _digest(cut, values, areas, centers),
                }
            )
            del values, vector, areas, centers, cut
        model = reader.model
    if start != (probe._stamp(case), probe._stamp(data)):
        raise ValueError("Input changed while preparing section output")
    meta = {
        "schema": SCHEMA,
        "solver_started": False,
        "engineering_acceptance": None,
        "status": "review_required" if any(r["warnings"] for r in records) else "measured",
        "source": {
            k: info[k]
            for k in (
                "release",
                "build",
                "dimension",
                "mode",
                "cellCount",
                "geometry_sha256",
                "boundary_sha256",
                "physics_sha256",
            )
        },
        "source_files": bundle["files"],
        "renamed_pair": bundle["renamed_pair"],
        "source_restrictions": info["blocked"],
        "phase": phase,
        "model": model,
        "overlay_velocity_phase": velocity,
        "phase_label": domain,
        "overlay_velocity_label": section.phase_label(velocity, reader.aliases),
        "overlay_velocity_zones": sorted(moving),
        "restart": {
            k: bundle["restart"][k]
            for k in (("iteration", "step", "time_s") if info["mode"] == "transient" else ("iteration",))
        },
        "selection": options,
        **({"reference": reference} if reference else {}),
        "sections": records,
        "limits": [
            "Native cell values on planar polygon intersections. No nodal interpolation.",
            "Weights are cut areas, including in a meridional 2-D view. They are not volume or mass weights.",
            "Streamlines use projected velocities on a masked grid and are not 3-D pathlines.",
            "Active areas can differ between quantities. Consult zone rows for coverage.",
        ],
    }
    _html(root / "index.html", meta)
    meta["files"] = {p.name: signature(p) for p in sorted(root.iterdir())}
    document(root / MANIFEST, meta)
    return meta


def _html(path, meta):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        emit = file.write
        emit("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fluent · 原生单元截面</title>
<style>
*{box-sizing:border-box}body{background:#eef4f5;color:#142f43;font:16px/1.6 'Segoe UI','Microsoft YaHei',sans-serif;margin:0}
main{width:min(1180px,95%);margin:auto;padding:26px 0}header,article{border:1px solid #d7e5e8;background:white;border-radius:10px;padding:20px 24px;margin-bottom:18px}
header{border-top:5px solid #08756b}h1,h2,p{margin:0 0 8px}h1{font-size:27px}h2{font-size:20px}
p{color:#435c6d}.warn{border-left:3px solid #aa6a28;background:#fff4e2;padding:8px 12px;color:#72410c}
a,summary{color:#00675f;font-weight:600;text-underline-offset:3px;cursor:pointer}summary{margin:14px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:14px}
figure{min-width:0;margin:16px 0 0;padding:10px;border:1px solid #dbe7e9;border-radius:6px}
figcaption{font-size:15px}img{width:100%;display:block;margin-top:8px}
.wide{overflow:auto}table{width:100%;border-collapse:collapse}th,td{text-align:right;white-space:nowrap;padding:7px 9px;border-bottom:1px solid #e1ebee;font-variant-numeric:tabular-nums;font-size:14px}
th{background:#eef6f7}td:first-child,th:first-child{text-align:left}
@media print{figure,header,table{break-inside:avoid}.grid{display:block}img{max-height:70vh;object-fit:contain}}
</style><main><header><h1>原生单元截面</h1>""")
        r = meta["restart"]
        clock = (
            f"瞬态 · 第 {r['step']} 步 · {r['time_s']:.10g} s"
            if "step" in r
            else f"稳态 · 迭代 {r['iteration']}"
        )
        emit(
            f"<p>{clock}　{escape(meta['phase_label'])}　{len(meta['sections'])} 个截面　{escape(meta['status'])}</p>"
        )
        if ref := meta.get("reference"):
            emit(
                f"<p><b>变化量为当前场减参考场。</b>参考场 {escape(ref['clock'])}。同网格按原生单元号配对。速度大小变化是两个速率之差。叠加流线取当前场。</p>"
            )
        links = [("section-summary.csv", "截面统计"), (MANIFEST, "输入与校验清单")]
        if meta["selection"]["profiles"]:
            links.extend([("profile-summary.csv", "沿线统计"), ("profile-values.csv", "逐区间明细")])
            emit("<p>沿线剖面按原生单元的实际相交长度加权。没有有效值的区间留空。</p>")
        if meta["selection"]["csv"]:
            links.append(("section-values.csv", "逐多边形数据"))
        emit("<p>" + "　".join(f'<a href="{p}">{v}</a>' for p, v in links) + "</p>")
        emit("<p>按每项数据实际覆盖的截面面积加权。空白表示未覆盖，未做节点插值。点击场图可查看原图。</p>")
        if meta["source"]["dimension"] == 2:
            emit("<p>二维按原生平面面积统计。轴对称工况采用子午面面积，不含旋转体积权重。</p>")
        if meta["selection"]["streamlines"]:
            emit("<p>流线方向来自面内速度投影，背景色表示完整速度大小。仅代表该时刻的面内趋势。</p>")
        if meta["overlay_velocity_phase"]:
            emit(
                f"<p>颜色表示所选物理量。叠加的面内流线取自 {escape(meta['overlay_velocity_label'])}，只在两种数据共同覆盖的区域绘制。</p>"
            )
        if "mass_transfer_raw" in meta["selection"]["fields"]:
            emit('<p class="warn">原始传质场沿用存储值。单位、正负和相间方向需按模型另行复核。</p>')
        if meta["source_restrictions"]:
            emit('<p class="warn">该输入有续算限制，本页仅展示保存的场数据。详见输入清单。</p>')
        emit("</header>")

        def table(rows):
            emit(
                '<div class="wide"><table><tr><th>范围</th><th>物理量</th><th>单位</th><th>有效面积 (m²)</th><th>面积加权平均</th><th>最小</th><th>最大</th></tr>'
            )
            for row in rows:
                name = escape(row["zone"]) if row["zone"] is not None else "所选区域"
                unit = "原始值" if row["unit"] == "raw" else escape(row["unit"])
                emit(f"<tr><td>{name}</td><td>{section.label(row['field'])[0]}</td><td>{unit}</td>")
                for key in ("area_m2", "area_weighted_mean", "min", "max"):
                    emit(f"<td>{row[key]:.8g}</td>")
                emit("</tr>")
            emit("</table></div>")

        for entry in meta["sections"]:
            where = (
                "二维原始平面"
                if entry["axis"] == "xy"
                else f"{entry['axis'].upper()} = {entry['position_m']:.10g} m"
            )
            emit(f"<article><h2>{entry['section']:02d}　{where}</h2>")
            emit(f"<p>{entry['unique_cells']:,} 个原生单元 · {entry['polygons']:,} 个截面多边形</p>")
            if "viewer" in entry:
                emit(
                    f'<p><a href="{entry["viewer"]}">交互查看截面 · 定位单元、切换字段和等比例缩放</a></p>'
                )
            for warning in entry["warnings"]:
                emit(f'<p class="warn">{escape(warning)}</p>')
            table([row for row in entry["summary"] if row["scope"] == "combined"])
            if meta.get("reference"):
                for row in entry["summary"]:
                    if row["scope"] == "combined":
                        emit(
                            f"<p>{section.label(row['field'])[0]}　面积加权平均绝对值 {row['area_weighted_mean_abs']:.8g}　均方根 {row['area_weighted_rms']:.8g}　最大绝对值 {row['max_abs']:.8g}（单元 #{row['max_abs_cell_id']}）</p>"
                        )
            emit("<details><summary>按单元区查看</summary>")
            table([row for row in entry["summary"] if row["scope"] == "zone"])
            emit('</details><div class="grid">')
            for image in entry["images"]:
                title = section.label(image["field"])[0]
                if image["streamlines"]:
                    title += " · 面内流线"
                if image["color_range"]:
                    title += " · 固定色阶"
                p = image["file"]
                links = "　".join(
                    f'<a href="{p[:-3]}{ext}">{ext.upper()}</a>'
                    for ext in ["png", *meta["selection"]["figure_export"]["formats"]]
                )
                emit(
                    f'<figure><figcaption>{title}　{links}</figcaption><a href="{p}"><img src="{p}" alt="{title}" loading="lazy"></a></figure>'
                )
            emit("</div>")
            profiles.html(emit, entry["profiles"], meta["selection"]["figure_export"])
            emit("</article>")
        emit("</main></html>\n")


def run(args):
    names, options = _settings(args)
    case, data = args.case, args.data
    if data is None:
        raise ValueError("Section data requires a matching .cas.h5 and .dat.h5 pair")
    if not (case.name.lower().endswith(".cas.h5") and data.name.lower().endswith(".dat.h5")):
        raise ValueError("Use a .cas.h5 and .dat.h5 pair for sections")
    stamps = probe._stamp(case), probe._stamp(data)
    strict = bool(options or args.strict or args.sha256_case or args.sha256_data)
    if strict:
        bundle = caseio.inspect(
            case,
            data,
            allow_renamed=args.allow_renamed_pair,
            sha256_case=args.sha256_case,
            sha256_data=args.sha256_data,
        )
    else:
        bundle = caseio.metadata(case, data, allow_renamed=args.allow_renamed_pair)
    if options is None:
        with surfaces._reading(case, data, bundle["case"]) as reader:
            result = section.catalog(reader, names, args.phase)
        if stamps != (probe._stamp(case), probe._stamp(data)):
            raise ValueError("Inputs changed during discovery")
        return {
            "status": "listed",
            "solver_started": False,
            "input_check": "full" if strict else "metadata_only",
            "mode": bundle["case"]["mode"],
            "cell_fields": result,
        }
    checking = args.verify is not None
    with ExitStack() as stack:
        if checking:
            root = directory(args.verify.resolve())
            manifest = bound(root, MANIFEST)
            digest = signature(manifest, args.slice_sha256)
            original = read_json(manifest)
            if original.get("schema") != SCHEMA or original.get("selection") != options:
                raise ValueError("Expected the same source pair and section options for --verify")
            stage = Path(stack.enter_context(TemporaryDirectory(prefix="cfd-slice-")))
        else:
            root = args.output.resolve()
            stage = stack.enter_context(staged_output(args.output, MANIFEST))
        meta = _build(stage, case, data, bundle, options, args)
        if stamps != (probe._stamp(case), probe._stamp(data)):
            raise ValueError("Input changed during export")
        if checking:
            if canonical(meta) != canonical(original):
                raise ValueError(
                    "Section report cannot be reproduced with these inputs and plot environment"
                )
            if {p.name for p in root.iterdir()} != {MANIFEST, *meta["files"]}:
                raise ValueError("Unexpected section inventory")
            for name, expected in meta["files"].items():
                signature(bound(root, name), expected)
            signature(manifest, digest)
        else:
            digest = signature(stage / MANIFEST)
    return {
        "status": meta["status"],
        "solver_started": False,
        "engineering_acceptance": None,
        "phase": meta["phase"],
        "overlay_velocity_phase": meta["overlay_velocity_phase"],
        "output": str(root),
        "slice_sha256": digest,
        **({"reference": meta["reference"]} if "reference" in meta else {}),
        "verified": checking,
        "integrity": "pinned" if args.slice_sha256 else "self_consistency",
        "sections": [
            {k: r[k] for k in ("axis", "position_m", "unique_cells", "warnings")}
            | {
                **({"viewer": r["viewer"]} if "viewer" in r else {}),
                "images": len(r["images"])
                + sum("file" in metric for profile in r["profiles"] for metric in profile["summary"]),
                "profiles": r["profiles"],
                "summary": [v for v in r["summary"] if v["scope"] == "combined"],
            }
            for r in meta["sections"]
        ],
        **({"passed": meta["status"] != "review_required"} if args.strict else {}),
    }
