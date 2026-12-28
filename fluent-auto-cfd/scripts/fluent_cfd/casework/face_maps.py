"""Offline maps and per-face measurements. The same reductions also feed case probe."""

from __future__ import annotations

import csv
import math
from contextlib import ExitStack
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..results import document
from . import caseio, face_plots, probe, section, surfaces
from .figure_export import export_options, settings
from .storage import bound, canonical, directory, read_json, signature, staged_output

_SCHEMA = "fluent-face-maps/v1"
_RECEIPT = "faces.json"
_NAMES = {"edges": "原生二维面段", "polygons": "平面面元投影", "centers": "三向面心投影"}
_SOURCES = {"native": "原生面值", "c0": "C0 邻元投影", "c1": "C1 邻元投影"}


def _settings(args):
    if args.faces_sha256 and not args.verify:
        raise ValueError("--faces-sha256 requires --verify")
    if args.data is None or not (
        args.case.name.lower().endswith(".cas.h5") and args.data.name.lower().endswith(".dat.h5")
    ):
        raise ValueError("Face maps require a .cas.h5 and .dat.h5 pair")
    fields = list(dict.fromkeys(args.field))
    if set(fields) - set(surfaces._KEYS):
        raise ValueError("Unknown face quantity. Use case probe --list-fields")
    if args.limits and (
        len(fields) != 1
        or not all(math.isfinite(v) for v in args.limits)
        or not math.isfinite(args.limits[1] - args.limits[0])
        or args.limits[0] >= args.limits[1]
    ):
        raise ValueError("Choose one field with finite increasing limits for --range")
    return {
        "zones": list(dict.fromkeys(args.zone)),
        "fields": fields,
        "phase": args.phase,
        "source": args.source,
        "range": args.limits,
        "viewer": args.viewer,
        "distribution": args.distribution,
        "csv": args.csv,
        "figure_export": settings(True, args.dpi, args.formats),
    }


def _read_zone(reader, zone, phase, opts):
    """Hold only the current zone. Keep per-face arrays out of JSON, never the complete volume mesh."""
    columns = {
        k: [] for k in ("ids", "c0", "c1", "centers", "measure", "counts", "vertices", *opts["fields"])
    }

    def block(ids, c0, c1, centers, measure, counts, vertices, values):
        for key, vec in zip(
            columns, (ids, c0, c1, centers, measure, counts, vertices, *values.values()), strict=True
        ):
            if vec is not None:
                columns[key].append(vec)

    summary = surfaces._reduce(
        reader, zone, phase, opts["source"], opts["fields"], False, None, None, on_block=block
    )
    data = {}
    for key, parts in columns.items():
        data[key] = None if not parts else parts[0] if len(parts) == 1 else np.concatenate(parts)
        parts.clear()
    if len(data["ids"]) != zone.count or data["ids"][0] != zone.lo or not np.all(np.diff(data["ids"]) == 1):
        raise ValueError("Inconsistent native face inventory")
    return data, summary


def _values(path, field_names, cols):
    length = cols["centers"].shape[1] == 2
    with path.open("x", encoding="utf-8-sig", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(
            [
                "face_id",
                "c0_cell_id",
                "c1_cell_id",
                "x_m",
                "y_m",
                "z_m",
                "length_m" if length else "area_m2",
                *field_names,
            ]
        )
        for i, face in enumerate(cols["ids"]):
            c1 = None if cols["c1"] is None else cols["c1"][i] + 1
            out.writerow(
                [
                    face + 1,
                    cols["c0"][i] + 1,
                    c1,
                    *cols["centers"][i],
                    *([None] if length else []),
                    cols["measure"][i],
                    *(cols[k][i] for k in field_names),
                ]
            )


def _zone(root, reader, zone, phase, clock, options, index):
    data, summary = _read_zone(reader, zone, phase, options)
    ids, centers = data["ids"], data["centers"]
    display = face_plots.projection(data.pop("vertices"), data.pop("counts"), ids)
    domain = section.phase_label(phase, reader.aliases)
    owner = options["source"]
    source = "native face" if owner == "native" else owner.upper() + " cell projection"
    title = (
        zone.name
        if zone.name.isascii() and zone.name.isprintable() and len(zone.name) <= 34
        else "face zone"
    )
    prefix = f"zone-{index:03d}"
    heading = f"{title} (ID {zone.id})   |   {domain}   |   {source}   |   {clock}."
    first = next(iter(summary.values()))
    record = {
        **reader.zone_info(zone),
        "model": reader.model,
        "display": display[0],
        "flow": first["flow"],
        "measure": first.get("area_m2", first.get("length_m")),
        "measure_key": "area_m2" if reader.dim == 3 else "length_m",
        "fields": [],
    }
    if display[0] == "polygons":
        record["projection_axes"] = "".join("xyz"[i] for i in display[1]["plane_axes"])
    if options["csv"]:
        record["csv"] = prefix + ".csv"
        _values(root / record["csv"], options["fields"], data)
    interactive = {}
    for key, item in summary.items():
        values = data[key]
        limits = options["range"] or ([0.0, 1.0] if key == "vof" else None)
        unit = item["unit"]
        note = heading
        if key in ("mass_flow", "mass_flux"):
            note += " Positive = inflow." if item["side"] == "boundary" else " Native flux orientation."
        if key in ("heat_flow", "heat_flux"):
            note += " Native heat-flux sign."
        path, scale = face_plots.draw(
            root, prefix + "-" + key, display, centers, key, unit, values, note, limits
        )
        q, levels, cdf = face_plots.distribution(values, data["measure"])
        lo = int(np.argmin(values))
        hi = int(np.argmax(values))
        row = {
            "field": key,
            "unit": unit,
            "stats": item["stats"],
            "notes": item["notes"],
            "quantiles": q,
            "min_face_id": int(ids[lo]) + 1,
            "max_face_id": int(ids[hi]) + 1,
            "min_center_m": centers[lo].tolist(),
            "max_center_m": centers[hi].tolist(),
            "minimum_count": int((values == values[lo]).sum()),
            "maximum_count": int((values == values[hi]).sum()),
            "map": path,
            "scale": {
                "limits": list(scale["limits"]),
                "kind": scale["kind"],
                "below": int(scale["below"]),
                "above": int(scale["above"]),
            },
        }
        if options["distribution"]:
            row["distribution"] = face_plots.empirical(
                root,
                prefix + "-" + key + "-cdf",
                levels,
                cdf,
                q,
                face_plots.label(key)[1],
                unit,
                note,
                reader.dim,
            )
        if options["viewer"]:
            interactive[key] = scale
        record["fields"].append(row)
    if options["viewer"]:
        from .face_view import write

        record["viewer"] = prefix + "-view.html"
        write(root / record["viewer"], record, data, interactive, domain, clock, _SOURCES[owner])
    return record


def _table(path, records):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "zone_id",
                "zone",
                "kind",
                "side",
                "faces",
                "area_m2",
                "length_m",
                "field",
                "unit",
                *probe._STATS,
                "min_face_id",
                "max_face_id",
                "p05",
                "p50",
                "p95",
                "mass_flow_unit",
                "positive",
                "negative",
                "net",
                "positive_measure_fraction",
                "negative_measure_fraction",
                "zero_measure_fraction",
            ]
        )
        for zone in records:
            flow = zone["flow"] or {}
            for r in zone["fields"]:
                writer.writerow(
                    [
                        zone["id"],
                        probe._label(zone["name"]),
                        probe._label(zone["kind"]),
                        zone["side"],
                        zone["count"],
                        *(
                            zone["measure"] if zone["measure_key"] == k else None
                            for k in ("area_m2", "length_m")
                        ),
                        r["field"],
                        r["unit"],
                        *(r["stats"].get(k) for k in probe._STATS),
                        r["min_face_id"],
                        r["max_face_id"],
                        *r["quantiles"].values(),
                        *(
                            flow.get(k)
                            for k in (
                                "unit",
                                "positive",
                                "negative",
                                "net",
                                "positive_measure_fraction",
                                "negative_measure_fraction",
                                "zero_measure_fraction",
                            )
                        ),
                    ]
                )


def _build(root, case, data, bundle, options):
    info = bundle["case"]
    restart = bundle["restart"]
    clock = (
        f"t = {restart['time_s']:.10g} s, step {restart['step']}"
        if info["mode"] == "transient"
        else f"iteration {restart['iteration']}"
    )
    with surfaces._reading(case, data, info) as reader, export_options(**options["figure_export"]):
        phase = surfaces.validate_selection(
            reader, options["zones"], options["fields"], options["phase"], options["source"]
        )
        records = [
            _zone(root, reader, reader.zones[zone], phase, clock, options, i)
            for i, zone in enumerate(options["zones"], 1)
        ]
        domain = section.phase_label(phase, reader.aliases)
    meta = {
        "schema": _SCHEMA,
        "selection": options,
        "phase": phase,
        "phase_label": domain,
        "mode": info["mode"],
        "restart": restart,
        "source_files": bundle["files"],
        "source_restrictions": info["blocked"],
        "geometry_sha256": info["geometry_sha256"],
        "renamed_pair": bundle["renamed_pair"],
        "zones": records,
        "solver_started": False,
        "engineering_acceptance": None,
    }
    _table(root / "face-summary.csv", records)
    _html(root / "index.html", meta)
    meta["files"] = {p.name: signature(p) for p in sorted(root.iterdir())}
    document(root / _RECEIPT, meta)
    return meta


def run(args):
    opts = _settings(args)
    case, data = args.case, args.data
    before = probe._stamp(case), probe._stamp(data)
    bundle = caseio.inspect(
        case,
        data,
        allow_renamed=args.allow_renamed_pair,
        sha256_case=args.sha256_case,
        sha256_data=args.sha256_data,
    )
    verifying = args.verify is not None
    with ExitStack() as stack:
        if verifying:
            root = directory(args.verify.resolve())
            manifest = bound(root, _RECEIPT)
            digest = signature(manifest, args.faces_sha256)
            original = read_json(manifest)
            if original.get("schema") != _SCHEMA or canonical(original["selection"]) != canonical(opts):
                raise ValueError("Choose the same face map selection and plot settings")
            stage = Path(stack.enter_context(TemporaryDirectory(prefix="cfd-faces-")))
        else:
            root = args.output.resolve()
            stage = stack.enter_context(staged_output(args.output, _RECEIPT))
        meta = _build(stage, case, data, bundle, opts)
        if before != (probe._stamp(case), probe._stamp(data)):
            raise ValueError("Inputs changed while extracting face maps")
        if verifying:
            if canonical(meta) != canonical(original) or {p.name for p in root.iterdir()} != {
                _RECEIPT,
                *meta["files"],
            }:
                raise ValueError("Cannot reproduce face map inventory and measurements")
            for name, expected in meta["files"].items():
                signature(bound(root, name), expected)
            signature(manifest, digest)
        else:
            digest = signature(stage / _RECEIPT)
    return {
        "status": "measured",
        "solver_started": False,
        "engineering_acceptance": None,
        "source_restrictions": meta["source_restrictions"],
        "verified": verifying,
        "output": str(root),
        "faces_sha256": digest,
        "integrity": "pinned" if args.faces_sha256 else "self_consistency",
        "phase": meta["phase"],
        "zones": meta["zones"],
    }


_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'">
<title>面区测量 · Fluent Auto CFD</title><style>
*{box-sizing:border-box}body{background:#eef4f5;color:#17384c;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}
main{width:min(1280px,100% - 24px);margin:24px auto}header,article{border:1px solid #d3e1e6;background:#fff;border-radius:10px;padding:clamp(14px,2vw,26px);margin-bottom:18px}
header{border-top:4px solid #00796c}h1,h2,p{margin:0 0 8px}h1{font-size:27px}h2{font-size:21px;overflow-wrap:anywhere}small,p{color:#446177}
a{color:#006b60;text-underline-offset:3px;font-weight:600}b{color:#16364c}
.info,.warn{padding:10px 16px;margin:12px 0;border-left:3px solid #00796c;background:#ecf7f6}.warn{background:#fff5dd;border-color:#bf7721;color:#83491a}
.scroll{overflow:auto;margin:14px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px;line-height:1.6;font-variant-numeric:tabular-nums}th{background:#eef4f6}td,th{padding:8px;border-bottom:1px solid #e1eaee}td:first-child,th:first-child{text-align:left}
figure{min-width:0;margin:12px 0 0;border:1px solid #d3e1e6;border-radius:7px;padding:10px}img{width:100%;display:block}
.grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(470px,100%),1fr))}
@media print{.grid{display:block}article,figure,table{break-inside:avoid}img{max-height:60vh;object-fit:contain}.scroll{overflow:visible}table{font-size:10px}}
</style><main><header><h1>面区测量与分布</h1>"""


def _num(x):
    return "—" if x is None else f"{x:.12g}"


def _flow_text(zone):
    f = zone["flow"]
    if not f:
        return ""
    incoming = f["direction"] == "inward_positive"
    unit = escape(f["unit"])
    pos, neg = ("流入", "流出") if incoming else ("正向", "负向")
    measure = "面积" if zone["measure_key"] == "area_m2" else "长度"
    message = (
        f"<b>{pos} {_num(f['positive'])}　{neg} {_num(f['negative'])}　净值 {_num(f['net'])} {unit}</b>"
    )
    message += f"<br>{pos}{measure}占比 {f['positive_measure_fraction']:.3%}　{neg}{measure}占比 {f['negative_measure_fraction']:.3%}"
    if incoming and zone["kind"].endswith("outlet") and f["positive"] > f["mass_tolerance"]:
        message += "<br>出口有局部流入。净值和局部回流应分别判断。"
    if not incoming:
        message += "<br>内部面正负沿用文件方向，不能直接按入口和出口解读。"
    return f'<p class="info">{message}</p>'


def _html(path, meta):
    opts = meta["selection"]
    state = meta["restart"]
    clock = (
        f"瞬态 · 第 {state['step']} 步 · {state['time_s']:.10g} s"
        if meta["mode"] == "transient"
        else f"稳态 · 迭代 {state['iteration']}"
    )
    with path.open("x", encoding="utf-8", newline="\n") as f:
        emit = f.write
        emit(_PAGE)
        emit(
            f'<p>{clock}　{escape(meta["phase_label"])}　{_SOURCES[opts["source"]]}　<a href="face-summary.csv">面区汇总</a>　<a href="faces.json">校验清单</a></p>'
        )
        emit(
            "<p>边界质量流量以流入为正，热流沿用文件符号。质量加权使用同相质量流量绝对值。分位数按面积或线长累计，取首次达到相应比例的实测值。</p>"
        )
        if meta["source_restrictions"]:
            emit('<p class="warn">该算例存在续算限制，详见校验清单。本页仅分析已保存数据。</p>')
        if "mass_flow" in opts["fields"] or "heat_flow" in opts["fields"]:
            emit("<p>单面流率随面元大小而变，求和得到面区总量。比较空间分布时优先查看通量。</p>")
        if meta["zones"][0]["model"] == "planar":
            emit("<p>平面二维流率按单位厚度报告。</p>")
        if meta["zones"][0]["model"] in ("axisymmetric", "2d-unknown"):
            emit("<p>二维几何线长未乘旋转面积权重。</p>")
        emit("</header>")
        for z in meta["zones"]:
            length = z["measure_key"] == "length_m"
            unit = "m" if length else "m²"
            m = "长度" if length else "面积"
            emit(
                f"<article><h2>{escape(z['name'])}　<small>面区 {z['id']} · {escape(z['kind'])}</small></h2>"
            )
            links = "　".join(
                f'<a href="{z[key]}">{label}</a>'
                for key, label in [("csv", "逐面明细"), ("viewer", "交互查看面心")]
                if key in z
            )
            emit(
                f"<p>{_NAMES[z['display']]}　{z['count']:,} 个面　{m} {_num(z['measure'])} {unit}　{links}</p>"
            )
            if z["display"] == "centers":
                emit(
                    "<p>该面区不共面。三向视图显示原生面心，投影中可能互相遮挡。统计采用每个面的真实权重。</p>"
                )
            emit(_flow_text(z))
            emit(
                f'<div class="scroll"><table><thead><tr><th>物理量</th><th>单位</th><th>{m}加权平均</th><th>质量加权平均</th><th>最小值</th><th>最大值</th><th>P05</th><th>P50</th><th>P95</th></tr></thead><tbody>'
            )
            for r in z["fields"]:
                s = r["stats"]
                avg = s["length_weighted_mean" if length else "area_weighted_mean"]
                emit(f"<tr><td>{face_plots.label(r['field'])[0]}</td><td>{escape(r['unit'])}</td>")
                for v in [avg, s.get("mass_weighted_mean"), s["min"], s["max"], *r["quantiles"].values()]:
                    emit(f"<td>{_num(v)}</td>")
                emit("</tr>")
            emit("</tbody></table></div>")
            for r in z["fields"]:
                key = r["field"]
                emit('<div class="grid">')
                for item in ("map", "distribution"):
                    if not r.get(item):
                        continue
                    name = r[item]
                    title = face_plots.label(key)[0] + (" · 累积分布" if item == "distribution" else "")
                    links = "　".join(
                        f'<a href="{name[:-3]}{ext}">{ext.upper()}</a>'
                        for ext in ["png", *opts["figure_export"]["formats"]]
                    )
                    emit(
                        f'<figure><figcaption><b>{title}</b>　{links}</figcaption><a href="{name}"><img loading="lazy" alt="{title}" src="{name}"></a></figure>'
                    )
                emit("</div>")
                emit(
                    f"<small>极值位置取并列时首个面编号。最小值面 {r['min_face_id']}，最大值面 {r['max_face_id']}。</small>"
                )
            emit("</article>")
        emit("</main></html>\n")
