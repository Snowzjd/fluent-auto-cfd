"""One replay for the engineering report, sampled Excel workbook and selected face histories."""

from __future__ import annotations

import os
import re
from hashlib import sha256
from html import escape
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import Field, model_validator

from ..results import document
from . import history, report, workbook
from .figure_export import settings
from .model import Strict
from .storage import bound, canonical, directory, read_json, signature, staged_output

_SCHEMA = "fluent-archive-review/v1"
_RECEIPT = "review.json"
_COMPONENTS = {"report": "report-manifest.json", "workbook": "workbook.json", "history": "history.json"}


class Selection(Strict):
    """Typed options may be replayed. Paths, solver controls and executable names may not."""

    plots: bool = True
    dpi: int | None = None
    formats: list[Literal["svg", "pdf"]] = Field(default_factory=list)
    axis: Literal["auto", "x", "y", "z"] = "auto"
    fraction: float = Field(gt=0, lt=1, default=0.503)
    cell_csv: bool = False
    every: int = Field(ge=1, default=1)
    every_seconds: float | None = Field(gt=0, default=None)
    statistics: bool = False
    stats_window_s: list[float] | None = None
    zone: list[str] = Field(default_factory=list)
    field: list[str] = Field(default_factory=list)
    source: Literal["native", "c0", "c1"] = "native"
    phase: str = "phase-1"
    metric: Literal["auto", "surface", "mass", "positive-mass", "negative-mass", "sum", "min", "max"] = (
        "auto"
    )
    saved_only: bool = False
    directions: bool = False
    track_faces: bool = False
    full_workbook: bool = False

    @model_validator(mode="after")
    def validate_request(self):
        if bool(self.zone) != bool(self.field):
            raise ValueError("Face history needs both --zone and --field")
        if not self.zone and (
            self.source != "native"
            or self.phase != "phase-1"
            or self.metric != "auto"
            or self.saved_only
            or self.directions
            or self.track_faces
        ):
            raise ValueError("History selectors require --zone and --field")
        if self.every_seconds is not None and self.every != 1:
            raise ValueError("Choose one workbook interval")
        if not self.plots and (self.axis != "auto" or self.fraction != 0.503):
            raise ValueError("Section options require plots")
        from . import time_stats

        time_stats.request(self)
        settings(self.plots, self.dpi, self.formats)
        return self

    def normalized(self):
        pub = settings(self.plots, self.dpi, self.formats)
        return self.model_copy(
            update={
                "dpi": pub["dpi"] if pub else None,
                "statistics": self.statistics or self.stats_window_s is not None,
                "directions": self.directions or self.track_faces,
                "formats": pub["formats"] if pub else [],
                "field": list(dict.fromkeys(self.field)),
                "zone": list(dict.fromkeys(self.zone)),
            }
        )

    def recorded(self):
        # Keep earlier receipts reproducible when optional tracking was not requested.
        record = self.model_dump()
        if not self.full_workbook:
            del record["full_workbook"]
        if not self.directions:
            del record["directions"], record["track_faces"]
        return record


def _input_stamps(checked):
    root = checked["root"]
    result = {}
    for name in checked["manifest"]["files"]:
        if name.endswith((".cas.h5", ".dat.h5")):
            s = bound(root, name).stat()
            result[name] = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    return result


def _overview(checked, a, book, hist):
    records = [r for p in checked["parts"] for r in p["records"]]
    sample_count = sum(n for sheet, n in book["rows"].items() if sheet.split()[0] == "监测")
    result = {
        "case_status": a["status"],
        "mode": a["mode"],
        "cells": a["cell_count"],
        "iterations": a["iterations"],
        "records": a["records"],
        "target_misses": a["target_misses"],
        "peak_residual_ratio": max(r["residual_max_ratio"] for r in records),
        "final_residual_ratio": records[-1]["residual_max_ratio"],
        "final_iteration": records[-1]["iteration"],
        "report_images": len(a["images"]),
        "plot_warnings": a["plot_warnings"],
        "workbook_samples": sample_count,
        "review": a["review"],
        "archive_warnings": a["warnings"],
        "history_frames": hist["frames"] if hist else 0,
        "history_missing": hist["missing_values"] if hist else 0,
        "history_images": len(hist.get("images", ())) if hist else 0,
    }
    if a["mode"] == "transient":
        result.update(
            time_start_s=a["time_start_s"],
            time_end_s=a["time_end_s"],
            physical_steps=a["physical_steps"],
            final_step=records[-1]["step"],
            dt_min_s=min(r["dt"] for r in records),
            dt_max_s=max(r["dt"] for r in records),
            last_dt_s=records[-1]["dt"],
            courant_max=a["global_courant_max"],
        )
    return result


def _title(value):
    return {
        "completed": "已完成",
        "paused": "已暂停",
        "review_required": "需要复核",
        "target_reached": "达到稳态停止目标",
    }.get(value, value)


def _html(meta):
    m = meta["summary"]
    opts = meta["selection"]
    transient = m["mode"] == "transient"
    kind = "瞬态" if transient else "稳态"
    cards = [
        ("网格单元", f"{m['cells']:,}"),
        ("累计迭代号", f"{m['final_iteration']:,}"),
        ("监测记录", f"{m['records']:,}"),
        ("残差超目标的记录", f"{m['target_misses']:,}"),
    ]
    if transient:
        cards.extend(
            [
                ("起算时间", f"{m['time_start_s']:.10g} s"),
                ("末次流动时间", f"{m['time_end_s']:.10g} s"),
                ("本次物理步数", f"{m['physical_steps']:,}"),
                ("末步步长", f"{m['last_dt_s']:.7g} s"),
            ]
        )
    items = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in cards)
    alerts = []
    if m["review"]:
        alerts.append("归档复核原因　" + str(m["review"]))
    if m["case_status"] == "paused":
        alerts.append("已暂停。此页只包含暂停前保存的记录。")
    if m["history_missing"]:
        alerts.append(f"有 {m['history_missing']} 个面区数值缺少有效权重。表格留空，曲线断开。")
    alerts.extend(m["plot_warnings"])
    alerts.extend(m["archive_warnings"])
    warnings = "".join(f'<p class="alert">{escape(str(v))}</p>' for v in alerts)
    time = ""
    if transient:
        time = f"<p>本段时间步长范围为 {m['dt_min_s']:.7g} 至 {m['dt_max_s']:.7g} s。末次物理步号为 {m['final_step']:,}。</p>"
    stride = (
        f"{opts['every_seconds']:.10g} s"
        if opts["every_seconds"] is not None
        else f"{opts['every']} 个" + ("物理步" if transient else "迭代")
    )
    guide = [
        ("report/index.html", "计算报告", f"查看求解设置、残差和收支。共 {m['report_images']} 张图。"),
        (
            "workbook/monitors.xlsx",
            "Excel 监测表",
            f"每 {stride} 采样，保留末点。共 {m['workbook_samples']:,} 条。"
            + ("统计页采用抽样前的监测记录。" if opts["statistics"] else "")
            + ("扩展表含" + "、".join(m["additional_sheets"]) + "。" if opts.get("full_workbook") else ""),
        ),
    ]
    if opts["zone"]:
        guide.append(
            (
                "history/index.html",
                "面区历史",
                f"{m['history_frames']:,} 个保存时刻，{m['history_images']} 张对比图。",
            )
        )
    products = "".join(
        f'<a class="card" href="{p}"><strong>{name} ↗</strong><span>{note}</span></a>'
        for p, name, note in guide
    )
    downloads = [
        ("report/monitors.csv", "完整监测"),
        ("report/residuals.csv", "逐迭代残差"),
        ("report/zone-fluxes.csv", "各面区收支"),
        ("report/field-ranges.csv", "场量范围"),
        ("report/controls.csv", "求解参数与重试"),
        ("report/checkpoints.csv", "保存段"),
    ]
    if opts["cell_csv"]:
        downloads.append(("report/cells.csv", "末次单元场值"))
    if opts["zone"]:
        downloads.append(("history/history.csv", "选定面区保存点"))
        if opts.get("directions"):
            downloads.append(("history/flow-directions.csv", "分向流量与面积占比"))
        if opts["statistics"]:
            downloads.append(("history/statistics.csv", "面区保存点统计"))
    if meta["phase_audit"]:
        downloads.extend(
            [("report/lee-sources.csv", "相间传质"), ("report/port-directions.csv", "端口流向")]
        )
    links = "".join(f'<a href="{p}">{txt}</a>' for p, txt in downloads)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fluent · 计算与数据</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f7;color:#142f45;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}}
main{{width:min(1120px,94%);margin:28px auto}}h1,h2,p,dl,dd{{margin:0}}h1{{font-size:29px}}h2{{font-size:20px;margin-bottom:8px}}
header,article,.card{{border-radius:12px;padding:21px 24px;border:1px solid #d7e4e9;background:#fff}}
header{{background:#123249;color:white;border:none}}header p,dt{{color:#c8e1eb}}dt{{font-size:14px}}dd{{font-size:21px;font-weight:600}}
dl,nav{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(215px,100%),1fr));gap:14px;margin-top:16px}}dl{{grid-template-columns:repeat(4,1fr)}}
a{{color:#00675e;text-underline-offset:4px}}.card{{display:grid;gap:5px;align-content:start;text-decoration:none}}.card:hover,.card:focus{{border-color:#008577}}
strong{{font-size:20px}}span,footer{{color:#456178}}article,.alert,footer{{margin-top:16px}}.alert{{padding:8px 14px;color:#793905;background:#fff2dc;border-left:4px solid #c47b27}}
div,code,p{{overflow-wrap:anywhere}}.links{{display:flex;gap:12px 24px;flex-wrap:wrap}}footer{{font-size:13px}}
@media(max-width:820px){{dl{{grid-template-columns:repeat(2,1fr)}}}}@media(max-width:460px){{h1{{font-size:23px}}dd{{font-size:16px}}}}
</style><main><header><h1>{kind}计算 · {escape(_title(m["case_status"]))}</h1>
<p>本次归档包含 {m["iterations"]:,} 次求解迭代。以下结果按已保存记录汇总。</p><dl>{items}</dl></header>
<nav>{products}</nav>{warnings}<article><h2>复核要点</h2>{time}
<p>末次最大残差目标比为 {m["final_residual_ratio"]:.6g}，全程监测峰值为 {m["peak_residual_ratio"]:.6g}。比值大于 1 表示至少一项残差高于工作流目标。</p>
<p>请结合守恒收支、关键物理量及网格与时间步敏感性判断结果。归档完整性检查不代表工程验收。</p></article>
<article><h2>下载 CSV 明细</h2><div class="links">{links}</div></article>
<footer><a href="{_RECEIPT}">导出清单</a>　原归档 SHA-256　<code>{meta["manifest_sha256"]}</code></footer></main></html>
"""


def _inventory(opts):
    return {f"{k}/{name}" for k, name in _COMPONENTS.items() if k != "history" or opts.zone}


def _check_root(root, opts, *, complete):
    components = {p.split("/")[0] for p in _inventory(opts)}
    wanted = {*components, "index.html"}
    if complete:
        wanted.add(_RECEIPT)
    if {p.name for p in root.iterdir()} != wanted:
        raise ValueError("Unexpected or missing review files")
    for name in components:
        directory(root / name)


def _products(checked, root, opts, verifying, replot):
    source = checked["receipt"]["manifest_sha256"]
    common = dict(
        manifest_sha256=source, strict=False, statistics=opts.statistics, stats_window_s=opts.stats_window_s
    )
    fig = dict(plots=opts.plots, dpi=opts.dpi, formats=opts.formats)

    def io(component):
        return {
            "verify": root / component if verifying else None,
            "output": None if verifying else root / component,
        }

    hist = None
    if opts.zone:
        args = SimpleNamespace(
            **common,
            **io("history"),
            **fig,
            archive=checked["root"],
            history_sha256=None,
            pair=None,
            zone=opts.zone,
            field=opts.field,
            phase=opts.phase,
            metric=opts.metric,
            directions=opts.directions,
            track_faces=opts.track_faces,
            source=opts.source,
            saved_only=opts.saved_only,
            allow_renamed_pair=False,
        )
        hist = history.run(args, checked=checked)
    folder = root / "report"
    if verifying:
        report.verify_report(
            folder, archive=checked["root"], case_expected=source, regenerate_plots=replot, checked=checked
        )
    else:
        report.export(
            checked, folder, **fig, cell_csv=opts.cell_csv, axis=opts.axis, fraction=opts.fraction
        )
    saved = read_json(bound(folder, "report-manifest.json"))
    expected = {
        "axis": opts.axis,
        "fraction": opts.fraction,
        "cell_csv": opts.cell_csv,
        "plots": opts.plots,
        "figure_export": settings(opts.plots, opts.dpi, opts.formats),
    }
    if canonical({k: saved.get(k) for k in expected}) != canonical(expected):
        raise ValueError("Report and review selections differ")
    a = read_json(bound(folder, "analysis.json"))
    supplement = None
    if opts.full_workbook:
        from .review_tables import ReviewTables

        supplement = ReviewTables(root, opts, saved, "phase_audit" in a, hist)
    book = workbook.run(
        checked,
        SimpleNamespace(
            **common,
            **io("workbook"),
            workbook_sha256=None,
            every=opts.every,
            every_seconds=opts.every_seconds,
        ),
        supplement=supplement,
    )
    summary = _overview(checked, a, book, hist)
    if supplement:
        summary["additional_sheets"] = list(dict.fromkeys(row["sheet"] for row in book["review_tables"]))
    status = summary["case_status"]
    if summary["history_missing"] or summary["plot_warnings"]:
        status = "review_required"
    return {
        "schema": _SCHEMA,
        "manifest_sha256": source,
        "status": status,
        "summary": summary,
        "solver_started": False,
        "engineering_acceptance": None,
        "selection": opts.recorded(),
        "phase_audit": "phase_audit" in a,
        "files": {key: signature(bound(root, key)) for key in sorted(_inventory(opts))},
    }


def _validate(original, selection, source):
    if original.get("schema") != _SCHEMA or original.get("manifest_sha256") != source:
        raise ValueError("Review refers to another archive or schema")
    opts = Selection.model_validate(original.get("selection")).normalized()
    if canonical(opts.recorded()) != canonical(original["selection"]):
        raise ValueError("Noncanonical review settings")
    if selection != Selection().normalized() and opts != selection:
        raise ValueError("Review selection differs. Omit export options to replay the recorded settings")
    return opts


def run(checked, args):
    verifying = args.verify is not None
    if (args.review_sha256 or args.regenerate_plots) and not verifying:
        raise ValueError("--review-sha256 and --regenerate-plots require --verify")
    source = checked["receipt"]["manifest_sha256"]
    opts = Selection.model_validate(
        {k: getattr(args, k) for k in Selection.model_fields if hasattr(args, k)}
    ).normalized()
    before = _input_stamps(checked)

    def confirm():
        signature(bound(checked["root"], "case-manifest.json"), source)
        if before != _input_stamps(checked):
            raise ValueError("Case or Data changed during review")

    if verifying:
        root = directory(Path(os.path.abspath(args.verify)))
        receipt = bound(root, _RECEIPT)
        digest = signature(receipt, args.review_sha256)
        original = read_json(receipt)
        opts = _validate(original, opts, source)
        if args.regenerate_plots and not opts.plots:
            raise ValueError("This review did not select plots")
        _check_root(root, opts, complete=True)
        expected = original["files"]
        if not isinstance(expected, dict) or set(expected) != {*_inventory(opts), "index.html"}:
            raise ValueError("Invalid review inventory")
        for key, value in expected.items():
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("Invalid review file digest")
            signature(bound(root, key), value)
        meta = _products(checked, root, opts, True, args.regenerate_plots)
        meta["files"]["index.html"] = sha256(_html(meta).encode("utf-8")).hexdigest()
        if canonical(meta) != canonical(original):
            raise ValueError("Review cannot be reproduced from this archive")
        confirm()
        for key, value in expected.items():
            signature(bound(root, key), value)
        signature(receipt, digest)
    else:
        root = args.output.resolve()
        if root.is_relative_to(checked["root"]):
            raise ValueError("Choose a new review folder outside the run archive")
        with staged_output(args.output, _RECEIPT) as stage:
            meta = _products(checked, stage, opts, False, False)
            with (stage / "index.html").open("x", encoding="utf-8", newline="\n") as file:
                file.write(_html(meta))
            meta["files"]["index.html"] = signature(stage / "index.html")
            _check_root(stage, opts, complete=False)
            confirm()
            document(stage / _RECEIPT, meta)
            digest = signature(stage / _RECEIPT)
    return {
        "status": meta["status"],
        "verified": verifying,
        "case_status": meta["summary"]["case_status"],
        "manifest_sha256": source,
        "review_sha256": digest,
        "summary": meta["summary"],
        "index": str(root / "index.html"),
        "output": str(root),
        "solver_started": False,
        "integrity": "pinned" if args.review_sha256 else "self_consistency",
        "source_pinned": bool(args.manifest_sha256),
        "engineering_acceptance": None,
        "report_plot_check": ("regenerated" if args.regenerate_plots else "hashes_only")
        if verifying and opts.plots
        else None,
        **({"passed": meta["status"] in ("completed", "target_reached")} if args.strict else {}),
    }
