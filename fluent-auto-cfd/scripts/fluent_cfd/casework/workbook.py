"""Stream static Excel tables from a replayed Case archive without Excel or a writer dependency.

The workbook is an export, never an input to the solver. Only measured records are used.
The exporter writes a deliberately small OOXML subset with inline text, no formula cells,
macros, dates, external relationships or path-dependent metadata.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..results import document
from .analysis import net_quality, pressure_drop
from .storage import bound, canonical, directory, fresh, read_json, signature

SCHEMA = "fluent-monitor-workbook/v1"
FILE = "monitors.xlsx"
RECEIPT = "workbook.json"
_ROW_LIMIT = 1_048_574  # Two frozen rows for title and headings.
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml."
_BAD_TEXT = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_LITERAL = re.compile(r"_(?=x[0-9a-fA-F]{4}_)")

# Fixed styles keep workbooks small even for large numbers of time steps.
_STYLES = f"""<styleSheet xmlns="{_MAIN}">
<numFmts count="1"><numFmt numFmtId="164" formatCode="0.000000E+00"/></numFmts>
<fonts count="3">
<font><sz val="11"/><color rgb="FF19364A"/><name val="Microsoft YaHei"/></font>
<font><b/><sz val="14"/><color rgb="FFFFFFFF"/><name val="Microsoft YaHei"/></font>
<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Microsoft YaHei"/></font>
</fonts><fills count="5">
<fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF15384B"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF006D68"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFEEF6F7"/></patternFill></fill>
</fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="7">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment vertical="center"/></xf>
<xf numFmtId="0" fontId="2" fillId="3" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="4" borderId="0" xfId="0" applyFill="1"/>
<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>
<xf numFmtId="164" fontId="0" fillId="4" borderId="0" xfId="0" applyFill="1" applyNumberFormat="1"/>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>"""


def _col(i):
    name = ""
    while i:
        i, r = divmod(i - 1, 26)
        name = chr(65 + r) + name
    return name


def _text(value):
    s = str(value)
    if _BAD_TEXT.search(s) or len(s.encode("utf-16-le")) > 65_534:
        raise ValueError("Invalid or oversized Excel cell text")
    return escape(_LITERAL.sub("_x005F_", s)).replace("\r", "&#13;")


def _cell(ref, v, stripe, style=None):
    if v is None:
        return ""
    if type(v) in (int, float):
        if not math.isfinite(v):
            raise ValueError("Nonfinite Excel measurement")
        fmt = (4 + int(stripe)) if isinstance(v, float) else (3 if stripe else 0)
        return f'<c r="{ref}" s="{fmt}"><v>{v}</v></c>'
    if style is None:
        style = 3 if stripe else 0
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{_text(v)}</t></is></c>'


def _member(archive, name):
    # A constant ZIP timestamp makes verification independent of the local clock.
    item = ZipInfo(name)
    item.create_system = 0
    item.compress_type = ZIP_DEFLATED
    return archive.open(item, "w", force_zip64=False)


def _sheet(archive, num, title, headers, rows, overview):
    if not 2 <= len(headers) <= 16_384:
        raise ValueError("Invalid Excel column count")
    cols = [_col(k + 1) for k in range(len(headers))]
    widths = (
        [26, 96]
        if overview
        else [
            36
            if label == "面区名称"
            else max(18, min(44, 4 + sum(1 if ch.isascii() else 2 for ch in label)))
            for label in headers
        ]
    )
    pane = '<pane ySplit="2" topLeftCell="A3" activePane="bottomLeft" state="frozen"/>'
    if headers[:2] == ["物理量", "位置"]:
        widths[:2] = [32, 34]
        pane = '<pane xSplit="2" ySplit="2" topLeftCell="C3" activePane="bottomRight" state="frozen"/>'
    with _member(archive, f"xl/worksheets/sheet{num}.xml") as raw:

        def emit(s):
            raw.write(s.encode("utf-8"))

        emit(
            f'<worksheet xmlns="{_MAIN}"><sheetViews><sheetView showGridLines="0" workbookViewId="0">'
            f"{pane}"
            '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="19"/><cols>'
        )
        for k, w in enumerate(widths, 1):
            emit(f'<col min="{k}" max="{k}" width="{w}" customWidth="1"/>')
        emit('</cols><sheetData><row r="1" ht="31" customHeight="1">')
        emit(_cell("A1", title, False, 1))
        emit('</row><row r="2" ht="33" customHeight="1">')
        for col, header in zip(cols, headers, strict=True):
            emit(_cell(f"{col}2", header, False, 2))
        emit("</row>")
        i = 2
        for i, row in enumerate(rows, 3):
            ht = ' ht="34" customHeight="1"' if overview else ""
            emit(f'<row r="{i}"{ht}>')
            emit(
                "".join(
                    _cell(f"{col}{i}", v, i % 2 == 0, 6 if overview and col == "B" else None)
                    for col, v in zip(cols, row, strict=True)
                )
            )
            emit("</row>")
        emit("</sheetData>")
        if not overview:
            emit(f'<autoFilter ref="A2:{cols[-1]}{i}"/>')
        emit(f'<mergeCells count="1"><mergeCell ref="A1:{cols[-1]}1"/></mergeCells></worksheet>')
        return i - 2


def _package(archive, sheets):
    def put(name, xml):
        with _member(archive, name) as raw:
            raw.write(xml.encode("utf-8"))

    put(
        "_rels/.rels",
        f'<Relationships xmlns="{_PKG}"><Relationship Id="rId1" '
        f'Type="{_REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
    )
    entries, rels, types = [], [], []
    for i, name in enumerate(sheets, 1):
        entries.append(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>')
        rels.append(f'<Relationship Id="rId{i}" Type="{_REL}/worksheet" Target="worksheets/sheet{i}.xml"/>')
        types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{_MIME}worksheet+xml"/>'
        )
    put(
        "xl/workbook.xml",
        f'<workbook xmlns="{_MAIN}" xmlns:r="{_REL}"><sheets>{"".join(entries)}</sheets></workbook>',
    )
    put("xl/styles.xml", _STYLES)
    put(
        "xl/_rels/workbook.xml.rels",
        f'<Relationships xmlns="{_PKG}">{"".join(rels)}'
        f'<Relationship Id="rId{len(sheets) + 1}" Type="{_REL}/styles" Target="styles.xml"/></Relationships>',
    )
    put(
        "[Content_Types].xml",
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{_MIME}sheet.main+xml"/>'
        f'<Override PartName="/xl/styles.xml" ContentType="{_MIME}styles+xml"/>{"".join(types)}</Types>',
    )


def _sample(parts, axis, every):
    """Anchor stride at the actual restart clock. Sparse prints never create fake rows."""
    start = previous = parts[0]["initial"][axis]
    next_mark = start + every
    last = None
    for part in parts:
        for record in part["records"]:
            value = record[axis]
            if value <= previous:
                raise ValueError("Repeated or reversed monitor clock")
            previous = value
            last = record
            if value >= next_mark:
                yield record
                next_mark = start + ((value - start) // every + 1) * every
                last = None
    if last is not None:
        yield last


def _sample_by_time(parts, seconds):
    """Use thresholds start + n*period on the actual accepted time axis.

    Work with the decimal form of saved times, so 0.3 - 0.1 reaches a
    0.2-second threshold. The next mark is anchored at the restart rather
    than at an overshooting sample. Never invent a row or repeat a point.
    """
    start = previous = parts[0]["initial"]["time_s"]
    if not math.isfinite(start) or start < 0:
        raise ValueError("Invalid initial flow time")
    origin, period = Fraction(str(start)), Fraction(str(seconds))
    target = origin + period
    last = None
    for part in parts:
        for record in part["records"]:
            value = record["time_s"]
            if not math.isfinite(value) or value <= previous:
                raise ValueError("Repeated or reversed monitor time")
            previous = value
            last = record
            current = Fraction(str(value))
            if current >= target:
                yield record
                target = origin + ((current - origin) // period + 1) * period
                last = None
    if last is not None:
        yield last


_ZONE_FIELDS = {
    "mass_kg_s": "质量流量 (kg/s)",
    "heat_w": "热流量 (W)",
    "pressure_pa": "面积加权静压 (Pa)",
    "temperature_k": "质量加权静温 (K)",
    "liquid_kg_s": "液相流量 (kg/s)",
    "vapor_kg_s": "汽相流量 (kg/s)",
    "liquid_temperature_k": "液相质量加权静温 (K)",
    "vapor_temperature_k": "汽相质量加权静温 (K)",
}


def _stats_rows(stats, records, info, fields, residuals, names):
    """Reduce one quantity at a time, before the requested display stride."""
    import numpy as np

    from .time_stats import FIELDS

    def row(name, location, values):
        data = np.fromiter(values, dtype=float, count=len(records))
        result = stats.row(data)
        return [name, location, *(result[k] for k in FIELDS)]

    if stats.transient:
        yield row("实际步长 (s)", "监测", (r["dt"] for r in records))
    yield row("最大残差目标比", "监测", (r["residual_max_ratio"] for r in records))
    yield row("净质量流入 (kg/s)", "全部边界", (r["mass_kg_s"]["Net"] for r in records))
    if "heat_w" in names:
        yield row("净热流量 (W)", "全部边界", (r.get("heat_w", {}).get("Net") for r in records))
    if "pressure_pa" in names and any(pressure_drop(r, info) is not None for r in records):
        yield row("入口减出口静压 (Pa)", "监测", (pressure_drop(r, info) for r in records))
    if "vapor_kg_s" in names:
        yield row("出口净质量含汽率", "监测", (net_quality(r, info) for r in records))
    if any(r.get("courant_max") is not None for r in records):
        yield row("最大 Courant 数", "监测", (r.get("courant_max") for r in records))
    for key in residuals:
        yield row(key, "残差", (r["residuals"].get(key) for r in records))
    for key in fields:
        available = set()
        for r in records:
            available.update(r.get(key, {}))
        for zone in info["zones"]:
            name = zone["name"]
            if name in available:
                yield row(
                    _ZONE_FIELDS[key], f"{zone['id']} · {name}", (r.get(key, {}).get(name) for r in records)
                )


def _tables(checked, every, meta):
    transient = meta["mode"] == "transient"
    parts, receipt = checked["parts"], checked["receipt"]
    info = checked["bundle"]["source"]["case"]
    axis = "step" if transient else "iteration"
    initial = parts[0]["initial"]
    names, residuals = set(), {}
    total = exceeded = 0
    peak = None
    for part in parts:
        for r in part["records"]:
            total += 1
            if r["residual_max_ratio"] > 1:
                exceeded += 1
            if peak is None or r["residual_max_ratio"] > peak["residual_max_ratio"]:
                peak = r
            names.update(r)
            residuals.update(dict.fromkeys(r["residuals"]))
    if not residuals or peak is None:
        raise ValueError("No monitor residuals available")
    fields = [k for k in _ZONE_FIELDS if k in names]
    label = "物理步" if transient else "迭代"

    seconds = meta.get("every_seconds")
    # All sheets use exactly the same selected record references. Keep the
    # full source records for extrema and threshold counts in the overview.
    by_time = tuple(_sample_by_time(parts, seconds)) if seconds is not None else None

    def samples():
        return iter(by_time) if by_time is not None else _sample(parts, axis, every)

    def stamps(r):
        return [r["step"], r["time_s"], r["dt"], r["iteration"]] if transient else [r["iteration"]]

    clocks = ["物理步号", "流动时间 (s)", "本步步长 (s)", "累计迭代号"] if transient else ["迭代号"]
    sample_count = sum(1 for _ in samples())
    summary = [
        ["计算模式", "瞬态" if transient else "稳态"],
        ["原归档状态", receipt["status"]],
        ["复核提示", receipt.get("review") or "请结合物理量、残差和守恒收支判断结果。归档检查只验证记录。"],
        [
            "采样规则",
            (
                f"从 {initial['time_s']:.12g} s 起，每 {seconds:.12g} s 取达到该时刻的首个实测点。跨越多个间隔只取一次，保留末点。"
                if seconds is not None
                else f"从{label}号 {initial[axis]} 起，每 {every} {label}取一条。取达到间隔的首个实测点，保留末点。"
            ),
        ],
        [
            "记录覆盖",
            f"原始监测点 {total} 个，输出 {sample_count} 个。末次{label}号为 {parts[-1]['records'][-1][axis]}。",
        ],
        [
            "全程残差复核",
            f"采样前有 {exceeded} 个监测点超过目标。最大目标比 {peak['residual_max_ratio']:.6g}，位于{label}号 {peak[axis]}。",
        ],
        ["数据范围", "只含已保存计算段的监测值，排除重试和复开。空白表示该量未提供或无法可靠计算。"],
        ["流量方向", "边界流入为正，流出为负。内部面沿用原生方向。不同面区不能直接相加。"],
        ["残差", "记录每个采样点的末次残差。最大目标比超过 1 表示至少一项超过目标。"],
    ]
    if transient:
        summary.append(
            ["瞬态收支", "净流入可改变域内储量。结合储量变化判断守恒。本步步长与输出点的时间间隔可能不同。"]
        )
    if "vapor_kg_s" in names:
        summary.append(
            [
                "出口净质量含汽率",
                "出口汽相净流出与总净流出之比。存在相净回流或分母无效时留空。局部回流请逐面复核。",
            ]
        )
    if "statistics" in meta:
        from . import time_stats

        records = [r for p in parts for r in p["records"]]
        xkey = "time_s" if transient else "iteration"
        stats = time_stats.Statistics(xkey, [r[xkey] for r in records], meta["statistics"])
        meta["statistics"].update(stats.metadata())
        range_label = "时间 (s)" if transient else "迭代号"
        start = stats.x[0].item()
        end = stats.x[-1].item()
        summary.append(
            [
                "统计页",
                f"使用抽样前的 {len(stats.x)} 个监测点。{range_label}从 {start:.12g} 至 {end:.12g}。极值位置和首末观测列按{range_label}记录。",
            ]
        )
        if transient:
            summary.append(["时间加权", time_stats.DETAILS])
            summary.append(
                [
                    "时间覆盖率",
                    f"有效积分时长占所选窗口 {stats.start:.12g} 至 {stats.end:.12g} s 的比例。孤立读数只计入算术平均。",
                ]
            )
    if receipt.get("experimental"):
        summary.append(["版本提示", "试验模式。请在目标 Fluent 版本独立核对。"])
    if "review_tables" in meta:
        additional = list(dict.fromkeys(data["sheet"] for data in meta["review_tables"]))
        summary.extend(
            [
                ["扩展工作表", "、".join(additional)],
                [
                    "取样区别",
                    "监测、面区和残差页按指定间隔取样。扩展页按各自来源保留检查点、设置记录和复核结果。",
                ],
                ["扩展复核", "请用 case review --verify 同时复核原归档、报表来源和整个工作簿。"],
            ]
        )
        if "分向流量" in additional:
            summary.append(
                [
                    "分向流量",
                    "正负向分别列流量大小，外边界净流入为正。内部面沿用文件方向。流量占比按双向绝对值之和计算。",
                ]
            )
        if "逐面流向" in additional:
            summary.append(
                ["逐面流向", "频率以全部保存点个数为分母。零值中断相邻异号计数，无法由此确定持续时间。"]
            )
        if "端口流向" in additional:
            summary.append(["端口方向", "端口复核表的净流出向外为正。与分向流量页的净流入符号相反。"])
    summary.append(["归档清单 SHA-256", receipt["manifest_sha256"]])
    yield "说明", ["项目", "内容"], iter(summary)

    cols = [*clocks, "内迭代数" if transient else "本段报告迭代数", "最大残差目标比", "净质量流入 (kg/s)"]
    if not transient:
        cols.append("相对质量净差")
    if "heat_w" in names:
        cols.append("净热流量 (W)")
    show_dp = "pressure_pa" in names and any(pressure_drop(r, info) is not None for r in samples())
    if show_dp:
        cols.append("入口减出口静压 (Pa)")
    if "vapor_kg_s" in names:
        cols.append("出口净质量含汽率")
    show_co = transient and any(r.get("courant_max") is not None for r in samples())
    if show_co:
        cols.append("最大 Courant 数")

    def monitors():
        for r in samples():
            row = [*stamps(r), r["inner_iterations"], r["residual_max_ratio"], r["mass_kg_s"]["Net"]]
            if not transient:
                row.append(r["net_fraction"])
            if "heat_w" in names:
                row.append(r.get("heat_w", {}).get("Net"))
            if show_dp:
                row.append(pressure_drop(r, info))
            if "vapor_kg_s" in names:
                row.append(net_quality(r, info))
            if show_co:
                row.append(r.get("courant_max"))
            yield row

    def zones():
        for r in samples():
            for zone in info["zones"]:
                name = zone["name"]
                if any(name in r.get(k, {}) for k in fields):
                    yield [
                        *stamps(r),
                        zone["id"],
                        name,
                        zone["kind"],
                        *(r.get(k, {}).get(name) for k in fields),
                    ]

    yield "监测", cols, monitors()
    yield "面区", [*clocks, "面区编号", "面区名称", "面区类型", *(_ZONE_FIELDS[k] for k in fields)], zones()
    yield (
        "残差",
        [*clocks, *residuals],
        ([*stamps(r), *(r["residuals"].get(k) for k in residuals)] for r in samples()),
    )

    if "statistics" in meta:
        headers = ["物理量", "位置", *time_stats.FIELDS.values()]
        yield "统计", headers, _stats_rows(stats, records, info, fields, residuals, names)


def _render(checked, every, path, *, seconds=None, statistics=None, supplement=None):
    if type(every) is not int or every < 1:
        raise ValueError("--every must be a positive integer")
    receipt = checked["receipt"]
    mode = checked["bundle"]["plan"]["mode"]
    if seconds is not None and (
        mode != "transient"
        or type(seconds) not in (float, int)
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("--every-seconds requires a finite positive interval and a transient archive")
    sheets = {}
    meta = {
        "schema": SCHEMA,
        "manifest_sha256": receipt["manifest_sha256"],
        "source_status": receipt["status"],
        "mode": mode,
        "every": every if seconds is None else None,
        "axis": "time_s" if seconds is not None else "step" if mode == "transient" else "iteration",
        **({"every_seconds": seconds} if seconds is not None else {}),
        "rows": sheets,
        **({"statistics": dict(statistics)} if statistics else {}),
    }
    tables = _tables(checked, every, meta)
    if supplement is not None:
        meta["review_tables"] = supplement.metadata()
        tables = chain(tables, supplement.sheets())
    with ZipFile(path, "x") as archive:
        for base, headers, stream in tables:
            page = 0
            while (first := next(stream, None)) is not None:
                page += 1
                name = base if page == 1 else f"{base} {page}"
                title = f"Fluent  /  {name}     ·     {receipt['status']}"
                chunk = chain((first,), islice(stream, _ROW_LIMIT - 1))
                sheets[name] = _sheet(archive, len(sheets) + 1, title, headers, chunk, base == "说明")
        _package(archive, sheets)
    meta["xlsx_sha256"] = signature(path)
    return meta


def run(checked, args, *, supplement=None):
    from . import time_stats

    stats = time_stats.request(args)
    checking = args.verify is not None
    if args.workbook_sha256 and not checking:
        raise ValueError("--workbook-sha256 requires --verify")
    if checking:
        root = directory(args.verify.resolve())
        if {p.name for p in root.iterdir()} != {FILE, RECEIPT}:
            raise ValueError("Unexpected workbook inventory")
        manifest = bound(root, RECEIPT)
        digest = signature(manifest, args.workbook_sha256)
        original = read_json(manifest, limit=1024**2)
        if "review_tables" in original and supplement is None:
            raise ValueError(
                "This extended workbook is verified with case review --verify on the complete review folder"
            )
        signature(bound(root, FILE), original["xlsx_sha256"])
        with TemporaryDirectory(prefix="cfd-sheet-") as tmp:
            meta = _render(
                checked,
                args.every,
                Path(tmp) / FILE,
                seconds=args.every_seconds,
                statistics=stats,
                supplement=supplement,
            )
        if canonical(original) != canonical(meta):
            raise ValueError(
                "Workbook cannot be reproduced with this archive, interval and statistics selection"
            )
        signature(manifest, digest)
        signature(bound(root, FILE), meta["xlsx_sha256"])
    else:
        root = fresh(args.output)
        try:
            with TemporaryDirectory(prefix=".export-", dir=root) as tmp:
                stage = Path(tmp)
                meta = _render(
                    checked,
                    args.every,
                    stage / FILE,
                    seconds=args.every_seconds,
                    statistics=stats,
                    supplement=supplement,
                )
                document(stage / RECEIPT, meta)
                for key in (FILE, RECEIPT):
                    (stage / key).rename(root / key)
            digest = signature(root / RECEIPT)
        except Exception:
            if not any(root.iterdir()):
                root.rmdir()
            raise
    status = meta["source_status"]
    return {
        **meta,
        "workbook_sha256": digest,
        "output": str(root),
        "verified": checking,
        "status": "review_required" if status == "review_required" else "exported",
        "integrity": "pinned" if args.workbook_sha256 else "self_consistency",
        "source_pinned": bool(args.manifest_sha256),
        "solver_started": False,
        "engineering_acceptance": None,
        **({"passed": status != "review_required"} if args.strict else {}),
    }
