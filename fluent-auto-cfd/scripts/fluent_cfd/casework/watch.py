"""A read-only console stream and a local, self-refreshing monitor. No server or Fluent connection."""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from contextlib import ExitStack, suppress
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from .storage import fresh
from .support import status

_ACTIVE = {"running", "saving"}
_STATUS = {
    "running": "运行中",
    "saving": "暂停保存中",
    "paused": "已暂停",
    "stopped": "已停止",
    "failed": "运行失败",
    "completed": "已完成",
    "target_reached": "达到稳态停止目标",
    "review_required": "需要复核",
}
_PHASE = {
    "preparing": "准备输入",
    "solving": "求解",
    "reopening": "复开核查",
    "checkpoint": "检查点已保存",
    "retrying": "准备重试",
    "finished": "已结束",
}
_END = {
    "terminal": "作业状态已结束",
    "sample_limit": "达到监测次数",
    "interrupted": "观察已停止",
    "stale_heartbeat": "状态长时间未刷新，请核查原作业",
    "monitor_error": "读取中断，请核查状态文件",
}
_WINDOW = 240


def _val(x, unit=""):
    if type(x) not in (float, int) or not math.isfinite(x):
        return "—"
    return (str(x) if type(x) is int else f"{x:.9g}") + unit


def _pct(x):
    return "—" if x is None else f"{x * 100:.2f}%"


def _line(rows, name):
    """Residuals in the current session only, logarithmic with zeros kept apart."""
    data = [(r["iteration"], r["residuals"].get(name)) for r in rows]
    positive = [v for _, v in data if v is not None and v > 0]
    lo = math.floor(math.log10(min(positive))) if positive else -1
    hi = math.ceil(math.log10(max(positive))) if positive else 0
    if hi <= lo:
        hi = lo + 1
    start, last = data[0][0], data[-1][0]
    paths = []
    dots = []
    gap = True
    for iteration, value in data:
        if value is None or not math.isfinite(value) or value < 0:
            gap = True
            continue
        x = 260 if start == last else 55 + 390 * (iteration - start) / (last - start)
        y = 110 if not value else 93 - 77 * (math.log10(value) - lo) / (hi - lo)
        if value > 0:
            paths.append(f"{'M' if gap else 'L'}{x:.2f},{y:.2f}")
        gap = not value
        marker = "#b06426" if gap else "#00776d"
        dots.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.1" fill="{marker}"><title>{iteration} · {_val(value)}</title></circle>'
        )
    axis = (
        f'<text x="260" y="130" text-anchor="middle">{start}</text>'
        if start == last
        else f'<text x="55" y="130">{start}</text><text x="445" y="130" text-anchor="end">{last}</text>'
    )
    zero = '<text x="46" y="114" text-anchor="end">0</text>' if any(v == 0 for _, v in data) else ""
    return f"""<article><h3>{escape(name)} <b>{_val(data[-1][1])}</b></h3>
<svg role="img" viewBox="0 0 460 140" aria-label="{escape(name)} 残差对迭代号">
<path d="M55 16H445 M55 54H445 M55 93H445" stroke="#cfdee6" fill="none"/>
<text x="46" y="20" text-anchor="end">1e{hi}</text><text x="46" y="97" text-anchor="end">1e{lo}</text>{zero}{axis}
<path d="{" ".join(paths)}" fill="none" stroke="#00776d" stroke-width="1.6"/>{"".join(dots)}</svg></article>"""


def _cards(rows):
    return "<dl>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in rows) + "</dl>"


def _html(sample, rows, interval, reason):
    p = sample["progress"]
    s = p.get("saved") or {}
    raw = sample.get("observed") or {}
    clock = raw.get("clock") or {}
    transient = p["mode"] == "transient"
    stats = sample.get("resources") or {}
    terminal = sample["status"] not in _ACTIVE
    if not terminal and not reason:
        refresh = f'<meta http-equiv="refresh" content="{max(1, math.ceil(interval))}">'
        message = "自动刷新中"
    else:
        refresh = ""
        message = _END.get(reason, "本次监测结束")
    phase = escape(_PHASE.get(sample.get("phase"), "未记录阶段"))
    status_text = escape(_STATUS.get(sample["status"], sample["status"]))
    phase = "　" + phase if sample["status"] == "running" and sample.get("phase") != "solving" else ""
    current = sample.get("latest") or {}
    name = escape(sample.get("session") or sample.get("checkpoint") or "—")
    a = [("观测迭代号", _val(current.get("iteration"))), ("本次进度", _pct(p.get("observed_fraction")))]
    b = [("保存迭代号", _val(s.get("iteration"))), ("计划完成比例", _pct(p.get("saved_fraction")))]
    if transient:
        a.extend(
            [
                ("观测流动时间", _val(clock.get("time_s"), " s")),
                ("观测物理步号", _val(clock.get("step"))),
                ("日志步长", _val(clock.get("dt_s"), " s")),
                ("求解段计划步长", _val(p.get("planned_dt_s"), " s")),
            ]
        )
        b.extend(
            [
                ("保存流动时间", _val(s.get("time_s"), " s")),
                ("已保存物理步数", _val(p.get("saved_steps"))),
                ("末次保存步长", _val(s.get("dt_s"), " s")),
                ("目标流动时间", _val(p.get("target_time_s"), " s")),
            ]
        )
    else:
        b.extend(
            [
                ("本次保存迭代数", _val(p.get("nominal_completed"))),
                ("计划迭代数", _val(p.get("nominal_target"))),
            ]
        )
    rss = stats.get("sampled_rss_bytes")
    c = [
        ("主机 CPU", _val(stats.get("sampled_cpu_percent_host"), "%")),
        ("等效用核", _val(stats.get("sampled_cpu_cores"))),
        ("进程工作集之和", f"{rss / 2**20:,.1f} MiB" if rss is not None else "—"),
        ("采样进程数", _val(stats.get("observed_processes"))),
    ]
    warnings = []
    if sample.get("retry_reason"):
        warnings.append("上一段重试原因　" + str(sample["retry_reason"]))
    if sample.get("review"):
        warnings.append("归档复核原因　" + str(sample["review"]))
    if sample.get("error"):
        warnings.append(str(sample["error"]))
    if raw.get("residual_warning"):
        warnings.append("本段日志暂时无法可靠提取残差。")
    if sample.get("heartbeat_stale"):
        status_text = "心跳中断 · 最后状态为" + status_text
        warnings.append("状态已超过两分钟未刷新，请在求解主机核查作业。")
    alerts = "".join(f'<p class="warning">{escape(s)}</p>' for s in warnings)
    title = "瞬态" if transient else "稳态"
    cards = ""
    if not terminal and sample.get("phase") == "solving":
        cards = f"<section><h2>本段日志观测 <small>尚未核验</small></h2>{_cards(a)}</section>"
    graphs = ""
    if rows:
        labels = dict.fromkeys(k for r in rows for k in r["residuals"])
        graphics = "".join(_line(rows, k) for k in labels)
        heading = "当前求解段残差" if sample.get("phase") == "solving" else "最后保存段的观测残差"
        graphs = f"""<h2>{heading}</h2><p>横轴为迭代号，纵轴为对数刻度。橙色点表示零值。只绘制轮询采集到的最近 {len(rows)} 条不同迭代记录，连线表示趋势。</p><aside>{graphics}</aside>"""
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fluent · 只读监测</title>
<style>
*{{box-sizing:border-box}}body{{background:#edf3f5;color:#17364c;margin:0;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}}
main{{width:min(1100px,94%);margin:24px auto}}h1,h2,h3,p,dd{{margin:0;overflow-wrap:anywhere}}h1{{font-size:27px}}h2{{font-size:19px}}h3{{font-size:15px}}
header,section,article{{padding:19px 24px;background:white;border:1px solid #d8e4e8;border-radius:12px;margin-bottom:13px}}
header{{color:white;background:#14344b;border:0}}header p{{color:#c9e1eb}}small{{font-weight:400;color:#87601f;margin-left:10px}}
dl{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr));margin:12px 0 0;gap:10px}}
dt{{color:#506c81;font-size:14px}}dd{{font-weight:600;font-variant-numeric:tabular-nums;font-size:19px}}b{{float:right;color:#037267}}
aside{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:0 12px;margin-top:12px}}
a{{color:#00675f}}svg{{display:block;width:100%}}text{{fill:#506c81;font-size:12px}}footer{{font-size:14px;color:#456479}}
.warning{{background:#ffefd8;color:#934913;padding:10px;margin-bottom:12px}}
</style><main><header><h1>{title}计算 · {status_text}{phase}</h1>
<p>只读监测　{name}　{escape(sample["sampled_at"])}　{message}</p></header>{alerts}{cards}
<section><h2>已确认保存 <small>{escape(s.get("checkpoint") or "尚无检查点")}</small></h2>{_cards(b)}</section>
<section><h2>作业资源采样</h2>{_cards(c)}</section>{graphs}
<footer>本页读取工作流状态，关闭或停止监测不会改变求解作业。日志观测可能因重试而回退。请以已保存的检查点和复核报告为准。　<a href="observations.jsonl">逐次观测记录</a></footer>
</main></html>
"""


def _page(root, sample, rows, interval, reason):
    dest = root / "index.html"
    text = _html(sample, rows, interval, reason)
    with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=root, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(text)
    try:
        if dest.is_symlink() or (dest.exists() and dest.stat().st_nlink != 1):
            raise ValueError("Live dashboard destination was replaced")
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def _stop(sample, index, limit):
    if sample["status"] not in _ACTIVE:
        return "terminal"
    if sample.get("heartbeat_stale"):
        return "stale_heartbeat"
    if limit is not None and index >= limit:
        return "sample_limit"
    return None


def stream(path, *, interval=None, samples=None, dashboard=None):
    """Yield one line-compatible observation at a time. A stop here never sends a solver signal."""
    if interval is None:
        interval = 1.0
    if type(interval) not in (float, int) or not math.isfinite(interval) or not 0.2 <= interval <= 3600:
        raise ValueError("Choose --interval between 0.2 and 3600 seconds")
    if samples is not None and (type(samples) is not int or samples < 1):
        raise ValueError("--samples must be a positive integer")
    if dashboard is not None and dashboard.resolve().is_relative_to(path.resolve()):
        raise ValueError("Keep the monitoring dashboard outside the run")
    with ExitStack() as stack:
        rows = deque(maxlen=_WINDOW)
        root = sample = reason = session = None
        index = 0
        try:
            while True:
                now = time.monotonic()
                data = status(path)
                index += 1
                if dashboard is not None and root is None:
                    root = fresh(dashboard)
                    journal = stack.enter_context(
                        (root / "observations.jsonl").open("x", encoding="utf-8", newline="\n")
                    )
                sample = {
                    **data,
                    "sequence": index,
                    "sampled_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
                }
                reason = _stop(sample, index, samples)
                if reason:
                    sample["watch_stop_reason"] = reason
                if root is not None:
                    name = (
                        sample.get("session")
                        if sample.get("phase") == "solving"
                        else sample.get("checkpoint")
                    )
                    if name != session or sample.get("phase") == "retrying":
                        rows.clear()
                    session = name
                    latest = sample.get("latest")
                    if latest and sample.get("phase") == "solving":
                        if rows and latest["iteration"] < rows[-1]["iteration"]:
                            rows.clear()
                        if not rows or latest["iteration"] != rows[-1]["iteration"]:
                            rows.append(latest)
                    sample["dashboard"] = str(root / "index.html")
                    journal.write(
                        json.dumps(sample, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                        + "\n"
                    )
                    journal.flush()
                    _page(root, sample, rows, interval, reason)
                yield sample
                if reason:
                    return
                time.sleep(max(0.0, interval - (time.monotonic() - now)))
        except (KeyboardInterrupt, GeneratorExit):
            reason = "interrupted"
            raise
        finally:
            if root is not None and sample and reason in (None, "interrupted"):
                with suppress(OSError, ValueError):
                    _page(root, sample, rows, interval, reason or "monitor_error")
