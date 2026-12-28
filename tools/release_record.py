"""Render the maintained Chinese notes, test counts and searchable Git history offline."""

from __future__ import annotations

import csv
import io
import re
from html import escape
from pathlib import Path


def _inline(text: str, commits: set[str]) -> str:
    def replace(match):
        value = match[1]
        if value.startswith("**"):
            return "<strong>" + escape(value[2:-2]) + "</strong>"
        key = value[1:-1]
        encoded = "<code>" + escape(key) + "</code>"
        return f'<a href="#c-{key}">{encoded}</a>' if key in commits else encoded

    parts = []
    last = 0
    for match in re.finditer(r"(`[^`]+`|\*\*.+?\*\*)", text):
        parts.append(escape(text[last : match.start()]))
        parts.append(replace(match))
        last = match.end()
    return "".join(parts) + escape(text[last:])


def _notes(md: str, commits: set[str]) -> str:
    """Only the structures used by DEVELOPMENT.md. Raw HTML and links are never executed."""
    blocks = []
    for index, part in enumerate(re.split(r"^## ", md, flags=re.M)[1:], 1):
        title, body = part.split("\n", 1)
        content = []
        for block in re.split(r"\n{2,}", body.strip()):
            lines = block.splitlines()
            if block.startswith("```powershell\n") and lines[-1] == "```":
                content.append("<pre><code>" + escape("\n".join(lines[1:-1])) + "</code></pre>")
            elif block.startswith("|"):
                rows = []
                for i, row in enumerate(lines):
                    if i == 1:
                        continue
                    tag = "td" if i else "th"
                    cells = [
                        f"<{tag}>{_inline(c.strip(), commits)}</{tag}>" for c in row.strip("|").split("|")
                    ]
                    rows.append("<tr>" + "".join(cells) + "</tr>")
                content.append(
                    '<div class="scroll"><table class="stages">' + "".join(rows) + "</table></div>"
                )
            elif block.startswith("- ") or block.startswith("1. "):
                tag = "ul" if block.startswith("- ") else "ol"
                items = [_inline(re.sub(r"^(-|\d+\.) ", "", line), commits) for line in lines]
                content.append(f"<{tag}>" + "".join(f"<li>{entry}</li>" for entry in items) + f"</{tag}>")
            else:
                content.append("<p>" + _inline(block, commits) + "</p>")
        anchor = "build" if title == "开发者复现" else f"notes-{index}"
        blocks.append(f'<section id="{anchor}"><h2>{escape(title)}</h2>{"".join(content)}</section>')
    if not blocks:
        raise ValueError("Missing development sections")
    return "".join(blocks)


def _test_sections(report: dict) -> str:
    suite, parity = report["pytest"], report["parity"]
    buckets = suite["按文件统计的跳过数"]
    groups = parity["groups"]
    types = parity["by_extension"]
    if (
        sum(buckets.values()) != suite["skipped"]
        or suite["passed"] + suite["failed"] + suite["skipped"] != suite["total"]
        or sum(types.values()) != parity["files"]
        or sum(g["files"] for g in groups.values()) != parity["files"]
        or sum(g["tasks"] for g in groups.values()) != parity["tasks"]
        or any(len(g["checks"]) != g["tasks"] for g in groups.values())
    ):
        raise ValueError("Inconsistent validation totals")
    rows = []
    for label, group in groups.items():
        items = "".join(f"<code>{escape(name)}</code> " for name in group["checks"])
        rows.append(
            f"<details><summary>{escape(label)} · {int(group['tasks'])} 组任务，{int(group['files'])} 个文件</summary>"
            f'<div class="checks">{items}</div></details>'
        )
    skip = "".join(
        f"<tr><td><code>{escape(path)}</code></td><td>{int(n)}</td></tr>" for path, n in buckets.items()
    )
    files = "".join(
        f"<span><b>{int(n)}</b> {escape(ext.lstrip('.').upper())}</span>" for ext, n in types.items()
    )
    return (
        f"<p>共 {int(suite['total'])} 项，失败 {int(suite['failed'])} 项。{escape(suite['补测说明'])}</p>"
        f"<details><summary>查看 {int(suite['skipped'])} 项跳过原因</summary>"
        f"<p>{escape(suite['跳过说明'])}</p><table><tr><th>测试文件</th><th>项数</th></tr>{skip}</table></details>"
        "<h3>Windows 控制台与 Python Skill 对照</h3>"
        f'<p>{escape(parity["口径"])}</p><div class="types">{files}</div>' + "".join(rows)
    )


def render_record(notes: bytes, csv_log: bytes, report: dict) -> bytes:
    rows = list(csv.reader(io.StringIO(csv_log.decode("utf-8-sig"))))[1:]
    keys = {r[0][:7] for r in rows}
    if (
        not rows
        or len(keys) != len(rows)
        or len(rows) != report["commits"]
        or report["source_commit"] != rows[-1][0]
        or any(not re.fullmatch("[a-f0-9]{40}", r[0]) for r in rows)
    ):
        raise ValueError("Unexpected Git history")
    history = []
    for commit, date, subject in reversed(rows):
        short = commit[:7]
        history.append(
            f'<tr id="c-{short}" data-id="{commit}"><td><a href="#c-{short}" title="{commit}"><code>{short}</code></a></td>'
            f'<td><time datetime="{escape(date)}">{escape(date[:10])} {escape(date[11:19])}</time></td>'
            f"<td>{escape(subject)}</td></tr>"
        )
    values = {
        "VERSION": escape(report["version"]),
        "HEAD": escape(report["source_commit"]),
        "COMMITS": str(len(rows)),
        "PASSED": str(int(report["pytest"]["passed"])),
        "SKIPPED": str(int(report["pytest"]["skipped"])),
        "TASKS": str(int(report["parity"]["tasks"])),
        "FILES": str(int(report["parity"]["files"])),
        "TESTS": _test_sections(report),
        "HISTORY": "".join(history),
        "NOTES": _notes(notes.decode("utf-8"), keys),
    }
    template = Path(__file__).with_name("release_record.html.in").read_text(encoding="utf-8")
    return re.sub(r"@@([A-Z]+)@@", lambda match: values[match[1]], template).encode()
