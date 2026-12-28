"""Bounded Fluent console observations. No journal evaluation and no acceptance decisions."""

from __future__ import annotations

import codecs
import csv
import math
import re
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path

from ..results import document
from .figure_export import export_options, settings
from .storage import regular, signature, staged_output
from .support import diagnostic_rules

_HEADER = re.compile(r"^iter\s+(.+?)\s+time/iter$", re.I)
_KEY = re.compile(r"[a-z0-9][a-z0-9_./:-]{0,74}")
_CLOCK = re.compile(r"^Flow time\s*=\s*(\S+?)\s*s?,\s*time step\s*=\s*(\d{1,16})\b", re.I)
_REVERSE = re.compile(
    r"\breversed flow on\s+(\d{1,16})\s+faces?\s+(?:of|on)\s+([\w-]+)\s+(\d{1,12})\b", re.I
)
_CHECK = re.compile(r"^(?:>\s*)?/?solve/monitors/residual/check-convergence\?(?:\s+(.*))?$", re.I)
_CONVERGED = re.compile(r"^!\s*(\d{1,16})\s+solution is converged\b", re.I)
_ETA = re.compile(r"\d+:\d{1,2}:\d{1,2}")
_RULES = [(code, re.compile(expr, re.I), hint) for code, expr, hint in diagnostic_rules()]
_BLOCK = 65536
_WINDOW = 1500


def _number(text):
    if not re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[EDed][+-]?[0-9]+)?", text):
        return None
    value = float(text.lower().replace("d", "e"))
    return value if math.isfinite(value) and value >= 0 else None


def _lines(path, size, limit, meta):
    """Scan a fixed byte snapshot, even if a writer appends while it is being read."""
    with path.open("rb") as raw:
        mark = raw.read(4)
        codec, width = ("utf-8", 1)
        has_bom = mark.startswith((codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        if mark.startswith(codecs.BOM_UTF16_LE):
            codec, width = "utf-16-le", 2
        elif mark.startswith(codecs.BOM_UTF16_BE):
            codec, width = "utf-16-be", 2
        elif b"\0" in mark:
            raise ValueError("Expected a text transcript")
        start = max(0, size - limit) if limit else 0
        start -= start % width
        discard = bool(start)
        if start:
            raw.seek(start - width)
            discard = raw.read(width) != "\n".encode(codec)
        raw.seek(start)
        meta.update(
            start_byte=start,
            snapshot_bytes=size,
            encoding=codec,
            encoding_is_assumed=not has_bom,
            replacement_characters=0,
        )
        decoder = codecs.getincrementaldecoder(codec)(errors="replace")
        pending = ""
        while raw.tell() < size:
            data = raw.read(min(size - raw.tell(), _BLOCK))
            if not data:
                raise ValueError("Transcript was truncated during reading")
            chunk = decoder.decode(data, final=raw.tell() == size)
            meta["replacement_characters"] += chunk.count("\ufffd")
            if "\0" in chunk:
                raise ValueError("Binary file or unsupported transcript encoding")
            lines = (pending + chunk).split("\n")
            pending = lines.pop()
            for line in lines:
                if not discard and len(line) <= _BLOCK:
                    yield line.lstrip("\ufeff").strip()
                else:
                    meta["skipped_lines"] += 1
                discard = False
            if discard or len(pending) > _BLOCK:
                pending = ""
                discard = True
        if discard or pending.strip():
            # An incomplete final row may be changing under a live writer.
            meta["unfinished_tail"] = True


def _table(stack, folder, name, headers):
    if not folder:
        return None
    stream = stack.enter_context((folder / name).open("x", encoding="utf-8-sig", newline=""))
    writer = csv.writer(stream)
    writer.writerow(headers)
    return writer


def _plots(folder, rows):
    from .graphics import _line_plot

    if not rows:
        return
    labels = list(rows[-1][1])
    index = [it for it, _ in rows]
    for i in range(0, len(labels), 8):
        values = {k: [row[k] for _, row in rows] for k in labels[i : i + 8]}
        _line_plot(
            folder / f"residuals-{i // 8 + 1:02d}.png",
            "Observed Fluent residuals",
            f"Last {len(rows)} printed rows in one segment. No convergence verdict.",
            index,
            values,
            xlabel="Printed iteration",
            ylabel="Reported residual",
            log=True,
        )


def _reduce(lines, folder, plots):
    labels = ()
    clocks = None
    window = deque(maxlen=_WINDOW)
    events = Counter()
    locations = {}
    counter = Counter()
    back = {}
    segment = 0
    last_step_row = 0
    last_check = last_converged = None
    with ExitStack() as stack:
        values_csv = _table(
            stack, folder, "residuals.csv", ["segment", "iteration", "quantity", "residual"]
        )
        clock_csv = _table(
            stack,
            folder,
            "steps.csv",
            ["step", "flow_time_s", "observed_dt_s", "last_printed_iteration", "new_printed_rows"],
        )
        for n, line in enumerate(lines, 1):
            if not line:
                continue
            if match := _HEADER.fullmatch(line):
                found = tuple(match[1].lower().split())
                if (
                    not 1 <= len(found) <= 128
                    or len(set(found)) != len(found)
                    or not all(_KEY.fullmatch(x) for x in found)
                ):
                    counter["ambiguous_headers"] += 1
                    labels = ()
                    continue
                if found != labels:
                    labels = found
                    window.clear()
                counter["headers"] += 1
                continue
            if labels and line[0].isdigit():
                parts = line.split()
                end = len(labels) + 1
                if (
                    len(parts) > end
                    and _ETA.fullmatch(parts[end])
                    and re.fullmatch(r"[0-9]{1,16}", parts[0])
                ):
                    it = int(parts[0])
                    values = [_number(s) for s in parts[1:end]]
                    if None in values:
                        counter["invalid_residual_rows"] += 1
                        window.clear()
                        continue
                    data = dict(zip(labels, values, strict=True))
                    if window and (it, data) == window[-1]:
                        counter["duplicate_rows"] += 1
                        continue
                    if window and it <= window[-1][0]:
                        counter["iteration_resets"] += 1
                        window.clear()
                    if not window:
                        segment += 1
                    if window and it > window[-1][0] + 1:
                        counter["nonconsecutive_rows"] += 1
                    window.append((it, data))
                    counter["rows"] += 1
                    if values_csv:
                        values_csv.writerows((segment, it, k, v) for k, v in data.items())
                    continue
            if match := _CLOCK.match(line):
                now, step = _number(match[1]), int(match[2])
                if now is None:
                    counter["invalid_clocks"] += 1
                    continue
                dt = None
                if clocks:
                    last_t, last_step = clocks["flow_time_s"], clocks["step"]
                    if now == last_t and step == last_step:
                        counter["duplicate_clocks"] += 1
                        continue
                    if now > last_t and step == last_step + 1:
                        dt = now - last_t
                    else:
                        counter["discontinuous_clocks"] += 1
                added = counter["rows"] - last_step_row
                last_step_row = counter["rows"]
                counter["clocks"] += 1
                clocks = {
                    "step": step,
                    "flow_time_s": now,
                    "observed_dt_s": dt,
                    "last_printed_iteration": window[-1][0] if added and window else None,
                    "new_printed_rows": added,
                }
                if clock_csv:
                    clock_csv.writerow(clocks.values())
                continue
            if match := _REVERSE.search(line):
                key = f"{match[2][:60]} {match[3]}"
                if len(back) < 256 or key in back:
                    record = back.setdefault(key, {"messages": 0, "max_faces": 0})
                    record["messages"] += 1
                    record["last_reported_faces"] = int(match[1])
                    record["max_faces"] = max(record["max_faces"], int(match[1]))
                else:
                    counter["other_reverse_messages"] += 1
            if match := _CHECK.fullmatch(line):
                # A journal echo can be rejected later. Do not infer active settings or
                # associate the reply order with an unrelated residual table header.
                answers = (match[1] or "").lower().split()
                recognized = 1 <= len(answers) <= 128 and set(answers) <= {"yes", "no"}
                counter["residual_check_commands"] += 1
                last_check = {
                    "scanned_line": n,
                    "yes": answers.count("yes") if recognized else None,
                    "no": answers.count("no") if recognized else None,
                    "all_no": "yes" not in answers if recognized else None,
                }
            if match := _CONVERGED.match(line):
                counter["native_convergence_messages"] += 1
                last_converged = {"scanned_line": n, "iteration": int(match[1])}
            for code, expr, _ in _RULES:
                if expr.search(line):
                    events[code] += 1
                    locations[code] = n
    if plots and window:
        _plots(folder, window)
    return {
        "printed_rows": counter["rows"],
        "segments": segment,
        "observed_clocks": counter["clocks"],
        "latest_clock": clocks,
        "last_window": None
        if not window
        else {
            "rows": len(window),
            "first_iteration": window[0][0],
            "last_iteration": window[-1][0],
            "latest": window[-1][1],
            "first": window[0][1],
        },
        "counts": dict(counter),
        "convergence": {
            "last_residual_check_echo": last_check,
            "last_native_message": last_converged,
            "verified": False,
        },
        "reverse_flow_messages": back,
        "findings": [
            {
                "code": code,
                "messages": events[code],
                "last_scanned_line": locations[code],
                "next_check": hint,
            }
            for code, _, hint in _RULES
            if events[code]
        ],
    }


def scan(path: Path, *, tail_mib=None, full=False, output=None, plots=False, dpi=None, formats=()):
    publication = settings(plots, dpi, formats)
    if tail_mib is not None and (type(tail_mib) is not int or tail_mib <= 0 or full):
        raise ValueError("Choose a positive --tail-mib or --full")
    if plots and not output:
        raise ValueError("--plots requires a new --output folder")
    path = regular(path)
    start = path.stat()
    meta = {"skipped_lines": 0, "unfinished_tail": False}
    lines = _lines(path, start.st_size, None if full else (tail_mib or 4) * 1024**2, meta)
    with ExitStack() as stack:
        root = stage = None
        if output is not None:
            root = Path(output).resolve()
            stage = stack.enter_context(staged_output(output, "log.json"))
        if publication:
            stack.enter_context(export_options(**publication))
        summary = _reduce(lines, stage, plots)
        end = path.stat()
        if (
            (end.st_dev, end.st_ino) != (start.st_dev, start.st_ino)
            or end.st_size < start.st_size
            or (end.st_size == start.st_size and end.st_mtime_ns != start.st_mtime_ns)
        ):
            raise ValueError("Transcript was rotated or overwritten during reading")
        result = {
            "schema": "fluent-log-snapshot/v1",
            "status": "scanned",
            "launched": False,
            "scope": {**meta, "grew_while_reading": end.st_size > start.st_size},
            "verified": False,
            **summary,
            "limits": [
                "Echoed checks may be rejected, changed or incomplete. A transient message may cover only one step.",
                "Printed observations only. A solver message does not verify convergence, exit or conservation.",
                "Reverse-flow messages count reports, not unique faces, area, mass flow or persistent backflow.",
                "Observed dt requires consecutive increasing printed step clocks. Missing values are unknown.",
            ],
        }
        if stage:
            if publication:
                result["figure_export"] = publication
            items = sorted(stage.iterdir())
            result["exports"] = {p.name: signature(p) for p in items}
            document(stage / "log.json", result)
            result["saved"] = {"directory": str(root), "sha256": signature(stage / "log.json")}
    return result
