"""Bounded observations for managed runs. Never treat log output as a saved checkpoint."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

from . import evidence

_LIMIT = 128 * 1024
_FLOW = re.compile(rf"^Flow time\s*=\s*({evidence._NUMBER})\s*s?,\s*time step\s*=\s*(\d{{1,18}})\s*$", re.I)
STALE_S = 120


def _tail(path):
    """Snapshot complete lines only, even if the solver appends during the read."""
    if path.is_symlink() or not path.is_file():
        return ""
    with path.open("rb") as file:
        st = os.fstat(file.fileno())
        if st.st_nlink != 1:
            return ""
        offset = max(0, st.st_size - _LIMIT)
        if offset:
            file.seek(offset - 1)
            boundary = file.read(1) == b"\n"
        data = file.read(min(st.st_size, _LIMIT))
    if offset and not boundary:
        data = data.partition(b"\n")[2]
    return data.rpartition(b"\n")[0].decode("ascii", "replace")


def _last_clock(lines):
    for raw in reversed(lines):
        line = raw.strip()
        try:
            if match := evidence._CLOCK.fullmatch(line):
                clock = evidence._read_clock(match)
                if not 0 <= clock["step"] < 2**63 or clock["time_s"] < 0 or clock["dt"] <= 0:
                    return None
                return {
                    "marker": "CFDW_" + match[1],
                    "step": clock["step"],
                    "time_s": clock["time_s"],
                    "dt_s": clock["dt"],
                }
            if match := _FLOW.fullmatch(line):
                at = evidence._num(match[1])
                if at < 0:
                    return None
                return {"marker": "flow_time", "step": int(match[2]), "time_s": at, "dt_s": None}
        except (ValueError, OverflowError):
            return None
    return None


def observe(path, *, transient, after=-1):
    """Latest live text in this native process. No evidence crosses a retry or reopen."""
    try:
        tail = _tail(Path(path))
    except OSError:
        return {}
    if not tail:
        return {}
    lines = tail.splitlines()
    result = {}
    if transient and (clock := _last_clock(lines)):
        result["clock"] = clock
    boundary = next(
        (i for i in range(len(lines) - 1, -1, -1) if evidence._BEGIN.fullmatch(lines[i].strip())), None
    )
    if boundary is not None:
        begin = evidence._BEGIN.fullmatch(lines[boundary].strip())
        if max(map(len, begin.groups())) <= 18:
            offset, steps, subdivision = map(int, begin.groups())
            result["block"] = {"offset": offset, "count": steps, "subdivision": subdivision}
        # Fluent can print the last iterate before the first new one in
        # every block. Do not count that restart echo as fresh progress.
        previous = next(
            (i + 1 for i in range(boundary - 1, -1, -1) if evidence._BEGIN.fullmatch(lines[i].strip())), 0
        )
        try:
            prior = evidence.residuals("\n".join(lines[previous:boundary]), after=after)
            if prior:
                after = prior[-1]["iteration"]
        except (ValueError, OverflowError):
            result["prior_window_incomplete"] = True
        lines = lines[boundary + 1 :]
    try:
        rows = evidence.residuals("\n".join(lines), after=after)
        if rows:
            result["latest"] = rows[-1]
    except (ValueError, OverflowError):
        # Corrupt or incomplete output is for the evidence parser to adjudicate.
        # Live monitoring must never stop a computation or show invented values.
        result["residual_warning"] = "unreadable_window"
    return result


def clear(state):
    for name in ("observed", "latest", "_tick"):
        state.pop(name, None)


def update(state, folder):
    if state.get("phase") != "solving":
        clear(state)
        return
    first = (state.get("last_clock") or {}).get("iteration", state.get("start_iteration", -1))
    observed = observe(
        folder / "fluent.trn",
        transient=state.get("mode") == "transient",
        after=first if type(first) is int else -1,
    )
    state.pop("latest", None)
    state.pop("observed", None)
    if not observed:
        return
    if "latest" in observed:
        state["latest"] = observed.pop("latest")
    state["observed"] = dict(observed, session=folder.name, verified=False)


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _saved(state, transient):
    raw = state.get("final") or state.get("last_clock")
    if not raw or not state.get("checkpoint"):
        return None
    saved = {"checkpoint": state["checkpoint"], "iteration": raw.get("iteration")}
    if transient:
        saved.update(step=raw.get("step"), time_s=raw.get("time_s"), dt_s=state.get("last_dt_s"))
    return saved


def progress(state):
    """Keep nominal workload, physical steps and native solver iterations distinct."""
    mode = state.get("mode")
    if not mode:
        mode = "transient" if "target_time_s" in state else "steady"
    transient = mode == "transient"
    saved = _saved(state, transient)
    completed = state.get("completed", 0)
    total = state.get("total")
    info = {
        "mode": mode,
        "saved": saved,
        "nominal_completed": completed,
        "nominal_target": total,
        "saved_fraction": None,
        "observed_fraction": None,
    }
    live = state.get("status") in ("running", "saving") and state.get("phase") == "solving"
    obs = state.get("observed") or {}
    observable = live and obs.get("session") == state.get("session")
    if transient:
        start = state.get("start_time_s")
        end = state.get("target_time_s")
        info.update(
            start_time_s=start,
            target_time_s=end,
            saved_steps=state.get("physical_steps", 0),
            planned_dt_s=state.get("effective_dt_s") if live else None,
        )
        if _number(start) and _number(end) and end > start:
            if not saved:
                info["saved_fraction"] = 0.0
            elif _number(saved["time_s"]):
                info["saved_fraction"] = (saved["time_s"] - start) / (end - start)
                info["saved_elapsed_s"] = saved["time_s"] - start
            at = (obs.get("clock") or {}).get("time_s")
            if (
                observable
                and _number(at)
                and at >= start
                and (not saved or not _number(saved["time_s"]) or at >= saved["time_s"])
            ):
                info["observed_elapsed_s"] = at - start
                info["observed_fraction"] = (at - start) / (end - start)
    elif _number(total) and total > 0:
        info["saved_fraction"] = completed / total
        base = state.get("start_iteration")
        current = (state.get("latest") or {}).get("iteration")
        if observable and _number(base) and _number(current) and current >= base + completed:
            info["observed_fraction"] = (current - base) / total
    for key in ("observed_fraction", "saved_fraction"):
        value = info[key]
        if value is not None and math.isclose(value, 1.0, rel_tol=1e-12):
            info[key] = 1.0
    return info
