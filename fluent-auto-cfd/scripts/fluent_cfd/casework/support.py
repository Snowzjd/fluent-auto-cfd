"""Portable discovery, bounded status reads, and evidence-based failure triage."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

from .storage import SCHEMA, directory, read_json


def _available_cpus():
    """Bound the host estimate by the CPUs granted to this process, if exposed."""
    import psutil

    physical = psutil.cpu_count(logical=False)
    logical = psutil.cpu_count() or os.cpu_count()
    try:
        affinity = len(psutil.Process().cpu_affinity()) or None
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        affinity = None
    available = min(n for n in (physical or logical or 1, logical, affinity) if n)
    return {
        "logical_cpus": logical,
        "physical_cores": physical,
        "affinity_cpus": affinity,
        "recommended_cores": min(1024, max(1, available - 1)),
    }


def cores(value):
    return _available_cpus()["recommended_cores"] if value == "auto" else int(value)


def preflight(
    case, *, req, data=None, sha256_case=None, sha256_data=None, exe=None, udf_dir=None, out_root=None
):
    from .. import environment, runtime
    from .runner import assess, first_journal

    bundle, _ = assess(
        case, data=data, req=req, udf_dir=udf_dir, sha256_case=sha256_case, sha256_data=sha256_data
    )
    source, plan, hashes = bundle["source"], bundle["plan"], bundle["udf"]
    info = source["case"]
    _, plan_detail = first_journal(bundle)
    errors = []
    warnings = []
    if schedule := plan.get("auto_time"):
        if schedule["purpose"] == "trial":
            warnings.append(
                "No confirmed physical end time. A bounded trial is scheduled for inspection only."
            )
        if schedule["purpose"] == "limited":
            warnings.append("The accepted step budget covers only part of the inherited target.")
        if schedule["dt_source"] == "duration_partition":
            warnings.append(
                "Initial dt was estimated from the duration. Verify temporal resolution independently."
            )
        if schedule["nonuniform_boiling_tail"]:
            warnings.append("A shorter final boiling step requires a phase inventory check.")
    if req.experimental:
        warnings.append(
            "Experimental release or build. Validate on a trusted reference before production use."
        )
    cpus = _available_cpus()
    if req.cores > (cpus["logical_cpus"] or 1):
        warnings.append("Requested cores exceed detected logical processors")
    if cpus["affinity_cpus"] and req.cores > cpus["affinity_cpus"]:
        warnings.append("Requested cores exceed the current process CPU affinity")
    if hashes:
        warnings.append("Existing native UDF sources and hooks require a separate code review")
    target = Path(out_root or ".").resolve()
    launcher = None
    resources = None
    detected = []
    if os.name != "nt" or sys.maxsize < 2**32:
        errors.append("Managed native execution currently requires 64-bit Windows Python")
    else:
        try:
            detected = environment.discover()
            launcher = environment.select_fluent(exe, plan["release"])
        except RuntimeError as exc:
            errors.append(str(exc))
        try:
            resources = runtime.check_resources(target)
            if not resources["ok"]:
                errors.append("Insufficient memory, commit headroom or disk space")
        except (OSError, RuntimeError) as exc:
            errors.append(str(exc))
        try:
            runtime._reject_external_sessions()
        except RuntimeError:
            errors.append("Another Fluent session is active. Managed runs are serialized.")
    tail = int(bool(plan.get("tail_s")) and plan["total"] > 1)
    sessions = math.ceil((plan["total"] - tail) / plan["checkpoint"]) + tail
    case_bytes = case.stat().st_size
    data_bytes = data.stat().st_size if data else case_bytes * 3
    # A planning estimate only. Legacy and CFF storage, compression and
    # transient field inventories differ; the runtime still checks free space.
    estimate = (case_bytes + data_bytes) * (sessions + 3 + (sessions + 1 if hashes else 0))
    with_retries = estimate + (case_bytes + data_bytes) * sessions * req.retries * (2 if hashes else 1)
    if resources and with_retries > resources["free_disk_bytes"]:
        warnings.append("Estimated checkpoint storage exceeds current free space")
    return {
        "status": "blocked" if errors else "ready",
        "launched": False,
        "license_checked": False,
        "solver": str(launcher) if launcher else None,
        "detected": detected,
        "release": plan["release"],
        "case_release": info["release"],
        "plan": plan,
        **plan_detail,
        "cells": info["cellCount"],
        "phases": info["phases"],
        "sources": source["files"],
        "udf_sources": hashes,
        "host": {
            "platform": sys.platform,
            **cpus,
            "requested_cores": req.cores,
        },
        "resources": resources,
        "checkpoint_estimate_bytes": estimate,
        "planned_sessions": sessions,
        "checkpoint_estimate_with_retries_bytes": with_retries,
        "warnings": warnings,
        "blocking_reasons": errors,
    }


def _tail(path, limit=512 * 1024):
    if path.is_symlink() or not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - limit))
        return f.read(limit).decode("utf-8", errors="replace")


def _snapshot(folder, host_cpus=None):

    samples = []
    for line in _tail(folder / "resources.jsonl").splitlines()[-4:]:
        try:
            sample = json.loads(line)
            if not isinstance(sample, dict) or not isinstance(sample.get("processes"), list):
                continue
            if not isinstance(sample.get("phase"), str):
                continue
            values = [
                sample["elapsed_s"],
                *(
                    sample.get(k)
                    for k in ("free_disk_bytes", "available_physical_bytes")
                    if sample.get(k) is not None
                ),
            ]
            for proc in sample["processes"]:
                values.extend(
                    [
                        proc["pid"],
                        proc["creation_time_100ns"],
                        proc.get("rss_bytes", 0),
                        proc.get("cpu_time_s", 0),
                    ]
                )
            if all(type(x) in (int, float) and x >= 0 and math.isfinite(x) for x in values):
                samples.append(sample)
        except (ValueError, KeyError, TypeError, OverflowError, AttributeError):
            continue
    if not samples:
        return None
    last = samples[-1]
    rows = last["processes"]
    utilization = used_cores = None
    if len(samples) >= 2:
        previous = samples[-2]

        def cpu(record):
            return {
                (r["pid"], r["creation_time_100ns"]): float(r["cpu_time_s"])
                for r in record["processes"]
                if "cpu_time_s" in r
            }

        after, before = cpu(last), cpu(previous)
        interval = last["elapsed_s"] - previous["elapsed_s"]
        if interval > 0 and before.keys() & after.keys():
            d = math.fsum(max(0, after[k] - before[k]) for k in after.keys() & before.keys())
            used_cores = round(d / interval, 4)
            if type(host_cpus) is int and host_cpus > 0:
                utilization = round(100 * d / interval / host_cpus, 2)
    result = {
        "phase": last["phase"],
        "elapsed_s": last["elapsed_s"],
        "observed_processes": len(rows),
        "sampled_cpu_percent_host": utilization,
        "sampled_cpu_cores": used_cores,
        "host_logical_cpus": host_cpus,
        "sampled_rss_bytes": sum(r.get("rss_bytes", 0) for r in rows),
        "free_disk_bytes": last.get("free_disk_bytes"),
        "available_physical_bytes": last.get("available_physical_bytes"),
    }
    if (folder / "execution.json").is_file():
        try:
            receipt = read_json(folder / "execution.json")
            result.update(cleanup_verified=receipt["cleanup_verified"], returncode=receipt["returncode"])
        except (OSError, ValueError, KeyError):
            result["cleanup_verified"] = None
    return result


def status(path):
    from . import telemetry

    root = directory(path.resolve())
    state = read_json(root / "case-status.json")
    if state.get("schema") != SCHEMA:
        raise ValueError("Unrecognized Case archive")
    old = "mode" not in state
    if old and (root / "case-request.json").is_file():
        # Older status files omitted the mode and restart clock. Read stored
        # request metadata only. No archive replay or solver launch here.
        try:
            req = read_json(root / "case-request.json", limit=8 * 1024 * 1024)
        except (OSError, ValueError):
            req = {}
            state["metadata_warning"] = "older_request_unavailable"
        plan = req.get("plan") or {}
        start = (req.get("source") or {}).get("restart") or {}
        state["mode"] = plan.get("mode")
        state.setdefault("total", plan.get("total"))
        state.setdefault("start_iteration", start.get("iteration", 0))
        if state["mode"] == "transient":
            state.setdefault("start_time_s", start.get("time_s", 0.0))
    name = state.get("session") or ("reopen" if state.get("reopened") else state.get("checkpoint"))
    active = state["status"] in ("running", "saving")
    if name and re.fullmatch(r"part-\d{4,9}|reopen", name):
        folder = root / name
        if folder.exists():
            folder = directory(folder)
            state["resources"] = _snapshot(folder, state.get("host_logical_cpus"))
            if state["resources"]:
                state["resources"]["session"] = name
            if old and active:
                telemetry.update(state, folder)
    if active:
        state["heartbeat_age_s"] = max(0, round(time.time() - state["updated_unix_s"], 2))
        state["heartbeat_stale"] = state["heartbeat_age_s"] > telemetry.STALE_S
    state["progress"] = telemetry.progress(state)
    if old and not active and state["progress"]["mode"] == "transient":
        saved = state["progress"]["saved"]
        if saved and saved.get("dt_s") is None and re.fullmatch(r"part-\d{4,9}", saved["checkpoint"]):
            # A historical status omitted dt. Only associate a printed step
            # size with it when both stored coordinates match a save marker.
            folder = root / saved["checkpoint"]
            if folder.is_dir():
                clock = telemetry.observe(directory(folder) / "fluent.trn", transient=True).get("clock")
                if (
                    clock
                    and clock["marker"] == "CFDW_SAVED"
                    and clock["step"] == saved["step"]
                    and math.isclose(clock["time_s"], saved["time_s"], rel_tol=1e-11)
                ):
                    saved.update(dt_s=clock["dt_s"], dt_source="matching_save_marker")
    return state


def diagnostic_rules():
    return [
        (
            "native_early_stop",
            r"native_early_stop",
            "原 Case 的停止判据提前结束稳态迭代。核对实际迭代数和连续几次报告。",
        ),
        (
            "reconstructed_phase_source",
            r"reconstructed_phase_source",
            "核对原始与复开 Data 的相变源项差异及主变量误差，保留原始 Data。",
        ),
        (
            "reconstructed_boundary_flux",
            r"reconstructed_boundary_flux",
            "对照原生边界报告和面重建证据，查看 port-directions.csv 与归档原始质量偏差。",
        ),
        (
            "license",
            r"license checkout failed|license manager error|no valid license|license server.*down",
            "检查 Fluent 版本、许可服务器和并行授权。不要修改算例。",
        ),
        (
            "precision_release",
            r"incompatible fluent release|unexpected fluent version|no verified|no fluent|version or build",
            "核对 Case 保存版本与启动器。可以显式指定安装路径，跨版本请先用参考算例做对照。",
        ),
        (
            "resource",
            r"resource stop|resource preflight|memory allocation|no space left|out of memory",
            "确认内存、提交余量和检查点磁盘空间，必要时减少核数或降低保存频率。",
        ),
        (
            "timeout",
            r"timeout|without console or transcript",
            "检查最后一条原生提示及日志更新时间。确认求解仍在推进后再延长相应超时。",
        ),
        (
            "udf",
            r"cannot load|not compiled for parallel|udf library did not load|scons: \*\*\*|undeclared identifier",
            "核对已审阅 UDF 的源文件、头文件和编译环境。保留原有模型及挂接。",
        ),
        (
            "mesh",
            r"negative volume|invalid mesh|mesh check failed|nonpositive.*(?:volume|area)",
            "将网格错误交还建模端，不在导入计算中改动几何或边界。",
        ),
        (
            "identity",
            r"protected case changed|sha-256 mismatch|restart clock|time-step differs|reopen.*differ",
            "复核配套 Case/Data、文件指纹与检查点时钟。当前输出不能当作已验证结果。",
        ),
        (
            "numerical",
            r"divergence detected|floating point exception|temperature limited to|unbounded.*residual",
            "从最近已核对状态复查时步、内迭代和松弛系数，逐项判断数值稳定性。",
        ),
        (
            "backflow",
            r"reversed flow on",
            "局部回流可能影响端口积分。复核原始出口位置和回流条件，不在自动调参中改动。",
        ),
        (
            "command",
            r"invalid command|invalid domain|please answer y\[es\]|error object",
            "核对目标版本的 TUI 提示、物理模型及相名称，保留原始日志。",
        ),
        (
            "phase_storage",
            r"phase_storage_mismatch|mixture_phase_mass_mismatch|fraction closure",
            "对照同一物理时刻的相分率、密度、质量流与域内储量，检查外加质量源。",
        ),
    ]


def diagnose(path):
    root = directory(path.resolve())
    state = status(root)
    name = state.get("session")
    sections = [str(state.get("error", ""))]
    if name and re.fullmatch(r"part-\d{4}|reopen", name) and (root / name).is_dir():
        folder = directory(root / name)
        sections.extend([_tail(folder / "fluent.trn"), _tail(folder / "console.log")])
    evidence = "\n".join(sections)
    rules = diagnostic_rules()
    if state.get("review"):
        evidence += "\n" + state["review"]
    findings = [
        {"code": code, "next_check": hint}
        for code, pattern, hint in rules
        if re.search(pattern, evidence, re.IGNORECASE)
    ]
    if state.get("heartbeat_age_s", 0) > 120:
        findings.append(
            {"code": "stale_status", "next_check": "状态更新已中断。先核对本次作业的进程和执行回执。"}
        )
    if (root / "case-manifest.json").is_file():
        from .analysis import analyze
        from .replay import replay

        checked = replay(root)
        diagnostics = analyze(checked)
        return {
            "status": "diagnosed",
            "state": state,
            "findings": findings,
            "verified": True,
            "warnings": diagnostics["warnings"],
            "next_checks": diagnostics["next_checks"],
            "solver_started": False,
        }
    return {
        "status": "diagnosed",
        "state": state,
        "findings": findings,
        "verified": False,
        "solver_started": False,
    }
