"""Replay actual SCN2 CFF samples at the ends of a steady G3 monitor window.

Read-only diagnostic. Only the terminal sample has an independent G4 reopen.
Never impute earlier face fields from the final pair or from printed means.
"""
from __future__ import annotations

from hashlib import sha256
from html import escape
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean
import tempfile

from ..config.models import SIDES
from ..monitoring import collector
from ..monitoring.quantities import quantities
from ..physics.nitrogen import MATERIAL_SHA256, is_nitrogen, validate_nitrogen
from ..physics.solution_plan import segments
from ..results import digest, hashes, read_bound
from ..simulation import _STAGE_FILES
from ..verification import verified_run
from . import nitrogen_ports as ports
from .cff_arrays import _bound
from .native_reports import _field_specs, _snapshot, _transcript

_SCHEMA = "fluent-auto-cfd/nitrogen-window-v1"
_PREFIX = ("resolved-case.json", "mesh-audit.json", "zones.json", "mesh-binding.json", "preflight.json")
_SUFFIXES = (".cas.h5", ".dat.h5")
_POWERS = ("duty_w", "q_adv_signed_w", "q_sensible_signed_w")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _regular(path):
    _require(path.is_file() and path.resolve(strict=True) == path and not path.is_symlink()
             and path.stat().st_nlink == 1, f"Missing or linked nitrogen window evidence: {path.name}")


def _window_plan(run):
    """Every stored monitor point must have its own terminal segment report and CFF pair."""
    info, case = run.manifest, run.case
    _require(info.get("version") == "V221" and info.get("mode") == "steady" and is_nitrogen(case)
             and info.get("status") == "passed" and run.g3["passed"] and run.g4["passed"]
             and "resumed_from" not in info, "A complete non-resumed G4 steady SCN2 run is required")
    validate_nitrogen(case)
    ctrl, n = case.control, case.criteria.stability_samples
    _require(ctrl.checkpoint_every and n >= 2, "Nitrogen window requires archived checkpoints, not a final pair alone")
    expected = list(range(ctrl.total-(n-1)*ctrl.report_every, ctrl.total+1, ctrl.report_every))
    window = run.g3["window"]
    _require(expected[0] > ctrl.first_order_iterations and run.g3["iteration"] == ctrl.total
             and run.g3["window_iterations"] == expected == [r["iteration"] for r in window]
             and [s["iteration"] for s in run.samples[-n:]] == expected
             and all(not row["failed_checks"] and row["balance"]["passed"] for row in window),
             "Missing, reordered or unaccepted G3 window samples")
    plan = segments(case)
    _require(info.get("checkpoints") == [p.stop for p in plan if not p.terminal],
             "Incomplete checkpoint inventory in nitrogen run")
    by_step = {p.stop: p for p in plan}
    _require(all(i in by_step for i in expected), "Each G3 sample requires its own segment-end checkpoint")
    return [(by_step[i], sample, row)
            for i, sample, row in zip(expected, run.samples[-n:], window, strict=True)]


def _stage_proof(run, part):
    """Cross-bind receipt metadata and hashes to this run's independently replayed manifest."""
    manifest, folder = run.manifest, run.folder
    evidence = manifest["evidence"]
    names = (*_STAGE_FILES, part.directory+".jou", "residuals.csv", "monitors.csv", "readback.json")
    stage = {name: evidence[f"{part.directory}/{name}"] for name in names}
    pair = {part.target+suffix: evidence[part.target+suffix] for suffix in _SUFFIXES}
    inputs = {part.source+suffix: evidence[part.source+suffix] for suffix in _SUFFIXES}
    proof = {f"{part.directory}/{k}": v for k, v in stage.items()}
    for name in (*proof, *pair, *inputs):
        _regular(folder/name)
    expected_files = {Path(name).name: value for name, value in pair.items()}
    if part.terminal:
        _require(expected_files == run.g3["files"], "Terminal CFF pair does not match G3")
    else:
        name = part.target+".json"
        _regular(folder/name)
        proof[name] = evidence[name]
        receipt = json.loads(read_bound(folder/name, proof[name]))
        expected = {
            "run_id": folder.name, "source": manifest["source"], "resumed_from": None,
            "case_sha256": run.case.sha256, "mesh_sha256": run.case.mesh.sha256,
            "solver_sha256": manifest["solver_sha256"], "iteration": part.stop, "completed": part.stop,
            "input": part.source, "files": expected_files, "evidence": stage,
            "prefix_hashes": {key: evidence[key] for key in _PREFIX},
        }
        _require(receipt == expected, f"Checkpoint provenance mismatch at iteration {part.stop}")
    return {"source": part.directory+"/fluent.trn", "segment_start_exclusive": part.start,
            "source_stage": part.directory, "native_files": pair, "input_files": inputs,
            "evidence_sha256": proof, "independent_g4_reopen": part.terminal}


def _copy_pair(folder, pair, target):
    """Make real byte copies with canonical worker names, never rename or link archived files."""
    target.mkdir(exist_ok=False)
    result = {}
    for source, signature in pair.items():
        suffix = next((end for end in _SUFFIXES if source.endswith(end)), None)
        _require(suffix and "final"+suffix not in result, "Invalid checkpoint CFF pair")
        path = folder/source
        _require(path.resolve(strict=True).is_relative_to(folder), "Checkpoint leaves source directory")
        _regular(path)
        name = "final"+suffix
        checksum = sha256()
        with path.open("rb") as src, (target/name).open("xb") as dst:
            while chunk := src.read(1 << 20):
                checksum.update(chunk)
                dst.write(chunk)
        _require(checksum.hexdigest() == signature, f"Checkpoint hash mismatch: {source}")
        result[name] = signature
    _bound(target, result, "arrays")
    return result


def _read_checkpoint(run, proof):
    root = Path(tempfile.gettempdir()).resolve(strict=True)
    _require(not root.is_relative_to(run.folder), "Temporary directory cannot be inside the run")
    with tempfile.TemporaryDirectory(prefix="scn2-window-", dir=root) as directory:
        target = Path(directory)/"results"
        files = _copy_pair(run.folder, proof["native_files"], target)
        cells = {name: {"id": z["id"], "count": z["count"]} for name, z in run.mesh["zones"].items()
                 if z["kind"] == "cell"}
        request = {
            "folder": str(target), "files": files, "cells": cells,
            "operating_pa": run.case.physics.operating_pressure_pa,
            "material": run.case.materials.fluid.model_dump(mode="json"),
            "zones": ports._specs(run.mesh, run.zones, run.setup["owners"]),
        }
        data = ports._worker(request, {run.zones[s]["cell"] for s in SIDES})
        _bound(target, files, "arrays")
    return data


def _reports(run, part, sample, row, proof):
    name = proof["source"]
    text = _transcript(run, name)
    _, observed = collector.collect(text, run.case, run.zones, start=part.start, stop=part.stop,
                                    volumes_m3=run.setup["geometry"]["volumes_m3"])
    _require(observed[-1] == sample and sample["iteration"] == part.stop == row["iteration"]
             and quantities(sample, run.case) == row["metrics"], "Native segment sample differs from G3")
    fields = _snapshot(text, name, sample, _field_specs(run.zones, run.case.control, nitrogen=True))["fields"]
    for key, field in fields.items():
        _require(field["source"] == name and field["unit"] in ("kg/s", "W", "K", "Pa")
                 and (key.endswith("_dp_pa") or (field["value"] == sample[key]
                      and type(field["line"]) is int and field["line"] > 0)),
                 f"Unbound native measurement: {name} {key}")
    return fields


def _normalize(audit, sample, delta_h):
    """Use face mass rates, not inlet velocity estimates or h at the bulk mean temperature."""
    masses = []
    for side in SIDES:
        stream = audit[side]
        flow = stream["inlet"]["mass_inward_kg_s"]
        _require(flow > 0 > stream["outlet"]["mass_inward_kg_s"]
                 and isclose(flow, sample[side+"_m_in"], rel_tol=1.e-6, abs_tol=0.),
                 f"{side} inlet mass or flow direction mismatch")
        masses.append(flow)
    maximum = min(masses)*delta_h
    _require(isfinite(maximum) and maximum > 0, "Nonpositive isobaric nitrogen heat reference")
    ratios = {side: audit[side]["q_sensible_signed_w"]/maximum for side in SIDES}
    _require(all(isfinite(r) for r in ratios.values()), "Nonfinite face sensible ratio")
    return maximum, ratios


def _sample(run, part, sample, row, delta_h):
    proof = _stage_proof(run, part)
    fields = _reports(run, part, sample, row, proof)
    if part.terminal:
        # Only this archived state has the separate native G4 readback.
        terminal = ports.nitrogen_ports_for_run(run)
        _require(terminal["run_id"] == run.folder.name and terminal["iteration"] == part.stop
                 and terminal["native_files"] == run.g3["files"], "Terminal nitrogen audit changed")
        audit = {key: terminal[key] for key in (*SIDES, "insulated", "signed_advective_imbalance",
                 "sensible_imbalance", "wall_imbalance", "checks", "limits",
                 "enthalpy_datum_midrange_j_kg", "enthalpy_datum_spread_j_kg")}
    else:
        audit = ports._diagnose(run, _read_checkpoint(run, proof), fields)
    maximum, ratios = _normalize(audit, sample, delta_h)
    checks = dict(audit["checks"])
    for side in SIDES:
        checks[side+"_sensible_ratio_bounds"] = 0 < ratios[side] <= 1
        checks[side+"_pressure_drop"] = fields[side+"_dp_pa"]["value"] > 0
    net = fsum([audit[s]["ports_inward_w"] for s in SIDES] +
               [p["heat_inward_w"] for p in audit["insulated"].values()])
    scale = max(abs(audit[s]["duty_w"]) for s in SIDES)
    global_error = abs(net)/scale if scale else None
    checks["global_energy"] = global_error is not None and global_error <= run.case.criteria.energy_imbalance
    failed = [key for key, ok in checks.items() if not ok]
    return {**proof, **audit, "iteration": part.stop, "reference_power_w": maximum,
            "sensible_ratio": ratios, "checks": checks, "failed_checks": failed, "qualified": not failed,
            "global_net_inward_w": net, "global_energy_imbalance": global_error,
            "native_dp_pa": {s: fields[s+"_dp_pa"]["value"] for s in SIDES},
            "native_dp_lines": {s: fields[s+"_dp_pa"]["lines"] for s in SIDES}}


def _spread(values):
    values = list(values)
    _require(values and all(isfinite(v) for v in values), "Missing or nonfinite nitrogen series")
    low, high, mean = min(values), max(values), fmean(values)
    return {"min": low, "max": high, "mean": mean, "absolute_range": high-low,
            "relative_range": (high-low)/abs(mean) if mean else None}


def _ranges(samples, criteria):
    ranges, checks = {}, {}
    for side in SIDES:
        series = {key: _spread(r[side][key] for r in samples) for key in _POWERS}
        series["sensible_ratio"] = _spread(r["sensible_ratio"][side] for r in samples)
        series["dp_pa"] = _spread(r["native_dp_pa"][side] for r in samples)
        series["outlet_t_abs_k"] = _spread(r[side]["outlet"]["t_abs_k"] for r in samples)
        for key, span in series.items():
            if key.endswith("_k"):
                ok = span["absolute_range"] <= criteria.temperature_range_k
            else:
                ok = span["relative_range"] is not None and span["relative_range"] <= criteria.relative_range
            checks["stable_"+side+"_"+key] = ok
        ranges[side] = series
    return ranges, checks


def _balance(folder, manifest_sha):
    run = verified_run(folder)
    _require(run.folder == folder and json.loads(read_bound(folder/"run-manifest.json", manifest_sha)) == run.manifest,
             "Nitrogen manifest changed during replay")
    selected = _window_plan(run)
    case = run.case
    # The first selected segment itself depends on the earlier checkpoint chain.
    # Validate those receipts too, without claiming their fields as window samples.
    for part in segments(case):
        if part.stop >= selected[0][0].stop:
            break
        _stage_proof(run, part)
    delta_h = case.materials.fluid.enthalpy_delta(case.cold.inlet_temperature_k, case.hot.inlet_temperature_k)
    samples = [_sample(run, part, sample, row, delta_h) for part, sample, row in selected]
    ranges, checks = _ranges(samples, case.criteria)
    for row in samples:
        checks[f"sample_{row['iteration']}"] = row["qualified"]
    evidence = run.manifest["evidence"]
    _require(hashes(folder, *evidence) == evidence and digest(folder/"run-manifest.json") == manifest_sha,
             "Nitrogen window archive changed during CFF reduction")
    failed = [key for key, ok in checks.items() if not ok]
    result = {
        "schema": _SCHEMA, "run_id": folder.name, "case_name": case.name, "source_status": "passed",
        "case_sha256": case.sha256, "mesh_sha256": case.mesh.sha256, "solver_sha256": run.manifest["solver_sha256"],
        "backend_sha256": ports.DLL_SHA256, "material_sha256": MATERIAL_SHA256,
        "run_manifest_sha256": manifest_sha, "evidence_sha256": evidence,
        "solver_version": run.manifest["version"], "mode": case.control.mode, "gravity": case.physics.gravity,
        "fluid": case.materials.fluid.fluent_name, "solid": case.materials.solid.fluent_name,
        "inlet_temperature_k": {s: getattr(case,s).inlet_temperature_k for s in SIDES},
        "operating_pressure_pa": case.physics.operating_pressure_pa, "sensible_zero_k": ports._limits(case.materials.fluid)[0],
        "temperature_interval_k": list(ports._limits(case.materials.fluid)),
        "inlet_enthalpy_span_j_kg": delta_h, "window_iterations": run.g3["window_iterations"],
        "sample_count": len(samples), "report_every": case.control.report_every,
        "checkpoint_every": case.control.checkpoint_every, "terminal_g4_reopened": True,
        "independently_reopened_iterations": [samples[-1]["iteration"]], "solver_started": False,
        "diagnostic_only": True, "verdict_changed": False, "window_effectiveness_released": False,
        "samples": samples, "ranges": ranges, "checks": checks, "failed_checks": failed,
        "qualified": not failed, "passed": not failed,
        "limits": {**samples[-1]["limits"], "relative_range": case.criteria.relative_range,
                   "temperature_range_k": case.criteria.temperature_range_k},
        "units": {"temperature": "K", "pressure": "Pa", "power": "W", "mass_flow": "kg/s",
                  "enthalpy": "J/kg", "sensible_ratio": "1", "iteration": "steady iteration"},
        "definitions": [
            "Each sample is an archived steady iteration, not a physical time. Each native source is the last report in its solve segment.",
            "Inward mass = -sum(SV_FLUX). Inward heat = sum(SV_HEAT_FLUX). Hot loss and cold gain are positive duties.",
            "q_adv_signed_w uses face SV_H. q_sensible_signed_w integrates the fixed-pressure cp table at each face.",
            "Native Flow Rate Enthalpy is checked against adjacent-cell SV_H[c0], distinct from face enthalpy.",
            "Reference power = min(measured inlet face mass rates) times integral(cp, Tc_in to Th_in).",
            "Sensible ratio = side q_sensible_signed_w / reference power. Relative span = (max-min)/abs(mean).",
        ],
        "limitations": [
            "Only the listed segment-end samples are covered. Unstored iterations and continuous-time effectiveness are not inferred.",
            "Only the final CFF pair underwent independent G4 reopen. Earlier pairs were read offline and compared with their own native rows.",
            "The original G3 and G4 verdicts remain unchanged. No grid independence or experimental validation is implied.",
        ],
    }
    json.dumps(result, allow_nan=False)
    return result


def window_balance(directory: Path) -> dict:
    """Verify an original SCN2 window and diagnose its actual saved pairs without launching a solver."""
    folder = Path(directory).absolute()
    try:
        _require(folder.resolve(strict=True) == folder and folder.is_dir() and not folder.drive.startswith("\\\\"),
                 "Expected a local, unlinked nitrogen archive")
        path = folder/"run-manifest.json"
        _regular(path)
        manifest_sha = digest(path)
        record = json.loads(read_bound(path, manifest_sha))
        _require("resumed_from" not in record and record.get("status") == "passed",
                 "A non-resumed G4 run is required for nitrogen window analysis")
        return _balance(folder, manifest_sha)
    except (OSError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Incomplete nitrogen window archive: {exc}") from exc


def render_window(data: dict) -> str:
    """Render actual sample locations, thermal ratios and traceable hashes. No source access."""
    from .report import _note, _percent, _table, _wrap
    _require(data.get("schema") == _SCHEMA and data["source_status"] == "passed"
             and data["terminal_g4_reopened"] is True and data["window_effectiveness_released"] is False
             and data["verdict_changed"] is False and data["solver_started"] is False,
             "Expected a saved SCN2 window diagnostic")
    samples = data["samples"]
    steps = [r["iteration"] for r in samples]
    _require(len(steps) == data["sample_count"] >= 2 and steps == data["window_iterations"]
             and all(b-a == data["report_every"] for a,b in zip(steps, steps[1:]))
             and [r["iteration"] for r in samples if r["independent_g4_reopen"]]
             == data["independently_reopened_iterations"] == [steps[-1]]
             and data["qualified"] is data["passed"] and data["qualified"] == (not data["failed_checks"])
             and data["qualified"] == (all(data["checks"].values()) and all(r["qualified"] for r in samples)),
             "Inconsistent saved window or qualification")
    labels = {"hot": "热侧", "cold": "冷侧"}
    name, run_id = escape(data["case_name"]), escape(data["run_id"])
    state = "采样核算通过" if data["qualified"] else "采样核算存在未通过项"
    body = (f'<header><small>FLUENT · V221　/　5 MPa 变物性氮　/　稳态迭代</small>'
            f'<h1>末窗逐面能量核查</h1><p>{name}　·　{state}　·　'
            f'第 {steps[0]}–{steps[-1]} 步，共 {len(steps)} 个存档样本</p></header>')
    body += _note(f'每 {data["report_every"]} 步取样。仅第 {steps[-1]} 步经过独立 G4 复开。'
                  '其余样本按各自的检查点和分段日志离线核对。稳态迭代步没有物理时长，'
                  '本报告不推断未存档步的热量，也不签发连续效能。')
    if data["failed_checks"]:
        body += _note("未通过项　"+"、".join(data["failed_checks"]))
    body += ('<h2>每个保存步的显热比</h2>'
             '<p>热侧放热与冷侧吸热为正。以各步较小的入口实测质量流量乘以冷热入口间的定压焓升，'
             '得到该步参考功率。分别用两侧逐面比热积分功率除以参考功率。</p>')
    body += _table(["迭代步", "文件来源", "参考功率 / W", "热侧显热比", "冷侧显热比", "核查结果"],
                   [[r["iteration"], "终态及独立复开" if r["independent_g4_reopen"] else "分段检查点",
                     f'{r["reference_power_w"]:.10g}', *[f'{r["sensible_ratio"][s]:.10g}' for s in SIDES],
                     "通过" if r["qualified"] else "、".join(r["failed_checks"])] for r in samples])
    body += (f'<p>定压焓升为 {data["inlet_enthalpy_span_j_kg"]:.9g} J/kg，逐面积分以 '
             f'{data["sensible_zero_k"]:g} K 为显热零点。保留每个面的流向，不用平均温度代替焓流积分。</p>')
    body += '<h2>实际取样的变化范围</h2>'
    metrics = (("duty_w", "壁热 / W"), ("q_adv_signed_w", "逐面静焓流 / W"),
               ("q_sensible_signed_w", "逐面比热积分 / W"), ("sensible_ratio", "显热比"),
               ("dp_pa", "静压降 / Pa"), ("outlet_t_abs_k", "出口质量加权温度 / K"))
    body += _table(["流路", "物理量", "最小值", "最大值", "绝对极差", "相对极差"], [
        [labels[side], title, *[f'{span[k]:.11g}' for k in ("min", "max", "absolute_range")],
         "按绝对温差核查" if key.endswith("_k") else _percent(span["relative_range"])]
        for side in SIDES for key, title in metrics for span in (data["ranges"][side][key],)])
    limits = data["limits"]
    body += (f'<p>相对极差为极差除以均值的绝对值，核查上限为 {_percent(limits["relative_range"])}。'
             f'出口温度按绝对极差核查，上限为 {limits["temperature_range_k"]:g} K。</p>')
    body += '<h2>逐步核对热量和守恒</h2>'
    body += _table(["迭代步", "流路", "壁热 / W", "逐面静焓流 / W", "逐面比热积分 / W", "相邻单元焓流 / W",
                    "质量不平衡", "面焓与壁热偏差", "积分与壁热偏差"], [
        [r["iteration"], labels[side],
         *[f'{r[side][key]:.10g}' for key in ("duty_w", "q_adv_signed_w", "q_sensible_signed_w", "q_owner_signed_w")],
         *[_percent(r[side][key]) for key in ("mass_imbalance", "signed_wall_mismatch", "sensible_wall_mismatch")]]
        for r in samples for side in SIDES])
    body += _table(["迭代步", "冷热壁热偏差", "冷热面焓流偏差", "冷热比热积分偏差", "全域能量不平衡", "回流面数"], [
        [r["iteration"], *[_percent(r[key]) for key in ("wall_imbalance", "signed_advective_imbalance",
                                                        "sensible_imbalance", "global_energy_imbalance")],
         sum(r[s][role]["reverse_faces"] for s in SIDES for role in ("inlet", "outlet"))] for r in samples])
    body += ('<p>壁面和端口收支采用原生总热流。逐面静焓流按面质量通量与面静焓 SV_H 求和。'
             '原生 Flow Rate Enthalpy 对应相邻单元焓流，只用于核对取值位置，不将其作为逐面显热。</p>'
             '<h2>档案定位</h2><p>下表行号依次为该分段日志中热侧和冷侧出口的原生总热流。'
             '完整文件哈希、各端口行号及每步判据见配套 JSON。</p>')
    body += _table(["迭代步", "原生日志", "出口行号", "数据文件", "数据 SHA-256 前 16 位"], [
        [r["iteration"], r["source"], " / ".join(str(r[s]["outlet"]["native"]["heat_inward_w"]["line"])
                                                   for s in SIDES), key, r["native_files"][key][:16]]
        for r in samples for key in r["native_files"] if key.endswith(".dat.h5")])
    body += (f'<p>运行 <code>{run_id}</code><br>原始清单 SHA-256 <code>{escape(data["run_manifest_sha256"])}</code>'
             f'<br>工况 SHA-256 <code>{escape(data["case_sha256"])}</code></p>')
    return _wrap(data["case_name"]+" · 末窗逐面能量核查", body)
