"""Optional read-only V221 comparison for independently reconstructed cell fields."""

from __future__ import annotations

import json
from math import fsum, isfinite
from pathlib import Path
import re
import shutil

from ..adapters.v221 import _journal
from ..checks import verify_read_pair
from ..environment import select_fluent
from ..mesh_check import _NUMBER, _number
from ..physics.case import uses_pinned_grid
from ..physics.zone_mapping import _name
from ..results import digest, document, execute, hashes, read_bound, transcript
from .cell_audit import cell_audit
from .field_reader import _verified_files


_ROLES = ("hot", "cold", "solid")
_PAIR = ("final.cas.h5", "final.dat.h5")
_READ = '/file/read-case-data "../results/final.cas.h5"'
_STAGE = "cell-reference"
_EVIDENCE = (_STAGE + ".jou", "fluent.trn", "console.log", "execution.json", "resources.jsonl")
_REPORTS = (
    ("temperature_min", "minimum", "temperature", "Min", "Static Temperature", "K", _ROLES),
    ("temperature_max", "maximum", "temperature", "Max", "Static Temperature", "K", _ROLES),
    ("temperature_volume_mean", "volume-avg", "temperature", "Volume-Weighted Average", "Static Temperature", "K", _ROLES),
    ("volume", "volume", "", "", "Total Volume", "m^3", _ROLES),
    ("gauge_pressure_min", "minimum", "pressure", "Min", "Static Pressure", "Pa", _ROLES[:2]),
    ("gauge_pressure_max", "maximum", "pressure", "Max", "Static Pressure", "Pa", _ROLES[:2]),
    ("speed_max", "maximum", "velocity-magnitude", "Max", "Velocity Magnitude", "m/s", _ROLES[:2]),
)
_TOLERANCES = {
    "K": {"absolute": 0.01, "relative": 0.0},
    "m^3": {"absolute": 0.0, "relative": 2e-6},
    "Pa": {"absolute": 1e-10, "relative": 0.001},
    "m/s": {"absolute": 1e-12, "relative": 0.001},
}
_PROMPT = re.compile(r"(?m)^[ \t]*(?:[a-zA-Z][a-zA-Z0-9/._-]*)?>[ \t]*(.*)$")
_ROW = re.compile(rf"(\S+)[ \t]+({_NUMBER})")
_SEPARATOR = re.compile(r"-+[ \t]+-+")
_SCOPE = ("Diagnostic agreement with local V221 cell fields only. "
          "Source verdict is preserved. No performance or acceptance gate is issued.")


def _local_files(folder, names):
    for name in names:
        path = folder / name
        if not path.is_relative_to(folder) or path.resolve(strict=True) != path:
            raise ValueError(f"Unbound cell reference path: {name}")


def _check_source(folder, request):
    evidence = request["source_evidence"]
    _local_files(folder, (*evidence, *(f"results/{name}" for name in _PAIR)))
    if hashes(folder, *evidence) != evidence:
        raise ValueError("Cell source evidence changed")
    _verified_files(folder / "results", request["native_files"])


def _reports(domains):
    if set(domains) != set(_ROLES):
        raise ValueError("Cell reference requires hot, cold and solid domains")
    zones = {role: _name(domains[role]["zone"]) for role in _ROLES}
    names = {name.casefold() for name in zones.values()}
    if len(names) != len(_ROLES) or "net" in names:
        raise ValueError("Ambiguous Fluent cell zones or reserved Net row")
    values = {}
    for role, row in domains.items():
        fields = {
            "temperature_min": row["min_k"]["value"], "temperature_max": row["max_k"]["value"],
            "temperature_volume_mean": row["mean_k"], "volume": row["volume_m3"],
        }
        if role != "solid":
            fields["gauge_pressure_min"], fields["gauge_pressure_max"] = row["pressure_gauge_range_pa"]
            fields["speed_max"] = row["max_speed_m_s"]["value"]
        values[role] = fields
    reports = []
    for key, action, variable, caption, field, unit, roles in _REPORTS:
        tokens = [f"/report/volume-integrals/{action}", *(zones[r] for r in roles), "()"]
        if variable:
            tokens.append(variable)
        command = " ".join([*tokens, "no"])
        reports.append({
            "metric": key, "command": command, "caption": caption, "heading": f"{field} [{unit}]",
            "unit": unit, "zones": [
                {"domain": r, "zone": zones[r], "offline": _number(values[r][key], f"{r} {key}")}
                for r in roles
            ],
        })
    return reports


def _request(folder):
    audit = cell_audit(folder)
    return {**_identity(folder, audit), "tolerances": _TOLERANCES, "reports": _reports(audit["domains"])}


def _identity(folder, audit, *, schema="fluent-auto-cfd/cell-audit-v1"):
    """Bind an independently replayed volume, section or port audit to its source."""
    if schema not in ("fluent-auto-cfd/cell-audit-v1", "fluent-auto-cfd/port-temperature-v1"):
        raise ValueError("Unknown native reference source")
    status = audit.get("source_status")
    if (audit.get("schema") != schema or audit.get("run_id") != folder.name
            or status not in ("passed", "failed") or audit.get("diagnostic_only") is not True
            or audit.get("verdict_changed") is not False or set(audit["native_files"]) != set(_PAIR)):
        raise ValueError("Expected an audited G4 or complete G3 rejection")
    evidence = dict(audit["evidence_sha256"])
    manifest = json.loads(read_bound(folder / "run-manifest.json", evidence["run-manifest.json"]))
    if status == "passed":
        # The manifest's proof hashes were already independently replayed by cell_audit.
        all_evidence = manifest["evidence"]
        if any(evidence[name] != all_evidence[name] for name in evidence.keys() & all_evidence.keys()):
            raise ValueError("Cell audit and source proof have different identities")
        # Native pairs are signature-checked with their audit hashes separately.
        evidence.update({k: v for k, v in all_evidence.items() if k not in {f"results/{n}" for n in _PAIR}})
    else:
        rejected = ("failure.json", "setup/fluent.trn", "solve/fluent.trn")
        if (folder / "results/diagnosis.json").exists():
            rejected += ("results/diagnosis.json",)
        _local_files(folder, rejected)
        evidence.update(hashes(folder, *rejected))
    identity = {key: audit[key] for key in (
        "run_id", "source_status", "verdict_changed", "diagnostic_only", "iteration", "case_sha256",
        "mesh_sha256", "solver_sha256", "native_files", "backend_sha256", "cell_count", "failed_checks",
    )}
    return {**identity, "source_evidence": evidence}


def _cell_journal(request):
    return _journal(_READ, *(report["command"] for report in request["reports"]))


def _parse_report(text, first_line, spec):
    lines = [(i, line.strip()) for i, line in enumerate(text.splitlines(), first_line) if line.strip()]
    headers = [spec["heading"]]
    if spec["caption"]:
        headers.insert(0, spec["caption"])
    prefix = len(headers)
    zones = list(reversed(spec["zones"]))  # V221 native list order, distinct from TUI selection order.
    if (len(lines) != prefix + len(zones) + 3
            or [" ".join(line.split()) for _, line in lines[:prefix]] != headers
            or not all(_SEPARATOR.fullmatch(lines[i][1]) for i in (prefix, len(lines) - 2))):
        raise ValueError(f"Wrong native report header, units, or table shape: {spec['metric']}")
    measured = {}
    for (line_no, line), name in zip(lines[prefix + 1:-2] + lines[-1:], [z["zone"] for z in zones] + ["Net"]):
        match = _ROW.fullmatch(line)
        if not match or match[1] != name:
            raise ValueError(f"Wrong, repeated or misplaced native domain row: {spec['metric']} {name}")
        measured[name] = {"native": _number(match[2], name), "native_line": line_no, "raw": match[2]}
    return measured


def _difference(native, offline, unit):
    tolerance = _TOLERANCES[unit]
    absolute = abs(native - offline)
    if not isfinite(absolute):
        raise ValueError("Nonfinite cell reference difference")
    relative = absolute / abs(offline) if offline else None
    limit = max(tolerance["absolute"], tolerance["relative"] * abs(offline))
    # Very large reported discrepancies need not fit in JSON as a ratio.
    if relative is not None and not isfinite(relative):
        relative = None
    return {
        "absolute_error": absolute, "relative_error": relative, "absolute_tolerance": limit,
        "passed": absolute <= limit,
    }


def _net_check(readings):
    # Net is the aggregation of the selected domains, never another per-domain value.
    volumes = {name: row["native"] for name, row in readings["volume"].items() if name != "Net"}
    if any(value <= 0 for value in volumes.values()):
        raise ValueError("Nonpositive native domain volume")
    total = fsum(volumes.values())
    for key, values in readings.items():
        net = values["Net"]["native"]
        domain = {name: row["native"] for name, row in values.items() if name != "Net"}
        if key == "volume":
            matches = _difference(net, total, "m^3")["passed"]
        elif key == "temperature_volume_mean":
            expected = fsum(value * (volumes[name] / total) for name, value in domain.items())
            matches = _difference(net, expected, "K")["passed"]
        else:
            reducer = min if key.endswith("_min") else max
            matches = net == reducer(domain.values())
        if not matches:
            raise ValueError(f"Native Net aggregation disagrees with selected domains: {key}")


def _parse(text, request):
    text = text.replace("\r\n", "\n")
    hits = list(_PROMPT.finditer(text))
    plans = request["reports"]
    if len(hits) != len(plans) + 2 or re.search(r"(?m)^[ \t]*iter[ \t]+continuity\b", text):
        raise ValueError("Unexpected Fluent commands or iterations in cell read-only transcript")
    start, *reports, end = hits
    if (not re.fullmatch(re.escape(_READ) + r'(?:[ \t]*Fast-loading "[^"\n]+")?[ \t]*', start[1])
            or not re.fullmatch(r"/exit(?:[ \t]+Transcript Stop Time:.*)?[ \t]*", end[1])):
        raise ValueError("Unexpected Fluent read-only command bounds")
    readings = {}
    for hit, next_hit, spec in zip(reports, hits[2:], plans):
        if not hit[0].startswith("> ") or " ".join(hit[1].split()) != spec["command"]:
            raise ValueError(f"Wrong, repeated or out-of-order native command: {spec['command']}")
        # The slice starts at the command's trailing newline.
        line = 1 + text.count("\n", 0, hit.end())
        readings[spec["metric"]] = _parse_report(text[hit.end():next_hit.start()], line, spec)
    _net_check(readings)
    return [
        {**zone, **row, "metric": spec["metric"], "unit": spec["unit"],
         "command": spec["command"], "header": spec["heading"],
         **_difference(row["native"], zone["offline"], spec["unit"])}
        for spec in plans for zone in spec["zones"]
        for row in (readings[spec["metric"]][zone["zone"]],)
    ]


def _stage_hashes(stage):
    _local_files(stage, _EVIDENCE)
    return hashes(stage, *_EVIDENCE)


def _report(request, rows, evidence):
    if request.get("port_temperature") is True:
        schema = "fluent-auto-cfd/port-temperature-reference-v1"
        scope = ("Read-only V221 face-temperature reductions. No performance or "
                 "acceptance gate is issued. Source verdict is preserved.")
    else:
        schema = ("fluent-auto-cfd/cell-map-reference-v1" if "map_axis" in request
                  else "fluent-auto-cfd/cell-reference-v1")
        scope = _SCOPE
    return {
        "schema": schema,
        **{k: v for k, v in request.items() if k != "reports"},
        "passed": all(row["passed"] for row in rows), "values_checked": len(rows),
        "comparisons": rows, "native_evidence": evidence,
        "native_iterations": 0, "scope": scope,
    }


def _summary(report, output):
    return {
        **{key: report[key] for key in (
            "passed", "source_status", "verdict_changed", "diagnostic_only", "run_id", "values_checked",
        )},
        "report": str(output / "comparison.json"),
    }


def compare_cells(directory, output, *, exe=None, limits=None):
    """Run opt-in V221 reads using two private copies and retain replayable evidence."""
    return _compare_reference(directory, output, _request, _parse, exe=exe, limits=limits)


def _compare_reference(directory, output, request_for, parse, *, exe=None, limits=None):
    folder = Path(directory).absolute()
    out = Path(output).resolve()
    if (out.is_relative_to(folder) or out.exists()
            or any((parent / "run-manifest.json").exists() for parent in out.parents)):
        raise ValueError("Choose a fresh directory outside run archives")
    request = request_for(folder)
    _check_source(folder, request)
    launcher = select_fluent(exe, "V221")
    if digest(launcher) != request["solver_sha256"]:
        raise ValueError("Native cell reference requires the original V221 Solver build")

    out.mkdir(parents=True)
    stage, inputs = out / _STAGE, out / "results"
    document(out / "request.json", request)
    try:
        inputs.mkdir()
        for name in _PAIR:
            shutil.copyfile(folder / "results" / name, inputs / name)
        _verified_files(inputs, request["native_files"])
        journal = _cell_journal(request)
        execution_limits = dict(limits or {}, double_pipe=uses_pinned_grid(request["mesh_sha256"]))
        text = execute(stage, launcher, journal, execution_limits)
        evidence = _stage_hashes(stage)
        if read_bound(stage / _EVIDENCE[0], evidence[_EVIDENCE[0]]).decode("ascii") != journal:
            raise ValueError("Native cell reference journal changed")
        recorded = read_bound(stage / "fluent.trn", evidence["fluent.trn"]).decode("utf-8", errors="replace")
        if recorded.replace("\r\n", "\n") != text:
            raise ValueError("Native cell reference transcript changed")
        verify_read_pair(out, "reopen", text)
        rows = parse(text, request)
        _verified_files(inputs, request["native_files"])
        _check_source(folder, request)
        if digest(launcher) != request["solver_sha256"] or _stage_hashes(stage) != evidence:
            raise ValueError("Solver or native cell evidence changed")
        report = _report(request, rows, evidence)
        # Leave any unverified staging evidence intact, and remove only our confirmed copies.
        for name in _PAIR:
            (inputs / name).unlink()
        inputs.rmdir()
        document(out / "comparison.json", report)
    except (Exception, KeyboardInterrupt) as exc:
        document(out / "failure.json", {
            "passed": False, "source_status": request["source_status"], "verdict_changed": False,
            "reason": str(exc) or type(exc).__name__,
        })
        raise
    return _summary(report, out)


def _json_bytes(record):
    return json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")


def replay_cells(directory, output):
    """Verify archived cell readback without selecting a launcher or consuming a licence."""
    return _replay_reference(directory, output, _request, _parse)


def _replay_reference(directory, output, request_for, parse):
    folder, out = Path(directory).absolute(), Path(output).resolve(strict=True)
    if out.is_relative_to(folder):
        raise ValueError("Cell reference evidence must live outside the source run")
    stage = out / _STAGE
    _local_files(out, ("request.json", "comparison.json", _STAGE))
    stored = {name: digest(out / name) for name in ("request.json", "comparison.json")}
    request = request_for(folder)
    evidence = _stage_hashes(stage)
    if (_json_bytes(json.loads(read_bound(out / "request.json", stored["request.json"]))) != _json_bytes(request)
            or read_bound(stage / _EVIDENCE[0], evidence[_EVIDENCE[0]]).decode("ascii") != _cell_journal(request)):
        raise ValueError("Cell reference request or journal changed")
    text = transcript(stage)
    verify_read_pair(out, "reopen", text)
    report = _report(request, parse(text, request), evidence)
    recorded = json.loads(read_bound(out / "comparison.json", stored["comparison.json"]))
    if _json_bytes(recorded) != _json_bytes(report) or _stage_hashes(stage) != evidence:
        raise ValueError("Cell reference result or native evidence changed")
    _check_source(folder, request)
    return _summary(report, out)
