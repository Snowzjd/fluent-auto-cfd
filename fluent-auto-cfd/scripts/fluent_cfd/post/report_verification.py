"""Verify a portable report by independently rebuilding it from native evidence."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory

from .plots import _FILES as _PLOT_FILES
from .report import generate


_MANIFEST = "report-manifest.json"
_SCHEMA = "fluent-auto-cfd/report-v1"
_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}")
_HASH = re.compile(r"[0-9a-f]{64}")
_BASIC = {"diagnosis.json", "report.html"}
_ACCEPTED = {"analysis.json", "metrics.csv", "native-reports.json"}
_OPTIONAL = {"cell-audit.json", "port-balance.json"}
_FIGURES = {"figures/plots.json", *(f"figures/{name}" for name in _PLOT_FILES.values())}


def _sha(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _unlinked(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Linked evidence path: {path.name}")
    return info


def _directory(path):
    folder = Path(path).absolute()
    if ".." in folder.parts:
        raise ValueError("Evidence paths must not contain parent traversal")
    for part in (*reversed(folder.parents), folder):
        if not stat.S_ISDIR(_unlinked(part).st_mode):
            raise ValueError(f"Expected an evidence directory: {part.name}")
    return folder


def _file(path):
    info = _unlinked(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Expected an unlinked regular evidence file: {path.name}")
    return path.read_bytes()


def _check_source_tree(folder):
    # Diagnostic-only runs can lack a sealed G3/G4 receipt. Check their local
    # archive paths before passing them to the reporting readers as well.
    for path in folder.iterdir():
        info = _unlinked(path)
        if stat.S_ISDIR(info.st_mode):
            _check_source_tree(path)
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Expected an unlinked regular source file: {path.name}")


def _decode(raw, label):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs)
        normalized = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc
    return value, normalized


def _manifest(raw, run_id):
    manifest, _ = _decode(raw, _MANIFEST)
    if not isinstance(manifest, dict) or manifest.get("report_schema") != _SCHEMA:
        raise ValueError("Unsupported report manifest schema")
    if manifest.get("run_id") != run_id or type(manifest.get("accepted")) is not bool:
        raise ValueError("Invalid report run identity or acceptance flag")
    accepted = manifest["accepted"]
    keys = {"report_schema", "run_id", "accepted", "status", "files"}
    status = manifest.get("status")
    if accepted:
        keys.update(("case_sha256", "mesh_sha256"))
        if not all(_sha(manifest.get(key)) for key in ("case_sha256", "mesh_sha256")):
            raise ValueError("Invalid report case or mesh identity")
    if set(manifest) != keys or status not in (("steady_converged", "physical_time_completed") if accepted
                                               else ("paused", "failed")):
        raise ValueError("Invalid report manifest fields or status")
    files = manifest["files"]
    required = _BASIC | _ACCEPTED if accepted else _BASIC
    allowed = required | _OPTIONAL | (_FIGURES if accepted else set())
    if not isinstance(files, dict) or not required <= files.keys() or not files.keys() <= allowed:
        raise ValueError("Invalid report artifact inventory or filename")
    if (files.keys() & _FIGURES and not _FIGURES <= files.keys()) or not all(map(_sha, files.values())):
        raise ValueError("Incomplete report figure inventory or invalid artifact SHA-256")
    return manifest


def _artifacts(folder, files):
    names = set()
    for path in folder.iterdir():
        if path.name == "figures" and files.keys() & _FIGURES:
            if not stat.S_ISDIR(_unlinked(path).st_mode):
                raise ValueError("Expected a figures directory")
            names.update(f"figures/{child.name}" for child in path.iterdir())
        else:
            names.add(path.name)
    if names != files.keys() | {_MANIFEST}:
        raise ValueError("Report directory does not match the artifact inventory")
    content = {}
    for name, expected in files.items():
        raw = _file(folder / name)
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Report artifact SHA-256 mismatch: {name}")
        content[name] = _decode(raw, name)[1] if name.endswith(".json") else raw
    return content


def _verify_pause(source, record):
    from ..config.loader import load_config
    from ..monitoring.checkpoint import load_checkpoint

    checkpoints = record.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints or any(type(step) is not int for step in checkpoints):
        raise ValueError("Paused run lacks a checkpoint receipt")
    completed = checkpoints[-1]
    checkpoint = f"checkpoints/cp-{completed:08d}.json"
    if completed <= 0 or checkpoints != sorted(set(checkpoints)) or record.get("checkpoint") != checkpoint:
        raise ValueError("Invalid paused run checkpoint identity")
    case = load_config(source / "resolved-case.json")
    info, _ = _decode(_file(source / "preflight.json"), "preflight.json")
    zones, _ = _decode(_file(source / "zones.json"), "zones.json")
    prefix = load_checkpoint(source / checkpoint, root=source.parent, case=case, info=info, zones=zones)
    if (prefix.completed != completed or prefix.residuals[-1]["iteration"] != record.get("iteration")
            or prefix.reference["case_sha256"] != record.get("case_sha256")):
        raise ValueError("Paused run does not match verified checkpoint")


def verify_report(directory, report, *, expected_sha256=None):
    """Bind the report receipt to original bytes and replay against the source run."""
    if expected_sha256 is not None and not _sha(expected_sha256):
        raise ValueError("Invalid expected report SHA-256")
    source = _directory(directory)
    original = _directory(report)
    run_id = source.name
    if not _RUN_ID.fullmatch(run_id) or original.is_relative_to(source):
        raise ValueError("Expected a native run and a separate report directory")
    raw = _file(original / _MANIFEST)
    report_sha256 = sha256(raw).hexdigest()
    if expected_sha256 is not None and report_sha256 != expected_sha256:
        raise ValueError("Report manifest SHA-256 does not match the expected value")
    manifest = _manifest(raw, run_id)
    files = manifest["files"]
    plots = bool(files.keys() & _FIGURES)
    content = _artifacts(original, files)
    fields = False
    if manifest["accepted"]:
        analysis = json.loads(content["analysis.json"])
        if not isinstance(analysis, dict):
            raise ValueError("Expected an analysis JSON object")
        fields = "fields" in analysis
        if (plots and not fields) or (fields and not isinstance(analysis["fields"], dict)):
            raise ValueError("Report requires valid field analysis")
    record, _ = _decode(_file(source / "run-manifest.json"), "run-manifest.json")
    expected_status = "passed" if manifest["accepted"] else manifest["status"]
    if not isinstance(record, dict) or record.get("run_id") != run_id or record.get("status") != expected_status:
        raise ValueError("Source run does not match the report identity or status")
    _check_source_tree(source)
    if expected_status == "paused":
        _verify_pause(source, record)
    with TemporaryDirectory(prefix="fluent-report-verify-") as temporary:
        rebuilt = Path(temporary) / "report"
        generate(source, rebuilt, fields=fields, plots=plots,
                 ports="port-balance.json" in files, cells="cell-audit.json" in files)
        replay = _manifest(_file(rebuilt / _MANIFEST), run_id)
        if ({key: value for key, value in manifest.items() if key != "files"}
                != {key: value for key, value in replay.items() if key != "files"}
                or files.keys() != replay["files"].keys()):
            raise ValueError("Report manifest differs from independent replay")
        regenerated = _artifacts(rebuilt, replay["files"])
        for name, payload in content.items():
            if regenerated[name] != payload:
                raise ValueError(f"Report artifact differs from independent replay: {name}")
    if _file(original / _MANIFEST) != raw:
        raise ValueError("Report manifest changed during replay")
    return {"run_id": run_id, "verified": True, "accepted": manifest["accepted"],
            "status": manifest["status"], "report_sha256": report_sha256, "files": files, "solver_started": False}
