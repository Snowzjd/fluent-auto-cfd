"""Offline replay of portable batch comparison and Morris reports."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from ..post.report_verification import _decode, _directory, _file, _sha
from . import commands


_OUTPUTS = {
    "compare": ("comparison.json", "comparison.csv", "report.html"),
    "sensitivity": ("sensitivity.json", "report.html"),
}
_METRIC = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){1,2}")


def _inventory(folder):
    names = {entry.name for entry in folder.iterdir()}
    for kind, artifacts in _OUTPUTS.items():
        if names == set(artifacts):
            return kind
    raise ValueError("Invalid batch analysis artifact inventory")


def _design_snapshot(path, report):
    from .sensitivity import _checked_design

    if path is None:
        raise ValueError("Sensitivity replay requires the original Morris design")
    given = Path(path)
    raw = _file(_directory(given.parent) / given.name)
    if len(raw) > 1024 * 1024:
        raise ValueError("Morris design exceeds the 1 MiB input contract")
    design, _ = _decode(raw, "Morris design")
    expected, _ = _checked_design(design)
    if expected["design_sha256"] != report.get("design_sha256"):
        raise ValueError("Morris design identity does not match the analysis")
    return raw


def verify_analysis(directory, report, *, design=None, expected_sha256=None):
    """Rebuild a closed batch's analysis and authenticate every published artifact."""
    if expected_sha256 is not None and not _sha(expected_sha256):
        raise ValueError("Invalid expected analysis SHA-256")
    source = _directory(directory)
    original = _directory(report)
    if original.is_relative_to(source):
        raise ValueError("Expected a report directory outside the sealed batch")
    kind = _inventory(original)
    primary, *other_files = _OUTPUTS[kind]
    raw = _file(original / primary)
    primary_sha = sha256(raw).hexdigest()
    if expected_sha256 is not None and primary_sha != expected_sha256:
        raise ValueError("Analysis JSON SHA-256 does not match the expected value")
    data, canonical = _decode(raw, primary)
    plan = _file(source / "batch.json")
    _decode(plan, "batch.json")
    plan_sha = sha256(plan).hexdigest()
    if not isinstance(data, dict) or data.get("plan_sha256") != plan_sha:
        raise ValueError("Analysis does not match the frozen batch plan SHA-256")

    arguments = SimpleNamespace(directory=source, batch_action=kind)
    if kind == "compare":
        if design is not None:
            raise ValueError("A comparison report does not use a Morris design")
        reference_row = data.get("reference_row")
        if type(reference_row) is not int or reference_row < 1:
            raise ValueError("Invalid comparison reference row")
        arguments.reference_row = reference_row
    else:
        metric = data.get("metric")
        if not isinstance(metric, str) or len(metric) > 96 or not _METRIC.fullmatch(metric):
            raise ValueError("Invalid sensitivity metric")
        arguments.metric = metric
        design_raw = _design_snapshot(design, data)

    content = {primary: raw, **{name: _file(original / name) for name in other_files}}
    with TemporaryDirectory(prefix="fluent-batch-analysis-verify-") as temporary:
        workspace = Path(temporary)
        rebuilt = workspace / "analysis"
        arguments.output = rebuilt
        if kind == "sensitivity":
            arguments.design = workspace / "design.json"
            arguments.design.write_bytes(design_raw)
        replay = commands._analysis(arguments)
        if _inventory(rebuilt) != kind:
            raise ValueError("Replayed batch analysis has a different artifact inventory")
        if _decode(_file(rebuilt / primary), primary)[1] != canonical:
            raise ValueError(f"Batch analysis artifact differs from independent replay: {primary}")
        for name in other_files:
            if _file(rebuilt / name) != content[name]:
                raise ValueError(f"Batch analysis artifact differs from independent replay: {name}")
    if (_file(source / "batch.json") != plan or _inventory(original) != kind
            or any(_file(original / name) != value for name, value in content.items())):
        raise ValueError("Batch analysis inputs changed during replay")

    result = {"verified": True, "kind": kind, "files": {name: sha256(value).hexdigest()
                                                       for name, value in content.items()},
              "plan_sha256": plan_sha, "count": replay["count"], "solver_started": False}
    if kind == "compare":
        result.update(reference_row=reference_row, excluded=replay["excluded"])
    else:
        result.update(metric=metric, design_sha256=data["design_sha256"], trajectories=data["trajectories"])
    return result
