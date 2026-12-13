"""Restore only a verified prefix. Never modify original runs or execute a saved Journal."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil

from ..config.loader import load_config
from ..config.models import CaseConfig
from ..physics.solution_plan import Segment, segments
from ..results import digest, hashes, native_files

_CP = re.compile(r"cp-([0-9]{8})\.json")


@dataclass(frozen=True)
class Prefix:
    folder: Path
    part: Segment
    reference: dict
    setup: dict
    identities: list
    residuals: list
    samples: list
    files: dict

    @property
    def completed(self) -> int:
        return self.part.stop

    def stage_pair(self, dest: Path) -> dict:
        """Copy only the selected checkpoint pair. All previous reports remain in their source run."""
        from ..verification import _within
        old = _within(self.folder, "checkpoints")
        new = _within(dest.resolve(), "checkpoints")
        expected = {Path(self.part.target).name + s for s in (".cas.h5", ".dat.h5")}
        if set(self.files) != expected or native_files(old, *expected) != self.files:
            raise ValueError("Checkpoint files do not match the approved pair")
        for name in self.files:
            with (old / name).open("rb") as incoming, (new / name).open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        for base in (old, new):
            if native_files(base, *self.files) != self.files:
                raise ValueError("Checkpoint changed during staging")
        return dict(self.files)


def from_reference(reference, *, root, case, info, zones, limit=None):
    from ..verification import _RUN, _require, _within
    if not isinstance(reference, dict) or not _RUN.fullmatch(reference.get("run_id", "")):
        raise ValueError("Invalid checkpoint run id")
    step = reference.get("completed")
    if type(step) is not int or step <= 0 or (limit is not None and step >= limit):
        raise ValueError("Nonmonotone checkpoint lineage")
    parent = _within(_within(Path(root).resolve(), reference["run_id"]), "checkpoints")
    path = _within(parent, f"cp-{step:08d}.json")
    _require(digest(path) == reference["receipt_sha256"], "checkpoint reference was modified")
    previous = load_checkpoint(path, root=root, case=case, info=info, zones=zones)
    _require(reference == previous.reference, "checkpoint identity")
    return previous


def load_checkpoint(path, *, root, case: CaseConfig, info: dict, zones: dict) -> Prefix:
    """Authenticate against the configured grid, binary, controls and re-evaluated raw reports."""
    from ..adapters import v221_cht as adapter
    from ..verification import _RUN, _require, _within, _load, _prefix, _stage
    from ..simulation import _checked_segment, _identity, _pair, _STAGE_FILES
    requested = Path(path)
    root = Path(root).resolve(strict=True)
    if requested.is_symlink():
        raise ValueError("Linked checkpoints are not permitted")
    if requested.parent.is_symlink() or requested.parent.parent.is_symlink():
        raise ValueError("Linked checkpoint directory")
    path = requested.resolve(strict=True)
    old = path.parent.parent
    match = _CP.fullmatch(path.name)
    if (old.parent != root or not _RUN.fullmatch(old.name) or path.parent.name != "checkpoints" or not match):
        raise ValueError("Checkpoint must be a local receipt in this output root")
    completed = int(match[1])
    plan = [p for p in segments(case) if p.stop <= completed and not p.terminal]
    if not plan or plan[-1].stop != completed:
        raise ValueError("Checkpoint is not a configured intermediate endpoint")
    record = _load(path)
    _require(record["run_id"] == old.name and record["completed"] == completed, "checkpoint path mismatch")
    archived = load_config(old / "resolved-case.json")
    _require(archived.canonical() == case.canonical() and record["case_sha256"] == case.sha256,
             "checkpoint configuration changed")
    old_info = _load(old / "preflight.json")
    _require(old_info["solver_sha256"] == info["solver_sha256"] == record["solver_sha256"]
             and old_info["mesh"]["sha256"] == case.mesh.sha256 == record["mesh_sha256"],
             "checkpoint executable or mesh changed")
    source = record["source"]
    _require(source["file"] in ("source.yaml","source.yml","source.json")
             and digest(old / source["file"]) == source["sha256"], "checkpoint source identity")
    _require(load_config(old / source["file"]).canonical() == case.canonical(), "checkpoint source resolution")
    previous = record.get("resumed_from")
    if previous:
        from ..verification import _g1
        _, bound = _g1(old, old_info, archived)
        _require(_load(old / "lineage.json") == previous, "checkpoint parent")
        parent = from_reference(previous, root=root, case=case, info=info, zones=zones, limit=completed)
        _require(_pair(old, parent.part.target) == parent.files, "imported checkpoint pair")
        setup = parent.setup
        all_rows, samples, ids = list(parent.residuals), list(parent.samples), list(parent.identities)
        plan = [p for p in plan if p.start >= parent.completed]
    else:
        _, bound, setup = _prefix(old, archived, old_info)
        ids, all_rows, samples = [_identity(old / "setup")], [], []
    _require(zones == bound, "checkpoint zone mapping")
    for part in plan:
        receipt = _load(old / (part.target + ".json"))
        stage = old / part.directory
        _require(receipt["case_sha256"] == case.sha256 and receipt["solver_sha256"] == info["solver_sha256"]
                 and receipt["mesh_sha256"] == case.mesh.sha256 and receipt["input"] == part.source
                 and receipt["run_id"] == old.name and receipt["completed"] == part.stop
                 and receipt.get("resumed_from") == previous, "checkpoint receipt binding")
        _require(hashes(stage, *_STAGE_FILES, stage.name + ".jou", "residuals.csv",
                        "monitors.csv", "readback.json") == receipt["evidence"], "checkpoint solve reports")
        _require(receipt["files"] == _pair(old,part.target), "checkpoint CFF pair")
        _require(receipt["prefix_hashes"] == hashes(old, "resolved-case.json", "mesh-audit.json",
                  "zones.json", "mesh-binding.json", "preflight.json"), "checkpoint prefix")
        text = _stage(old, part.directory, adapter.solve(archived, bound, part))
        audit, rows, data = _checked_segment(old, text, archived, bound, part,
                                             all_rows[-1]["iteration"] if all_rows else None, setup)
        _require(audit["owners"] == setup["owners"] and audit == _load(stage/"readback.json")
                 and receipt["iteration"] == rows[-1]["iteration"], "checkpoint readback or progress")
        ids.append(_identity(stage))
        all_rows.extend(rows)
        samples.extend(data)
    _require(len(set(ids)) == len(ids), "repeated checkpoint process")
    ref = {"run_id": old.name, "completed": completed, "receipt_sha256": digest(path),
           "case_sha256": case.sha256, "files": record["files"]}
    return Prefix(old, plan[-1], ref, setup, ids, all_rows, samples, record["files"])
