"""Read-only engineering checks against a documented terminal report reference."""
from __future__ import annotations

from pathlib import Path
import re

from ..verification import verified_run
from .native_reports import check_reference


def _native_location(run, source, sha256):
    if source.name != "fluent.trn" or source.parent.name not in ("solve", "reopen"):
        raise ValueError("Native reference must be solve/fluent.trn or reopen/fluent.trn in a verified G4 run")
    source_run = source.parent.parent
    if (source_run == run.folder or source_run.name == run.folder.name
            or sha256 in run.manifest["evidence"].values()):
        raise ValueError("Native reference reuses evidence from the run under review")
    if not (source_run / "run-manifest.json").is_file():
        raise ValueError("Native reference requires a complete verified G4 source archive")
    other = verified_run(source_run)
    if ("resumed_from" in run.manifest or "resumed_from" in other.manifest
            or set(run.identities).intersection(other.identities)):
        raise ValueError("Native reference requires two independent cold starts")
    if other.case.sha256 != run.case.sha256 or other.case.mesh.sha256 != run.case.mesh.sha256:
        raise ValueError("Native reference case_sha256 and mesh_sha256 must match the run under review")
    relative = source.relative_to(source_run).as_posix()
    if other.manifest["evidence"].get(relative) != sha256:
        raise ValueError("Requested SHA-256 is not bound to the native reference transcript")
    return {"kind": "verified_g4_transcript", "run_id": other.folder.name, "path": relative}


def check(folder: Path, source: Path, *, method: str, sha256: str, description: str) -> dict:
    """Replay archived G4 and compare terminal quantities with a hash-bound reference."""
    if method not in ("manual-extraction", "native-report"):
        raise ValueError("Reference method must be manual-extraction or native-report")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Expected a lowercase SHA-256 for the reference source")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("A reference description is required")
    path = Path(source)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular, unlinked reference source")
    path = path.resolve(strict=True)
    run = verified_run(Path(folder))
    location = (_native_location(run, path, sha256) if method == "native-report"
                else {"kind": "manual_worksheet", "json_pointer": "/values"})
    result = check_reference(run, {
        "case_sha256": run.case.sha256,
        "mesh_sha256": run.case.mesh.sha256,
        "method": method,
        "evidence": {"path": path, "sha256": sha256, "description": description},
    })
    return {
        **result,
        "evidence": {"sha256": sha256, "location": location},
        "comparison_count": len(result["comparison"]),
        "read_only": True,
        "solver_started": False,
        "scope": {"comparison": "terminal_report_values", "experimental_accuracy_verified": False},
    }

