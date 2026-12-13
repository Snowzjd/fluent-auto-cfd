"""Bind Fluent mesh files and optional portable handoffs without executing them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import stat


_SHA = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_HDF = b"\x89HDF\r\n\x1a\n"


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non-finite JSON: {value}")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _regular(path):
    info = path.lstat()
    # Reject junctions and symlinks, including Windows reparse points.
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise ValueError(f"expected a regular file: {path}")
    return info


def _identity(path):
    try:
        before = _regular(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = _regular(path)
    except OSError as exc:
        raise ValueError(f"cannot read file {path}: {exc}") from exc
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, name) != getattr(after, name) for name in fields):
        raise ValueError(f"file changed while hashing: {path}")
    return digest.hexdigest(), after.st_size


def _mesh_format(path):
    with path.open("rb") as stream:
        head = stream.read(8192)
    name = path.name.lower()
    if name.endswith(".msh.h5"):
        if not head.startswith(_HDF):
            raise ValueError(".msh.h5 file lacks the HDF5 signature")
        return "fluent_msh_h5"
    if not name.endswith(".msh"):
        raise ValueError("expected Fluent .msh or .msh.h5")
    if head.lstrip().startswith(b"$MeshFormat"):
        raise ValueError("Gmsh .msh is not a Fluent mesh")
    # Fluent ASCII and binary MSH both use a textual section header. Binary
    # sections may contain non-text bytes after this identifying preamble.
    if not re.match(rb"\s*\(\s*[02](?:\s|\()", head) or not re.search(rb"\(\s*2\s+[23]\s*\)", head):
        raise ValueError("missing Fluent MSH header or dimension section")
    return "fluent_msh"


def _unit(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("mesh unit must be a nonempty string")
    aliases = {"m": "m", "meter": "m", "metre": "m", "meters": "m", "metres": "m",
               "mm": "mm", "millimeter": "mm", "millimetre": "mm", "millimeters": "mm", "millimetres": "mm",
               "cm": "cm", "centimeter": "cm", "centimetre": "cm", "centimeters": "cm", "centimetres": "cm",
               "um": "um", "µm": "um", "micrometer": "um", "micrometre": "um",
               "in": "in", "inch": "in", "inches": "in", "ft": "ft", "foot": "ft", "feet": "ft"}
    normalized = value.strip().lower()
    if normalized not in aliases:
        raise ValueError(f"unsupported or ambiguous mesh unit: {value}")
    return aliases[normalized]


def _metadata_unit(document):
    units = []
    for key in ("unit", "length_unit", "coordinate_unit"):
        if document.get(key) is not None:
            units.append(_unit(document[key]))
    mesh = document.get("mesh")
    if isinstance(mesh, dict):
        for key in ("unit", "length_unit", "coordinate_unit"):
            if mesh.get(key) is not None:
                units.append(_unit(mesh[key]))
    if len(set(units)) > 1:
        raise ValueError("conflicting units in mesh metadata")
    return units[0] if units else None


def _metadata_hash(document):
    hashes = []
    for key in ("mesh_sha256", "fluent_sha256"):
        if document.get(key) is not None:
            hashes.append(document[key])
    mesh = document.get("mesh")
    if isinstance(mesh, dict) and mesh.get("sha256") is not None:
        hashes.append(mesh["sha256"])
    for digest in hashes:
        if not isinstance(digest, str) or not _SHA.fullmatch(digest.lower()):
            raise ValueError("invalid mesh SHA-256 in metadata")
    if len({digest.lower() for digest in hashes}) > 1:
        raise ValueError("conflicting mesh SHA-256 values in metadata")
    return hashes[0].lower() if hashes else None


def _handoff(root):
    if root.is_symlink() or getattr(root.lstat(), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise ValueError("handoff directory cannot be a link")
    manifest_path = root / "handoff-manifest.json"
    sums_path = root / "SHA256SUMS"
    _regular(manifest_path)
    _regular(sums_path)
    manifest = _json(manifest_path)
    if manifest.get("schema") != "am13-solver-handoff/v1" or not isinstance(manifest.get("mesh"), dict):
        raise ValueError("unsupported handoff schema or missing mesh")
    mesh = manifest["mesh"]
    name = mesh.get("file")
    journal = manifest.get("journal")
    if not isinstance(name, str) or not _NAME.fullmatch(name) or journal != "fluent_check_mesh.jou":
        raise ValueError("unsafe or malformed handoff filenames")
    try:
        lines = sums_path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"invalid handoff checksums: {exc}") from exc
    checksums = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if not match or match[2] in checksums:
            raise ValueError("malformed or duplicate handoff checksum")
        checksums[match[2]] = match[1]
    expected_files = {name, "handoff-manifest.json", journal}
    if len(expected_files) != 3 or set(checksums) != expected_files:
        raise ValueError("unexpected handoff checksum inventory")
    if {entry.name for entry in root.iterdir()} != expected_files | {"SHA256SUMS"}:
        raise ValueError("unexpected handoff directory inventory")
    for entry, digest in checksums.items():
        if _identity(root / entry)[0] != digest:
            raise ValueError(f"handoff checksum mismatch: {entry}")
    mesh_path = root / name
    digest, size = _identity(mesh_path)
    mesh_type = _mesh_format(mesh_path)
    if (mesh.get("sha256") != digest or type(mesh.get("size_bytes")) is not int
            or mesh["size_bytes"] != size or mesh.get("format") != mesh_type):
        raise ValueError("handoff mesh identity or format mismatch")
    inspection = manifest.get("inspection")
    if isinstance(inspection, dict) and inspection.get("mesh_sha256") not in (None, digest):
        raise ValueError("handoff inspection refers to a different mesh")
    return mesh_path, manifest


def bind_mesh(path: Path, *, expected_sha256=None, metadata=None) -> dict:
    """Bind a Fluent mesh or AM13 handoff; never run any embedded journal.

    Unit may remain unknown. A future solver must resolve it before scaling or
    making dimensional assertions; this function does not alter the mesh.
    """
    try:
        candidate = Path(path).absolute()
        handoff = None
        if candidate.is_dir():
            candidate, handoff = _handoff(candidate)
        _regular(candidate)
        candidate = candidate.resolve(strict=True)
        digest, size = _identity(candidate)
        mesh_type = _mesh_format(candidate)
        # Validate again after signature read to detect concurrent replacement.
        if _identity(candidate) != (digest, size):
            raise ValueError("mesh changed during input validation")
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or not _SHA.fullmatch(expected_sha256.lower()):
                raise ValueError("expected_sha256 must be a SHA-256 digest")
            if expected_sha256.lower() != digest:
                raise ValueError("mesh SHA-256 differs from expected value")
        explicit = _json(Path(metadata)) if metadata is not None else None
        sources = [source for source in (handoff, explicit) if source is not None]
        units = [_metadata_unit(source) for source in sources]
        units = [unit for unit in units if unit is not None]
        if len(set(units)) > 1:
            raise ValueError("conflicting mesh units across metadata sources")
        for source in sources:
            expected = _metadata_hash(source)
            if expected is not None and expected != digest:
                raise ValueError("metadata refers to a different mesh SHA-256")
        result = {"path": str(candidate), "sha256": digest, "format": mesh_type,
                  "size_bytes": size, "unit": units[0] if units else None,
                  "metadata": {}}
        if handoff is not None:
            result["metadata"]["handoff"] = handoff
        if explicit is not None:
            result["metadata"]["supplied"] = explicit
        return result
    except OSError as exc:
        raise ValueError(f"cannot bind mesh: {exc}") from exc


def validate_identity(binding: dict) -> None:
    """Recheck mesh bytes, format and bound metadata before solver input."""
    if not isinstance(binding, dict) or not isinstance(binding.get("path"), str):
        raise ValueError("invalid mesh binding")
    digest = binding.get("sha256")
    if not isinstance(digest, str) or not _SHA.fullmatch(digest):
        raise ValueError("invalid bound mesh SHA-256")
    path = Path(binding["path"])
    actual, size = _identity(path)
    if (actual != digest or size != binding.get("size_bytes")
            or _mesh_format(path) != binding.get("format")):
        raise ValueError("mesh identity or format changed")
    metadata = binding.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("invalid bound mesh metadata")
    units = []
    for source in metadata.values():
        if not isinstance(source, dict):
            raise ValueError("invalid bound metadata source")
        expected = _metadata_hash(source)
        if expected is not None and expected != digest:
            raise ValueError("bound metadata refers to another mesh")
        unit = _metadata_unit(source)
        if unit is not None:
            units.append(unit)
    if len(set(units)) > 1 or (units and binding.get("unit") != units[0]):
        raise ValueError("bound mesh unit conflicts with metadata")
    if binding.get("unit") is not None:
        _unit(binding["unit"])
