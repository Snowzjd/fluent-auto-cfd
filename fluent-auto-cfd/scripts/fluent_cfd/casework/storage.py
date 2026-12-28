"""Fresh directories, atomic live state, and immutable input identities."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ..results import digest, document

SCHEMA = "fluent-existing-case/v1"


def regular(path: Path) -> Path:
    p = Path(path).expanduser()
    if p.is_symlink() or not p.is_file() or not p.stat().st_size:
        raise ValueError(f"Expected a nonempty regular file: {p.name}")
    resolved = p.resolve(strict=True)
    if resolved.stat().st_nlink != 1 or ":" in resolved.name:
        raise ValueError(f"Linked file or alternate stream refused: {resolved.name}")
    return resolved


def directory(path: Path) -> Path:
    p = Path(path)
    if not p.is_dir() or p.is_symlink() or p.resolve(strict=True) != p.absolute():
        raise ValueError("Expected a local archive directory without links")
    return p.resolve(strict=True)


def fresh(path: Path) -> Path:
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("Choose a new output directory")
    if any(
        (p / "case-manifest.json").exists() or (p / "run-manifest.json").exists()
        for p in path.resolve().parents
    ):
        raise ValueError("Do not write inside an existing run")
    path.mkdir(parents=True, exist_ok=False)
    return directory(path.resolve())


@contextmanager
def staged_output(destination, marker):
    """Build beside a new destination. Publish its manifest last, never on failure."""
    root = fresh(destination)
    try:
        with TemporaryDirectory(prefix=".building-", dir=root) as folder:
            stage = Path(folder)
            yield stage
            regular(stage / marker)
            products = sorted(stage.iterdir(), key=lambda p: (p.name == marker, p.name))
            for product in products:
                target = root / product.name
                if target.exists() or target.is_symlink():
                    raise ValueError("Output directory changed during export")
                product.rename(target)
    except Exception:
        if root.is_dir() and not any(root.iterdir()):
            root.rmdir()
        raise


def signature(path: Path, expected: str | None = None) -> str:
    value = digest(regular(path))
    if expected is not None and (
        not re.fullmatch("[a-fA-F0-9]{64}", expected) or value != expected.lower()
    ):
        raise ValueError(f"Changed file or SHA-256 mismatch: {path.name}")
    return value


def snapshot(src: Path, dest: Path, expected: str) -> None:
    with regular(src).open("rb") as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out, length=4 * 1024**2)
    signature(dest, expected)
    signature(src, expected)


def bound(root: Path, rel: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./_-]{0,200}", rel) or "//" in rel:
        raise ValueError("Unsafe evidence path")
    parts = rel.split("/")
    if set(parts) & {".", "..", ""}:
        raise ValueError("Unsafe evidence path")
    p = root.joinpath(*parts)
    if regular(p) != p.absolute() or not p.resolve().is_relative_to(root.resolve()):
        raise ValueError("Linked archive evidence")
    return p


def read_json(path: Path, limit: int = 64 * 1024**2) -> dict:
    def pairs(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate JSON key")
        return dict(items)

    with regular(path).open("rb") as f:
        buf = f.read(limit + 1)
    if len(buf) > limit:
        raise ValueError("JSON artifact too large")
    value = json.loads(buf, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid object in {path.name}")  # noqa: TRY004 - invalid file content
    canonical(value)
    return value


def canonical(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def identity(value) -> str:
    return sha256(canonical(value)).hexdigest()


def atomic(root: Path, data: dict) -> None:
    path = root / "case-status.json"
    temp = root / ("state-" + uuid.uuid4().hex + ".tmp")
    document(temp, {"schema": SCHEMA, **data, "updated_unix_s": round(time.time(), 3)})
    for i in range(10):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(0.025)
