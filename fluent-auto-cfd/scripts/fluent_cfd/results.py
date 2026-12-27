"""Append-only run artifacts and validated V221 process evidence."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid


def run_fluent(*args, **kwargs):
    """Load the native supervisor only for a solver invocation."""
    from .runtime import run_fluent as launch

    return launch(*args, **kwargs)


def digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing, empty or linked file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_bound(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked batch evidence: {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed or unbound batch evidence: {path.name}")
    return raw


def document(path: Path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def csv_table(path: Path, rows: list[dict]):
    with path.open("x", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def read(path: Path) -> str:
    # On Chinese Windows V221 embeds non-UTF-8 timestamps in its ASCII reports.
    return path.read_text(encoding="utf-8", errors="replace")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:12]}"


def new_directory(root: Path, *, run_id=None) -> Path:
    identifier = new_run_id() if run_id is None else run_id
    if not isinstance(identifier, str) or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}", identifier):
        raise ValueError("Invalid native run identifier")
    dest = root.resolve() / identifier
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def hashes(folder: Path, *files: str) -> dict:
    return {name: digest(folder / name) for name in files}


def native_files(folder: Path, *files: str) -> dict:
    for name in files:
        with (folder / name).open("rb") as handle:
            if handle.read(8) != b"\x89HDF\r\n\x1a\n":
                raise ValueError(f"Missing HDF5 signature: {name}")
    return hashes(folder, *files)


def transcript(directory: Path, *, allow_repartition: bool = False) -> str:
    info = json.loads(read(directory / "execution.json"))
    if (info["returncode"] != 0 or info["error"] or info["cleanup_verified"] is not True
            or not info["root_identity"] or not info["observed_processes"]):
        raise ValueError(f"Unverified process lifecycle: {directory}")
    text = read(directory / "fluent.trn").replace("\r\n", "\n")
    console = read(directory / "console.log")
    if ("Welcome to ANSYS Fluent 2022 R1" not in console or
            not re.search(r"Build Id:\s*10213\b", text) or
            not re.search(r"Cortex Process ID:\s*\d+", text) or
            not re.search(r"(?m)^> /exit\b", text) or "Transcript Stop Time:" not in text):
        raise ValueError("Missing V221 build, startup or normal exit evidence")
    cortex = re.findall(r"(?m)^Cortex Process ID:[ \t]*(\d+)[ \t]*$", text)
    if (len(cortex) != 1 or info["root_identity"] not in info["observed_processes"]
            or not any(item.get("pid") == int(cortex[0]) for item in info["observed_processes"])):
        raise ValueError("The recorded process tree does not contain the Fluent launcher and Cortex")
    checked = text
    if allow_repartition:
        # A partitioned mesh written by a single-rank V221 Solver can emit this
        # exact informational pair. Do not suppress any other native warning.
        def verified_write(matches):
            command_path = (directory / matches["requested"]).resolve()
            actual = Path(matches["observed"]).resolve()
            if command_path != actual or not actual.is_relative_to(directory.resolve().parent):
                raise ValueError("Partitioned Case write has a different native destination")
            return matches["header"]

        checked = re.sub(
            r'(?m)(?P<header>^> /file/write-case(?:-data)? "?(?P<requested>[^"\n]+\.cas\.h5)"?[ \t]*\n[ \t]*\n'
            r'Writing to [^"\n]*"(?P<observed>[^"\n]*\.cas\.h5)" in NODE0 mode and compression level [0-9]+ \.\.\.\n)'
            r"Warning: reading (?P<count>[2-9]|[1-9][0-9]+) partition grid onto 1 compute node machine\.\n"
            r"[ \t]*Combining every (?P=count) partitions\.[ \t]*\n(?=[ \t]*Done\.\s+Writing mesh \.\.\.)",
            verified_write, text)
    invalid = re.search(
        r"(?im)^\s*(?:Error(?: at [^:\n]+)?:|Fatal Error|Invalid command|Warning:|"
        r"negative volume|Divergence detected|Floating point exception|License checkout failed)"
        r"[^\n]*|Please answer y\[es\]|\bError Object:|\btemperature limited to\b", checked)
    if invalid:
        raise ValueError(f"Native failure or warning requires review: {invalid[0].strip()}")
    return text


def execute(directory: Path, exe: Path, journal: str, limits: dict, *, allow_repartition=False) -> str:
    directory.mkdir()
    path = directory / f"{directory.name}.jou"
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(journal)
    run_fluent(exe, directory, path, **limits)
    return transcript(directory, allow_repartition=allow_repartition)
