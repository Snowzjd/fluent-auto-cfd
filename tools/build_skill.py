"""Package an installable fluent-auto-cfd Skill using only the Python standard library.

    python -B tools/build_skill.py --out-dir dist
    python -B tools/build_skill.py --verify dist/fluent-auto-cfd-<VERSION>.zip

--source accepts a source tree without Git metadata or the extracted Skill directory.
    python -B tools/build_skill.py --install dist/fluent-auto-cfd-<VERSION>.zip --skills-dir PROJECT/.agents/skills

An explicit destination is required. Install uses a fresh Skill directory only.
This command never installs dependencies or starts Fluent.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import posixpath
import re
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NAME = "fluent-auto-cfd"
MANIFEST = "MANIFEST.sha256"
# Release inputs are text. Keep the size of an accidental binary or archive bounded.
MAX_FILE = 2 * 1024 * 1024
MAX_CONTENT = 16 * 1024 * 1024
MAX_FILES = 1024
# Only reviewed examples and profiles are redistributable. Never glob for tables,
# YAML files, scripts under tools/, licensed data or locally generated cases.
COMMON = {
    "VERSION",
    "LICENSE",
    "NOTICE",
    "requirements.txt",
    "requirements-case.txt",
    "requirements-post.txt",
    "tools/prepare_nitrogen.py",
    "tools/refprop_nitrogen.py",
    "tools/pche_gci.py",
    "tools/pche_refinement.py",
    "tools/pche_linear_audit.py",
    "tools/pche_trajectory_validation.py",
}
COMMON.update(
    "examples/" + filename
    for filename in (
        "double_pipe_cht.json",
        "double_pipe_cht.yaml",
        "double_pipe_midpoint_pool.json",
        "double_pipe_reference_pool.json",
        "double_pipe_transient.yaml",
        "double_pipe_transient_paired.yaml",
        "double_pipe_transient_window.yaml",
        "double_pipe_velocity_space.json",
        "mc_checkpoint.yaml",
        "mc_cht.yaml",
        "mc_midpoint_pool.json",
        "mc_velocity_space.json",
        "pche_n2_candidates.json",
        "pche_n2_coarse.yaml",
        "pche_n2_face_window.yaml",
        "pche_n2_fine.yaml",
        "pche_n2_medium.yaml",
        "pche_n2_refined.yaml",
        "pche_n2_velocity_space.json",
    )
)
ASSETS = {
    "SKILL.md",
    "agents/openai.yaml",
    "templates/base.yaml",
    "templates/water-aluminum.yaml",
    "scripts/fluent_cfd/post/cell_map.html",
    "scripts/fluent_cfd/casework/face_view.html",
    "scripts/fluent_cfd/casework/section_view.html",
    "scripts/fluent_cfd/casework/table_view.html",
}
# Entry points and dynamic workers may be loaded by path rather than by import.
REQUIRED = (
    COMMON
    | ASSETS
    | {
        "scripts/auto_cfd.py",
        "scripts/auto_cfd_case.py",
        "scripts/check_env.py",
        "scripts/fluent_cfd/casework/catalog.py",
        "scripts/fluent_cfd/casework/cell_report.py",
        "scripts/fluent_cfd/casework/cell_stats.py",
        "scripts/fluent_cfd/casework/cell_zones.py",
        "scripts/fluent_cfd/casework/distributions.py",
        "scripts/fluent_cfd/casework/field_pair.py",
        "scripts/fluent_cfd/casework/cloud.py",
        "scripts/fluent_cfd/casework/figure_export.py",
        "scripts/fluent_cfd/casework/face_view.py",
        "scripts/fluent_cfd/casework/section_view.py",
        "scripts/fluent_cfd/casework/table_view.py",
        "scripts/fluent_cfd/casework/viewer_payload.py",
        "scripts/fluent_cfd/casework/face_maps.py",
        "scripts/fluent_cfd/casework/face_plots.py",
        "scripts/fluent_cfd/casework/frames.py",
        "scripts/fluent_cfd/casework/profiles.py",
        "scripts/fluent_cfd/casework/review.py",
        "scripts/fluent_cfd/casework/review_tables.py",
        "scripts/fluent_cfd/casework/section.py",
        "scripts/fluent_cfd/casework/slices.py",
        "scripts/fluent_cfd/casework/telemetry.py",
        "scripts/fluent_cfd/casework/table_data.py",
        "scripts/fluent_cfd/casework/table_plots.py",
        "scripts/fluent_cfd/casework/time_stats.py",
        "scripts/fluent_cfd/casework/trends.py",
        "scripts/fluent_cfd/casework/watch.py",
        "scripts/fluent_cfd/casework/probe.py",
        "scripts/fluent_cfd/casework/history.py",
        "scripts/fluent_cfd/casework/flow_history.py",
        "scripts/fluent_cfd/casework/face_directions.py",
        "scripts/fluent_cfd/casework/workbook.py",
        "scripts/fluent_cfd/casework/logscan.py",
        "scripts/fluent_cfd/casework/surfaces.py",
        "scripts/fluent_cfd/casework/stepcheck.py",
        "scripts/fluent_cfd/casework/phase_audit.py",
        "scripts/fluent_cfd/casework/lee_audit.py",
        "references/observations.md",
        "references/field-visualization.md",
        "scripts/fluent_cfd/__init__.py",
        "scripts/fluent_cfd/config/loader.py",
        "scripts/fluent_cfd/casework/commands.py",
        "scripts/fluent_cfd/post/_hdf_worker.py",
        "scripts/fluent_cfd/post/_case_settings_worker.py",
        "scripts/fluent_cfd/post/_port_temperature_worker.py",
        "scripts/fluent_cfd/post/_nitrogen_worker.py",
        "references/existing-case.md",
        "references/execution.md",
    }
)
PRIVATE = {
    "credentials",
    "credential",
    "private",
    "personal",
    "local",
    "secrets",
    "secret",
    "tokens",
    "token",
    "password",
    "scratch",
    "debug",
    "tmp",
    "temp",
    "test",
    "tests",
    "work",
    "runs",
    "logs",
    "backup",
    "refprop",
    "properties",
    "users",
    "venv",
    "pycache",
    "dist",
    "build",
    "output",
    "outputs",
}
INVALID_DEVICE = re.compile(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])")


def _public(stem: str) -> bool:
    return not INVALID_DEVICE.fullmatch(stem) and PRIVATE.isdisjoint(
        re.split("[-_]", stem.lower())
    )


def _package_path(parts: tuple[str, ...]) -> bool:
    return all(
        re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", part) and _public(part)
        for part in parts
    )


def _allowed(key: str) -> bool:
    if key in COMMON or key in ASSETS:
        return True
    path = PurePosixPath(key)
    if path.as_posix() != key or len(path.parts) < 2:
        return False
    area, *directories, filename = path.parts
    if area == "references":
        return (
            not directories
            and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*\.md", filename))
            and _public(path.stem)
        )
    if area != "scripts" or path.suffix != ".py":
        return False
    return (not directories or directories[0] == "fluent_cfd") and _package_path(
        (*directories, path.stem)
    )


def _regular(path: Path, *, directory=False, limit=MAX_FILE):
    info = path.lstat()
    match = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not match(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(
            f"Expected an ordinary {'directory' if directory else 'file'}: {path}"
        )
    if not directory and info.st_size > limit:
        raise ValueError(f"File too large for the Skill: {path}")


def _modules(folder: Path, prefix: str):
    """Walk only Python package directories, without following filesystem links."""
    _regular(folder, directory=True)
    for entry in sorted(folder.iterdir()):
        key = f"{prefix}/{entry.name}"
        if _allowed(key):
            yield key
        elif (
            (prefix != "scripts" or entry.name == "fluent_cfd")
            and _package_path((entry.name,))
            and entry.is_dir()
        ):
            _regular(entry, directory=True)
            if (entry / "__init__.py").is_file():
                yield from _modules(entry, key)


def _read(root: Path, key: str) -> bytes:
    path = root
    for part in key.split("/")[:-1]:
        path /= part
        _regular(path, directory=True)
    path = root / key
    _regular(path)
    return path.read_bytes()


def collect(source: Path) -> dict[str, bytes]:
    source = Path(source).absolute()
    _regular(source, directory=True)
    skill = source if (source / "SKILL.md").is_file() else source / NAME
    _regular(skill, directory=True)
    refs = skill / "references"
    _regular(refs, directory=True)
    keys = ASSETS.union(_modules(skill / "scripts", "scripts"))
    keys.update(
        f"references/{p.name}"
        for p in refs.iterdir()
        if _allowed(f"references/{p.name}")
    )
    content = {}
    for key in sorted(keys | COMMON):
        content[key] = _read(source if key in COMMON else skill, key)
    _validate(content)
    return content


def _validate(content: dict[str, bytes]) -> str:
    missing = REQUIRED.difference(content)
    if missing:
        raise ValueError(f"Missing required file: {min(missing)}")
    if len(content) >= MAX_FILES or sum(map(len, content.values())) > MAX_CONTENT:
        raise ValueError("Skill content exceeds the release size limit")
    if len({key.casefold() for key in content}) != len(content):
        raise ValueError("Case-insensitive file name collision")
    for key, data in content.items():
        if not _allowed(key):
            raise ValueError(f"Unexpected Skill entry: {key}")
        if len(data) > MAX_FILE or b"\x00" in data:
            raise ValueError(f"Not a supported text file: {key}")
        text = data.decode("utf-8-sig")
        if key.endswith(".md"):
            for link in re.findall(r"\]\(([^)\s]+)\)", text):
                path = link.split("#", 1)[0]
                if not path or path.startswith(("https://", "http://", "mailto:")):
                    continue
                target = posixpath.normpath(
                    posixpath.join(posixpath.dirname(key), path)
                )
                if target not in content:
                    raise ValueError(f"Broken local link in {key}: {link}")
        if key.endswith(".py") and key.count("/") >= 2:
            package = posixpath.dirname(key) + "/__init__.py"
            if package not in content:
                raise ValueError(f"Missing package marker: {package}")
    version = content["VERSION"].decode("ascii").strip()
    if (
        not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][a-zA-Z0-9][a-zA-Z0-9.-]*)?", version)
        or len(version) > 64
    ):
        raise ValueError("Invalid release version")
    module = content["scripts/fluent_cfd/__init__.py"].decode("utf-8-sig")
    if not re.search(
        rf'^__version__ = "{re.escape(version)}"\s*$', module, re.MULTILINE
    ):
        raise ValueError("Workflow script version and VERSION differ")
    doc = content["SKILL.md"].decode("utf-8").replace("\r\n", "\n")
    front = re.match(r"---\n(.*?)\n---(?:\n|$)", doc, re.DOTALL)
    if (
        not front
        or not re.search(rf"^name:[ \t]*{NAME}[ \t]*$", front[1], re.MULTILINE)
        or not re.search(r"^description:[ \t]*\S", front[1], re.MULTILINE)
    ):
        raise ValueError(
            "SKILL.md must declare the Skill name and description in its front matter"
        )
    return version


def _manifest(content: dict[str, bytes]) -> bytes:
    return "".join(
        f"{hashlib.sha256(content[key]).hexdigest()}  {key}\n"
        for key in sorted(content)
    ).encode("utf-8")


def scripts_identity(source: Path) -> str:
    """Digest the reviewed Python and template inputs to detect mixed same-version builds."""
    content = collect(source)
    inputs = {
        key: data
        for key, data in content.items()
        if key.startswith(("scripts/", "templates/"))
    }
    return "Workflow inputs SHA-256 " + hashlib.sha256(_manifest(inputs)).hexdigest()


def _checksum(path: Path) -> bytes:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return f"{digest}  {path.name}\n".encode()


def sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _verified(archive: Path) -> tuple[dict, dict[str, bytes]]:
    """Check the outer checksum, file inventory, types and payload hashes without unpacking."""
    archive = Path(archive)
    _regular(archive, limit=MAX_CONTENT + MAX_FILE)
    _regular(sidecar(archive))
    raw = archive.read_bytes()
    checksum = f"{hashlib.sha256(raw).hexdigest()}  {archive.name}\n".encode()
    if sidecar(archive).read_bytes() != checksum:
        raise ValueError("ZIP SHA-256 mismatch")
    content = {}
    total = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
        if len(bundle.infolist()) > MAX_FILES:
            raise ValueError("Too many ZIP entries")
        for item in bundle.infolist():
            key = item.filename.removeprefix(NAME + "/")
            total += item.file_size
            if (
                key == item.filename
                or key in content
                or item.orig_filename != item.filename
                or not (key == MANIFEST or _allowed(key))
                or not stat.S_ISREG(item.external_attr >> 16)
                or item.flag_bits & 1
                or item.compress_type != zipfile.ZIP_DEFLATED
                or item.file_size > MAX_FILE
                or total > MAX_CONTENT + MAX_FILE
            ):
                raise ValueError(f"Invalid ZIP entry: {item.filename}")
            content[key] = bundle.read(item)
    saved = content.pop(MANIFEST, None)
    if saved != _manifest(content):
        raise ValueError("Skill SHA-256 manifest mismatch")
    version = _validate(content)
    content[MANIFEST] = saved
    return {
        "archive": str(archive),
        "checksum": str(sidecar(archive)),
        "version": version,
        "files": len(content),
        "sha256": checksum.decode("utf-8").split()[0],
    }, content


def verify(archive: Path) -> dict:
    """Verify and report an archive without writing to disk."""
    return _verified(archive)[0]


def install(archive: Path, skills_dir: Path) -> dict:
    """Stage verified regular files next to a new Skill directory and publish once."""
    details, content = _verified(archive)
    root = Path(skills_dir).absolute()
    root.mkdir(parents=True, exist_ok=True)
    _regular(root, directory=True)
    target = root / NAME
    if target.exists() or target.is_symlink():
        raise FileExistsError(
            f"Skill already exists. Choose a new project or move the old copy first: {target}"
        )
    # The snapshot checked above is the only source of extracted bytes.
    with tempfile.TemporaryDirectory(dir=root, prefix=".install-") as tmp:
        stage = Path(tmp) / NAME
        stage.mkdir()
        for name, payload in content.items():
            entry = stage / name
            entry.parent.mkdir(parents=True, exist_ok=True)
            with entry.open("xb") as out:
                out.write(payload)
        if collect(stage) != {k: v for k, v in content.items() if k != MANIFEST}:
            raise ValueError("Staged Skill validation failed")
        if (stage / MANIFEST).read_bytes() != content[MANIFEST]:
            raise ValueError("Staged Skill manifest changed")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Skill already exists: {target}")
        stage.rename(target)
    return {**details, "installed": str(target), "dependencies_installed": False}


def build(out_dir: Path, *, source: Path = ROOT) -> Path:
    """Build the same ZIP for identical bytes independent of Git, mtimes and source paths."""
    content = collect(source)
    version = content["VERSION"].decode("ascii").strip()
    content[MANIFEST] = _manifest(content)
    out_dir = Path(out_dir).absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    _regular(out_dir, directory=True)
    name = f"{NAME}-{version}.zip"
    target = out_dir / name
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".skill-") as tmp:
        archive = Path(tmp) / name
        with zipfile.ZipFile(archive, "w") as bundle:
            for key in sorted(content):
                item = zipfile.ZipInfo(f"{NAME}/{key}", date_time=(1980, 1, 1, 0, 0, 0))
                item.create_system = 3
                item.external_attr = (stat.S_IFREG | 0o644) << 16
                bundle.writestr(
                    item,
                    content[key],
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
        sidecar(archive).write_bytes(_checksum(archive))
        verify(archive)
        archive.replace(target)
        sidecar(archive).replace(sidecar(target))
    return target


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument(
        "--out-dir", type=Path, help="Write the Skill ZIP and its .zip.sha256 file here"
    )
    actions.add_argument(
        "--verify",
        type=Path,
        metavar="ZIP",
        help="Verify ZIP plus adjacent .zip.sha256",
    )
    actions.add_argument(
        "--install",
        type=Path,
        metavar="ZIP",
        help="Verify and install the Skill into a new folder in --skills-dir",
    )
    cli.add_argument("--skills-dir", type=Path, help="Destination parent for --install")
    cli.add_argument(
        "--source",
        type=Path,
        help="Source root for --out-dir (default: repository root)",
    )
    args = cli.parse_args(argv)
    if bool(args.install) != bool(args.skills_dir):
        cli.error("Pass --install ZIP and --skills-dir DIRECTORY together")
    if not args.out_dir and args.source:
        cli.error("--source is only valid with --out-dir")
    try:
        if args.install:
            result = install(args.install, args.skills_dir)
        else:
            archive = args.verify or build(args.out_dir, source=args.source or ROOT)
            result = verify(archive)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Skill package error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
