"""Combine the matching trusted Windows portable build and a fresh Skill in one offline kit.

Run after tools/build_case_portable.py, using the locally generated console ZIP.
The console is repacked without the Matplotlib example datasets. No source checkout,
solver files, user data, study folders or external report directories are copied.
"""

from __future__ import annotations

import argparse
import hashlib
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

if __package__:
    from . import build_skill
else:
    import build_skill

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text(encoding="ascii").strip()
PREFIX = "FluentAutoCFD/"
GUIDE = "使用说明.html"
RUNTIME = {
    "AutoCFD/AutoCFD.exe",
    "AutoCFD/LICENSE.txt",
    "AutoCFD/NOTICE.txt",
    "AutoCFD/README.md",
    "AutoCFD/THIRD-PARTY.txt",
}
TEMPLATE = "AutoCFD/_internal/fluent_cfd/casework/face_view.html"
SECTION = "AutoCFD/_internal/fluent_cfd/casework/section_view.html"
TABLE = "AutoCFD/_internal/fluent_cfd/casework/table_view.html"
REFERENCE = "AutoCFD/fluent-auto-cfd/references/field-visualization.md"
RUNTIME_DIRS = (
    "AutoCFD/licenses/",
    "AutoCFD/_internal/",
    "AutoCFD/fluent-auto-cfd/references/",
)


def _runtime_entries(portable):
    names = set()
    for item in portable.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (
            (name not in RUNTIME and not name.startswith(RUNTIME_DIRS))
            or "\\" in name
            or ":" in name
            or path.as_posix() != name
            or any(p in (".", "..") or p.rstrip(". ") != p for p in path.parts)
            or item.is_dir()
            or stat.S_ISLNK(item.external_attr >> 16)
            or name.casefold() in names
        ):
            raise ValueError(f"Unexpected console member: {name}")
        names.add(name.casefold())
        if name.startswith("AutoCFD/_internal/matplotlib/mpl-data/sample_data/"):
            continue
        if path.suffix.lower() in {
            ".h5",
            ".cas",
            ".dat",
            ".jou",
            ".trn",
            ".lic",
            ".log",
            ".key",
        }:
            raise ValueError(f"Unexpected solver or local artifact: {name}")
        yield item
    if not all(n.casefold() in names for n in RUNTIME) or not all(
        any(n.startswith(parent.lower()) for n in names) for parent in RUNTIME_DIRS
    ):
        raise ValueError("Incomplete portable build")
    if not all(key in portable.namelist() for key in (TEMPLATE, SECTION, TABLE, REFERENCE)):
        raise ValueError("Missing interactive viewer or plotting instructions")
    for key in (TEMPLATE, SECTION, TABLE):
        template = ROOT / "fluent-auto-cfd/scripts/fluent_cfd/casework" / Path(key).name
        if portable.read(key) != template.read_bytes():
            raise ValueError(f"Outdated viewer template: {template.name}")
    lines = portable.read("AutoCFD/THIRD-PARTY.txt").decode("utf-8").splitlines()
    if len(lines) < 2 or lines[1] != build_skill.scripts_identity(ROOT):
        raise ValueError("Console and Skill workflow inputs differ")
    banner = lines[0]
    if banner != f"Fluent Auto CFD | Existing Case CLI {VERSION}":
        raise ValueError("Console and Skill versions differ")
    if portable.read("AutoCFD/README.md") != (ROOT / "CASE_PORTABLE.md").read_bytes():
        raise ValueError("Outdated console manual")
    for nested in portable.namelist():
        if (
            nested.startswith(RUNTIME_DIRS[-1])
            and portable.read(nested) != (ROOT / nested.split("/", 1)[1]).read_bytes()
        ):
            raise ValueError("Outdated console reference")


def build(portable: Path, out: Path) -> Path:
    """Package from this exact source checkout and its own console build."""
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"FluentAutoCFD-Workflow-{VERSION}-Windows-x64.zip"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(prefix=".kit-", dir=out) as scratch:
        stage = Path(scratch)
        skill = build_skill.build(stage)
        if build_skill.verify(skill)["version"] != VERSION:
            raise ValueError("Skill version mismatch")
        guide = (ROOT / "WORKFLOW.html").read_bytes()
        if skill.name.encode() not in guide:
            raise ValueError("Incorrect Skill version in guide")
        checksums = {}
        with (
            zipfile.ZipFile(portable) as runtime,
            zipfile.ZipFile(stage / dest.name, "x") as kit,
        ):

            def add(name, content):
                entry = zipfile.ZipInfo(PREFIX + name)
                entry.create_system = 0
                kit.writestr(
                    entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6
                )
                checksums[name] = hashlib.sha256(content).hexdigest()

            for item in _runtime_entries(runtime):
                add(item.filename, runtime.read(item))
            for item in (
                skill,
                build_skill.sidecar(skill),
                ROOT / "tools/build_skill.py",
            ):
                add("Skill/" + item.name, item.read_bytes())
            add(GUIDE, guide)
            opener = (ROOT / "tools/Open-Workflow.cmd").read_text(encoding="ascii")
            add("Open-Workflow.cmd", opener.replace("\n", "\r\n").encode("ascii"))
            add(
                "SHA256SUMS.txt",
                "".join(f"{checksums[k]}  {k}\n" for k in sorted(checksums)).encode(
                    "utf-8"
                ),
            )
        with zipfile.ZipFile(stage / dest.name) as kit:
            if len(kit.namelist()) != len(checksums):
                raise ValueError("Unexpected kit inventory")
            for name, digest in checksums.items():
                if hashlib.sha256(kit.read(PREFIX + name)).hexdigest() != digest:
                    raise ValueError(f"Corrupt kit file: {name}")
        (stage / dest.name).rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "portable",
        type=Path,
        help="matching local ZIP from tools/build_case_portable.py",
    )
    parser.add_argument("out", type=Path, help="output directory")
    args = parser.parse_args()
    print(build(args.portable, args.out))


if __name__ == "__main__":
    main()
