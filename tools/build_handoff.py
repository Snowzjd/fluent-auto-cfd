"""Build or verify an offline source + Windows + Skill release from a clean local branch.

No network, packaging service, solver or external Python packages are involved.
Only use locally reviewed inputs. The adjacent hash checks integrity, not publisher identity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

if __package__:
    from . import build_workflow_setup as setup
    from .release_record import render_record
else:
    import build_workflow_setup as setup
    from release_record import render_record

ROOT, VERSION = setup.ROOT, setup.VERSION
BRANCH = "feature/skill-core"
PREFIX = f"AutoCFD-{VERSION}/"
OUT = f"FluentAutoCFD-Workflow-{VERSION}-完整交付.zip"
BUNDLE = f"fluent-auto-cfd-{VERSION}.bundle"
SKILL = f"fluent-auto-cfd-{VERSION}.zip"
SUMS = "SHA256SUMS.txt"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode("utf-8").rstrip("\n")


def safe_name(name: str) -> None:
    p = PurePosixPath(name)
    if (
        not p.parts
        or p.is_absolute()
        or p.as_posix() != name
        or ".." in p.parts
        or re.search(r'[\\:*?"<>|\x00-\x1f]', name)
        or any(s.rstrip(". ") != s for s in p.parts)
        or re.search(r"(^|/)(con|prn|aux|nul|com\d|lpt\d)([./]|$)", name, re.I)
    ):
        raise ValueError(f"Invalid path {name!r}")


def sums(files: dict[str, bytes]) -> bytes:
    return "".join(f"{digest(files[k])}  {k}\n" for k in sorted(files)).encode("utf-8")


def inventory(manifest: bytes) -> dict[str, str]:
    found = {}
    links = set()
    for line in manifest.decode("utf-8").splitlines():
        key, name = line.split("  ", 1)
        safe_name(name)
        if not re.fullmatch(r"[a-f0-9]{64}", key) or name.casefold() in links:
            raise ValueError(f"Invalid digest, repeated path or alias {name}")
        found[name] = key
        links.add(name.casefold())
    if not found:
        raise ValueError("Empty manifest")
    return found


def check_archive(archive: zipfile.ZipFile, prefix: str, manifest: str = SUMS) -> dict[str, str]:
    members = inventory(archive.read(prefix + manifest))
    if manifest in members or len(archive.infolist()) != len(members) + 1:
        raise ValueError("Wrong ZIP entry count")
    for item in archive.infolist():
        if stat.S_ISLNK(item.external_attr >> 16) or item.is_dir():
            raise ValueError(f"Linked or empty ZIP entry {item.filename}")
    if {prefix + k for k in members} | {prefix + manifest} != set(archive.namelist()):
        raise ValueError("Unexpected ZIP entries")
    for name, expected in members.items():
        with archive.open(prefix + name) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch {name}")
    return members


def sources() -> dict[str, bytes]:
    names = git("ls-files", "-z").strip("\0").split("\0")
    manifest = (ROOT / "MANIFEST.sha256").read_bytes()
    expected = inventory(manifest)
    if set(names) != set(expected) | {"MANIFEST.sha256"}:
        raise ValueError("Tracked sources and source manifest differ")
    files = {"source/MANIFEST.sha256": manifest}
    for name, checksum in expected.items():
        path = ROOT / name
        if (
            path.is_symlink()
            or not path.is_file()
            or path.suffix.lower()
            in {
                ".cas",
                ".dat",
                ".h5",
                ".exe",
                ".dll",
                ".lic",
                ".key",
                ".log",
                ".zip",
                ".bundle",
                ".xlsx",
                ".png",
                ".pyc",
                ".trn",
                ".jou",
                ".facproj",
                ".pem",
                ".env",
            }
        ):
            raise ValueError(f"Non-source file {name!r}")
        raw = path.read_bytes()
        if digest(raw) != checksum:
            raise ValueError(f"Changed source file {name}")
        files["source/" + name] = raw
    return files


def log_table(rows: str) -> tuple[bytes, int]:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["提交编号", "作者时间（含时区）", "提交说明"])
    count = 0
    for row in rows.splitlines():
        commit, when, message = row.split("\t", 2)
        if not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError("Missing source commit")
        if message.lstrip().startswith(("=", "+", "-", "@")):
            message = "'" + message
        writer.writerow([commit, when, message])
        count += 1
    return buffer.getvalue().encode("utf-8-sig"), count


def render_landing(head: str, commits: int, count: int, report: dict) -> bytes:
    page = (ROOT / "tools/handoff.html.in").read_text(encoding="utf-8")
    fields = {
        "VERSION": VERSION,
        "REV": head,
        "COMMITS": str(commits),
        "FILES": str(count),
        "PASSED": str(report["pytest"]["passed"]),
        "SKIPPED": str(report["pytest"]["skipped"]),
        "TASKS": str(report["parity"]["tasks"]),
        "ARTIFACTS": str(report["parity"]["files"]),
    }
    for key, value in fields.items():
        page = page.replace("@@" + key + "@@", html.escape(value))
    if "@@" in page:
        raise ValueError("Unexpanded handoff token")
    return page.encode("utf-8")


def verify(path: Path, *, sidecar: bool = True) -> dict:
    if sidecar and path.with_suffix(".zip.sha256").read_bytes() != f"{sha(path)}  {path.name}\n".encode():
        raise ValueError("External ZIP digest mismatch")
    with zipfile.ZipFile(path) as z:
        manifest = check_archive(z, PREFIX)

        def read(name: str) -> bytes:
            return z.read(PREFIX + name)

        src = inventory(read("source/MANIFEST.sha256"))
        actual = {
            n[7:]: h
            for n, h in manifest.items()
            if n.startswith("source/") and n != "source/MANIFEST.sha256"
        }
        if src != actual:
            raise ValueError("Source inventory mismatch")
        for direct, tracked in [
            ("使用说明.html", "WORKFLOW.html"),
            ("开发记录.md", "DEVELOPMENT.md"),
            ("Skill/build_skill.py", "tools/build_skill.py"),
        ]:
            if manifest[direct] != src[tracked]:
                raise ValueError(f"Document or installer and source differ: {direct}")
        report = json.loads(read("验证记录.json"))
        if report["version"] != VERSION or read("source/VERSION").decode().strip() != VERSION:
            raise ValueError("Version mismatch")
        for name in (f"Windows/{setup.KIT}", f"Windows/{setup.SETUP}", f"Git/{BUNDLE}", f"Skill/{SKILL}"):
            if manifest[name] != report["sha256"][name.split("/")[-1]]:
                raise ValueError(f"Artifact differs from the tested copy {name}")
        rows = list(csv.reader(io.StringIO(read("提交记录.csv").decode("utf-8-sig"))))
        if rows[-1][0] != report["source_commit"] or len(rows) - 1 != report["commits"]:
            raise ValueError("Commit metadata mismatch")
        if read("开发记录.html") != render_record(read("开发记录.md"), read("提交记录.csv"), report):
            raise ValueError("Development report and underlying records differ")
        if read("开始使用.html") != render_landing(
            report["source_commit"], len(rows) - 1, len(src) + 1, report
        ):
            raise ValueError("Handoff summary differs from source and validation")
        installer = read("Windows/" + setup.SETUP)
        kit_sha = manifest["Windows/" + setup.KIT]
        if not installer.startswith(b"MZ") or f"{VERSION}\n{kit_sha}\n".encode() not in installer:
            raise ValueError("Setup does not match the bundled Windows archive")
        with zipfile.ZipFile(io.BytesIO(read("Windows/" + setup.KIT))) as portable:
            inner = check_archive(portable, "FluentAutoCFD/")
            for name in [
                "使用说明.html",
                "Skill/build_skill.py",
                "Skill/" + SKILL,
                "Skill/" + SKILL + ".sha256",
            ]:
                if inner[name] != manifest[name]:
                    raise ValueError(f"Windows kit differs for {name}")
        with zipfile.ZipFile(io.BytesIO(read("Skill/" + SKILL))) as skill:
            check_archive(skill, "fluent-auto-cfd/", "MANIFEST.sha256")
        if read("Skill/" + SKILL + ".sha256") != f"{manifest['Skill/' + SKILL]}  {SKILL}\n".encode():
            raise ValueError("Incorrect Skill sidecar")
        return {
            "version": VERSION,
            "commit": report["source_commit"],
            "source_files": len(src) + 1,
            "members": len(manifest) + 1,
            "sha256": sha(path),
        }


def build(release: Path, validation: Path, out: Path) -> Path:
    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain"):
        raise ValueError(f"Start from a clean {BRANCH} checkout")
    head = git("rev-parse", "HEAD")
    if git("bundle", "list-heads", str((release / BUNDLE).resolve())) != f"{head} refs/heads/{BRANCH}":
        raise ValueError("Expected full branch bundle at the tested commit")
    report = json.loads(validation.read_bytes())
    if (
        report["source_commit"] != head
        or report["version"] != VERSION
        or report["pytest"]["failed"]
        or report["parity"]["failed"]
    ):
        raise ValueError("Release validation does not match this source")
    csv_log, commits = log_table(git("log", "--reverse", "--format=%H%x09%aI%x09%s"))
    if commits != report["commits"]:
        raise ValueError("Wrong commit count")
    files = sources()
    landing = render_landing(head, commits, len(files), report)
    files.update(
        {
            "开始使用.html": landing,
            "使用说明.html": files["source/WORKFLOW.html"],
            "开发记录.md": files["source/DEVELOPMENT.md"],
            "开发记录.html": render_record(files["source/DEVELOPMENT.md"], csv_log, report),
            "提交记录.csv": csv_log,
            "验证记录.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode()
            + b"\n",
            "Skill/build_skill.py": files["source/tools/build_skill.py"],
        }
    )
    for folder, filename in (
        ("Windows", setup.SETUP),
        ("Windows", setup.KIT),
        ("Skill", SKILL),
        ("Skill", SKILL + ".sha256"),
        ("Git", BUNDLE),
    ):
        origin = release / filename
        if not origin.is_file() or origin.is_symlink():
            raise ValueError(f"Expected regular local file {filename}")
        files[f"{folder}/{filename}"] = origin.read_bytes()
    files[SUMS] = sums(files)
    out.mkdir(exist_ok=True, parents=True)
    target = out / OUT
    side = target.with_suffix(".zip.sha256")
    for dest in (target, side):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=out, prefix=".delivery-") as tmp:
        stage = Path(tmp) / OUT
        stamp = stage.with_suffix(".zip.sha256")
        with zipfile.ZipFile(stage, "x") as archive:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(PREFIX + name)
                info.create_system = 0
                method = zipfile.ZIP_STORED if name.endswith((".bundle", ".zip")) else zipfile.ZIP_DEFLATED
                archive.writestr(info, data, compress_type=method)
        stamp.write_bytes(f"{sha(stage)}  {target.name}\n".encode())
        verify(stage)
        stage.rename(target)
        stamp.rename(side)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify), ensure_ascii=False))
    elif args.release_dir and args.validation and args.out_dir:
        print(build(args.release_dir, args.validation, args.out_dir))
    else:
        parser.error("Pass --verify ZIP or --release-dir DIR --validation REPORT --out-dir DIR")
