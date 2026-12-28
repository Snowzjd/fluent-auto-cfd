"""Compile the Windows x64 per-user installer. By default keep its verified ZIP adjacent.

Run on Windows using the system .NET Framework compiler, after building the matching kit.
Use --embed to make a separate one-file download. No signing or network access is used.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text(encoding="ascii").strip()
KIT = f"FluentAutoCFD-Workflow-{VERSION}-Windows-x64.zip"
SETUP = "WorkflowSetup.exe"
OFFLINE = f"FluentAutoCFD-Workflow-{VERSION}-Setup-x64.exe"


def compiler() -> Path:
    return Path(os.environ.get("SYSTEMROOT", "C:/Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"


def build(kit: Path, *, embed: bool = False) -> Path:
    if not compiler().is_file() or os.name != "nt":
        raise OSError("Build on Windows x64 with the .NET Framework 4.x compiler.")
    if kit.name != KIT or not kit.is_file() or kit.is_symlink():
        raise ValueError(f"Expected trusted local {KIT}")
    kit = kit.resolve()
    target = kit.with_name(OFFLINE if embed else SETUP)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with kit.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with tempfile.TemporaryDirectory(dir=kit.parent, prefix=".wf-setup-") as folder:
        stage = Path(folder)
        info = stage / "workflow.info"
        info.write_text(f"{VERSION}\n{digest}\n", encoding="ascii", newline="\n")
        exe = stage / target.name
        shutil.copyfile(kit, stage / KIT)
        subprocess.run(
            [
                str(compiler()),
                "/nologo",
                "/warnaserror+",
                "/target:winexe",
                "/platform:x64",
                "/optimize+",
                "/utf8output",
                "/codepage:65001",
                "/r:System.Windows.Forms.dll",
                "/r:System.Drawing.dll",
                "/r:System.IO.Compression.dll",
                "/win32manifest:" + str(ROOT / "tools/WorkflowSetup.manifest"),
                "/resource:" + info.name + ",Workflow.info",
                *(["/resource:" + KIT + ",Workflow.zip"] if embed else []),
                "/out:" + str(exe),
                str(ROOT / "tools/WorkflowSetup.cs"),
            ],
            cwd=stage,
            check=True,
        )
        subprocess.run([str(exe), "--check-kit"], check=True, timeout=180)
        exe.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument(
        "--embed", action="store_true", help="include the entire archive in a single setup file"
    )
    args = parser.parse_args()
    print(build(args.kit, embed=args.embed))
