"""Build the standalone Case CLI on Windows x64 using a prepared, offline venv."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

if __package__:
    from . import build_skill
else:
    import build_skill

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "fluent-auto-cfd"
VERSION = (ROOT / "VERSION").read_text(encoding="ascii").strip()
NOTICES = [
    "numpy",
    "matplotlib",
    "pillow",
    "contourpy",
    "cycler",
    "fonttools",
    "kiwisolver",
    "pyparsing",
    "python-dateutil",
    "tzdata",
    "pydantic",
    "pydantic-core",
    "annotated-types",
    "typing-extensions",
    "typing-inspection",
    "psutil",
    "pyYAML",
    "h5py",
    "packaging",
    "setuptools",
    "pyinstaller",
]


def notices(folder: Path, inputs: str):
    licenses = folder / "licenses"
    licenses.mkdir()
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(ROOT / name, folder / f"{name}.txt")
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", licenses / "Python.txt")
    versions = [
        f"Fluent Auto CFD | Existing Case CLI {VERSION}",
        inputs,
        "See LICENSE.txt, NOTICE.txt and licenses for original terms and notices.",
        "Ansys Fluent is installed and licensed separately. No solver is included.",
        f"Python {platform.python_version()}",
    ]
    for name in NOTICES:
        dist = metadata.distribution(name)
        versions.append(f"{dist.name} {dist.version}")
        count = 0
        for entry in dist.files or []:
            if ".dist-info/" not in str(entry) or not (
                "/licenses/" in str(entry)
                or entry.name.lower().startswith(
                    ("license", "licence", "notice", "copying")
                )
            ):
                continue
            src = Path(dist.locate_file(entry))
            if src.is_file() and src.suffix not in (".py", ".pyc"):
                count += 1
                target = licenses / name
                target.mkdir(exist_ok=True)
                shutil.copyfile(src, target / f"{count:02d}-{src.name}")
        if not count:
            raise RuntimeError(f"Missing notice for {dist.name}")
    (folder / "THIRD-PARTY.txt").write_text(
        "\n".join(versions) + "\n", encoding="utf-8"
    )
    shutil.copyfile(ROOT / "CASE_PORTABLE.md", folder / "README.md")
    refs = folder / "fluent-auto-cfd" / "references"
    refs.mkdir(parents=True)
    for doc in (
        "existing-case.md",
        "existing-case-validation.md",
        "observations.md",
        "field-visualization.md",
        "batch.md",
        "analysis.md",
        "execution.md",
        "double-pipe.md",
    ):
        shutil.copyfile(APP / "references" / doc, refs / doc)


def build(out: Path):
    if (
        sys.platform != "win32"
        or sys.maxsize <= 2**32
        or platform.machine().lower() not in ("amd64", "x86_64")
    ):
        raise SystemExit("Build on x64 Windows with 64-bit CPython.")
    inputs = build_skill.scripts_identity(ROOT)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYINSTALLER_CONFIG_DIR=str(out / "config"),
        MPLCONFIGDIR=str(out / "matplotlib"),
        MPLBACKEND="Agg",
        PYTHONPATH="",
    )
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "PyInstaller",
        "--name",
        "AutoCFD",
        "--console",
        "--onedir",
        "--noupx",
        "--log-level",
        "WARN",
        "--specpath",
        str(out),
        "--workpath",
        str(out / "build"),
        "--distpath",
        str(out / "dist"),
        "--hidden-import",
        "matplotlib.backends.backend_agg",
        "--hidden-import",
        "matplotlib.backends.backend_svg",
        "--hidden-import",
        "matplotlib.backends.backend_pdf",
        "--add-data",
        str(APP / "scripts/fluent_cfd/casework/face_view.html") + os.pathsep + "fluent_cfd/casework",
        "--add-data",
        str(APP / "scripts/fluent_cfd/casework/section_view.html") + os.pathsep + "fluent_cfd/casework",
        "--add-data",
        str(APP / "scripts/fluent_cfd/casework/table_view.html") + os.pathsep + "fluent_cfd/casework",
    ]
    for mod in (
        "PySide6",
        "PyQt6",
        "PyQt5",
        "tkinter",
        "pyvista",
        "vtk",
        "scipy",
        "openpyxl",
        "pytest",
    ):
        cmd.extend(("--exclude-module", mod))
    cmd.append(str(APP / "scripts" / "auto_cfd_case.py"))
    subprocess.run(cmd, cwd=out, env=env, check=True)
    folder = out / "dist" / "AutoCFD"
    exe = folder / "AutoCFD.exe"
    result = subprocess.check_output(
        [str(exe), "--version"], cwd=out, text=True, env=env
    )
    if result.strip() != "AutoCFD " + VERSION:
        raise RuntimeError("Case CLI does not match VERSION")
    subprocess.run([str(exe), "case", "--help"], check=True, cwd=out, env=env)
    if inputs != build_skill.scripts_identity(ROOT):
        raise RuntimeError("Workflow inputs changed during portable build")
    notices(folder, inputs)
    archive = out / f"FluentAutoCFD-Workflow-{VERSION}-portable-x64.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for src in sorted(folder.rglob("*")):
            if src.is_file():
                bundle.write(src, src.relative_to(folder.parent))
    with zipfile.ZipFile(archive) as bundle:
        if bad := bundle.testzip():
            raise RuntimeError(f"Archive verification failed at {bad}")
    print(archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "out", type=Path, help="fresh output folder, must not already exist"
    )
    build(cli.parse_args().out)
