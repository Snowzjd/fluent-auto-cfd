"""User-facing installation, fresh Python checks and offline diagnostic behavior."""

from __future__ import annotations

import builtins
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import check_env
import pytest

from tools import build_skill

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    destination = tmp_path_factory.mktemp("离线 交付")
    archive = build_skill.build(destination)
    details = build_skill.install(archive, destination / "技能 路径")
    assert details["dependencies_installed"] is False
    installed = Path(details["installed"])
    count = sum(item.is_file() for item in installed.rglob("*"))
    manifest = (installed / build_skill.MANIFEST).read_text(encoding="utf8")
    assert count == len(manifest.splitlines()) + 1
    assert details["files"] == build_skill.verify(archive)["files"] == count
    return archive, installed


def _isolated(cwd, script, *args):
    return subprocess.run(
        [sys.executable, "-I", "-B", "-S", str(script), *map(str, args)],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": "", "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf-8",
        timeout=20,
        check=False,
    )


def test_install_checks_payload_and_never_overwrites_existing_skill(release, tmp_path):
    archive, root = release
    assert build_skill.collect(BASE) == build_skill.collect(root)
    with pytest.raises(FileExistsError):
        build_skill.install(archive, root.parent)
    target = tmp_path / "用户 项目" / ".agents" / "skills"
    run = _isolated(
        tmp_path, build_skill.__file__, "--install", archive, "--skills-dir", target
    )
    assert run.returncode == 0, run.stderr
    assert Path(json.loads(run.stdout)["installed"]) == target / build_skill.NAME
    assert [d.name for d in target.iterdir()] == [build_skill.NAME]
    sentinel = target / build_skill.NAME / "SKILL.md"
    sentinel.write_text("keep", encoding="utf8")
    with pytest.raises(FileExistsError):
        build_skill.install(archive, target)
    assert sentinel.read_text(encoding="utf8") == "keep"


def test_install_does_not_create_directories_on_a_stale_checksum(release, tmp_path):
    archive, _ = release
    bad = tmp_path / archive.name
    bad.write_bytes(archive.read_bytes()[:-1])
    build_skill.sidecar(bad).write_bytes(build_skill.sidecar(archive).read_bytes())
    with pytest.raises(ValueError, match="mismatch"):
        build_skill.install(bad, tmp_path / "target")
    assert not (tmp_path / "target").exists()


def test_failed_install_leaves_no_partial_target(release, tmp_path, monkeypatch):
    archive, _ = release

    def reject(*args):
        raise OSError("temporary write problem")

    monkeypatch.setattr(build_skill, "collect", reject)
    with pytest.raises(OSError, match="temporary write problem"):
        build_skill.install(archive, tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "args",
    [
        ("--install", "x"),
        ("--verify", "x", "--skills-dir", "dir"),
        ("--install", "x", "--skills-dir", "dir", "--source", "y"),
    ],
)
def test_no_ambiguous_install_options(args):
    with pytest.raises(SystemExit) as result:
        build_skill.main(args)
    assert result.value.code == 2


@pytest.mark.parametrize(
    "profile,wanted",
    [
        ("log", set()),
        ("probe", {"numpy", "h5py"}),
        ("case", {"psutil", "pydantic", "pyyaml", "numpy", "h5py", "matplotlib"}),
        ("mesh", {"psutil", "pydantic", "pyyaml"}),
        (
            "post",
            {
                "psutil",
                "pydantic",
                "pyyaml",
                "numpy",
                "scipy",
                "matplotlib",
                "pyvista",
                "vtk",
            },
        ),
    ],
)
def test_checks_are_read_only_profile_specific_and_work_without_pip(
    release, tmp_path, profile, wanted
):
    _, root = release
    run = _isolated(tmp_path, root / "scripts/check_env.py", profile)
    assert run.returncode == int(bool(wanted)), run.stderr
    data = json.loads(run.stdout)
    assert set(data["packages"]) == wanted
    assert all(info["status"] == "missing" for info in data["packages"].values())
    assert data["declared_packages_available"] is (not wanted)
    assert data["skill_version"] == (BASE / "VERSION").read_text().strip()
    assert not data["solver_started"] and not data["license_checked"]
    assert list(tmp_path.iterdir()) == []


def test_no_distribution_import_for_presence_check(monkeypatch):
    def forbid(*args):
        pytest.fail("No user package should be loaded by the presence check")

    original = builtins.__import__

    def guard(name, *args, **kw):
        if name in {
            "matplotlib",
            "numpy",
            "h5py",
            "psutil",
            "pydantic",
            "yaml",
            "vtkmodules",
        }:
            forbid(name)
        return original(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", guard)
    for profile in check_env.PROFILES:
        assert check_env.check(profile)["profile"] == profile


def test_numeric_version_fallback_and_includes(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "packaging.specifiers", None)
    assert check_env._status("3.9", ">=3.9,<4") == "present"
    assert check_env._status("4.0.0", ">=3.9,<4") == "version_mismatch"
    assert check_env._status("9.7.2", "==9.7.2") == "present"
    assert check_env._status("9.7.2rc1", "==9.7.2") == "check_version"
    assert check_env._status("2", "!=1") == "check_version"
    monkeypatch.setattr(check_env, "ROOT", tmp_path)
    (tmp_path / "requirements.txt").write_text("-r requirements.txt\n", encoding="utf8")
    with pytest.raises(ValueError, match="include"):
        list(check_env._constraints("requirements.txt"))
    with pytest.raises(ValueError, match="include"):
        list(check_env._constraints("../requirements.txt"))


def test_log_and_csv_use_only_stdlib_after_install(release, tmp_path):
    _, root = release
    source = tmp_path / "记录.trn"
    source.write_bytes(
        b"> /solve/monitors/residual/check-convergence? no no\n"
        b"iter continuity energy time/iter\n 1 1.2e-6 2.2e-7 0:00:39 2\n"
        b"Flow time = 0.0002s, time step = 5\n"
        b"Flow time = 0.0003s, time step = 6\n"
    )
    # -S removes site packages but keeps the shipped Python script directory importable.
    target = tmp_path / "解析输出"
    run = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            str(root / "scripts/auto_cfd.py"),
            "case",
            "log",
            str(source),
            "--output",
            str(target),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "", "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf8",
        check=False,
        timeout=15,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["latest_clock"]["observed_dt_s"] == pytest.approx(1e-4)
    assert report["convergence"]["last_residual_check_echo"]["all_no"] is True
    with (target / "residuals.csv").open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2
    assert build_skill.collect(root) == build_skill.collect(BASE)


@pytest.mark.parametrize(
    "entry,banner",
    [("auto_cfd.py", "fluent-auto-cfd"), ("auto_cfd_case.py", "AutoCFD")],
)
def test_isolated_cli_loads_only_installed_siblings(release, tmp_path, entry, banner):
    _, root = release
    version = (root / "VERSION").read_text("ascii").strip()
    cmd = root / "scripts" / entry
    (tmp_path / "auto_cfd.py").write_text("raise AssertionError('wrong directory')")
    (tmp_path / "fluent_cfd.py").write_text("raise AssertionError('wrong module')")
    result = _isolated(tmp_path, cmd, "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{banner} {version}"
    data = tmp_path / "日志 记录.trn"
    data.write_text(
        "Flow time = 0.1s, time step = 1\nFlow time = 0.2s, time step = 2\n",
        encoding="ascii",
    )
    reading = _isolated(tmp_path, cmd, "case", "log", data)
    assert reading.returncode == 0, reading.stderr
    assert json.loads(reading.stdout)["latest_clock"]["step"] == 2


def test_same_version_inputs_match_only_for_same_workflow_code(release):
    _, root = release
    assert build_skill.scripts_identity(BASE) == build_skill.scripts_identity(root)
    data = build_skill.collect(root)
    data["scripts/fluent_cfd/__init__.py"] = b'__version__ = "0.0.0"\n'
    with pytest.raises(ValueError, match="script version"):
        build_skill._validate(data)
