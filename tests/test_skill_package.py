"""Offline release checks. Neither a solver nor a REFPROP installation is needed."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from tools import build_skill as package


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = tmp_path_factory.mktemp("中文 空格")
    archive = package.build(root / "独立 打包")
    package.verify(archive)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(root / "另一 目录")
    return archive, root / "另一 目录" / package.NAME


def _cli(cwd, script, *args):
    env = dict(
        os.environ,
        HOME=str(cwd / "home"),
        USERPROFILE=str(cwd / "home"),
        PYTHONPATH="",
        PYTHONUTF8="1",
        MPLCONFIGDIR=str(cwd / "plot-cache"),
        MPLBACKEND="Agg",
    )
    return subprocess.run(
        [sys.executable, "-s", "-B", str(script), *map(str, args)],
        check=False,
        cwd=cwd,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=45,
    )


def test_single_installable_root_and_all_payload_digests(installed):
    archive, skill = installed
    version = (skill / "VERSION").read_text().strip()
    assert archive.name == f"fluent-auto-cfd-{version}.zip"
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (
        package.sidecar(archive).read_bytes()
        == f"{checksum}  {archive.name}\n".encode()
    )
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert bundle.namelist() == sorted(bundle.namelist())
        assert all(name.startswith("fluent-auto-cfd/") for name in bundle.namelist())
        assert all(
            entry.date_time == (1980, 1, 1, 0, 0, 0) for entry in bundle.infolist()
        )
        assert all(
            stat.S_ISREG(entry.external_attr >> 16) for entry in bundle.infolist()
        )
    start, yaml_text, _ = (
        (skill / "SKILL.md").read_text(encoding="utf-8").split("---", 2)
    )
    header = yaml.safe_load(yaml_text)
    assert not start and header["name"] == skill.name and header["description"]
    ui = yaml.safe_load((skill / "agents/openai.yaml").read_text(encoding="utf-8"))
    assert ui["interface"]["display_name"]
    listed = (skill / package.MANIFEST).read_text(encoding="utf-8").splitlines()
    files = {
        p.relative_to(skill).as_posix(): p for p in skill.rglob("*") if p.is_file()
    }
    files.pop(package.MANIFEST)
    assert listed == [
        f"{hashlib.sha256(files[key].read_bytes()).hexdigest()}  {key}"
        for key in sorted(files)
    ]
    assert set(files) >= {
        "scripts/auto_cfd.py",
        "scripts/fluent_cfd/casework/journal.py",
        "scripts/fluent_cfd/post/cell_map.html",
        "scripts/fluent_cfd/post/_hdf_worker.py",
        "templates/base.yaml",
        "templates/water-aluminum.yaml",
        "references/existing-case-validation.md",
        "examples/mc_cht.yaml",
        "examples/pche_n2_medium.yaml",
        "tools/refprop_nitrogen.py",
        "NOTICE",
        "LICENSE",
    }
    assert {k for k in files if k.startswith("requirements")} == {
        "requirements.txt",
        "requirements-case.txt",
        "requirements-post.txt",
    }
    assert not any(key.startswith(("tests/", ".git/", "tools/build_")) for key in files)
    for key in ("requirements-case.txt", "requirements-post.txt"):
        for line in files[key].read_text(encoding="utf-8").splitlines():
            if line.startswith("-r "):
                assert line[3:].strip() in files


def test_all_skill_module_imports_resolve_in_the_zip(installed):
    """Include rarely-used batch, diagnostic and post-processing imports too."""
    _, skill = installed
    root = skill / "scripts"
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*.py")}

    def check(source, parts):
        module = "/".join(parts)
        assert module + ".py" in files or module + "/__init__.py" in files, (
            f"{source} requires missing packaged module {module}"
        )

    for key, file in files.items():
        for node in ast.walk(ast.parse(file.read_bytes(), filename=key)):
            if isinstance(node, ast.ImportFrom):
                parent = key.split("/")[: -node.level] if node.level else []
                if node.module is None:
                    for alias in node.names:
                        check(key, [*parent, alias.name])
                elif node.level or node.module.split(".")[0] == "fluent_cfd":
                    check(key, [*parent, *node.module.split(".")])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "fluent_cfd":
                        check(key, alias.name.split("."))


def _source_copy(skill, source):
    """Copy the published text files only, never unrelated files from a checkout."""
    for path in skill.rglob("*"):
        if path.is_file() and path.name != package.MANIFEST:
            key = path.relative_to(skill).as_posix()
            output = (
                source / key if key in package.COMMON else source / package.NAME / key
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(path.read_bytes())
            os.utime(output, (946684800, 946684800))


def test_cli_rebuild_without_git_ignores_local_data(installed, tmp_path):
    archive, skill = installed
    source = tmp_path / "无 Git"
    _source_copy(skill, source)
    private = [
        "fluent-auto-cfd/templates/scn2-ss316.json",
        "docs/pche/properties.json",
        "fluent-auto-cfd/references/private-notes.md",
        "fluent-auto-cfd/scripts/fluent_cfd/post/private.py",
        "fluent-auto-cfd/scripts/fluent_cfd/post/__pycache__/cache.pyc",
        "fluent-auto-cfd/scripts/fluent_cfd/post/case.cas.h5",
        "fluent-auto-cfd/scripts/fluent_cfd/post/other.html",
        "fluent-auto-cfd/scripts/fluent_cfd/casework/input.dat.h5",
        "fluent-auto-cfd/scripts/experiments/study.py",
        "fluent-auto-cfd/agents/other.yaml",
        "examples/custom-case.yaml",
        "examples/private.json",
        "tools/extra.py",
        "tools/build_case_portable.py",
        "requirements-dev.txt",
        "fluent-auto-cfd/templates/other.yaml",
        "fluent-auto-cfd/scripts/private.key",
    ]
    for key in private:
        file = source / key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"Excluded synthetic input\x00")
    script = Path(package.__file__)
    assert not (source / ".git").exists()
    run = _cli(tmp_path, script, "--source", source, "--out-dir", tmp_path / "新 打包")
    assert run.returncode == 0, run.stderr
    artifact = Path(json.loads(run.stdout)["archive"])
    assert archive.read_bytes() == artifact.read_bytes()
    assert (
        package.sidecar(archive).read_bytes() == package.sidecar(artifact).read_bytes()
    )
    checked = _cli(tmp_path, script, "--verify", artifact)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout) == json.loads(run.stdout)
    assert not (tmp_path / "home").exists()
    assert not (source / ".git").exists()


def test_repack_extracted_skill_and_accept_new_modules(installed, tmp_path):
    archive, skill = installed
    copy = package.build(tmp_path / "复制", source=skill)
    assert copy.read_bytes() == archive.read_bytes()
    source = tmp_path / "源码"
    _source_copy(skill, source)
    added = {
        "scripts/fluent_cfd/casework/new_metric.py": "VALUE = 1\n",
        "scripts/offline_check.py": "print('offline')\n",
        "references/new-metric.md": "[Guide](../SKILL.md)\n",
    }
    for name, content in added.items():
        (source / package.NAME / name).write_text(content, encoding="utf-8")
    selected = package.collect(source)
    assert set(added) <= selected.keys()


@pytest.mark.parametrize(
    "name, contents",
    [
        ("VERSION", "../../unsafe"),
        ("fluent-auto-cfd/SKILL.md", "---\nname: wrong\ndescription: wrong\n---\n"),
        ("fluent-auto-cfd/references/analysis.md", "[Missing](missing-file.md)\n"),
    ],
)
def test_invalid_release_fails_before_writing(installed, tmp_path, name, contents):
    _, skill = installed
    source = tmp_path / "src"
    _source_copy(skill, source)
    (source / name).write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        package.build(tmp_path / "out", source=source)
    assert not (tmp_path / "out").exists()


def test_builder_requires_explicit_action_and_no_home_writes(tmp_path):
    run = _cli(tmp_path, Path(package.__file__))
    assert run.returncode == 2
    assert not list(tmp_path.iterdir())


def test_stale_outer_checksum_is_rejected(installed, tmp_path):
    archive, _ = installed
    copy = tmp_path / archive.name
    copy.write_bytes(archive.read_bytes() + b"modified")
    package.sidecar(copy).write_bytes(package.sidecar(archive).read_bytes())
    result = _cli(tmp_path, Path(package.__file__), "--verify", copy)
    assert result.returncode == 1 and "ZIP SHA-256 mismatch" in result.stderr


@pytest.mark.parametrize("change", ["payload", "link", "outside", "unlisted"])
def test_recomputed_zip_checksum_does_not_bypass_inventory(installed, tmp_path, change):
    archive, _ = installed
    copy = tmp_path / archive.name
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(copy, "w") as dest:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == "fluent-auto-cfd/scripts/auto_cfd.py":
                if change == "payload":
                    data += b"\n# altered"
                elif change == "link":
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                elif change == "outside":
                    info.filename = "fluent-auto-cfd/../other.py"
                else:
                    info.filename = "fluent-auto-cfd/templates/scn2-ss316.json"
            dest.writestr(info, data)
    checksum = hashlib.sha256(copy.read_bytes()).hexdigest()
    package.sidecar(copy).write_bytes(f"{checksum}  {copy.name}\n".encode())
    with pytest.raises(ValueError, match="manifest mismatch|Invalid ZIP entry"):
        package.verify(copy)


@pytest.mark.parametrize(
    "example, mode",
    [
        ("double_pipe_cht.yaml", "steady"),
        ("double_pipe_transient.yaml", "transient"),
        ("mc_cht.yaml", "steady"),
    ],
)
def test_unpacked_mesh_workflow_resolves_own_templates(
    installed, tmp_path, example, mode
):
    _, skill = installed
    case = skill / "examples" / example
    completed = _cli(
        tmp_path,
        skill / "scripts/auto_cfd.py",
        "config",
        "validate",
        case,
        "--require-v221",
    )
    assert completed.returncode == 0, completed.stderr
    data = json.loads(completed.stdout)
    assert data["status"] == "valid" and data["mode"] == mode
    assert data["license"] == "not_checked_offline"
    assert data["source_sha256"] == hashlib.sha256(case.read_bytes()).hexdigest()


def test_unpacked_existing_case_workflow_and_version(installed, tmp_path):
    _, skill = installed
    version = _cli(tmp_path, skill / "scripts/auto_cfd_case.py", "--version")
    assert version.returncode == 0, version.stderr
    assert (
        version.stdout.strip() == "AutoCFD " + (skill / "VERSION").read_text().strip()
    )
    run = _cli(tmp_path, skill / "scripts/auto_cfd.py", "case", "--help")
    assert run.returncode == 0, run.stderr
    for entry in ("inspect", "preflight", "plan", "solve", "resume", "verify-report", "history", "workbook"):
        assert entry in run.stdout


@pytest.mark.parametrize(
    "name",
    [
        "pche_gci.py",
        "pche_refinement.py",
        "pche_trajectory_validation.py",
        "pche_linear_audit.py",
        "prepare_nitrogen.py",
    ],
)
def test_pche_scripts_can_resolve_unpacked_modules_from_external_cwd(
    installed, tmp_path, name
):
    _, skill = installed
    help_result = _cli(tmp_path, skill / "tools" / name, "--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "--help" in help_result.stdout


def test_no_property_substitution_for_unlicensed_nitrogen_data(installed, tmp_path):
    _, skill = installed
    assert not (skill / "templates/scn2-ss316.json").exists()
    run = _cli(
        tmp_path,
        skill / "scripts/auto_cfd.py",
        "config",
        "validate",
        skill / "examples/pche_n2_medium.yaml",
    )
    assert run.returncode == 1
    error = json.loads(run.stderr)
    assert error["status"] == "failed" and "prepare_nitrogen.py" in error["error"]
