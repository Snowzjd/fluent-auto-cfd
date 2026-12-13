"""Regression checks for local reconstruction of the pinned nitrogen profile."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools import prepare_nitrogen
from tools import refprop_nitrogen


def test_fresh_destination_and_check_are_byte_exact(tmp_path):
    target = tmp_path / "docs" / "pche" / "property-audit.json"
    prepare_nitrogen._save(target, {"passed": True}, False)
    assert target.read_bytes() == b'{\n  "passed": true\n}\n'
    prepare_nitrogen._save(target, {"passed": True}, True)
    with pytest.raises(FileExistsError):
        prepare_nitrogen._save(target, {"passed": False}, False)
    target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="Reference differs"):
        prepare_nitrogen._save(target, {"passed": True}, True)


@pytest.mark.parametrize("conflict", ["exists", "same", "nested"])
def test_cli_refuses_conflicting_output_before_opening_refprop(tmp_path, monkeypatch, capsys, conflict):
    template, audit = tmp_path / "template.json", tmp_path / "audit.json"
    if conflict == "exists":
        audit.write_text("preserve", encoding="utf-8")
    elif conflict == "same":
        audit = template
    else:
        audit = template / "audit.json"

    def must_not_load(*_args):
        pytest.fail("The CLI opened REFPROP with invalid output paths")

    monkeypatch.setattr(prepare_nitrogen, "_load_engine", must_not_load)
    with pytest.raises(SystemExit) as failure:
        prepare_nitrogen.main(["--refprop-root", str(tmp_path), "--template", str(template), "--audit", str(audit)])
    assert failure.value.code == 2
    assert ("Refusing to overwrite" if conflict == "exists" else "separate file paths") in capsys.readouterr().err
    assert not template.exists()
    if conflict == "exists":
        assert audit.read_text(encoding="utf-8") == "preserve"


def test_api_script_override_remains_compatible(tmp_path):
    module = tmp_path / "custom.py"
    module.write_text("def LegacyRefprop(root, fluids, composition): return root, fluids, composition\n", encoding="utf-8")
    assert prepare_nitrogen._load_engine(tmp_path, module) == (tmp_path, ["NITROGEN.FLD"], None)


@pytest.mark.skipif(os.name != "nt", reason="Windows installation layout")
def test_wrong_refprop_release_fails_before_loading_dll(tmp_path, monkeypatch):
    (tmp_path / "FLUIDS").mkdir()
    for name in ("REFPROP.EXE", "REFPRP64.DLL", "FLUIDS/NITROGEN.FLD", "FLUIDS/HMX.BNC"):
        (tmp_path / name).touch()
    monkeypatch.setattr(refprop_nitrogen, "_file_version", lambda _path: "10.0.0.0")
    with pytest.raises(ValueError, match=r"9\.1\.0\.0 is required.*10\.0\.0\.0"):
        refprop_nitrogen.RefpropNitrogen(tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows REFPROP 9.1 ABI")
def test_rebuild_in_installed_skill_layout(tmp_path):
    refprop_root = os.environ.get("FLUENT_CFD_TEST_REFPROP_ROOT")
    if not refprop_root:
        pytest.skip("Specify the directory of a local REFPROP 9.1 installation")
    installed = tmp_path / "fluent-auto-cfd"
    installed.mkdir()
    (installed / "tools").mkdir()
    shutil.copytree(prepare_nitrogen.SKILL_ROOT / "scripts", installed / "scripts",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for file in ("prepare_nitrogen.py", "refprop_nitrogen.py"):
        shutil.copyfile(Path(prepare_nitrogen.__file__).with_name(file), installed / "tools" / file)
    command = [sys.executable, "-B", str(installed / "tools" / "prepare_nitrogen.py"),
               "--refprop-root", str(Path(refprop_root).resolve())]
    env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, env=env, timeout=25)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["material_sha256"] == prepare_nitrogen.MATERIAL_SHA256
    template = installed / "templates/scn2-ss316.json"
    audit = installed / "docs/pche/properties.json"
    for generated, recorded in ((template, prepare_nitrogen.SKILL_ROOT / "templates/scn2-ss316.json"),
                                (audit, prepare_nitrogen.ROOT / "docs/pche/properties.json")):
        assert generated.is_file()
        if recorded.is_file():
            assert sha256(generated.read_bytes()).digest() == sha256(recorded.read_bytes()).digest()
    checked = subprocess.run([*command, "--check"], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=25)
    assert checked.returncode == 0, checked.stderr

