"""Test both Windows installer layouts with a small archive, without a GUI or solver."""

import hashlib
import os
import subprocess
import zipfile

import pytest

from tools import build_workflow_setup as setup

pytestmark = pytest.mark.skipif(
    os.name != "nt" or not setup.compiler().is_file(), reason="Windows .NET Framework compiler required"
)


def _archive(directory, extra=None):
    files = {
        "AutoCFD/AutoCFD.exe": b"not executable",
        "AutoCFD/_internal/alpha.txt": b"test",
        "使用说明.html": "离线".encode(),
        f"Skill/fluent-auto-cfd-{setup.VERSION}.zip": b"fixture",
    }
    files.update(extra or {})
    hashes = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items())
    files["SHA256SUMS.txt"] = hashes.encode()
    path = directory / setup.KIT
    with zipfile.ZipFile(path, "x") as archive:
        for key, value in files.items():
            archive.writestr("FluentAutoCFD/" + key, value)
    return path, files


def _run(program, *args, expected=0):
    result = subprocess.run([program, *args], timeout=30, capture_output=True)
    assert result.returncode == expected, result.stderr


@pytest.mark.parametrize("embed", [True, False])
def test_verified_per_user_setup_never_overwrites(tmp_path, embed):
    package, files = _archive(tmp_path)
    installer = setup.build(package, embed=embed)
    with pytest.raises(FileExistsError):
        setup.build(package, embed=embed)
    if embed:
        package.rename(tmp_path / "not-used.zip")
    dest = tmp_path / "中文 工作流"
    _run(installer, "--verify", dest, expected=1)
    _run(installer, "--install", "relative", expected=1)
    _run(installer, "--unknown", expected=2)
    assert not dest.exists()
    _run(installer, "--install", dest)
    _run(installer, "--verify", dest)
    _run(installer, "--install", dest)
    for path, data in files.items():
        assert (dest / path).read_bytes() == data
    (dest / "用户文件").write_text("keep", encoding="utf-8")
    _run(installer, "--install", dest, expected=1)
    assert (dest / "用户文件").read_bytes() == b"keep"
    (dest / "用户文件").rename(tmp_path / "saved")
    (dest / "使用说明.html").write_bytes(b"other")
    _run(installer, "--verify", dest, expected=1)
    _run(installer, "--install", dest, expected=1)
    assert (dest / "使用说明.html").read_bytes() == b"other"
    if not embed:
        package.write_bytes(b"truncated")
        _run(installer, "--check-kit", expected=1)
        _run(installer, "--install", tmp_path / "no-copy", expected=1)
        assert not (tmp_path / "no-copy").exists()


@pytest.mark.parametrize("name", ["../outside", "AutoCFD/../bad", "AutoCFD/aux.ini", "AutoCFD/AutoCFD.EXE"])
def test_setup_rejects_invalid_archive_names(tmp_path, name):
    package, _ = _archive(tmp_path, {name: b"bad"})
    with pytest.raises(subprocess.CalledProcessError):
        setup.build(package)
    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / setup.SETUP).exists()
