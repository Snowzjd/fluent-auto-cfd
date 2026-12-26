"""The portable executable shares the exact Case interface with the full workflow."""

import json
import os
from pathlib import Path

import auto_cfd
import auto_cfd_case as portable
import pytest


def test_version_matches_release(capsys):
    version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    with pytest.raises(SystemExit) as exit_info:
        portable.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == "AutoCFD " + version


@pytest.mark.parametrize(
    "args",
    [
        ["discover"],
        [
            "case",
            "inspect",
            "--case",
            "中文 路径/a.cas.h5",
            "--fields",
            "--data",
            "a.dat.h5",
        ],
        ["case", "preflight", "--case", "a.cas", "--cores", "auto", "--auto-time"],
        ["case", "plan", "--case", "a.cas", "--iterations", "70", "--output", "plan"],
        [
            "case",
            "solve",
            "--case",
            "a.cas.h5",
            "--auto-time",
            "--boiling",
            "--output",
            "run",
        ],
        ["case", "status", "run"],
        ["case", "pause", "run"],
        ["case", "resume", "run", "--output", "next"],
        ["case", "stop", "run"],
        ["case", "verify", "run"],
        ["case", "diagnose", "run"],
        ["case", "report", "run", "--output", "doc", "--plots", "--cell-csv"],
        ["case", "verify-report", "doc", "--archive", "run"],
    ],
)
def test_identical_arguments(args):
    assert vars(portable.parser().parse_args(args)) == vars(
        auto_cfd.parser().parse_args(args)
    )


def test_source_only_command_rejected():
    with pytest.raises(SystemExit) as exit_info:
        portable.main(["study"])
    assert exit_info.value.code == 2


def test_json_error_for_missing_input(tmp_path, capsys):
    assert portable.main(["case", "inspect", "--case", str(tmp_path / "none.cas")]) == 1
    out = capsys.readouterr()
    assert not out.out
    assert json.loads(out.err)["status"] == "failed"


@pytest.mark.parametrize("configured", [False, True])
def test_plot_config_is_temporary(monkeypatch, configured):
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    if configured:
        monkeypatch.setenv("MPLCONFIGDIR", "original")
    found = []

    def capture(args):
        assert args.plots
        cache = Path(os.environ["MPLCONFIGDIR"])
        assert cache.is_dir()
        found.append(cache)
        return 12

    monkeypatch.setattr(portable, "dispatch", capture)
    assert (
        portable.main(["case", "report", "run", "--output", "report", "--plots"]) == 12
    )
    assert not found[0].exists()
    assert os.environ.get("MPLCONFIGDIR") == ("original" if configured else None)
