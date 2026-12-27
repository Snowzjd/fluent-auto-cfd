"""Only log observations, no solver and no assumption of a fixed equation inventory."""

import codecs
import csv
import json

import pytest
from auto_cfd import main
from fluent_cfd.casework import logscan
from fluent_cfd.casework.storage import signature


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "utf-16"])
def test_transient_repeated_header_reprint_and_unrelated_messages(tmp_path, codec):
    src = tmp_path / "运行记录 1.trn"
    src.write_text(
        "  iter continuity u-phase-1 energy-p2 time/iter\n"
        "  20 2D-3 1e-3 0 0:00:01 5\n"
        " ! 20 solution is converged\n"
        "Flow time = 0.120s, time step = 40\n"
        "Flow time = 0.120s, time step = 40\n"
        "  iter continuity u-phase-1 energy-p2 time/iter\n"
        "  20 2D-3 1e-3 0 0:00:02 20\n"
        " Reversed flow on 14 faces of pressure-outlet 300.\n"
        " Warning: Reversed flow on 3 faces of pressure-outlet 300.\n"
        "  21 1e-4 5.6E-8 1e-13 0:00:05 2\n"
        "Flow time = 1.25e-1 s, time step = 41\n"
        "copyright 或其他信息\n"
        "  22 1e-4 1e-8 4e-14 0:00:00",
        encoding=codec,
    )
    old = signature(src)
    out = tmp_path / "report"
    result = logscan.scan(src, full=True, output=out)
    assert signature(src) == old
    assert result["status"] == "scanned" and not result["verified"] and not result["launched"]
    assert result["printed_rows"] == 2 and result["observed_clocks"] == 2
    assert result["latest_clock"]["observed_dt_s"] == pytest.approx(0.005)
    assert result["latest_clock"]["new_printed_rows"] == 1
    assert result["last_window"]["latest"]["u-phase-1"] == 5.6e-8
    assert result["reverse_flow_messages"]["pressure-outlet 300"] == {
        "messages": 2,
        "max_faces": 14,
        "last_reported_faces": 3,
    }
    assert result["counts"]["native_convergence_messages"] == 1
    assert result["scope"]["unfinished_tail"] and result["counts"]["duplicate_clocks"] == 1
    with (out / "residuals.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and float(rows[0]["residual"]) == 0.002
    assert result["exports"]["steps.csv"] == signature(out / "steps.csv")
    assert result["saved"]["sha256"] == signature(out / "log.json")
    with pytest.raises(ValueError, match="new output"):
        logscan.scan(src, output=out)


def test_no_time_is_inferred_when_step_clocks_jump_or_iteration_counter_resets(tmp_path):
    src = tmp_path / "raw.log"
    src.write_text(
        "  iter continuity omega time/iter\n"
        "  94 8e-5 3e-3 0:01:00 60\n"
        "  95 8e-5 3e-3 0:01:00 60\n"
        "Flow time = 0.021s, time step = 2\n"
        "  97 2e-6 1e-6 0:00:57 58\n"
        "Flow time = 0.042s, time step = 4\n"
        "  1 5e-4 8.1e-7 0:00:57 58\n",
        encoding="ascii",
    )
    r = logscan.scan(src)
    assert r["latest_clock"]["observed_dt_s"] is None
    assert r["counts"]["discontinuous_clocks"] == 1 and r["counts"]["iteration_resets"] == 1
    assert r["counts"]["nonconsecutive_rows"] == 1
    assert r["last_window"]["rows"] == 1


def test_invalid_equation_columns_or_nonfinite_rows_are_not_reported(tmp_path):
    src = tmp_path / "bad.log"
    src.write_text(
        "iter continuity continuity time/iter\n"
        "  1 1e-12 1e-10 0:01:03\n"
        "iter energy continuity time/iter\n"
        "  2 nan 9e-2 0:01:02\n"
        "  3 1e400 -1 0:00:01\n"
        " Divergence detected in AMG solver\n"
        "  Error at host: floating point exception\n"
        "license checkout failed\n"
        "scons: *** compile failure\n"
        "Invalid command [unknown]\n"
        "  warning: /exit yes\n",
        encoding="ascii",
    )
    r = logscan.scan(src)
    assert r["printed_rows"] == 0 and r["last_window"] is None
    assert r["counts"]["invalid_residual_rows"] == 2
    assert r["counts"]["ambiguous_headers"] == 1
    assert {"license", "udf", "command", "numerical"} <= {f["code"] for f in r["findings"]}
    assert not r["verified"] and not r["launched"]


def test_stream_budget_discards_partial_initial_row_and_handles_unbounded_lines(tmp_path):
    src = tmp_path / "large.out"
    src.write_bytes(
        codecs.BOM_UTF8
        + b"license checkout failed\n"
        + b"a" * 1400000
        + b"\niter k epsilon time/iter\n  900 1e-9 2e-6 00:00:02 50\n"
    )
    tail = logscan.scan(src, tail_mib=1)
    full = logscan.scan(src, full=True)
    assert tail["scope"]["start_byte"] > 0 and not tail["findings"]
    assert full["scope"]["start_byte"] == 0 and full["findings"][0]["code"] == "license"
    assert tail["printed_rows"] == full["printed_rows"] == 1
    assert full["scope"]["skipped_lines"] == 1
    for i in (0, -1, 2.0, False):
        with pytest.raises(ValueError, match="tail-mib"):
            logscan.scan(src, tail_mib=i)


def test_only_retains_last_bounded_window_and_handles_non_ascii(tmp_path, monkeypatch):
    monkeypatch.setattr(logscan, "_WINDOW", 8)
    src = tmp_path / "档案.trn"
    src.write_text(
        "iter rho cp time/iter\n" + "".join(f"{i} 1e-2 3e-8 0:00:00 1\n" for i in range(300)),
        encoding="utf-16",
    )
    r = logscan.scan(src)
    assert r["printed_rows"] == 300 and r["last_window"]["first_iteration"] == 292
    assert r["observed_clocks"] == 0 and r["latest_clock"] is None


def test_log_cli_and_plot(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    path = tmp_path / "test 2.log"
    path.write_text("iter continuity energy time/iter\n1 1E-4 0 0:00:01 9\n2 2e-5 0 0:00:01 8\n")
    out = tmp_path / "report"
    assert main(["case", "log", str(path), "--full", "--plots", "--output", str(out)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["exports"]["residuals-01.png"] == signature(out / "residuals-01.png")
    assert (out / "residuals-01.png").read_bytes().startswith(b"\x89PNG")
    assert main(["case", "log", str(path), "--plots"]) == 1
    assert "output" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.parametrize(
    "command,yes,no,all_no",
    [
        ("no NO", 0, 2, True),
        ("yes no yes", 2, 1, False),
        ("", None, None, None),
        ("no false", None, None, None),
        ("yes " * 129, None, None, None),
    ],
)
def test_echo_is_observed_without_claiming_active_convergence(tmp_path, command, yes, no, all_no):
    src = tmp_path / "journal.log"
    src.write_bytes(
        b"ignore this mention of /solve/monitors/residual/check-convergence? yes\n"
        b"> /solve/monitors/residual/check-convergence? yes\n"
        b"! 135 solution is converged\n"
        + f"> /solve/monitors/residual/check-convergence? {command}\n".encode()
        + b"\xff non-utf8\nInvalid command\n"
    )
    r = logscan.scan(src, full=True)
    assert r["counts"]["residual_check_commands"] == 2
    assert r["convergence"] == {
        "last_residual_check_echo": {"scanned_line": 4, "yes": yes, "no": no, "all_no": all_no},
        "last_native_message": {"scanned_line": 3, "iteration": 135},
        "verified": False,
    }
    assert r["scope"]["encoding_is_assumed"] and r["scope"]["replacement_characters"] == 1
    assert not r["verified"]


def test_no_commands_in_tail_are_treated_as_unknown(tmp_path):
    src = tmp_path / "local.log"
    src.write_bytes(
        codecs.BOM_UTF8 + b"> /solve/monitors/residual/check-convergence? no\n" + b"x" * 1100000 + b"\n"
    )
    r = logscan.scan(src, tail_mib=1)
    assert r["convergence"]["last_residual_check_echo"] is None
    assert not r["scope"]["encoding_is_assumed"]
    assert logscan.scan(src, full=True)["convergence"]["last_residual_check_echo"]["all_no"]


def test_does_not_treat_binary_as_a_transcript(tmp_path):
    p = tmp_path / "solver.out"
    p.write_bytes(b"\0abc")
    with pytest.raises(ValueError, match="text transcript"):
        logscan.scan(p)
