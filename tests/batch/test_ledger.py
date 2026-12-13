import sqlite3

import pytest

from fluent_cfd.batch.ledger import open_ledger


def test_batch_ledger_binds_plan_and_keeps_every_transition(tmp_path):
    with open_ledger(tmp_path, "1" * 64, create=True) as ledger:
        first = ledger.start("case-0001", 1)
        ledger.finish(first, "failed", 1.25, {"error": "native failure", "run_directory": "one/old"})
        ledger.event("paused", reason="attempt_budget")
    with open_ledger(tmp_path, "1" * 64) as ledger:
        second = ledger.start("case-0001", 2)
        assert [row["status"] for row in ledger.attempts()] == ["failed", "running"]
        ledger.finish(second, "passed", 2.5, {"run_directory": "one/new"})
        with pytest.raises(ValueError, match="concurrently changed"):
            ledger.finish(second, "failed", 3, {})
        assert [row["elapsed_s"] for row in ledger.attempts()] == [1.25, 2.5]
        assert ledger.events()[0]["detail"]["reason"] == "attempt_budget"
    with pytest.raises(ValueError, match="differs from ledger"):
        with open_ledger(tmp_path, "2" * 64):
            pytest.fail("Accepted changed batch identity")


def test_invalid_persistent_amount_is_rejected(tmp_path):
    with open_ledger(tmp_path, "1" * 64, create=True) as ledger:
        attempt = ledger.start("case-0001", 1)
        with pytest.raises(ValueError, match="Invalid audit completion"):
            ledger.finish(attempt, "failed", float("inf"), {})
        ledger.finish(attempt, "failed", 0.5, {})
    with sqlite3.connect(tmp_path / "ledger.sqlite3") as connection:
        connection.execute("UPDATE attempts SET elapsed_s=-1")
    with open_ledger(tmp_path, "1" * 64) as ledger, pytest.raises(ValueError, match="Invalid completed"):
        ledger.attempts()
