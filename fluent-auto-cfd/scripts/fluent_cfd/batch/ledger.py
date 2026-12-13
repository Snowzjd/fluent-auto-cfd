"""Durable, transactional receipt storage for a frozen batch plan."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from math import isfinite
import re
import sqlite3


_DATABASE = "ledger.sqlite3"
_SCHEMA = """
CREATE TABLE identity (singleton INTEGER PRIMARY KEY CHECK(singleton = 1), plan_sha256 TEXT NOT NULL);
CREATE TABLE attempts (
    case_id TEXT NOT NULL,
    number INTEGER NOT NULL CHECK(number >= 1),
    status TEXT NOT NULL CHECK(status IN ('running','passed','failed','interrupted','blocked')),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    elapsed_s REAL,
    detail TEXT NOT NULL,
    PRIMARY KEY(case_id, number)
);
CREATE TABLE events (
    number INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""
_TERMINAL = {"passed", "failed", "interrupted", "blocked"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _decode(row):
    result = dict(row)
    try:
        result["detail"] = json.loads(result["detail"])
    except (ValueError, TypeError) as exc:
        raise ValueError("Malformed batch ledger event or attempt") from exc
    if not isinstance(result["detail"], dict):
        raise ValueError("Batch ledger detail must be an object")
    return result


class Ledger:
    def __init__(self, connection):
        self.connection = connection

    def attempts(self):
        rows = [_decode(row) for row in self.connection.execute("SELECT * FROM attempts ORDER BY case_id, number")]
        for row in rows:
            if row["status"] == "running":
                if row["finished_at"] is not None or row["elapsed_s"] is not None:
                    raise ValueError("Running batch attempt has unexpected completion data")
            elif (
                row["status"] not in _TERMINAL or not isinstance(row["finished_at"], str)
                or type(row["elapsed_s"]) not in (float, int)
                or not isfinite(row["elapsed_s"]) or row["elapsed_s"] < 0
            ):
                raise ValueError("Invalid completed batch effort in ledger")
        return rows

    def events(self):
        return [_decode(row) for row in self.connection.execute("SELECT * FROM events ORDER BY number")]

    def event(self, kind, **detail):
        with self.connection:
            self.connection.execute("INSERT INTO events(at, kind, detail) VALUES (?, ?, ?)", (now(), kind, _json(detail)))

    def start(self, case_id, number, *, inventory=None, reserved_run_id=None, invocation=None):
        started = now()
        detail = {"phase": "allocated"}
        if inventory is not None:
            detail["run_inventory"] = inventory
        if reserved_run_id is not None:
            if not isinstance(reserved_run_id,str) or re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}", reserved_run_id) is None:
                raise ValueError("Malformed reserved native run ID")
            detail["reserved_run_id"] = reserved_run_id
        with self.connection:
            if invocation is not None:
                # This transaction linearizes a cooperative pause against the next allocation.
                self.connection.execute("BEGIN IMMEDIATE")
                pause = self.connection.execute(
                    "SELECT detail FROM events WHERE kind='pause_requested' ORDER BY number DESC LIMIT 1"
                ).fetchone()
                if pause is not None and json.loads(pause[0]).get("invocation") == invocation:
                    return None
            self.connection.execute(
                "INSERT INTO attempts(case_id, number, status, started_at, detail) VALUES (?, ?, 'running', ?, ?)",
                (case_id, number, started, _json(detail)),
            )
        return {"case_id": case_id, "number": number, "started_at": started, "status": "running", "detail": detail}

    def finish(self, attempt, status, elapsed_s, detail):
        if status not in _TERMINAL or type(elapsed_s) not in (int, float) or not isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("Invalid audit completion for batch attempt")
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE attempts SET status=?, finished_at=?, elapsed_s=?, detail=? "
                "WHERE case_id=? AND number=? AND status='running'",
                (status, now(), elapsed_s, _json(detail), attempt["case_id"], attempt["number"]),
            )
            if cursor.rowcount != 1:
                raise ValueError("Batch ledger concurrently changed an active attempt")


@contextmanager
def open_ledger(directory, plan_sha256, *, create=False):
    if not isinstance(plan_sha256, str) or re.fullmatch("[0-9a-f]{64}", plan_sha256) is None:
        raise ValueError("Invalid frozen batch plan SHA-256")
    path = directory / _DATABASE
    if path.is_symlink() or path.resolve().parent != directory.resolve():
        raise ValueError("Unsafe batch ledger path")
    if create:
        with path.open("xb"):
            pass
    elif not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing batch ledger")
    connection = sqlite3.connect(path, timeout=5)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous=FULL")
        if create:
            with connection:
                connection.executescript(_SCHEMA)
                connection.execute("INSERT INTO identity VALUES (1, ?)", (plan_sha256,))
        rows = connection.execute("SELECT singleton, plan_sha256 FROM identity").fetchall()
        if [(row["singleton"], row["plan_sha256"]) for row in rows] != [(1, plan_sha256)]:
            raise ValueError("Frozen batch plan SHA-256 differs from ledger")
        yield Ledger(connection)
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Invalid batch ledger: {exc}") from exc
    finally:
        connection.close()
