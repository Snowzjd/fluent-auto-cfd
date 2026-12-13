"""Single-seat batch arbitration and host-resource admission checks."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import re
from tempfile import gettempdir
from threading import Lock

import psutil

from .. import runtime


_LOCK = Lock()
_BATCH_MUTEX = r"Global\FluentAutoCFD.BatchSlot"
_POSIX_LOCK_PREFIX = "fluent-auto-cfd-batch"
_RESOURCE_KEYS = {
    "min_available_memory_bytes": "available_physical_bytes",
    "min_available_commit_bytes": "available_commit_bytes",
    "min_free_disk_bytes": "free_disk_bytes",
    "min_logical_cpus": "logical_cpus",
}
_LICENSE_FAILURE = re.compile(
    r"license\s+checkout\s+failed|unable\s+to\s+check\s*out|could not\s+check\s*out|"
    r"flex(?:net|lm)\s+licensing\s+error|license\s+server\s+(?:is\s+)?(?:down|unavailable|not responding)|"
    r"(?:no|not enough)\s+(?:valid\s+|available\s+|fluent\s+)*licen[cs]es?\b|"
    r"licen[cs]es?\s+(?:available\s+)?(?:in use|unavailable|not available)|"
    r"licensed number of users already reached",
    re.IGNORECASE,
)
_RESOURCE_FAILURE = re.compile(
    r"insufficient resources|fluent resource stop|fluent resource preflight failed|external fluent session prevents launch|"
    r"another fluent run holds the machine slot|abandoned fluent runner slot",
    re.IGNORECASE,
)
_CLEANUP_FAILURE = re.compile(r"\bFluent cleanup could not be verified\b", re.IGNORECASE)
_INTERRUPTED = re.compile(r"^\s*Fluent execution interrupted\b", re.IGNORECASE)


class BatchBusy(RuntimeError):
    """The global single-seat batch scheduler is already active."""


@contextmanager
def _windows_slot():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    api.CreateMutexW.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    api.WaitForSingleObject.restype = wintypes.DWORD
    for method in (api.ReleaseMutex, api.CloseHandle):
        method.argtypes = (wintypes.HANDLE,)
        method.restype = wintypes.BOOL
    handle = api.CreateMutexW(None, False, _BATCH_MUTEX)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    acquired = False
    try:
        result = api.WaitForSingleObject(handle, 0)
        if result == runtime.WAIT_TIMEOUT:
            raise BatchBusy("Another Fluent batch holds the machine slot")
        if result not in (0, runtime.WAIT_ABANDONED):
            raise ctypes.WinError(ctypes.get_last_error())
        acquired = True
        yield
    finally:
        try:
            if acquired and not api.ReleaseMutex(handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            api.CloseHandle(handle)


@contextmanager
def _posix_slot():
    import fcntl

    path = Path(gettempdir()) / f"{_POSIX_LOCK_PREFIX}-{os.getuid()}.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "rb+", closefd=True) as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BatchBusy("Another Fluent batch holds the machine slot") from exc
        yield


@contextmanager
def batch_slot():
    """Lock across processes for the batch lifetime, distinct from the native Job slot."""
    if not _LOCK.acquire(blocking=False):
        raise BatchBusy("Another Fluent batch holds the machine slot")
    try:
        slot = _windows_slot if os.name == "nt" else _posix_slot
        with slot():
            yield
    finally:
        _LOCK.release()


def thresholds(options):
    if options is None:
        return {}
    if not isinstance(options, dict) or options.keys() - _RESOURCE_KEYS.keys():
        raise ValueError("Unknown batch resource threshold")
    if any(type(value) is not int or value <= 0 for value in options.values()):
        raise ValueError("Batch resource thresholds must be positive integer byte or CPU counts")
    return {_RESOURCE_KEYS[key]: value for key, value in options.items()}


def resource_report(directory, *, double_pipe, options=None):
    report = runtime.check_resources(directory, double_pipe=double_pipe)
    minimums = {**report["minimum_bytes"], "logical_cpus": 1}
    cpu_count = psutil.cpu_count(logical=True) or 0
    try:
        cpu_count = len(psutil.Process().cpu_affinity())
    except (AttributeError, psutil.Error, NotImplementedError):
        pass
    observed = {**report, "logical_cpus": cpu_count}
    for key, value in thresholds(options).items():
        minimums[key] = max(minimums[key], value)
    failed = [name for name, minimum in minimums.items() if observed[name] < minimum]
    return {**observed, "minimums": minimums, "failed": failed, "ok": not failed}


def stop_reason(message, run_folder=None):
    """Recognize blocking host/licensing errors from validated run-local evidence."""
    if _CLEANUP_FAILURE.search(message):
        return "cleanup_unverified"
    if _INTERRUPTED.search(message):
        return "interrupted"
    if _RESOURCE_FAILURE.search(message):
        return "resource"
    if _LICENSE_FAILURE.search(message):
        return "license"
    if run_folder is None:
        return None
    for stage in run_folder.iterdir():
        if stage.is_symlink() or not stage.is_dir() or not re.fullmatch(r"mesh|setup|solve|reopen|segment-[0-9]{8}", stage.name):
            continue
        for name in ("console.log", "fluent.trn"):
            log = stage / name
            if log.is_symlink() or not log.is_file() or not log.resolve().is_relative_to(run_folder.resolve()):
                continue
            with log.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    if _LICENSE_FAILURE.search(line):
                        return "license"
                    if _RESOURCE_FAILURE.search(line):
                        return "resource"
    return None
