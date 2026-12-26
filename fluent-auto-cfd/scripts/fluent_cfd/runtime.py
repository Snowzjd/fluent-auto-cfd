"""Run a Fluent journal in a private Windows Job Object."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable

import psutil


def _external_environment(env: dict[str, str]) -> dict[str, str]:
    """Do not make external solvers resolve a launcher bundle's Qt or Python."""
    root = getattr(sys, "_MEIPASS", "")
    if not root:
        return env
    base = os.path.normcase(os.path.abspath(root))

    def inside(path: str) -> bool:
        name = os.path.normcase(os.path.abspath(path.strip('"')))
        return name == base or name.startswith(base + os.sep)

    clean = {}
    for key, value in env.items():
        name = key.upper()
        if name.startswith(("_PYI_", "PYINSTALLER_", "QT_", "QML")):
            continue
        if name in ("PYTHONHOME", "PYTHONPATH", "MPLCONFIGDIR"):
            continue
        if name == "PATH":
            value = os.pathsep.join(part for part in value.split(os.pathsep) if not inside(part))
        clean[key] = value
    return clean


@contextmanager
def _external_dll_search():
    """Limit the process-wide change to the suspended CreateProcess call."""
    if os.name != "nt" or not getattr(sys, "_MEIPASS", ""):
        yield
        return
    api = ct.WinDLL("kernel32", use_last_error=True)
    get, set_dir = api.GetDllDirectoryW, api.SetDllDirectoryW
    get.argtypes = wt.DWORD, wt.LPWSTR
    get.restype = wt.DWORD
    set_dir.argtypes = (wt.LPCWSTR,)
    set_dir.restype = wt.BOOL
    previous = ct.create_unicode_buffer(32768)
    n = get(len(previous), previous)
    if n >= len(previous):
        raise RuntimeError("Cannot preserve the DLL search directory")
    if not set_dir(None):
        raise ct.WinError(ct.get_last_error())
    try:
        yield
    finally:
        if not set_dir(previous.value or None):
            raise ct.WinError(ct.get_last_error())


CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_NO_WINDOW = 0x08000000
USE_SHOW_WINDOW = 0x001
USE_STD_HANDLES = 0x100
HANDLE_LIST = 0x00020002
JOB_LIST = 0x0002000D
JOB_PROCESS_IDS = 3
JOB_EXTENDED_LIMITS = 9
KILL_ON_JOB_CLOSE = 0x2000
MORE_DATA = 234
WAIT_TIMEOUT = 258
WAIT_ABANDONED = 128
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
CLEANUP_EXIT_CODE = 125
_SLOT_NAME = r"Global\FluentAutoCFD.NativeSlot"
_SLOT_LOCK = threading.Lock()


@contextmanager
def _native_slot():
    """Hold the single Fluent Auto CFD slot across Windows sessions."""
    if os.name != "nt":
        raise OSError("The Fluent runner slot requires Windows")
    if not _SLOT_LOCK.acquire(blocking=False):
        raise RuntimeError("Another Fluent run holds the machine slot")
    handle, acquired = None, False
    try:
        api = ct.WinDLL("kernel32", use_last_error=True)
        api.CreateMutexW.argtypes = (ct.c_void_p, wt.BOOL, wt.LPCWSTR)
        api.CreateMutexW.restype = wt.HANDLE
        api.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
        api.WaitForSingleObject.restype = wt.DWORD
        api.ReleaseMutex.argtypes = (wt.HANDLE,)
        api.ReleaseMutex.restype = wt.BOOL
        api.CloseHandle.argtypes = (wt.HANDLE,)
        api.CloseHandle.restype = wt.BOOL
        handle = api.CreateMutexW(None, False, _SLOT_NAME)
        if not handle:
            raise ct.WinError(ct.get_last_error())
        result = api.WaitForSingleObject(handle, 0)
        acquired = result in (0, WAIT_ABANDONED)
        if result == WAIT_ABANDONED:
            raise RuntimeError("Abandoned Fluent runner slot; verify previous cleanup first")
        if result == WAIT_TIMEOUT:
            raise RuntimeError("Another Fluent run holds the machine slot")
        if not acquired:
            raise ct.WinError(ct.get_last_error())
        yield
    finally:
        try:
            if acquired and not api.ReleaseMutex(handle):
                raise ct.WinError(ct.get_last_error())
        finally:
            if handle:
                api.CloseHandle(handle)
            _SLOT_LOCK.release()


class BasicLimits(ct.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ct.c_longlong),
        ("PerJobUserTimeLimit", ct.c_longlong),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ct.c_size_t),
        ("MaximumWorkingSetSize", ct.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ct.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class ExtendedLimits(ct.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimits),
        ("IoInfo", ct.c_ulonglong * 6),
        ("ProcessMemoryLimit", ct.c_size_t),
        ("JobMemoryLimit", ct.c_size_t),
        ("PeakProcessMemoryUsed", ct.c_size_t),
        ("PeakJobMemoryUsed", ct.c_size_t),
    ]


class StartupInfo(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("lpReserved", wt.LPWSTR),
        ("lpDesktop", wt.LPWSTR),
        ("lpTitle", wt.LPWSTR),
        *[(name, wt.DWORD) for name in (
            "dwX", "dwY", "dwXSize", "dwYSize", "dwXCountChars", "dwYCountChars",
            "dwFillAttribute", "dwFlags",
        )],
        ("wShowWindow", wt.WORD),
        ("cbReserved2", wt.WORD),
        ("lpReserved2", ct.c_void_p),
        ("hStdInput", wt.HANDLE),
        ("hStdOutput", wt.HANDLE),
        ("hStdError", wt.HANDLE),
    ]


class StartupInfoEx(ct.Structure):
    _fields_ = [("StartupInfo", StartupInfo), ("lpAttributeList", ct.c_void_p)]


class ProcessInformation(ct.Structure):
    _fields_ = [
        ("hProcess", wt.HANDLE), ("hThread", wt.HANDLE),
        ("dwProcessId", wt.DWORD), ("dwThreadId", wt.DWORD),
    ]


@dataclass(frozen=True, order=True)
class ProcessIdentity:
    pid: int
    creation_time_100ns: int


class _WindowsJob:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Native Fluent process containment requires Windows")
        self.api = ct.WinDLL("kernel32", use_last_error=True)
        self.job = None
        self.process = ProcessInformation()
        self.assigned = False
        self.root = None
        self.observed = {}
        self._bind_api()
        self.job = self._checked(self.api.CreateJobObjectW(None, None))
        try:
            limits = ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
            self._checked(self.api.SetInformationJobObject(
                self.job, JOB_EXTENDED_LIMITS, ct.byref(limits), ct.sizeof(limits)
            ))
        except BaseException:
            self.close()
            raise

    def _bind_api(self):
        ptr, handle, dword, boolean = ct.c_void_p, wt.HANDLE, wt.DWORD, wt.BOOL
        functions = {
            "CreateJobObjectW": (handle, ptr, wt.LPCWSTR),
            "SetInformationJobObject": (boolean, handle, ct.c_int, ptr, dword),
            "QueryInformationJobObject": (boolean, handle, ct.c_int, ptr, dword, ptr),
            "TerminateJobObject": (boolean, handle, wt.UINT),
            "InitializeProcThreadAttributeList": (boolean, ptr, dword, dword, ptr),
            "UpdateProcThreadAttribute": (boolean, ptr, dword, ct.c_size_t, ptr, ct.c_size_t, ptr, ptr),
            "DeleteProcThreadAttributeList": (None, ptr),
            "GetCurrentProcess": (handle,),
            "DuplicateHandle": (boolean, handle, handle, handle, ptr, dword, boolean, dword),
            "CreateProcessW": (boolean, wt.LPCWSTR, wt.LPWSTR, ptr, ptr, boolean, dword,
                               ptr, wt.LPCWSTR, ptr, ptr),
            "GetProcessTimes": (boolean, handle, ptr, ptr, ptr, ptr),
            "OpenProcess": (handle, dword, boolean, dword),
            "IsProcessInJob": (boolean, handle, handle, ptr),
            "ResumeThread": (dword, handle),
            "TerminateProcess": (boolean, handle, wt.UINT),
            "WaitForSingleObject": (dword, handle, dword),
            "GetExitCodeProcess": (boolean, handle, ptr),
            "CloseHandle": (boolean, handle),
        }
        for name, (result, *arguments) in functions.items():
            method = getattr(self.api, name)
            method.restype = result
            method.argtypes = arguments

    @staticmethod
    def _checked(value):
        if not value:
            raise ct.WinError(ct.get_last_error())
        return value

    def _identity(self, pid, handle):
        times = (wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME())
        self._checked(self.api.GetProcessTimes(handle, *(ct.byref(value) for value in times)))
        created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        if created <= 0:
            raise OSError("Invalid process creation time")
        return ProcessIdentity(pid, created)

    def _duplicate_stream(self, stream):
        import msvcrt

        current = self.api.GetCurrentProcess()
        copy = wt.HANDLE()
        self._checked(self.api.DuplicateHandle(
            current, msvcrt.get_osfhandle(stream.fileno()), current, ct.byref(copy), 0, True, 2
        ))
        return copy.value

    def _create_suspended(self, argv, cwd, env, console):
        size = ct.c_size_t()
        attribute_count = 2
        self.api.InitializeProcThreadAttributeList(None, attribute_count, 0, ct.byref(size))
        if not size.value:
            raise ct.WinError(ct.get_last_error())
        attribute_list = ct.create_string_buffer(size.value)
        self._checked(self.api.InitializeProcThreadAttributeList(
            attribute_list, attribute_count, 0, ct.byref(size)
        ))
        duplicates = []
        try:
            with open(os.devnull, "rb") as stdin:
                for stream in (stdin, console):
                    duplicates.append(self._duplicate_stream(stream))
            handles = (wt.HANDLE * len(duplicates))(*duplicates)
            self._checked(self.api.UpdateProcThreadAttribute(
                attribute_list, 0, HANDLE_LIST, handles, ct.sizeof(handles), None, None
            ))
            # Assign at CreateProcessW, so even a hard supervisor exit before
            # the first instruction can only leave a process in the private Job.
            job_list = (wt.HANDLE * 1)(self.job)
            self._checked(self.api.UpdateProcThreadAttribute(
                attribute_list, 0, JOB_LIST, job_list, ct.sizeof(job_list), None, None
            ))
            startup = StartupInfoEx()
            startup.StartupInfo.cb = ct.sizeof(startup)
            startup.StartupInfo.dwFlags = USE_STD_HANDLES | USE_SHOW_WINDOW  # wShowWindow defaults to SW_HIDE
            startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput = duplicates
            startup.StartupInfo.hStdError = startup.StartupInfo.hStdOutput
            startup.lpAttributeList = ct.cast(attribute_list, ct.c_void_p)
            command = ct.create_unicode_buffer(subprocess.list2cmdline(argv))
            environment = None
            if env is not None:
                entries = [f"{key}={env[key]}" for key in sorted(env, key=str.casefold)]
                environment = ct.create_unicode_buffer("\0".join(entries) + "\0")
            flags = CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW
            with _external_dll_search():
                self._checked(self.api.CreateProcessW(
                    argv[0], command, None, None, True, flags, environment, str(cwd),
                    ct.byref(startup), ct.byref(self.process),
                ))
        finally:
            for handle in duplicates:
                self.api.CloseHandle(handle)
            self.api.DeleteProcThreadAttributeList(attribute_list)

    def launch(self, argv, cwd, env, console):
        self._create_suspended(argv, cwd, env, console)
        owned = wt.BOOL()
        self._checked(self.api.IsProcessInJob(self.process.hProcess, self.job, ct.byref(owned)))
        if not owned.value:
            raise OSError("Suspended process is outside the private Job")
        self.assigned = True
        self.root = self._identity(self.process.dwProcessId, self.process.hProcess)
        self.observed[self.root] = self.process.hProcess
        if self.api.ResumeThread(self.process.hThread) != 1:
            raise OSError("Could not resume the owned suspended process")

    def member_pids(self):
        slots = 32
        while True:
            class ProcessList(ct.Structure):
                _fields_ = [
                    ("assigned", wt.DWORD), ("listed", wt.DWORD), ("pids", ct.c_size_t * slots),
                ]

            data = ProcessList()
            if self.api.QueryInformationJobObject(
                self.job, JOB_PROCESS_IDS, ct.byref(data), ct.sizeof(data), None
            ):
                return tuple(data.pids[:data.listed])
            if ct.get_last_error() != MORE_DATA:
                raise ct.WinError(ct.get_last_error())
            slots = max(slots * 2, data.assigned)

    def members(self, pids):
        identities = []
        for pid in pids:
            rights = PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
            handle = self.api.OpenProcess(rights, False, pid)
            if not handle:
                continue
            try:
                owned = wt.BOOL()
                self._checked(self.api.IsProcessInJob(handle, self.job, ct.byref(owned)))
                if owned.value:
                    identity = self._identity(pid, handle)
                    identities.append(identity)
                    if identity not in self.observed:
                        self.observed[identity] = handle
                        handle = None
            finally:
                if handle:
                    self.api.CloseHandle(handle)
        return tuple(sorted(identities))

    def _wait(self, handle, timeout_ms):
        status = self.api.WaitForSingleObject(handle, timeout_ms)
        if status not in (0, WAIT_TIMEOUT):
            raise ct.WinError(ct.get_last_error())
        return status == 0

    def returncode(self):
        if not self.process.hProcess or not self._wait(self.process.hProcess, 0):
            return None
        code = wt.DWORD()
        self._checked(self.api.GetExitCodeProcess(self.process.hProcess, ct.byref(code)))
        return code.value

    def cleanup(self, timeout_s=10):
        if not self.process.hProcess:
            return
        if self.assigned:
            pids = self.member_pids()
            self.members(pids)
            if pids:
                self._checked(self.api.TerminateJobObject(self.job, CLEANUP_EXIT_CODE))
        elif self.returncode() is None:
            # Membership verification failed before the initial thread could run.
            self._checked(self.api.TerminateProcess(self.process.hProcess, CLEANUP_EXIT_CODE))
        deadline = time.monotonic() + timeout_s
        while True:
            root_exited = self.returncode() is not None
            # Windows may remove a process from the Job's active list before
            # signaling the process object. Retained handles cannot alias a
            # reused PID and let us verify actual termination across that gap.
            observed_exited = all(self._wait(handle, 0) for handle in self.observed.values())
            if root_exited and observed_exited and (not self.assigned or not self.member_pids()):
                return
            if time.monotonic() >= deadline:
                raise OSError("Owned process exit and empty Job Object were not verified")
            time.sleep(0.05)

    def close(self):
        # The Job handle is not inherited. Its close also enforces kill-on-close.
        handles = dict.fromkeys((self.job, self.process.hThread, self.process.hProcess, *self.observed.values()))
        for handle in handles:
            if handle:
                self.api.CloseHandle(handle)


_FLUENT_PROCESS = re.compile(
    r"(?:fluent(?:[_-][a-z0-9]+)*|cortex(?:[_-][a-z0-9]+)*|cx\d+[a-z0-9_-]*|"
    r"fl(?:_mpi)?\d+)\.exe",
    re.IGNORECASE,
)
_RESOURCE_INTERVAL_S = 5.0
_POLL_INTERVAL_S = 0.2

_GIB = 1024 ** 3
_PHYSICAL = "available_physical_bytes"
_COMMIT = "available_commit_bytes"
_DISK = "free_disk_bytes"
_PREFLIGHT_MINIMUM = {_PHYSICAL: 6 * _GIB, _COMMIT: 6 * _GIB, _DISK: 12 * _GIB}
_RESOURCE_LABELS = {_PHYSICAL: "available physical memory", _COMMIT: "available commit", _DISK: "free disk space"}


class _PerformanceInformation(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        *[(name, ct.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
            "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
            "KernelNonpaged", "PageSize",
        )],
        ("HandleCount", wt.DWORD),
        ("ProcessCount", wt.DWORD),
        ("ThreadCount", wt.DWORD),
    ]


def _memory_available() -> tuple[int, int]:
    if os.name != "nt":
        raise RuntimeError("Fluent resource checks require Windows")
    get_performance = ct.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    get_performance.argtypes = (ct.POINTER(_PerformanceInformation), wt.DWORD)
    get_performance.restype = wt.BOOL
    info = _PerformanceInformation()
    info.cb = ct.sizeof(info)
    if not get_performance(ct.byref(info), info.cb):
        raise ct.WinError(ct.get_last_error())
    available_physical = info.PhysicalAvailable * info.PageSize
    available_commit = max(0, info.CommitLimit - info.CommitTotal) * info.PageSize
    return available_physical, available_commit


def _resource_snapshot(directory: Path) -> dict[str, int]:
    path = Path(directory).resolve()
    while not path.exists() and path != path.parent:
        path = path.parent
    if not path.is_dir():
        raise RuntimeError(f"Cannot locate the output volume for {directory}")
    available_physical, available_commit = _memory_available()
    return {_PHYSICAL: available_physical, _COMMIT: available_commit, _DISK: shutil.disk_usage(path).free}


def check_resources(directory: Path, *, double_pipe=False) -> dict:
    """Report whether the output volume and Windows memory meet startup limits."""
    try:
        snapshot = _resource_snapshot(directory)
    except OSError as exc:
        raise RuntimeError(f"Could not check Fluent startup resources: {exc}") from exc
    minimums = dict(_PREFLIGHT_MINIMUM)
    if double_pipe:
        # Only the pinned 47,360-cell fixture. Allow 1.5 GiB above the 2.5 GiB
        # runtime reserve (measured aggregate peak sample ~1.04 GiB in V221).
        minimums[_PHYSICAL] = 4 * _GIB
    failed = [name for name, minimum in minimums.items() if snapshot[name] < minimum]
    return {
        **snapshot,
        "minimum_bytes": minimums,
        "failed": failed,
        "ok": not failed,
    }


def _resource_failure(snapshot, key, minimum_bytes):
    return f"{_RESOURCE_LABELS[key]} {snapshot[key] / _GIB:.2f} GiB below {minimum_bytes / _GIB:g} GiB"


def _runtime_resource_check(snapshot, low_memory_streak):
    hard_limits = {_PHYSICAL: _GIB, _COMMIT: _GIB, _DISK: 4 * _GIB}
    hard_failures = [
        _resource_failure(snapshot, key, minimum)
        for key, minimum in hard_limits.items()
        if snapshot[key] < minimum
    ]
    soft_limit = 5 * _GIB // 2
    low_memory = min(snapshot[_PHYSICAL], snapshot[_COMMIT]) < soft_limit
    streak = low_memory_streak + 1 if low_memory else 0
    if hard_failures:
        return streak, "Fluent resource stop: " + ", ".join(hard_failures)
    if streak >= 2:
        return streak, "Fluent resource stop: physical memory or commit below 2.5 GiB in two consecutive samples"
    return streak, None


def _reject_external_sessions():
    active = []
    for process in psutil.process_iter(("pid", "name"), ad_value=None):
        name = process.info["name"]
        if name and _FLUENT_PROCESS.fullmatch(name):
            active.append(f"{name} (PID {process.info['pid']})")
    if active:
        raise RuntimeError("External Fluent session prevents launch: " + ", ".join(active))


def _check_tui_tail(path: Path, size: int) -> None:
    """Stop a runaway prompt even when it keeps the console watchdog alive."""
    if size < 160:
        return
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, size - 16384))
            tail = stream.read(16384).lower()
    except OSError:
        # Log sharing can be temporarily denied during creation or rotation.
        return
    for message in (
        b"unknown -- enter choice again",
        b"please answer y[es] or n[o]",
        b"please answer yes or no",
    ):
        if tail.count(message) >= 6:
            raise RuntimeError(
                "Fluent repeated an interactive prompt. Check the journal and solver version "
                f"({path.name}, {message.decode('ascii')})"
            )


def _progress_marker(console: Path, transcript: Path) -> tuple[int, int]:
    def size(path):
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    return size(console), size(transcript)


def _sample(resources, identities, elapsed, *, phase, snapshot):
    rows = []
    for identity in identities:
        row = asdict(identity)
        try:
            process = psutil.Process(identity.pid)
            with process.oneshot():
                cpu = process.cpu_times()
                row.update(cpu_time_s=cpu.user + cpu.system, rss_bytes=process.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        rows.append(row)
    record = {"phase": phase, "elapsed_s": round(elapsed, 3), "processes": rows, **snapshot}
    print(json.dumps(record), file=resources, flush=True)


def _supervise(job, console, transcript, resources, started, timeout_s, startup_s, stall_s, poll=None):
    previous = (0, 0)
    last_progress = started
    has_started = False
    next_sample = started
    low_memory_streak = 0
    while True:
        pids = job.member_pids()
        identities = job.members(pids)
        code = job.returncode()
        now = time.monotonic()
        elapsed = now - started
        exited = code is not None and (code != 0 or not pids)
        if poll is not None:
            poll()
        if now >= next_sample or exited:
            snapshot = _resource_snapshot(console.parent)
            resource_error = None
            if not exited:
                low_memory_streak, resource_error = _runtime_resource_check(snapshot, low_memory_streak)
            snapshot.update(low_memory_streak=low_memory_streak, resource_stop=resource_error)
            _sample(resources, identities, elapsed, phase="exit" if exited else "runtime", snapshot=snapshot)
            if resource_error:
                raise RuntimeError(resource_error)
            next_sample = now + _RESOURCE_INTERVAL_S

        if code is not None and code != 0:
            raise RuntimeError(f"Fluent exited with return code {code}")
        if code == 0 and not pids:
            return
        if elapsed >= timeout_s:
            raise RuntimeError(f"Fluent total timeout after {timeout_s:g} s")

        marker = _progress_marker(console, transcript)
        if marker != previous:
            for path, size, old_size in zip((console, transcript), marker, previous, strict=True):
                if size > old_size:
                    _check_tui_tail(path, size)
            previous = marker
            last_progress = now
        has_started = has_started or marker[1] > 0
        if not has_started and elapsed >= startup_s:
            raise RuntimeError(f"Fluent startup timeout after {startup_s:g} s without a transcript")
        if has_started and now - last_progress >= stall_s:
            raise RuntimeError(f"Fluent progress timeout after {stall_s:g} s without console or transcript growth")

        next_deadline = last_progress + stall_s if has_started else started + startup_s
        wake = min(now + _POLL_INTERVAL_S, started + timeout_s, next_deadline, next_sample)
        time.sleep(max(0.0, wake - time.monotonic()))


def run_fluent(
    exe: Path,
    directory: Path,
    journal: Path,
    *,
    timeout_s: float = 3600,
    startup_s: float = 180,
    stall_s: float = 600,
    double_pipe: bool = False,
    mode: str = "3ddp",
    cores: int = 1,
    as_invoker: bool = False,
    poll: Callable[[], None] | None = None,
) -> dict:
    """Run a local journal and return its execution receipt after verified cleanup."""
    if mode not in ("2d", "2ddp", "3d", "3ddp") or type(cores) is not int or not 1 <= cores <= 1024:
        raise ValueError("Invalid solver mode or core count")
    if type(as_invoker) is not bool or (poll is not None and not callable(poll)):
        raise ValueError("Invalid process options")
    for seconds in (timeout_s, startup_s, stall_s):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("Fluent timeouts must be positive and finite")
    if os.name != "nt":
        raise RuntimeError("Native Fluent process containment requires Windows")
    try:
        exe = Path(exe).resolve(strict=True)
        directory = Path(directory).resolve(strict=True)
        journal = Path(journal)
        if journal.parent == Path("."):
            journal = directory / journal.name
        journal = journal.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Could not resolve Fluent execution paths: {exc}") from exc
    if not exe.is_file() or exe.suffix.lower() != ".exe":
        raise RuntimeError(f"Fluent executable must be a Windows .exe file: {exe}")
    if not directory.is_dir() or journal.parent != directory or not journal.is_file():
        raise RuntimeError("Fluent journal must be a file in the run directory")

    argv = [str(exe), mode, "-g", f"-t{cores}", "-i", journal.name]
    console_path = directory / "console.log"
    transcript = directory / "fluent.trn"
    receipt_path = directory / "execution.json"
    resource_path = directory / "resources.jsonl"
    if journal in (console_path, transcript, receipt_path, resource_path):
        raise RuntimeError("Fluent journal collides with a runtime artifact path")
    try:
        with _native_slot():
            _reject_external_sessions()
            for path in (console_path, transcript, receipt_path, resource_path):
                if os.path.lexists(path):
                    raise RuntimeError(f"Fluent execution artifact already exists: {path}")
            started = time.monotonic()
            job = None
            error = None
            try:
                with resource_path.open("x", encoding="utf-8") as resources:
                    preflight = check_resources(directory, double_pipe=double_pipe)
                    _sample(resources, (), time.monotonic() - started, phase="preflight", snapshot=preflight)
                    if not preflight["ok"]:
                        failures = [
                            _resource_failure(preflight, key, preflight["minimum_bytes"][key])
                            for key in preflight["failed"]
                        ]
                        raise RuntimeError("Fluent resource preflight failed: " + ", ".join(failures))

                    private_temp = tempfile.mkdtemp(prefix="fluent-temp-", dir=directory)
                    env = dict(os.environ, TEMP=private_temp, TMP=private_temp, ANSYSCL_BIND_TO_LOOPBACK="1")
                    if as_invoker:
                        env["__COMPAT_LAYER"] = (env.get("__COMPAT_LAYER", "") + " RunAsInvoker").strip()
                    with console_path.open("xb") as console:
                        job = _WindowsJob()
                        job.launch(argv, directory, _external_environment(env), console)
                        _supervise(job, console_path, transcript, resources, started, timeout_s, startup_s, stall_s, poll)
            except KeyboardInterrupt:
                error = "Fluent execution interrupted"
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            finally:
                cleanup_error = None
                returncode = None
                if job is not None:
                    try:
                        job.cleanup()
                        returncode = job.returncode()
                    except (Exception, KeyboardInterrupt) as exc:
                        cleanup_error = str(exc) or type(exc).__name__
                    finally:
                        job.close()
            if cleanup_error:
                cleanup_message = f"Fluent cleanup could not be verified ({cleanup_error})"
                error = f"{error}. {cleanup_message}" if error else cleanup_message
            root = job.root if job else None
            observed = sorted(job.observed) if job else []
            receipt = {
                "argv": argv,
                "elapsed_s": round(time.monotonic() - started, 3),
                "returncode": returncode,
                "root_pid": root.pid if root else None,
                "root_identity": asdict(root) if root else None,
                "observed_processes": [asdict(identity) for identity in observed],
                "cleanup_verified": job is not None and cleanup_error is None,
                "error": error,
            }
            with receipt_path.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, indent=2)
                stream.write("\n")
            if error:
                raise RuntimeError(error)
            return receipt
    except OSError as exc:
        raise RuntimeError(f"Fluent Windows execution failed: {exc}") from exc
