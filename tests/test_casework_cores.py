"""Core recommendations must not assume a particular development host or solver license."""

from types import SimpleNamespace

import psutil
import pytest
from auto_cfd_case import parser
from fluent_cfd.casework import support


@pytest.mark.parametrize(
    ("logical", "physical", "mask", "expected"),
    [
        (12, 6, 12, 5),
        (64, 32, 4, 3),
        (20, None, 10, 9),
        (4, 4, 1, 1),
        (2, 1, 0, 1),
        (4096, 2048, 4096, 1024),
    ],
)
def test_auto_cores_use_host_and_process_limits(monkeypatch, logical, physical, mask, expected):
    monkeypatch.setattr(
        psutil, "cpu_count", lambda logical=True, detected=logical: detected if logical else physical
    )
    monkeypatch.setattr(psutil, "Process", lambda: SimpleNamespace(cpu_affinity=lambda: list(range(mask))))
    assert support._available_cpus() == {
        "logical_cpus": logical,
        "physical_cores": physical,
        "affinity_cpus": mask or None,
        "recommended_cores": expected,
    }
    assert support.cores("auto") == expected
    assert support.cores("9") == 9


def test_optional_affinity_missing_cross_platform_and_resume(monkeypatch):
    def denied():
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: 24 if logical else 12)
    for process in (lambda: object(), denied):
        monkeypatch.setattr(psutil, "Process", process)
        assert support.cores("auto") == 11
        for args in (["plan", "--case", "a.cas.h5"], ["resume", "run"]):
            ns = parser().parse_args(["case", *args, "--output", "new", "--cores", "auto"])
            assert ns.cores == 11
