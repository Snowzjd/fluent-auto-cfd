from pathlib import Path

import pytest

from fluent_cfd.checks import audit_initial, verify_read_pair
from fluent_cfd.adapters import v221


def _evidence(folder: Path, pair: str):
    return f"""> /file/read-case-data "../{pair}.cas.h5"Fast-loading "hdfio.bin"
Done.
Reading from HOST:"{folder}/{pair}.cas.h5" in NODE0 mode ...
  Reading mesh ...
Done.
Reading from HOST:"{folder}/{pair}.dat.h5" in NODE0 mode ...
  Reading results.
Parallel variables...
Done.
> /exit
"""


@pytest.mark.parametrize("stage,pair", (("solve", "setup/initial"), ("reopen", "results/final")))
def test_native_read_is_bound_to_one_pair(tmp_path, stage, pair):
    original = _evidence(tmp_path, pair)
    verify_read_pair(tmp_path, stage, original)
    for bad in (original.replace("Reading results.", "Reading failed."),
                original.replace("Reading mesh ...", ""),
                original.replace(".dat.h5", "2.dat.h5"),
                original.replace(str(tmp_path), str(tmp_path / "foreign")),
                original.replace("/exit", "/solve/initialize/initialize-flow"),
                original.replace("/exit", "/solve/patch tube_wall () temperature 400"),
                original + original):
        with pytest.raises(ValueError):
            verify_read_pair(tmp_path, stage, bad)


def _initial_log():
    lines = []
    for cmd in v221.setup_journal().splitlines():
        lines.append("> " + cmd)
        if cmd.startswith("/report/volume-integrals/"):
            if "temperature" in cmd:
                lines.extend(["tube_wall 303.15", "inner_fluid 313.15", "annulus_fluid 293.15"])
            else:
                lines.extend(["inner_fluid 0", "annulus_fluid 0"])
    return "\n".join(lines)


def test_zero_initial_state_must_be_observed():
    text = _initial_log()
    assert audit_initial(text)["speed_max_m_s"] == 0
    for changed in (text.replace("inner_fluid 0", "inner_fluid 0.003", 1),
                    text.replace("pressure 0", "pressure 100"),
                    text.replace("x-velocity 0", "x-velocity 1"),
                    text.replace("annulus_fluid 293.15", "annulus_fluid 300"),
                    text + "\n> /solve/iterate 1"):
        with pytest.raises(ValueError):
            audit_initial(changed)
