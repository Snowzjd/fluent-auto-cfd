"""Repeated input prompts are never progress, even in a growing log."""

from io import StringIO
from time import monotonic
from types import SimpleNamespace

import pytest

from fluent_cfd import runtime


@pytest.mark.parametrize("where", ["console.log", "fluent.trn"])
@pytest.mark.parametrize("prompt", [
    "new method [none] 'none' unknown -- enter choice again.",
    "Change Saturation Temperature? [no] Please answer y[es] or n[o].",
])
def test_prompt_loop_before_timeout(tmp_path, where, prompt):
    job = SimpleNamespace(member_pids=lambda: (), members=lambda pids: (), returncode=lambda: None)
    (tmp_path / where).write_bytes(((prompt + "\r\nmethods: (one two three)\r\n") * 12).encode("ascii"))
    with pytest.raises(RuntimeError, match="interactive prompt"):
        runtime._supervise(
            job, tmp_path / "console.log", tmp_path / "fluent.trn",
            StringIO(), monotonic(), 3, 3, 3,
        )


def test_no_alert_on_repeated_normal_iterations_or_old_prompt(tmp_path):
    path = tmp_path / "console.log"
    prior = b"unknown -- enter choice again.\r\n"
    normal = b"Flow time = 1e-05s, time step = 1\r\n"
    path.write_bytes(prior * 10 + normal * 1000 + prior * 2)
    runtime._check_tui_tail(path, path.stat().st_size)
    runtime._check_tui_tail(tmp_path / "rotated", 2048)
