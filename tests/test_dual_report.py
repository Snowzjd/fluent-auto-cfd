"""Dual-unit storage readings are traceable in the transient report."""
from decimal import Decimal
import json
from math import ulp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from fluent_cfd.post import report
from fluent_cfd.post.report_verification import verify_report
from fluent_cfd.post.transient_view import render_thermometry, terminal_thermometry


def test_terminal_view_distinguishes_native_bulk_readings_from_storage_input():
    sample = {"step": 12, "hot_t_bulk": 303.15, "cold_t_bulk": 273.15, "solid_t_bulk": 269.15,
              "bulk_c_hot": 30.000004, "bulk_c_cold": 0., "bulk_c_solid": -4.0000002}
    run = SimpleNamespace(
        case=SimpleNamespace(control=SimpleNamespace(mode="transient", bulk_temperature_readback="kelvin-celsius")),
        samples=[{"step": 11}, sample],
    )
    result = terminal_thermometry(run)
    assert result["step"] == 12
    assert result["domains"]["hot"] == {
        "native_k": 303.15, "native_c": 30.000004, "storage_temperature_k": 303.150004,
        "storage_uncertainty_k": 5e-7 + 2 * ulp(303.150004),
    }
    assert result["domains"]["cold"]["storage_uncertainty_k"] == 2 * ulp(273.15)
    assert result["domains"]["solid"]["storage_temperature_k"] == 269.1499998
    html = render_thermometry(result, report._table)
    assert "<td>30.000004</td><td>303.150004</td>" in html
    assert "<td>-4.0000002</td><td>269.1499998</td>" in html
    assert "沿用算例配置" in html and "温度精度界 / K" in html


@pytest.mark.parametrize(("mode", "readback"), [("transient", "kelvin"), ("steady", "kelvin-celsius")])
def test_legacy_report_view_adds_no_markup(mode, readback):
    control = SimpleNamespace(mode=mode, bulk_temperature_readback=readback)
    run = SimpleNamespace(case=SimpleNamespace(control=control), samples=[])
    assert terminal_thermometry(run) is None
    assert render_thermometry(None, report._table) == ""


def test_dual_report_rebuilds_from_native_terminal_data():
    source = os.getenv("FLUENT_CFD_DUAL_REPORT_RUN")
    if not source:
        pytest.skip("Set FLUENT_CFD_DUAL_REPORT_RUN to a sealed dual-unit run")
    with TemporaryDirectory(prefix="fluent-dual-report-test-") as temporary:
        target = Path(temporary) / "report"
        assert report.generate(Path(source), target)["accepted"]
        analysis = json.loads((target / "analysis.json").read_bytes())
        native = json.loads((target / "native-reports.json").read_bytes())["solve"]
        view = analysis["terminal_thermometry"]
        assert view["step"] == native["state"]["step"]
        assert set(view["domains"]) == {"hot", "cold", "solid"}
        for domain, row in view["domains"].items():
            assert row["native_k"] == native["fields"][domain + "_t_bulk"]["value"]
            assert row["native_c"] == native["fields"]["bulk_c_" + domain]["value"]
            celsius = Decimal(native["fields"]["bulk_c_" + domain]["raw_value"])
            expected = float(celsius + Decimal("273.15"))
            quantum = Decimal(5).scaleb(celsius.adjusted() - 8) if celsius else Decimal(0)
            assert row["storage_temperature_k"] == expected
            assert row["storage_uncertainty_k"] == float(quantum) + 2 * ulp(expected)
        html = (target / "report.html").read_text(encoding="utf-8")
        assert "末步蓄热温度 · 双温标读数" in html
        assert verify_report(source, target)["verified"]


def test_historical_kelvin_report_rebuilds_byte_for_byte():
    source, original = (os.getenv("FLUENT_CFD_" + key) for key in ("WINDOW_RUN", "WINDOW_REPORT"))
    if not source or not original:
        pytest.skip("Set FLUENT_CFD_WINDOW_RUN and FLUENT_CFD_WINDOW_REPORT to the retained Kelvin report pair")
    with TemporaryDirectory(prefix="fluent-kelvin-report-test-") as temporary:
        target = Path(temporary) / "report"
        original_path = Path(original)
        manifest = json.loads((original_path / "report-manifest.json").read_bytes())
        assert report.generate(Path(source), target, cells="cell-audit.json" in manifest["files"])["accepted"]
        assert sorted(file.name for file in target.iterdir()) == sorted(file.name for file in original_path.iterdir())
        for path in target.iterdir():
            assert path.read_bytes() == (original_path / path.name).read_bytes(), path.name

