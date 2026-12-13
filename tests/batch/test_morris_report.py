from copy import deepcopy
from html import escape
import re

import pytest

from fluent_cfd.batch.morris_report import render_sensitivity
from fluent_cfd.batch.parameters import Parameter
from fluent_cfd.batch.sensitivity import morris_analysis, morris_design


VELOCITY = "hot.inlet_velocity_m_s"
PRESSURE = "cold.outlet_gauge_pressure_pa"


def _results(*, dimension=2, zero=False):
    parameters = [Parameter(field=VELOCITY, unit="m/s", lower=1, upper=8)]
    if dimension == 2:
        parameters.append(Parameter(field=PRESSURE, unit="Pa", lower=0, upper=14))
    design = morris_design(parameters, trajectories=2, levels=8, seed=42)
    observations = [
        {
            "trajectory": point["trajectory"],
            "point": point["point"],
            "parameters": point["parameters"],
            "value": 0 if zero else -2 * point["parameters"][VELOCITY] + 3 * point["parameters"].get(PRESSURE, 0),
        }
        for point in design["points"]
    ]
    effects = morris_analysis(design, observations, output_unit="W")
    effects.update(
        metric="hot.duty_w",
        plan_sha256="a" * 64,
        run_ids=[f"20261212T192000Z-{i:012x}" for i, _ in enumerate(observations)],
    )
    return effects


def test_report_shows_normalized_ranking_si_values_and_provenance():
    effects = _results()
    original = deepcopy(effects)
    html = render_sensitivity(effects)

    assert effects == original
    assert html.startswith('<!DOCTYPE html>\n<html lang="zh-CN">')
    assert '<meta charset="utf-8">' in html
    assert html.index(PRESSURE) < html.index(VELOCITY)
    for expected in (
        "2 个参数，2 条轨迹，每条 3 个点，共 6 个设计点和运行，得到 4 个基本效应",
        "每单位归一化输入 (W)", "每单位 SI 输入", "W / (m/s)", "W / (Pa)",
        "μ", "μ*", "σ", "Δy / Δu", "Δy / Δx", "软件回归样本", "网格独立性",
        "hot.duty_w", effects["plan_sha256"], effects["design_sha256"],
        '<td class="num">-14</td>', '<td class="num">-2</td>',
        '<td class="num">42<span class="bar"',
    ):
        assert expected in html
    assert len(re.findall(r"轨迹 \d+</summary>", html)) == 2
    for data in effects["parameters"].values():
        for item in data["elementary_effects"]:
            start = item["from_point"]
            before = effects["run_ids"][3 * item["trajectory"] + start]
            after = effects["run_ids"][3 * item["trajectory"] + start + 1]
            assert re.search(fr"<tr><th scope=\"row\">{start} → {start + 1}</th>.*?{before}.*?{after}.*?</tr>", html)
    assert "<script" not in html and "src=" not in html


def test_one_parameter_zero_response_draws_zero_width_and_preserves_zero():
    html = render_sensitivity(_results(dimension=1, zero=True))

    assert "1 个参数，2 条轨迹，每条 2 个点，共 4 个设计点和运行，得到 2 个基本效应" in html
    assert 'style="width:0.00000%"' in html
    assert '<td class="num">0</td>' in html
    assert '<td class="num">-0</td>' not in html
    assert "NaN" not in html
    assert PRESSURE not in html


def test_untrusted_text_is_escaped_in_metadata_summary_and_trajectory():
    effects = _results(dimension=1)
    marker = '<img src="x" onerror="alert(1)"> &'
    effects.update(metric=marker, output_unit=marker, notes="PRIVATE OUTPUT PATH")
    effects["parameters"][marker] = effects["parameters"].pop(VELOCITY)
    effects["parameters"][marker]["input_unit"] = marker

    html = render_sensitivity(effects)

    assert escape(marker) in html
    assert marker not in html and "<img" not in html
    assert "PRIVATE OUTPUT PATH" not in html


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("method", "sobol", "Morris OAT"),
        ("trajectories", True, "two trajectories"),
        ("delta_normalized", 0, "normalized step"),
        ("design_sha256", "xyz", "SHA-256"),
        ("run_ids", [], "unique run ID"),
        ("parameters", {}, "one parameter"),
    ],
)
def test_malformed_effect_document_fails_clearly(field, value, message):
    effects = _results()
    effects[field] = value
    with pytest.raises(ValueError, match=message):
        render_sensitivity(effects)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "123", 10**500])
def test_invalid_numeric_statistic_fails_clearly(value):
    effects = _results()
    effects["parameters"][VELOCITY]["per_si_unit"]["mu"] = value
    with pytest.raises(ValueError, match="finite number"):
        render_sensitivity(effects)


def test_malformed_trajectory_cannot_be_mapped_to_another_run():
    effects = _results()
    first = effects["parameters"][VELOCITY]["elementary_effects"][0]
    second = effects["parameters"][PRESSURE]["elementary_effects"][0]
    second.update(from_point=first["from_point"], to_point=first["to_point"])
    with pytest.raises(ValueError, match="unique consecutive point pairs"):
        render_sensitivity(effects)
