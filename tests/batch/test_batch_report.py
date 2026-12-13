from copy import deepcopy
import json
import re
import shutil
import subprocess

import pytest

from fluent_cfd.batch.report import render_comparison


_HOT = "hot.inlet_velocity_m_s"
_COLD = "cold.inlet_velocity_m_s"


def _metric(value, unit, *, reason=None, reference=1):
    return {
        "value": value, "unit": unit, "delta": value - reference if value is not None else None,
        "reference_value": reference, "relative_delta": (value - reference) / abs(reference) if value is not None and reference else None,
        "relative_status": "value_unavailable" if value is None else "available" if reference else "zero_reference",
        "unavailable_reason": reason,
    }


def _row(index, hot, cold):
    return {
        "row": index, "run_id": f"20261212T192000Z-{index:012x}", "case_sha256": f"{index:064x}",
        "inputs": {_HOT: hot, _COLD: cold}, "elapsed_s": 20.5 + index, "attempts": 1,
        "iteration": 400, "source": {"file": "source.json", "sha256": "a" * 64},
        "native_files": {"final.cas.h5": "b" * 64, "final.dat.h5": "c" * 64},
        "metrics": {
            "hot.dp_pa": _metric(index, "Pa"), "cold.dp_pa": _metric(index * 2, "Pa"),
            "hot.duty_w": _metric(index * 0.15, "W"), "cold.duty_w": _metric(index * 0.14, "W"),
            "hot.q_adv_w": _metric(index * 0.125, "W"),
            "hot.q_wall_w": _metric(index * -0.15, "W"), "cold.q_wall_w": _metric(index * 0.14, "W"),
            "balance.energy_error.global": _metric(.002, "1", reference=0),
            "balance.wall_mismatch.hot": _metric(.0692, "1"),
            "hot.nu_effective": _metric(None, "1", reason="missing_hydraulic_diameter"),
        },
    }


@pytest.fixture
def comparison():
    runs = [_row(8, .06, .06), _row(2, .04, .06), _row(5, .06, .04), _row(1, .04, .04)]
    return {
        "units": "SI", "runs": runs, "excluded": [], "reference_row": 1,
        "reference": {"index": 3, "run_id": runs[-1]["run_id"], "case_sha256": runs[-1]["case_sha256"]},
        "plan_sha256": "d" * 64, "mesh_sha256": "e" * 64, "solver_sha256": "f" * 64,
        "parameters": [{"field": name, "unit": "m/s", "lower": .04, "upper": .06} for name in (_HOT, _COLD)],
    }


def test_complete_two_speed_grid_renders_labelled_heatmaps_and_original_rows(comparison):
    original = deepcopy(comparison)
    html = render_comparison(comparison)
    assert comparison == original
    assert html.count('data-chart-mode="heatmap"') == 2
    assert "静压降 (Pa)" in html and "壁面换热量 (W)" in html
    assert "热侧入口速度 (m/s)" in html and "冷侧入口速度 (m/s)" in html
    assert "原生 G3" in html and "G4 独立复开复验" in html
    assert "缺少水力直径 Dh" in html and "6.92%" in html and "参考值为零" in html
    assert "壁面换热量减焓差显热：热侧 0.025 W；冷侧未定义。" in html
    assert re.findall(r'<tr data-row="(\d+)"', html) == ["1", "2", "5", "8"]
    assert 'href="#case-1"' in html and 'id="case-1"' in html
    assert comparison["mesh_sha256"] in html and comparison["reference"]["case_sha256"] in html


def test_exclusions_or_irregular_or_duplicate_factor_points_use_scatter(comparison):
    comparison["excluded"] = [{"row": 3, "id": "case-0003-bbbbbbbbbbbb", "status": "failed", "elapsed_s": 4, "metrics": {}}]
    html = render_comparison(comparison)
    assert html.count('data-chart-mode="scatter"') == 2
    assert 'data-row="3" data-state="excluded"' in html
    assert "该行不参与图表" in html
    assert "无插值" in html
    comparison["excluded"] = []
    comparison["runs"][0]["inputs"][_HOT] = .07
    assert render_comparison(comparison).count('data-chart-mode="scatter"') == 2
    comparison["runs"][0]["inputs"] = comparison["runs"][1]["inputs"].copy()
    assert render_comparison(comparison).count('data-chart-mode="scatter"') == 2


def test_wrong_unit_nonfinite_and_undefined_values_remain_visible(comparison):
    row = comparison["runs"][0]
    row["metrics"]["hot.dp_pa"]["unit"] = "kPa"
    row["metrics"]["hot.duty_w"]["value"] = float("nan")
    row["metrics"]["cold.dp_pa"]["value"] = True
    row["metrics"].pop("hot.q_wall_w")
    html = render_comparison(comparison)
    assert "单位不一致" in html and "无效数值" in html and "缺项" in html
    assert "NaN" not in html and "kPa" not in html
    assert html.count('data-chart-mode="scatter"') == 2


def test_report_does_not_embed_untrusted_markup_or_machine_paths(comparison):
    marker = '<img src="http://bad.invalid/x" onerror="steal()">'
    for position in (comparison, comparison["runs"][0], comparison["runs"][0]["source"]):
        position["directory"] = r"C:\Users\User\Private\batch"
        position["notes"] = marker
    comparison["runs"][0]["run_id"] = marker
    comparison["runs"][0]["source"]["file"] = "file:///private/key"
    comparison["runs"][0]["metrics"]["hot.nu_effective"]["unavailable_reason"] = marker
    comparison["excluded"] = [{"row": 50, "id": marker, "status": marker}]
    html = render_comparison(comparison)
    assert marker not in html and "steal" not in html and "bad.invalid" not in html
    assert "Private" not in html and "private/key" not in html
    assert len(re.findall(r"<script\b", html)) == 1 and "<script src=" not in html
    assert "未提供或无效" in html


def test_reference_and_row_identity_require_valid_structure(comparison):
    comparison["runs"][0]["row"] = 1
    with pytest.raises(ValueError, match="重复"):
        render_comparison(comparison)
    comparison["runs"][0]["row"] = 8
    comparison["reference_row"] = 12
    with pytest.raises(ValueError, match="参考行"):
        render_comparison(comparison)


def test_inline_controls_sort_filter_and_navigate(comparison, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is optional for testing the inline browser controls")
    comparison["excluded"] = [{"row": 3, "id": "case-0003-bbbbbbbbbbbb", "status": "failed"}]
    html = render_comparison(comparison)
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    attrs = [
        {**dict(re.findall(r'data-([a-z]+)="([^"]*)"', text)), "label": row}
        for text, row in re.findall(r'<tr (data-row="[^"]+"[^>]*)>(.*?)</tr>', html, re.S)
    ]
    wrapper = """
const assert=require('node:assert/strict');
const input=(value='')=>({value,listen:{},addEventListener(event,cb){this.listen[event]=cb}});
const search=input(),filter=input('all'),sort=input('row'),counter={},detail={scrollIntoView(){this.scrolled=true}};
const initial=JSON.parse(process.argv[2]).map(item=>({dataset:item,textContent:item.label}));
const body={rows:initial.slice(),appendChild(row){this.rows=this.rows.filter(v=>v!==row);this.rows.push(row)}};
global.document={querySelector(key){return {'#cases tbody':body,'#query':search,'#status':filter,'#sort':sort,'#visible':counter}[key]},
getElementById(key){return key==='case-5'?detail:null}};
global.location={hash:''};
global.window={listen:{},addEventListener(event,cb){this.listen[event]=cb}};
""" + script + """
assert.deepEqual(body.rows.map(r=>r.dataset.row),['1','2','3','5','8']);
sort.value='elapsed';sort.listen.change();
assert.deepEqual(body.rows.map(r=>r.dataset.row),['8','5','2','1','3']);
filter.value='excluded';filter.listen.change();
assert.deepEqual(body.rows.filter(r=>!r.hidden).map(r=>r.dataset.row),['3']);
filter.value='all';search.value='#5';search.listen.input();
assert.deepEqual(body.rows.filter(r=>!r.hidden).map(r=>r.dataset.row),['5']);
location.hash='#case-5';window.listen.hashchange();
assert.equal(detail.open,true);
assert.equal(counter.textContent,'显示 1 / 5 行');
"""
    source = tmp_path / "check-report.js"
    source.write_text(wrapper, encoding="utf-8")
    subprocess.run([node, str(source), json.dumps(attrs, ensure_ascii=False)], check=True, timeout=10)
