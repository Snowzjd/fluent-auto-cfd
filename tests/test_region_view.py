from copy import deepcopy
from html import escape
import re

import pytest

from fluent_cfd.diagnostics.region_view import render_regions


def _region(first, index, *, unit="K", count=3, volume=2e-9):
    low, high = (313.1500002, 318.5) if unit == "K" else (-.047, -.006)
    extreme = high if unit == "K" else low
    return {
        "first_cell_id": first, "extreme_cell_id": first, "extreme_cell_index": index,
        "cell_count": count, "volume_m3": volume, "bounds_m": {
            "x": [-.001, .001], "y": [.003, .011], "z": [-.03, .01],
        },
        "center_m": [0, .007, -.01], "extreme_cell_center_m": [-.0005, .004, -.015],
        "value_range": [low, high], "extreme_value": extreme,
    }


def _selection(rows, *, unit="K", cell_extra=0, volume_extra=0, component_extra=0, below_min=0):
    volume = sum(row["volume_m3"] for row in rows) + volume_extra
    return {
        "value_unit": unit, "selected_cell_count": sum(row["cell_count"] for row in rows) + cell_extra,
        "selected_volume_m3": volume, "selected_volume_fraction": volume / 1e-8,
        "component_count": len(rows) + component_extra,
        "components_meeting_min_cells": len(rows) + component_extra - below_min,
        "components_omitted_by_limit": component_extra - below_min,
        "regions": rows,
    }


def _data(*, reverse_only=False):
    record = {
        "schema": "fluent-auto-cfd/cell-regions-v1", "run_id": "archive",
        "source_status": "failed", "diagnostic_only": True, "verdict_changed": False,
        "iteration": 40, "failed_checks": ["energy_balance"], "cell_count": 20,
        "min_cells": 1, "max_regions_per_detection": 1,
        "thresholds": {"hotspot_k": None if reverse_only else 313.1500001,
                       "low_speed_m_s": None, "reverse_speed_m_s": .005 if reverse_only else None},
        "domains": {},
    }
    key, unit = ("reverse_axial", "m/s") if reverse_only else ("hotspot", "K")
    for role, zone_id, first, last, axis in (("hot", 4, 1, 10, "-z"), ("cold", 5, 11, 16, "+y"),
                                            ("solid", 7, 17, 20, None)):
        detections = {key: _selection([], unit=unit)}
        if role == "hot":
            detections[key] = _selection([_region(first, 0, unit=unit)], unit=unit,
                                         cell_extra=1, volume_extra=1e-9, component_extra=1)
        if role == "solid" and reverse_only:
            detections = {}
        record["domains"][role] = {
            "zone": f"test_{role}", "zone_id": zone_id, "cell_ids": [first, last],
            "domain_cell_count": last - first + 1, "domain_volume_m3": 1e-8, "axis": axis,
            "detections": detections,
        }
    return record


def test_hotspot_exact_threshold_status_projection_and_truncation():
    data = _data()
    before = deepcopy(data)

    html = render_regions(data)

    assert data == before
    assert '<html lang="zh-CN">' in html
    for expected in (
        "原始 G3 拒绝，未进入 G4", "原始验收结论保持不变", "energy_balance",
        "静温 T ≥ 313.1500001 K", "313.1500002 至 318.5",
        "2 个连通区", "1 个因区域数上限截断", "表内保留 1 个",
        "选中 4 个单元，体积 3e-09 m³，占本域体积 30%", "无单元满足此阈值",
        "体积重心 x / y / z (mm)", "首个 / 极值 CFF 单元 ID", "包围范围 (mm)",
        "低速区不能单独判定为死区", "出口回流须根据出口面通量判断",
        "横轴 z 为 -30 / 10 mm", "纵轴 y 为 3 / 11 mm", "比例尺 10 mm",
        'cx="311.000" cy="164.200"', "0 / 7 / -10", "-0.5 / 4 / -15",
    ):
        assert expected in html
    assert "https://" not in html and "<script" not in html
    assert 'id="boxes-hot-hotspot"' in html
    assert 'for="boxes-hot-hotspot"' in html
    assert re.findall(r'<circle\b', html) == ["<circle"]


def test_reverse_only_renders_signed_axes_and_no_solid_detection():
    data = _data(reverse_only=True)
    data.update(source_status="passed", failed_checks=[])
    cold = data["domains"]["cold"]
    cold["detections"]["reverse_axial"] = _selection([_region(11, 0, unit="m/s")], unit="m/s")

    html = render_regions(data)

    assert "原始 G3 通过，G4 独立复开复验通过" in html
    assert "逆轴区" in html
    assert "u·e &lt; −(0.005)" in html
    assert "-0.047 至 -0.006" in html
    assert "<code>+y</code>" in html and "<code>-z</code>" in html
    assert "重心的 y–z 正交投影" in html
    assert "当前启用的阈值适用于流体域" in html
    assert "热点" not in html


def test_empty_and_min_cell_filters_omit_charts_without_hiding_totals():
    data = _data()
    data["min_cells"] = 5
    data["domains"]["hot"]["detections"]["hotspot"] = _selection(
        [], cell_extra=4, volume_extra=3e-9, component_extra=2, below_min=2
    )
    html = render_regions(data)
    assert "选中 4 个单元" in html and "2 个低于单元数门槛" in html
    assert "没有区域达到最小单元数" in html and "无单元满足此阈值" in html
    assert "<svg" not in html


def test_projection_shows_five_largest_but_table_keeps_all():
    data = _data()
    data["max_regions_per_detection"] = 6
    regions = [_region(i, i-1, count=1, volume=1e-9) for i in range(1, 7)]
    data["domains"]["hot"]["detections"]["hotspot"] = _selection(regions)
    html = render_regions(data)
    assert len(re.findall(r'<circle\b', html)) == 5
    assert "按体积取前 5 个" in html and "表内保留 6 个" in html
    assert '<tr><th scope="row">6</th>' in html


def test_untrusted_labels_are_escaped_and_other_attributes_are_omitted():
    data = _data()
    content = '<img src=x onerror="alert(1)">&'
    data.update(run_id=content, failed_checks=[content], original_path="SECRET_MUST_NOT_APPEAR")
    data["domains"]["hot"]["zone"] = content
    html = render_regions(data)
    assert html.count(escape(content)) == 3
    assert "<img" not in html and "SECRET_MUST_NOT_APPEAR" not in html


@pytest.mark.parametrize(("edit", "message"), [
    (lambda d: d.update(diagnostic_only=1), "unchanged G3/G4"),
    (lambda d: d["thresholds"].update(hotspot_k=True), "Invalid number"),
    (lambda d: d["domains"]["hot"].update(axis="x"), "flow axis"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"].update(value_unit="Pa"), "detection units"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"].update(selected_volume_fraction=.5), "selected volume"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"].update(components_omitted_by_limit=0), "component counts"),
    (lambda d: d.update(cell_count=21), "partition"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"]["regions"][0].update(extreme_cell_index=20), "CFF cell numbering"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"]["regions"][0].update(center_m=[0, 0, 0]), "projected bounds"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"]["regions"][0].update(extreme_value=700), "inconsistent with the threshold"),
    (lambda d: d["domains"]["hot"]["detections"]["hotspot"]["regions"][0].update(volume_m3=float("nan")), "Invalid number"),
])
def test_inconsistent_plot_evidence_rejected(edit, message):
    data = _data()
    edit(data)
    with pytest.raises(ValueError, match=message):
        render_regions(data)


def test_zero_speed_threshold_is_evaluated_at_zero():
    data = _data(reverse_only=True)
    data["thresholds"].update(reverse_speed_m_s=None, low_speed_m_s=0)
    hot, cold = (data["domains"][role] for role in ("hot", "cold"))
    area = _region(1, 0, unit="m/s")
    area.update(value_range=[0, 0], extreme_value=0)
    hot["detections"] = {"low_speed": _selection([area], unit="m/s")}
    cold["detections"] = {"low_speed": _selection([], unit="m/s")}
    result = render_regions(data)
    assert "速度模 |u| ≤ 0 m/s" in result and "<td>0 至 0</td>" in result
    assert 'tabindex="0" aria-label="区域明细，可横向滚动"' in result