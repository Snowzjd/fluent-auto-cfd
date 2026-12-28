"""Stream verified review tables into the same Excel file as the monitor records."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from . import history, time_stats
from .storage import bound, read_json, signature

_LABELS = {
    **time_stats.FIELDS,
    "frame": "保存点",
    "iteration": "迭代号",
    "step": "物理步号",
    "time_s": "流动时间 (s)",
    "interval_s": "保存间隔 (s)",
    "observed_dt_s": "相邻步实测步长 (s)",
    "subdivisions": "区间细分数",
    "inner_limit": "内迭代上限",
    "inner": "内迭代上限",
    "pressure_relaxation": "压力松弛系数",
    "momentum_relaxation": "动量松弛系数",
    "pressure": "压力松弛系数",
    "momentum": "动量松弛系数",
    "pseudo_scale": "伪时间比例",
    "name": "计算段",
    "verdict": "处理结果",
    "reason": "原因",
    "completed": "实际完成数",
    "field": "物理量",
    "unit": "单位",
    "min": "最小值",
    "max": "最大值",
    "cells": "单元数",
    "zone_id": "面区编号",
    "zone": "面区名称",
    "phase": "相域",
    "kind": "面区类型",
    "faces": "面数",
    "source": "取值来源",
    "metric": "统计方式",
    "value": "所选统计量",
    "sum": "求和",
    "area_m2": "面积 (m²)",
    "length_m": "边长 (m)",
    "area_weighted_mean": "面积加权平均",
    "length_weighted_mean": "边长加权平均",
    "mass_weighted_mean": "质量加权平均（流率绝对值）",
    "positive_mass_weighted_mean": "正向质量加权平均",
    "negative_mass_weighted_mean": "负向质量加权平均",
    "flow_unit": "流量单位",
    "flow_direction": "流向约定",
    "flow_positive": "正向流量",
    "flow_negative": "负向流量（带符号）",
    "flow_net": "有符号净流量",
    "flow_positive_count": "正向面数",
    "flow_negative_count": "负向面数",
    "flow_zero_count": "零流量面数",
    "axis": "统计轴",
    "requested_from": "请求起点",
    "requested_to": "请求终点",
    "direction": "流向约定",
    "measure_key": "几何量单位",
    "measure": "面积或边长",
    "positive_rate": "正向流量大小",
    "negative_rate_abs": "负向流量大小",
    "net_signed_rate": "有符号净流量",
    "gross_rate": "双向流量绝对值之和",
    "positive_measure_fraction": "正向面积或边长占比",
    "negative_measure_fraction": "负向面积或边长占比",
    "zero_measure_fraction": "零流量面积或边长占比",
    "positive_count": "正向面数",
    "negative_count": "负向面数",
    "zero_count": "零流量面数",
    "positive_gross_fraction": "正向流量占比",
    "negative_gross_fraction": "负向流量占比",
    "net_near_zero": "净值接近零",
    "mass_tolerance": "净值数值容差",
    "face_id": "原始面号",
    "x_m": "面心 X (m)",
    "y_m": "面心 Y (m)",
    "z_m": "面心 Z (m)",
    "saved_frames": "保存点数",
    "positive_fraction": "正向保存点占比",
    "negative_fraction": "负向保存点占比",
    "adjacent_opposite_signs": "相邻保存点异号次数",
    "min_signed_rate": "最小有符号流量",
    "max_signed_rate": "最大有符号流量",
    "alpha_sum_error_max": "相分数和最大偏差",
    "vapor_fraction_weighted": "加权汽相体积分数",
    "weight": "加权方式",
    "interface_cells": "界面单元数",
    "alpha_jump_max": "相分数最大跳变",
    "fluid_volume_m3": "流体体积 (m³)",
    "liquid_mass_kg": "液相质量 (kg)",
    "vapor_mass_kg": "汽相质量 (kg)",
    "total_mass_kg": "两相总质量 (kg)",
    "phase_mass_discrepancy_kg": "相质量差异 (kg)",
    "mixture_mass_kg": "混合物质量 (kg)",
    "end_step_net_inflow_kg": "按步末值估算净流入 (kg)",
    "domain_storage_change_kg": "域内储量变化 (kg)",
    "storage_minus_inflow_kg": "储量变化减净流入 (kg)",
    "throughput_scale_kg": "通过量基准 (kg)",
    "normalized_difference": "归一化差异",
    "status": "复核状态",
    "tested_cells": "检查单元数",
    "exceed_count": "超差单元数",
    "max_abs_kg_m3_s": "最大绝对差 (kg/m³/s)",
    "max_ratio": "最大容差比",
    "worst_cell_id": "最大偏差单元号",
    "stored_at_worst_kg_m3_s": "原始场值 (kg/m³/s)",
    "compared_at_worst_kg_m3_s": "对照场值 (kg/m³/s)",
    "inward_faces": "流入面数",
    "outward_faces": "流出面数",
    "inward_area_fraction": "流入面积占比",
    "outward_area_fraction": "流出面积占比",
    "inward_kg_s": "流入 (kg/s)",
    "outward_kg_s": "流出 (kg/s)",
    "net_outward_kg_s": "净流出 (kg/s)",
    "reverse_faces": "反向面数",
    "reverse_kg_s": "反向流量 (kg/s)",
    "reverse_area_fraction": "反向面积占比",
    "phase_sum_max_abs_kg_s": "两相和最大绝对差 (kg/s)",
    "reverse_to_inlet": "反向流量与入口比",
    "matches_mass_kg_s": "总质量流量符合",
    "matches_liquid_kg_s": "液相流量符合",
    "matches_vapor_kg_s": "汽相流量符合",
}
for source, caption in [("native", "原始"), ("formula", "重构")]:
    for name, quantity in [
        ("evaporation", "蒸发"),
        ("condensation", "凝结"),
        ("net_evaporation", "净蒸发"),
    ]:
        _LABELS[f"{source}_{name}_kg_s"] = f"{caption}{quantity} (kg/s)"
_TEXT = {
    "zone",
    "name",
    "field",
    "kind",
    "phase",
    "frame",
    "unit",
    "flow_unit",
    "status",
    "source",
    "reason",
    "verdict",
    "metric",
    "measure_key",
    "direction",
    "flow_direction",
    "axis",
    "weight",
}
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?")


def _label(sheet, key):
    if key == "count":
        return "请求数" if sheet == "求解参数" else "面数"
    if sheet == "逐面流向" and key in ("positive_count", "negative_count", "zero_count"):
        return {"positive_count": "正向次数", "negative_count": "负向次数", "zero_count": "零流量次数"}[key]
    return _LABELS.get(key, key)


def _value(key, text):
    if text == "":
        return None
    if key == "metric":
        return history._LABELS.get(text, text)
    if key == "source":
        return {"native": "面原值", "c0": "C0 邻元", "c1": "C1 邻元"}.get(text, text)
    if key in ("flow_direction", "direction"):
        return {"inward_positive": "流入为正", "file_positive": "文件正向"}.get(text, text)
    if key == "measure_key":
        return {"area_m2": "m²", "length_m": "m"}.get(text, text)
    if key in _TEXT:
        return text
    if text in ("True", "False"):
        return "是" if text == "True" else "否"
    if not _NUMBER.fullmatch(text):
        return text
    if re.fullmatch(r"[+-]?\d+", text):
        # Excel represents numeric cells with at most 15 significant digits.
        return int(text) if len(text.lstrip("+-")) <= 15 else text
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite value in a verified review table")
    return value


@dataclass(frozen=True)
class Table:
    path: Path
    sheet: str
    digest: str
    prefix: tuple = ()

    def check(self):
        return signature(bound(self.path.parent, self.path.name), self.digest)

    def header(self):
        self.check()
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, strict=True), [])
        if not header or len(set(header)) != len(header):
            raise ValueError(f"Invalid review headings in {self.path.name}")
        return header

    def rows(self, head):
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != head:
                raise ValueError("Review table headings changed between sheets")
            for row in reader:
                yield [*self.prefix, *(_value(key, value) for key, value in zip(head, row, strict=True))]
        self.check()


class ReviewTables:
    """Only fixed outputs from the current, validated review may contribute sheets."""

    def __init__(self, root, opts, report_meta, phase, hist):
        self.tables = []

        def add(folder, manifest, name, sheet, prefix=()):
            sha = manifest["files"].get(name)
            if not isinstance(sha, str):
                raise ValueError(f"Missing review table: {name}")
            self.tables.append(Table(bound(root / folder, name), sheet, sha, prefix))

        for name, sheet in (
            ("checkpoints", "检查点"),
            ("controls", "求解参数"),
            ("field-ranges", "场值范围"),
        ):
            add("report", report_meta, name + ".csv", sheet)
        if phase:
            add("report", report_meta, "lee-sources.csv", "传质复核")
            add("report", report_meta, "port-directions.csv", "端口流向")
        if hist:
            receipt = bound(root / "history", "history.json")
            signature(receipt, hist["history_sha256"])
            meta = read_json(receipt)
            signature(receipt, hist["history_sha256"])
            add("history", meta, "history.csv", "面区历史")
            if opts.statistics:
                add("history", meta, "statistics.csv", "面区统计")
            if opts.directions:
                add("history", meta, "flow-directions.csv", "分向流量")
            if opts.track_faces:
                for i, zone in enumerate(hist["directions"]["zones"], 1):
                    add(
                        "history",
                        meta,
                        f"flow-{i:03d}-faces.csv",
                        "逐面流向",
                        (zone["zone_id"], zone["zone"], zone["phase"]),
                    )

    def metadata(self):
        return [
            {"sheet": t.sheet, "file": t.path.parent.name + "/" + t.path.name, "sha256": t.digest}
            for t in self.tables
        ]

    def sheets(self):
        for sheet, parts in groupby(self.tables, key=lambda t: t.sheet):
            tables = list(parts)
            head = tables[0].header()
            keys = ["zone_id", "zone", "phase", *head] if tables[0].prefix else head
            yield sheet, [_label(sheet, k) for k in keys], self._rows(tables, head)

    @staticmethod
    def _rows(tables, head):
        for table in tables:
            table.check()
            yield from table.rows(head)
