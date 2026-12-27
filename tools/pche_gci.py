"""Replay PCHE evidence and calculate a three-grid spatial sensitivity estimate."""

from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    _skill = _root / "fluent-auto-cfd" if (_root / "fluent-auto-cfd/scripts").is_dir() else _root
    sys.path.insert(0, str(_skill / "scripts"))

from fluent_cfd.integrations.gci import _LEVELS, _checked_path, _number, _sha, verified_uniform_observations
from fluent_cfd.integrations.refinement import read_uniform_triad


REPORT_SCHEMA = "pche-uniform-gci-analysis/v1"
_REPORT_JSON = "analysis.json"
_REPORT_HTML = "report.html"
_FACTOR = 1.25
_NOISE_MULTIPLE = 10
_CELIK_DOI = "10.1115/1.2960953"
_STATUS = {
    "computed": "单调序列，已计算条件性 GCI",
    "exact_zero_grid_difference": "至少一对相邻网格结果完全相同",
    "near_zero_grid_difference": "相邻网格差低于显示解析度或复开差",
    "iterative_variation_unresolved": "迭代稳定窗波动相对网格差过大",
    "oscillatory": "相邻网格差异符号交替",
    "no_positive_order": "单调序列无法拟合可辨识的正阶误差模型",
    "near_zero_reference": "归一化参考值近零或跨零",
    "numerical_anomaly": "外推式数值异常",
}


def _value(mapping, name):
    return _number(mapping[name], name)


def _order(a, b, target):
    """Fit the unique p>0 for a single signed C*h**p error term.

    With a=ln(r21) and b=ln(r32), the log ratio of differences is
    b*p + ln(1-exp(-b*p)) - ln(1-exp(-a*p)). The derivative is
    b/(1-exp(-bp)) - a/(exp(ap)-1) > 1/p - 1/p, so bisection suffices.
    """
    limit = math.log(b / a)
    if target - limit <= 64 * math.ulp(max(abs(target), abs(limit), 1.0)):
        return None
    if a == b:
        return target / a

    def error(p):
        return b * p + math.log(-math.expm1(-b * p)) - math.log(-math.expm1(-a * p)) - target

    lower, upper = 0.0, max(1.0, target / b)
    for _ in range(1024):
        if error(upper) >= 0:
            break
        upper *= 2
        if not math.isfinite(upper):
            raise ArithmeticError("Could not bracket a finite positive apparent order")
    else:
        raise ArithmeticError("Could not bracket the apparent order")
    for _ in range(100):
        middle = (lower + upper) / 2
        if error(middle) < 0:
            lower = middle
        else:
            upper = middle
    order = (lower + upper) / 2
    if abs(error(order)) > 1e-10:
        raise ArithmeticError("The solved apparent order did not satisfy the error-ratio equation")
    return order


def _error_term(difference, scaled_order):
    # Avoid overflow in expm1 at high p and cancellation at small p.
    return difference * math.exp(-scaled_order) / -math.expm1(-scaled_order)


def sensitivity(values, resolution, r21, r32):
    """Return conditional Richardson/Celik estimates for one replayed observable."""
    fine, medium, coarse = (_value(values, level) for level in _LEVELS)
    a, b = (math.log(_number(value, "refinement ratio")) for value in (r21, r32))
    if min(a, b) <= 0:
        raise ValueError("Refinement ratios must exceed one")

    def bounds(field):
        seq = [_value(resolution[level], field) for level in _LEVELS]
        if min(seq) < 0:
            raise ValueError("Noise evidence must be nonnegative")
        return seq

    uncertainty = bounds("display_rounding_abs")
    g4_difference = bounds("g4_difference_abs")
    iteration = bounds("tail_variation_from_final_abs")
    e21, e32 = medium - fine, coarse - medium
    absolute = [abs(e21), abs(e32)]
    scale = max(abs(fine), abs(medium), abs(coarse))
    floating_point_floor = 64 * math.ulp(scale)
    paired = lambda entries: (entries[0] + entries[1], entries[1] + entries[2])
    resolution_limit = [max(native + reopened, floating_point_floor)
                        for native, reopened in zip(paired(uncertainty), paired(g4_difference))]
    iteration_limit = [_NOISE_MULTIPLE * spread for spread in paired(iteration)]
    reference_limit = [max(native + reopened + spread, floating_point_floor)
                       for native, reopened, spread in zip(uncertainty, g4_difference, iteration)]
    signed = (e21 > 0) == (e32 > 0)
    result = {
        "values": values, "resolution": resolution,
        "epsilon_21": e21 if math.isfinite(e21) else None, "epsilon_32": e32 if math.isfinite(e32) else None,
        "absolute_difference_21": absolute[0] if math.isfinite(absolute[0]) else None,
        "absolute_difference_32": absolute[1] if math.isfinite(absolute[1]) else None,
        "difference_sign_pattern": "same_sign" if signed else "alternating_sign",
        "difference_resolution_abs": dict(zip(("21", "32"), resolution_limit)),
        "iteration_screen_abs": dict(zip(("21", "32"), iteration_limit)),
        "classification": None, "apparent_order_p": None,
        "richardson_extrapolated": None, "extrapolated_relative_error_21_fraction": None,
        "fine_absolute_extrapolation_error": None,
        "relative_error_21_fraction": None, "relative_error_32_fraction": None,
        "gci_fine_21_fraction": None, "gci_medium_32_fraction": None, "asymptotic_ratio": None,
    }
    if not all(math.isfinite(value) for value in (*absolute, *resolution_limit, *iteration_limit, *reference_limit)):
        return {**result, "classification": "numerical_anomaly",
                "difference_resolution_abs": None, "iteration_screen_abs": None}

    def relative(numerator, reference, floor):
        if abs(reference) <= floor:
            return None
        value = numerator / abs(reference)
        return value if math.isfinite(value) else None

    result["relative_error_21_fraction"] = relative(absolute[0], fine, reference_limit[0])
    result["relative_error_32_fraction"] = relative(absolute[1], medium, reference_limit[1])
    if min(absolute) == 0:
        return {**result, "classification": "exact_zero_grid_difference", "difference_sign_pattern": "zero_difference"}
    if any(delta <= limit for delta, limit in zip(absolute, resolution_limit)):
        return {**result, "classification": "near_zero_grid_difference"}
    if not signed:
        return {**result, "classification": "oscillatory"}
    if any(delta < limit for delta, limit in zip(absolute, iteration_limit)):
        return {**result, "classification": "iterative_variation_unresolved"}

    try:
        p = _order(a, b, math.log(absolute[1]) - math.log(absolute[0]))
        if p is None:
            return {**result, "classification": "no_positive_order"}
        fine_correction = _error_term(e21, p * a)
        medium_correction = _error_term(e32, p * b)
        extrapolated = fine - fine_correction
        if (not all(math.isfinite(x) for x in (p, fine_correction, medium_correction, extrapolated))
                or 0 in (fine_correction, medium_correction)):
            raise ArithmeticError("Unrepresentable Richardson correction")
        result.update(apparent_order_p=p, richardson_extrapolated=extrapolated,
                      fine_absolute_extrapolation_error=abs(fine_correction))
        if ((fine > 0) != (medium > 0) or (fine > 0) != (extrapolated > 0)
                or abs(extrapolated) <= max(reference_limit)
                or None in (result["relative_error_21_fraction"], result["relative_error_32_fraction"])):
            return {**result, "classification": "near_zero_reference"}

        fine_gci = relative(_FACTOR * abs(fine_correction), fine, reference_limit[0])
        medium_gci = relative(_FACTOR * abs(medium_correction), medium, reference_limit[1])
        extrapolation_error = relative(abs(fine_correction), extrapolated, max(reference_limit))
        if not all(value is not None and value > 0 for value in (fine_gci, medium_gci, extrapolation_error)):
            raise ArithmeticError("Unrepresentable relative error or GCI")
        asymptotic_ratio = math.exp(math.log(medium_gci) - math.log(fine_gci) - p * a)
        if not math.isfinite(asymptotic_ratio) or asymptotic_ratio <= 0:
            raise ArithmeticError("Unrepresentable asymptotic ratio")
    except (ArithmeticError, ValueError):
        return {**result, "classification": "numerical_anomaly"}
    return {**result, "classification": "computed", "gci_fine_21_fraction": fine_gci,
            "gci_medium_32_fraction": medium_gci, "asymptotic_ratio": asymptotic_ratio,
            "extrapolated_relative_error_21_fraction": extrapolation_error}


def inspect(triad_path):
    data, confirm = read_uniform_triad(triad_path)
    confirm()
    return {**data, "status": "mesh_measurements_verified", "gci_calculated": False,
            "solver_replayed": False, "solver_started": False}


def report(triad, runs, handoff, observations_sha):
    bound, receipts = verified_uniform_observations(triad, runs, handoff, expected_sha256=observations_sha)
    grids = {level: row["grid_measurements"] for level, row in receipts.items()}
    fine, medium, coarse = (grids[level]["h_m"] for level in _LEVELS)
    r21, r32 = medium / fine, coarse / medium
    metrics = {}
    for name in bound["metric_names"]:
        values = {level: row["metrics"][name] for level, row in receipts.items()}
        resolution = {level: row["metric_resolution"][name] for level, row in receipts.items()}
        metrics[name] = {"unit": receipts["fine"]["units"][name], **sensitivity(values, resolution, r21, r32)}
    native = {}
    for level, row in receipts.items():
        native[level] = {
            "run_id": row["provenance"]["run_id"], "run_manifest_sha256": row["provenance"]["run_manifest_sha256"],
            "case_sha256": row["provenance"]["case_sha256"], "evidence_sha256": row["provenance"]["evidence_sha256"],
            "iteration": row["provenance"]["iteration"], "mesh_readback": row["fluent_mesh_readback"],
            "solver_receipt_sha256": bound["grids"][level]["solver_receipt"]["sha256"],
        }
    common = receipts["fine"]["provenance"]
    return {
        "schema": REPORT_SCHEMA, "status": "sensitivity_evaluated",
        "gci_calculated": any(row["classification"] == "computed" for row in metrics.values()),
        "solver_started": False, "mesh_independence_claimed": False,
        "source": {"observations_sha256": bound["observations_sha256"],
                   "triad_manifest_sha256": bound["triad_manifest_sha256"], "metric_origin": "solver_verified",
                   "icad": common["icad"], "solver_version": common["solver_version"],
                   "solver_sha256": common["solver_sha256"], "configuration": common["configuration"],
                   "native_run_evidence": native},
        "method": {"reference_doi": _CELIK_DOI, "dimension": 3,
                   "characteristic_size": "h_i=(V_i/N_i)^(1/3), full fluid-fluid-solid volume",
                   "model": "Single signed error term C*h^p; monotonic grids with identifiable p > 0",
                   "safety_factor": _FACTOR, "r21": r21, "r32": r32,
                   "directional_refinement": common["refinement_pairs"],
                   "refinement_ratios_above_1p3": min(r21, r32) > 1.3,
                   "iteration_to_adjacent_grid_difference": 1 / _NOISE_MULTIPLE,
                   "convergence_scope": "Grid sensitivity only. GCI is conditional on the three-grid model."},
        "grids": grids, "metrics": metrics,
    }


def render_html(data):
    def display(value, factor=1):
        return "—" if value is None else escape(f"{value * factor:.8g}")

    def cells(values):
        return "".join(f"<td>{value}</td>" for value in values)

    labels = {"fine": "细", "medium": "中", "coarse": "粗"}
    grid_rows, metric_rows, spacing_rows, details = [], [], [], []
    for level, row in data["grids"].items():
        native = data["source"]["native_run_evidence"][level]
        readback = native["mesh_readback"]
        thickness = [distance for walls in row["first_hex_wall_normal_thickness_m"].values()
                     for distance in walls.values()]
        grid_rows.append("<tr>" + cells([
            labels[level], str(row["cell_count"]), str(row["cells_by_domain"]["hot_fluid"]),
            str(row["cells_by_domain"]["cold_fluid"]), str(row["cells_by_domain"]["solid_wall"]),
            display(row["h_m"], 1e6), display(min(thickness), 1e6), display(max(thickness), 1e6),
            display(readback["minimum_orthogonal_quality"]), display(readback["maximum_equivolume_skew"]),
            display(readback["maximum_aspect_ratio"]), escape(native["run_id"]),
        ]) + "</tr>")
        for axis, rows in row["native_spacing"].items():
            for part in rows:
                lo, hi = part["interval_m"]
                spacing_rows.append("<tr>" + cells([
                    labels[level], escape(axis), f"{display(lo, 1e3)}–{display(hi, 1e3)}",
                    str(part["divisions"]), display(part["mean_m"], 1e6),
                ]) + "</tr>")
        details.append(f"<li>{labels[level]}档输入网格 <code>{escape(row['mesh_sha256'])}</code></li>")
    for name, row in data["metrics"].items():
        metric_rows.append("<tr>" + cells([
            escape(name), escape(row["unit"]), _STATUS[row["classification"]],
            *(display(row["values"][level]) for level in _LEVELS),
            display(row["absolute_difference_21"]), display(row["absolute_difference_32"]),
            display(row["apparent_order_p"]), display(row["richardson_extrapolated"]),
            display(row["relative_error_21_fraction"], 100), display(row["relative_error_32_fraction"], 100),
            display(row["gci_fine_21_fraction"], 100), display(row["gci_medium_32_fraction"], 100),
        ]) + "</tr>")
    source, method = data["source"], data["method"]
    empirical = "两对总体细化比均大于 1.3。" if method["refinement_ratios_above_1p3"] else "至少一对总体细化比未超过 1.3。"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCHE 三档网格敏感性</title><style>
*{{box-sizing:border-box}}body{{max-width:1400px;margin:3rem auto;padding:0 1rem;font:16px/1.65
"Microsoft YaHei",system-ui,sans-serif;color:#182636;background:#f4f7fa}}h1,h2{{line-height:1.2}}
h1{{font-size:2rem}}h2{{font-size:1.25rem;margin-top:2rem}}.scroll{{overflow:auto;border:1px solid #cbd6e0;border-radius:.4rem}}
table{{border-collapse:collapse;width:100%;background:#fff}}th,td{{padding:.5rem .7rem;border-bottom:1px solid #d9e2e9;
text-align:left;white-space:nowrap}}th{{background:#e1edf5}}tbody tr:nth-child(even){{background:#f2f6f9}}
code{{overflow-wrap:anywhere}}summary{{cursor:pointer}}li{{margin-bottom:.4rem}}
</style></head><body>
<h1>PCHE 三档网格敏感性</h1>
<p>共同 ICAD 几何含 30 mm 长的两个 1 mm × 1 mm 逆流通道及 0.4 mm 围壁和隔板。三档工况与求解设置一致，
并分别通过稳态与独立复开回放。特征尺寸 h 按各档完整流固域体积除以单元数后开立方计算。</p>
<p>总体细化比 r₂₁ 为 {display(method['r21'])}，r₃₂ 为 {display(method['r32'])}。{empirical}
局部网格增密比随坐标与 CAD 分区变化，GCI 按等效 h 估计。</p>
<h2>网格和 Fluent 原生读回</h2>
<div class="scroll"><table><thead><tr><th>档位</th><th>总单元</th><th>热侧</th><th>冷侧</th><th>固体</th>
<th>h (µm)</th><th>最小首层 (µm)</th><th>最大首层 (µm)</th><th>最小正交质量</th><th>最大等体积偏斜</th>
<th>最大长宽比</th><th>运行编号</th></tr></thead><tbody>{''.join(grid_rows)}</tbody></table></div>
<p>首层为壁面到第一个内侧节点平面的法向厚度；壁面到首个六面体中心的距离为该厚度的一半。
本算例采用层流模型，y⁺ 无壁面函数验收项。</p>
<details><summary>查看各方向 CAD 分区的实测平均间距</summary>
<div class="scroll"><table><thead><tr><th>档位</th><th>方向</th><th>区间 (mm)</th><th>分段数</th><th>间距 (µm)</th>
</tr></thead><tbody>{''.join(spacing_rows)}</tbody></table></div></details>
<h2>观测量与估计</h2>
<div class="scroll"><table><thead><tr><th>观测量</th><th>单位</th><th>判读</th><th>细</th><th>中</th><th>粗</th>
<th>细–中绝对差</th><th>中–粗绝对差</th><th>观测阶 p</th><th>外推值</th>
<th>细–中相对差 (%)</th><th>中–粗相对差 (%)</th><th>细格 GCI (%)</th><th>中格 GCI (%)</th>
</tr></thead><tbody>{''.join(metric_rows)}</tbody></table></div>
<p>计算采用 φ(h)=φ₀+C hᵖ 的单项误差模型和 1.25 安全因子。仅为符号一致且可辨识正阶的序列计算条件性 GCI。
显示解析度、复开差以及末段迭代波动用来判断相邻网格差是否可分辨，迭代波动上界须不超过相邻网格差的十分之一。
网格独立性仍需针对预设的物理量容差和模型适用范围判断。</p>
<p><a href="https://doi.org/{_CELIK_DOI}">Celik 等，2008</a></p>
<h2>原始证据</h2>
<ul><li>三档清单 <code>{escape(source['triad_manifest_sha256'])}</code></li>
<li>独立复开 ICAD 源 <code>{escape(source['icad']['native_sha256'])}</code></li>
<li>观测归档 <code>{escape(source['observations_sha256'])}</code></li>{''.join(details)}</ul>
</body></html>
"""


def _output_target(root, sources):
    target = root.absolute()
    if any(target.resolve().is_relative_to(source.resolve()) for source in sources):
        raise ValueError("Write the analysis outside all original evidence directories")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Output path already exists: {target}")
    return target


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mesh = commands.add_parser("inspect", help="verify ICAD provenance and three native mesh measurements")
    mesh.add_argument("--triad", type=Path, required=True)
    mesh.add_argument("--output", type=Path)
    for name in ("analyze", "verify"):
        command = commands.add_parser(name)
        for option in ("triad", *_LEVELS, "handoff"):
            command.add_argument("--" + option, type=Path, required=True)
        command.add_argument("--observations-sha256", required=True)
        if name == "analyze":
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--report", type=Path, required=True)
            command.add_argument("--report-sha256", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect":
            data = inspect(args.triad)
            raw = _json_bytes(data)
            if args.output:
                target = _output_target(args.output, [args.triad.parent])
                with target.open("xb") as stream:
                    stream.write(raw)
                data = {"status": data["status"], "path": str(target), "sha256": sha256(raw).hexdigest()}
        else:
            runs = {level: getattr(args, level) for level in _LEVELS}
            sources = [args.triad.parent, args.handoff, *runs.values()]
            target = (_output_target(args.output, sources) if args.command == "analyze"
                      else _checked_path(args.report, directory=True))
            if any(target.resolve().is_relative_to(source.resolve()) for source in sources):
                raise ValueError("Analysis must be outside all original evidence directories")
            payload = report(args.triad, runs, args.handoff, args.observations_sha256)
            expected = {_REPORT_JSON: _json_bytes(payload), _REPORT_HTML: render_html(payload).encode("utf-8")}
            signature = sha256(expected[_REPORT_JSON]).hexdigest()
            html_signature = sha256(expected[_REPORT_HTML]).hexdigest()
            if args.command == "analyze":
                target.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".pche-gci-", dir=target.parent) as temporary:
                    staging = Path(temporary) / "report"
                    staging.mkdir()
                    for name, raw in expected.items():
                        (staging / name).write_bytes(raw)
                    staging.rename(target)
            else:
                if (_sha(args.report_sha256, "pinned report") != signature
                        or {file.name for file in target.iterdir()} != expected.keys()
                        or any(_checked_path(target / name).read_bytes() != raw for name, raw in expected.items())):
                    raise ValueError("Saved PCHE analysis differs from its independent replay or pinned SHA-256")
            data = {"status": "verified" if args.command == "verify" else payload["status"],
                    "analysis_json": str(target / _REPORT_JSON), "report_html": str(target / _REPORT_HTML),
                    "analysis_sha256": signature, "html_sha256": html_signature,
                    "metric_classification": {name: row["classification"] for name, row in payload["metrics"].items()},
                    "gci_calculated": payload["gci_calculated"], "solver_started": False}
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

