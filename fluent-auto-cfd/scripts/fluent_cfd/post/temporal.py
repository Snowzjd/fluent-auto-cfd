"""Sensitivity to the time increment on one mesh, using common physical clocks."""
from __future__ import annotations

from decimal import Decimal
from math import fsum, gcd, isclose, isfinite, sqrt
from pathlib import Path

from ..monitoring.conservation import _rounding
from ..results import digest
from ..verification import verified_run


_FIELDS = {
    "hot_duty_w": ("热侧壁面放热", "W"), "cold_duty_w": ("冷侧壁面吸热", "W"),
    "hot_t_out_k": ("热侧出口静温", "K"), "cold_t_out_k": ("冷侧出口静温", "K"),
    "hot_dp_pa": ("热侧静压降", "Pa"), "cold_dp_pa": ("冷侧静压降", "Pa"),
    "solid_t_bulk_k": ("固体体积均温", "K"),
}
_ROLES = ("hot","cold","solid","global")


def _primitive_error(key, row, value):
    if key.endswith("_dp_pa"):
        side = key.split("_")[0]
        return _rounding(row[side+"_p_in"]) + _rounding(row[side+"_p_out"])
    return _rounding(value)


def _series(folder):
    signature = digest(folder/"run-manifest.json")
    run = verified_run(folder)
    case, result = run.case, run.g3
    ctrl = case.control
    if (ctrl.mode!="transient" or ctrl.scheme!="first-order-implicit" or run.manifest.get("resumed_from")
            or result.get("physical_time_completed") is not True or run.g4.get("passed") is not True
            or result.get("passed") is not True or run.manifest["version"]!="V221"
            or result.get("statistical_convergence_claimed") is not False
            or result.get("step")!=ctrl.steps or len(run.samples)!=ctrl.steps
            or len(result["step_details"])!=ctrl.steps):
        raise ValueError("Time comparison needs verified independent, complete, cold-started transient G4 runs")
    stable_config = case.model_dump(mode="json")
    stable_config.pop("name")
    for name in ("steps","time_step_s"):
        stable_config["control"].pop(name)
    common = (stable_config, run.manifest["solver_sha256"], run.zones,
              run.setup["geometry"], run.setup["owners"])
    ys, bounds = ({k:[] for k in _FIELDS} for _ in range(2))
    for i,(sample,item) in enumerate(zip(run.samples,result["step_details"],strict=True),1):
        expected = i*ctrl.time_step_s
        if (sample["step"]!=i or item["step"]!=i or item["passed"] is not True
                or not isclose(sample["time_s"],expected,rel_tol=1e-9)
                or not isclose(item["time_s"],expected,rel_tol=1e-9)
                or not isclose(sample["dt_s"],ctrl.time_step_s,rel_tol=1e-9)):
            raise ValueError("Nonconsecutive or incomplete native physical clocks")
        for key in _FIELDS:
            value = item["metrics"][key]
            if type(value) not in (int,float) or not isfinite(value):
                raise ValueError("Nonfinite time history")
            ys[key].append(value)
            bounds[key].append(_primitive_error(key,sample,value))
    if digest(folder/"run-manifest.json")!=signature:
        raise ValueError("Changed native manifest during transient replay")
    record = {
        "run_id":folder.name, "case_sha256":case.sha256, "manifest_sha256":signature,
        "mesh_sha256":case.mesh.sha256, "solver_sha256":run.manifest["solver_sha256"],
        "native_files":result["files"],"verified_gates":run.manifest["passed_gates"],
        "time_step_s":ctrl.time_step_s,"steps":ctrl.steps,"time_s":result["time_s"],
        "inner_iterations":result["iteration"], "local_stability":result["statistical_stability"]["status"],
        "cumulative":{d:{k:result["cumulative"][d][k] for k in
                          ("net_in_j","storage_j","residual_j","precision_j","reference_j","precision_status","energy_error","passed")}
                      for d in _ROLES},
        "integrated_wall_duty_j":{s:fsum(v*ctrl.time_step_s for v in ys[s+"_duty_w"])
                                  for s in ("hot","cold")},
    }
    return {"record":record, "identities":run.identities, "common":common, "y":ys, "bounds":bounds}


def _paired(times, a, b, first, second, temperature):
    diff = [v-u for u,v in zip(a,b,strict=True)]
    if (not diff or not len(diff)==len(times)==len(first)==len(second)
            or any(not isfinite(v) for v in diff)):
        raise ValueError("Mismatched or nonfinite aligned series")
    idx = max(range(len(diff)), key=lambda i:abs(diff[i]))
    bound = first[-1]+second[-1]
    denom = abs(b[-1])
    ratio = None if temperature or denom<=second[-1] else abs(diff[-1])/denom
    squared = fsum(v*v for v in diff)
    if not isfinite(squared):
        raise ValueError("Unrepresentable aligned series norm")
    resolved = (abs(Decimal(str(b[-1])) - Decimal(str(a[-1]))) >
                Decimal(str(first[-1])) + Decimal(str(second[-1])))
    return {"terminal_signed_difference":diff[-1], "terminal_absolute_difference":abs(diff[-1]),
            "terminal_relative_difference":ratio, "terminal_print_precision_bound":bound,
            "terminal_resolved":resolved, "peak_absolute_difference":abs(diff[idx]),
            "first_difference":diff[0], "first_squared_fraction":diff[0]*diff[0]/squared if squared else None,
            "peak_time_s":times[idx], "rms_difference":sqrt(squared/len(diff))}


def _aligned(series):
    if not 2<=len(series)<=3:
        raise ValueError("Provide two or three runs")
    ordered = sorted(series, key=lambda s:s["record"]["steps"])
    reference = ordered[0]
    coarse = reference["record"]
    dt = Decimal(str(coarse["time_step_s"]))
    count = coarse["steps"]
    duration = count*dt
    times = [float(dt*i) for i in range(1,count+1)]
    rows, values, bounds = [], [], []
    seen, names, counts = set(), set(), set()
    for snapshot in ordered:
        record = snapshot["record"]
        ids, name, size = snapshot["identities"], record["run_id"], record["steps"]
        if (snapshot["common"]!=reference["common"] or seen.intersection(ids)
                or len(set(ids))!=len(ids) or len(ids)<3 or name in names):
            raise ValueError("Require independent runs with identical grid, physics, criteria, controls and solver")
        if (size in counts or size%count or Decimal(str(record["time_step_s"]))*size!=duration
                or not isclose(record["time_s"],float(duration),rel_tol=1e-9)):
            raise ValueError("Time steps must be distinct, nested on the coarse clock and cover the same duration")
        seen.update(ids)
        names.add(name)
        counts.add(size)
        stride = size//count
        rows.append({**record,"aligned_stride":stride})
        values.append({k:seq[stride-1::stride] for k,seq in snapshot["y"].items()})
        bounds.append({k:seq[stride-1::stride] for k,seq in snapshot["bounds"].items()})
    fields = {}
    for key,(label,unit) in _FIELDS.items():
        aligned = [obj[key] for obj in values]
        limits = [obj[key] for obj in bounds]
        if any(len(block)!=len(times) for block in aligned):
            raise ValueError("Missing data at a common clock")
        # Use every exact shared time of each adjacent pair. The 6-step trace
        # must not hide the 1 ms startup sample shared by 12 and 24 steps.
        changes = []
        for left, right in zip(ordered, ordered[1:]):
            n, m = left["record"]["steps"], right["record"]["steps"]
            shared = gcd(n,m)
            ticks = [float(duration*j/shared) for j in range(1,shared+1)]
            stride_a, stride_b = n//shared, m//shared
            a, b = left["y"][key][stride_a-1::stride_a], right["y"][key][stride_b-1::stride_b]
            da, db = left["bounds"][key][stride_a-1::stride_a], right["bounds"][key][stride_b-1::stride_b]
            pair = _paired(ticks,a,b,da,db,unit=="K")
            changes.append({**pair,"common_samples":shared,"first_time_s":ticks[0],
                            "first_coarser":a[0],"first_finer":b[0]})
        # Comparing changes between grids of time levels does not establish an order of accuracy.
        direct = _paired(times,aligned[0],aligned[-1],limits[0],limits[-1],unit=="K")
        fields[key] = {"label":label,"unit":unit, "aligned_values":aligned,
                       "adjacent":changes, "coarsest_to_finest":direct}
    return {"schema":"fluent-auto-cfd/time-comparison-v1", "solver_started":False,
            "diagnostic_only":True, "verdict_changed":False, "statistical_convergence_claimed":False,
            "temporal_independence_claimed":False, "mesh_sha256":coarse["mesh_sha256"],
            "solver_sha256":coarse["solver_sha256"], "time_s":float(duration),
            "common_samples":count, "common_times_s":times, "runs":rows, "metrics":fields,
            "definitions":[
                "Plots use the common clock of all runs. Each adjacent pair uses every shared step at its own common times.",
                "No interpolation or t=0 reports.",
                "Signed change is finer minus coarser. The relative denominator is the absolute finer value.",
                "Use absolute K for temperatures. A print bound only describes displayed precision.",
                "Integrated wall energy sums every end-of-step value at its own dt, not a downsampled series.",
                "A local plateau is sample-count based and covers a different physical interval at each dt.",
                "No temporal GCI, order of accuracy, long-time behavior, or experimental validity inferred.",
            ]}


def compare_time(directories):
    """Pure offline comparison of equally long cold starts, sorted coarse to fine."""
    paths = [Path(d).resolve(strict=True) for d in directories]
    if not 2<=len(paths)<=3 or len(set(paths))!=len(paths):
        raise ValueError("Choose two or three distinct native transient archives")
    data = _aligned([_series(p) for p in paths])
    expected = {r["run_id"]:r["manifest_sha256"] for r in data["runs"]}
    if any(digest(p/"run-manifest.json")!=expected[p.name] for p in paths):
        raise ValueError("Native manifest changed during comparison")
    return data


def _chart(data, key):
    from html import escape
    field = data["metrics"][key]
    times = data["common_times_s"]
    curves = field["aligned_values"]
    if not 2<=len(times)<=200:
        return ""
    flat = [v for line in curves for v in line]
    minimum, maximum = min(flat),max(flat)
    if minimum==maximum:
        return ""
    margin = .08*(maximum-minimum)
    low, high = minimum-margin, maximum+margin
    x = lambda t: 74+640*(t-times[0])/(times[-1]-times[0])
    y = lambda v: 204-156*(v-low)/(high-low)
    title = escape(field["label"])+" / "+escape(field["unit"])
    out = [f'<figure><svg viewBox="0 0 755 253" width="100%" role="img" aria-label="{title}" '
           'style="max-width:860px;display:block;margin:auto" font-size="13" fill="#264259">'
           f'<text x="14" y="23" font-weight="600">{title}</text>']
    for i in range(5):
        v = low+(high-low)*i/4
        py = y(v)
        out.append(f'<path d="M74 {py:.2f}H714" stroke="#dee6ed"/>'
                   f'<text text-anchor="end" x="67" y="{py+4:.2f}">{v:.5g}</text>')
    for i in sorted({0,len(times)//4,len(times)//2,3*len(times)//4,len(times)-1}):
        out.append(f'<text text-anchor="middle" x="{x(times[i]):.2f}" y="223">{times[i]:.6g}</text>')
    for i,(line,run) in enumerate(zip(curves,data["runs"],strict=True)):
        color = ("#aa451e","#106e9c","#087560")[i]
        stroke = ("7 4","3 3","none")[i]
        loc = 270+i*158
        path = " ".join(f"{x(t):.2f},{y(v):.2f}" for t,v in zip(times,line,strict=True))
        out.append(f'<path d="M{loc} 18h25" stroke="{color}" stroke-width="2.5" stroke-dasharray="{stroke}"/>'
                   f'<text x="{loc+31}" y="22" fill="{color}">{run["time_step_s"]:.6g} s</text>'
                   f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{stroke}" points="{path}"/>')
        for t,v in zip(times,line,strict=True):
            out.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="3" fill="{color}">'
                       f'<title>Δt = {run["time_step_s"]:.6g} s · {t:.8g} s · {v:.8g} {field["unit"]}</title></circle>')
    out.append('<text text-anchor="middle" x="394" y="246">共同物理时间 / s</text></svg></figure>')
    return "".join(out)


def render_time(data):
    from html import escape
    from .report import _table, _note, _percent, _wrap
    cases = data["runs"]
    fields = data["metrics"]
    labels = [f'Δt = {row["time_step_s"]:.7g} s' for row in cases]
    body = (f'<header><small>FLUENT · V221　/　固定步长瞬态</small><h1>时间步长对计算结果的影响</h1>'
            f'同网格 · {len(cases)} 次独立冷启动 · 终点 {data["time_s"]:.7g} s · '
            f'{data["common_samples"]} 个共同采样时刻</header>')
    body += _note("各自的时间推进、逐步守恒和独立复开均已通过。共同终点上的差值用于评估步长影响，不能证明时间步无关、统计收敛或实验准确性。")
    body += '<h2>相同物理时刻的末次读数</h2>'
    rows = [[f["label"]+" / "+f["unit"],*[line[-1] for line in f["aligned_values"]],
             f["coarsest_to_finest"]["terminal_signed_difference"]] for f in fields.values()]
    body += _table(["指标",*labels,"最细减最粗"],rows)
    body += ("<p>只有时间步长、外步数和工况名称允许不同。其余工况、离散设置与判据保持一致。"
             "按最粗步长取共同时间点，无插值，无初始时刻样本。出口取质量加权静温，压降取进出口面积加权静压差。</p>")
    body += _chart(data,"hot_duty_w") + _chart(data,"cold_duty_w")
    body += '<h2>相邻步长的变化</h2>'
    body += ("<p>末次变化取细步长读数减粗步长读数。相对差取绝对变化量除以较细步长读数的绝对值。"
             "温度仅比较绝对差。峰值和均方根差覆盖所有共同采样时刻，包含启动过程。打印位数只反映输出分辨率。</p>")
    for i in range(len(cases)-1):
        pair_info = fields["hot_dp_pa"]["adjacent"][i]
        body += ('<h3>'+labels[i]+' → '+labels[i+1]+f'　·　{pair_info["common_samples"]} 个两档共同样本</h3>')
        rows = []
        for f in fields.values():
            pair=f["adjacent"][i]
            value=pair["terminal_relative_difference"]
            rows.append([f["label"]+" / "+f["unit"],pair["terminal_signed_difference"],
                         _percent(value) if value is not None else "—",pair["peak_absolute_difference"],
                         pair["peak_time_s"],pair["rms_difference"],
                         "可分辨" if pair["terminal_resolved"] else "精度内"])
        body += _table(["指标","末次变化","末次相对差","最大绝对差","峰值时刻 s","均方根差","末次差值"],rows)
    body += '<h2>启动时刻对压降差的影响</h2>'
    body += ("<p>趋势图采用所有档共同的时间点。相邻两档另取二者全部共同时间点，首点时刻可能不同。"
             "首点贡献率为该点压降差的平方占该对全部共同点差值平方和的比例。"
             "若差值集中在首点，全时段均方根差不代表末段的典型差异。</p>")
    comparisons = []
    for key in ("hot_dp_pa","cold_dp_pa"):
        row = fields[key]
        for i,pair in enumerate(row["adjacent"]):
            fraction = pair["first_squared_fraction"]
            comparisons.append([row["label"], labels[i]+" → "+labels[i+1], pair["first_time_s"],
                                pair["first_coarser"], pair["first_finer"], pair["first_difference"],
                                f"{fraction*100:.7f}%" if fraction is not None else "无差异",
                                pair["terminal_signed_difference"]])
    body += _table(["指标","时间步长","首点时间 / s","首点粗 / Pa","首点细 / Pa","首点差 / Pa","首点贡献率","末次差 / Pa"],comparisons)
    body += '<h2>累计能量与内迭代</h2>'
    body += _table(["步长 s","外步","总内迭代","热侧放热 J","冷侧吸热 J","全域蓄热 J","全域不平衡"],[
        [r["time_step_s"],r["steps"],r["inner_iterations"],r["integrated_wall_duty_j"]["hot"],
         r["integrated_wall_duty_j"]["cold"],r["cumulative"]["global"]["storage_j"],
         _percent(r["cumulative"]["global"]["energy_error"])] for r in cases])
    body += ("<p>逐档用全部时间步的末值乘以该档步长，累计各侧壁面能量。全域蓄热取三个域的总变化，"
             "由外界净热输入核对。两侧壁热差主要反映固体蓄热，不能直接当作全域不平衡。"
             "各档按相同样本数检查局部稳定性，实际覆盖时长不同。</p>")
    body += ("<p>全域不平衡以各步参考交换功率乘以步长后求和作为分母。该比例不表示相对净蓄热的偏差。"
             "比较小幅蓄热变化时，需同时考虑两组末态均温和体积的输出精度。</p>")
    if all("reference_j" in r["cumulative"]["global"] for r in cases):
        energy = []
        for case in cases:
            total, solid = (case["cumulative"][d] for d in ("global","solid"))
            energy.append([case["time_step_s"], solid["storage_j"], total["net_in_j"], total["residual_j"],
                           total["precision_j"], total["reference_j"],
                           _percent((abs(total["residual_j"])+total["precision_j"])/total["reference_j"])])
        body += _table(["步长 s","固体蓄热 J","全域净输入 J","全域残差 J","打印界 J","累计参考量 J","全域上界"],energy)
    body += '<h2>原始档案</h2>'+_table(["步长 s","运行标识","抽取间隔 / 外步","末窗诊断"],[
        [r["time_step_s"],r["run_id"],r["aligned_stride"],
         {"stable":"局部平稳","varying":"仍在变化","insufficient_evidence":"样本不足"}[r["local_stability"]]]
        for r in cases])
    body += '<p>网格 SHA-256　<code>'+escape(data["mesh_sha256"])+'</code></p>'
    return _wrap("瞬态步长对比",body)
