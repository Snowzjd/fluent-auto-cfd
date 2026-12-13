"""Steady water and isobaric nitrogen accounting from independently replayed fields.

Only the terminal Case/Data pair contains signed face groups. Earlier native
samples are shown with their original G3 checks. The side identity is algebraic
and is not an additional convergence test or a transport mechanism inference.
"""
from __future__ import annotations

from html import escape
import json
from math import fsum, isfinite, ulp
from pathlib import Path

from ..config.models import SIDES
from ..results import hashes, read_bound
from .port_flux import _NITROGEN_SCHEMA, _require_nitrogen_ports, port_balance

_CP, _T0 = 4182.0, 298.15
_TERMS = {
    "report_precision": "原生报告显示精度",
    "temperature_weights": "温度加权方式",
    "mass_datum": "净质量残差的焓基准项",
    "port_remainder": "两端口总热流减有符号焓流",
    "exterior": "该侧外壁流入热量",
    "negative_side_residual": "该侧总热量不平衡的反号项",
}


def _v(obj, key):
    x = obj[key]
    if type(x) not in (float, int) or not isfinite(x):
        raise ValueError(f"Missing finite energy component: {key}")
    return x


def _agree(a, b, tol, name):
    if not (isfinite(a) and isfinite(b) and abs(a-b) <= tol):
        raise ValueError(f"Inconsistent terminal {name}")


def _group_check(port, direction):
    """Check mass, temperature moments and enthalpy for each direction independently."""
    m = _v(port, "mass_inward_kg_s")
    f, r = (_v(port, name+"_mass_kg_s") for name in ("forward","reverse"))
    if not f > r >= 0:
        raise ValueError("The signed decomposition needs forward net flow")
    fm, rm = direction*f, -direction*r
    _agree(m, fsum((fm,rm)), 64*ulp(f+r), "mass groups")
    _agree(_v(port, "reverse_mass_fraction"), r/(f+r), 1e-13, "reverse mass fraction")
    tf = _v(port, "t_forward_k")
    tr = _v(port, "t_reverse_k") if r else 0.
    if tf <= 0 or (r and tr <= 0) or (not r and port["t_reverse_k"] is not None):
        raise ValueError("Invalid directional mean temperature")
    moment = f*tf + r*tr
    _agree(moment, (f+r)*_v(port,"t_abs_k"), 96*ulp(moment), "absolute mass temperature")
    _agree(fm*tf + rm*tr, m*_v(port,"t_signed_k"), 96*ulp(moment), "signed temperature")
    # Carry the HDF water-property comparison tolerance in units of power.
    # Account separately for roundoff in the much larger cp*m*T moments.
    tol = (f+r)*1e-7 + 1e-12*_CP*(f*abs(tf-_T0)+r*abs(tr-_T0)) + 192*ulp(_CP*moment)
    h = _v(port,"enthalpy_inward_w")
    h_f, h_r = (_v(port,x+"_enthalpy_inward_w") for x in ("forward","reverse"))
    _agree(_CP*fm*(tf-_T0), h_f, tol, "forward enthalpy")
    _agree(_CP*rm*(tr-_T0), h_r, tol, "reverse enthalpy")
    _agree(h_f+h_r, h, tol, "summed enthalpy")
    groups = {x:_v(port,x+"_remainder_w") for x in ("forward","reverse","zero_flux")}
    remainder = _v(port,"remainder_w")
    _agree(fsum(groups.values()),remainder,tol,"directional remainder")
    _agree(h+remainder,_v(port,"heat_inward_w"),tol,"port total heat")
    return tol, groups


def _decompose(side, row, exterior, native):
    """Compute all six components without backfilling the remainder by subtraction."""
    k = 1 if side == "hot" else -1
    i, o = row["inlet"], row["outlet"]
    ti, ri = _group_check(i,1)
    to, ro = _group_check(o,-1)
    tol = ti+to
    mi, mo = i["mass_inward_kg_s"], o["mass_inward_kg_s"]
    a = k*_CP*mi*(i["t_abs_k"]-o["t_abs_k"])
    g = _v(row, "q_adv_report_w")
    # Native display precision is deliberately kept distinct from CFF values.
    observed = k*_CP*i["native"]["mass_inward_kg_s"]["value"]*(
        i["native"]["t_abs_k"]["value"] - o["native"]["t_abs_k"]["value"])
    _agree(observed,g,tol,"G3 sensible heat")
    _agree(_v(native,side+"_q_adv_w"),g,tol,"sensible report identity")
    total = fsum((i["heat_inward_w"],o["heat_inward_w"]))
    h = fsum((i["enthalpy_inward_w"],o["enthalpy_inward_w"]))
    wall = _v(row,"wall_w")
    d = -k*wall
    b = fsum((total,wall,exterior))
    _agree(row["wall"]["heat_inward_w"],wall,tol,"wall orientation")
    _agree(d,_v(row,"duty_w"),tol,"duty")
    _agree(total,_v(row,"ports_inward_w"),tol,"terminal ports")
    _agree(k*h,_v(row,"q_adv_signed_w"),tol,"signed enthalpy")
    _agree(b,_v(row,"residual_w"),tol,"side balance")
    split = {label:{group:k*x for group,x in rest.items()} for label,rest in
             (("inlet",ri),("outlet",ro))}
    terms = {
        "report_precision": a-g,
        "temperature_weights": k*_CP*mi*((i["t_signed_k"]-i["t_abs_k"])-(o["t_signed_k"]-o["t_abs_k"])),
        "mass_datum": k*_CP*(mi+mo)*(o["t_signed_k"]-_T0),
        "port_remainder": fsum(v for port in split.values() for v in port.values()),
        "exterior": k*exterior, "negative_side_residual": -k*b,
    }
    _agree(terms["port_remainder"],k*_v(row,"ports_remainder_w"),tol,"port remainder")
    _agree(fsum((a,terms["temperature_weights"],terms["mass_datum"])),k*h,tol,"signed enthalpy identity")
    error = fsum((d,-g,-fsum(terms.values())))
    _agree(error,0.,tol,"power identity")
    return {
        "wall_duty_w":d, "reported_advective_w":g, "absolute_weight_advective_w":a, "signed_advective_w":k*h,
        "gap_w":d-g, "components_w":terms, "port_groups_w":split, "closure_error_w":error,
        "arithmetic_tolerance_w":tol,"net_mass_inward_kg_s":mi+mo,
        "reported_wall_mismatch":row["reported_wall_mismatch"], "signed_wall_mismatch":row["signed_wall_mismatch"],
        "outlet_reverse_mass_fraction":o["reverse_mass_fraction"],"t_out_reverse_k":o["t_reverse_k"],
        "t_out_forward_k":o["t_forward_k"],"t_out_signed_k":o["t_signed_k"],"t_out_abs_k":o["t_abs_k"],
        "native_lines":{name:{key:r["line"] for key,r in row[name]["native"].items()}
                        for name in ("inlet","outlet","wall")},
    }


_NITROGEN_BUDGET = "fluent-auto-cfd/nitrogen-energy-budget-v1"


def _nitrogen_side(side, row, native, datum):
    """Account with signed native fluxes. Never infer an enthalpy from mean temperature."""
    sign = 1 if side == "hot" else -1
    i, o = row["inlet"], row["outlet"]
    ports = (i, o)

    def power(field):
        return sign * fsum(_v(port, field) for port in ports)

    total = power("heat_inward_w")
    face = power("enthalpy_inward_w")
    sensible = power("sensible_inward_w")
    owner = power("owner_enthalpy_inward_w")
    reported = sign * fsum(_v(port["native"]["owner_enthalpy_inward_w"], "value") for port in ports)
    duty = -sign * _v(row["wall"], "heat_inward_w")
    scale = max(abs(_v(port, key)) for port in ports for key in
                ("heat_inward_w", "enthalpy_inward_w", "sensible_inward_w", "owner_enthalpy_inward_w"))
    tol = 128 * ulp(scale)
    for port in ports:
        for field in ("enthalpy_inward_w", "sensible_inward_w"):
            _agree(fsum(_v(port, flow+"_"+field) for flow in ("forward", "reverse")),
                   _v(port, field), tol, "directed nitrogen "+field)
        _agree(_v(port, "enthalpy_inward_w") + _v(port, "remainder_w"),
               _v(port, "heat_inward_w"), tol, "nitrogen port total")
    for value, field in ((duty, "duty_w"), (face, "q_adv_signed_w"), (owner, "q_owner_signed_w"),
                         (sensible, "q_sensible_signed_w"), (sign*total, "ports_inward_w")):
        _agree(value, _v(row, field), tol, field)
    _agree(reported, _v(native, side+"_q_adv_w"), tol, "G3 adjacent-cell enthalpy")
    net = fsum(_v(port, "mass_inward_kg_s") for port in ports)
    datum_power = sign * net * datum
    _agree(datum_power, _v(row, "datum_mass_term_signed_w"), tol, "nitrogen enthalpy datum")
    corrected = _v(row, "datum_corrected_difference_signed_w")
    _agree(fsum((face, -sensible, -datum_power)), corrected, tol, "integrated nitrogen enthalpy")
    terms = {
        "owner_display": owner-reported,
        "face_minus_owner": -_v(row, "owner_minus_face_signed_w"),
        "port_remainder": power("remainder_w"),
        "negative_side_residual": -sign*_v(row, "ports_plus_wall_w"),
    }
    _agree(terms["face_minus_owner"], face-owner, tol, "nitrogen face and adjacent cell")
    _agree(terms["negative_side_residual"], duty-total, tol, "nitrogen wall and ports")
    error = fsum((duty, -reported, -fsum(terms.values())))
    _agree(error, 0., tol, "nitrogen wall-to-report identity")
    return {
        "wall_duty_w": duty, "total_ports_signed_w": total, "signed_advective_w": face,
        "sensible_signed_w": sensible, "owner_signed_w": owner, "reported_advective_w": reported,
        "gap_w": duty-reported, "components_w": terms, "closure_error_w": error,
        "arithmetic_tolerance_w": tol, "net_mass_inward_kg_s": net, "datum_mass_term_signed_w": datum_power,
        "datum_corrected_difference_signed_w": corrected, "signed_wall_mismatch": row["signed_wall_mismatch"],
        "sensible_wall_mismatch": row["sensible_wall_mismatch"],
        "ports": {role: {field: row[role][field] for field in (
            "zone", "mass_inward_kg_s", "heat_inward_w", "enthalpy_inward_w", "sensible_inward_w",
            "owner_enthalpy_inward_w", "remainder_w", "reverse_mass_fraction", "native")}
            for role in ("inlet", "outlet")},
        "wall_native": row["wall"]["native"]["heat_inward_w"],
    }


def _nitrogen_budget(folder, flux, case, final):
    _require_nitrogen_ports(flux)
    if (case["materials"]["fluid"]["fluent_name"] != "scn2" or final["passed"] is not True
            or final["iteration"] != flux["iteration"] or not final["window"]
            or final["balance"].get("advective_basis") != "adjacent_cell_enthalpy_flow"
            or final["files"] != flux["native_files"]):
        raise ValueError("Inconsistent nitrogen G3 and terminal field evidence")
    sides = {side: _nitrogen_side(side, flux[side], final["metrics"], flux["enthalpy_datum_midrange_j_kg"])
             for side in SIDES}
    samples = [{"iteration": row["iteration"], "failed_checks": row["failed_checks"],
                "wall_duty_w": {side: row["metrics"][side+"_duty_w"] for side in SIDES},
                "reported_owner_w": {side: row["metrics"][side+"_q_adv_w"] for side in SIDES}}
               for row in final["window"]]
    if (len(samples) != case["criteria"]["stability_samples"] or samples[-1]["iteration"] != flux["iteration"]
            or [row["iteration"] for row in samples] != final["window_iterations"]
            or hashes(folder, *flux["evidence_sha256"]) != flux["evidence_sha256"]):
        raise ValueError("Nitrogen archive or monitor window changed")
    result = {k: flux[k] for k in (
        "run_id", "source_status", "diagnostic_only", "verdict_changed", "iteration", "case_sha256",
        "mesh_sha256", "solver_sha256", "native_files", "backend_sha256", "evidence_sha256",
        "qualified", "checks", "failed_checks", "signed_advective_imbalance", "sensible_imbalance",
        "wall_imbalance", "enthalpy_datum_midrange_j_kg", "enthalpy_datum_spread_j_kg",
        "sensible_zero_k", "table_interval_k", "operating_pressure_pa", "limits")}
    result.update(
        schema=_NITROGEN_BUDGET, case_name=case["name"], fluid="scn2", sides=sides, native_window=samples,
        source_transcript="solve/fluent.trn", port_audit_schema=flux["schema"],
        sign="Port fluxes are inward positive. Stream duties are positive for hot loss and cold gain.",
        identity="D-G = (O-G) + (F-O) + (P-F) + (D-P). F-S = signed mass datum term + corrected difference.",
        definitions={
            "D": "Fluid-side wall duty.", "G": "Signed net native Flow Rate Enthalpy from printed G3 port rows.",
            "O": "Unrounded adjacent-cell enthalpy flow using SV_H[c0] and face SV_FLUX.",
            "F": "Port-face static enthalpy flow using face SV_H and signed SV_FLUX.",
            "S": "Signed face flux from the fixed-pressure integral of piecewise-linear cp(T) at each face.",
            "P": "Signed total port heat from SV_HEAT_FLUX, compared with native Total Heat Transfer Rate.",
        },
        limitations=[*flux["limitations"], "The G3 history contains owner-cell diagnostics only. "
                     "Face accounting is limited to the final archived field pair and cannot change G3 or G4."],
    )
    json.dumps(result, allow_nan=False)
    return result


def energy_budget(directory: Path) -> dict:
    folder = Path(directory).absolute()
    flux = port_balance(folder)
    bound = flux["evidence_sha256"]
    def load(name):
        return json.loads(read_bound(folder/name,bound[name]))
    case, final = load("resolved-case.json"), load("results/g3.json")
    if flux.get("schema") == _NITROGEN_SCHEMA:
        return _nitrogen_budget(folder, flux, case, final)
    readback, zones = load("solve/readback.json"), load("zones.json")
    if (readback["materials"]["water-liquid"]["specific_heat_j_kg_k"] != _CP or
            flux["diagnostic_only"] is not True or flux["verdict_changed"] is not False
            or final["passed"] is not (flux["source_status"]=="passed")
            or final["iteration"] != flux["iteration"] or not final["window"]):
        raise ValueError("A bound steady constant-water diagnostic is required")
    by_cell = {zones[side]["cell"]:side for side in SIDES}
    by_cell[zones["solid"]] = "solid"
    outer = {side:[] for side in (*SIDES,"solid")}
    for surface in flux["insulated"]:
        owner, = readback["owners"][surface["zone"]]
        outer[by_cell[owner]].append(_v(surface,"heat_inward_w"))
    sides = {side:_decompose(side,flux[side],fsum(outer[side]),final["metrics"]) for side in SIDES}
    samples = [{
        "iteration":row["iteration"], "failed_checks":row["failed_checks"],
        "wall_mismatch":row["balance"]["wall_mismatch"], "wall_status":row["balance"]["wall_mismatch_status"],
        "advective_error":row["balance"]["advective_error"], "advective_status":row["balance"]["advective_status"],
    } for row in final["window"]]
    if (len(samples) != case["criteria"]["stability_samples"] or samples[-1]["iteration"] != flux["iteration"]
            or [x["iteration"] for x in samples] != final["window_iterations"] or hashes(folder,*bound) != bound):
        raise ValueError("The archive or its final monitor window changed")
    summary = {k:flux[k] for k in ("run_id","source_status","diagnostic_only","verdict_changed","iteration",
        "case_sha256","mesh_sha256","solver_sha256","native_files","backend_sha256","evidence_sha256","failed_checks",
        "reported_advective_imbalance","signed_advective_imbalance")}
    result = {
        "schema":"fluent-auto-cfd/energy-budget-v1", **summary, "sides":sides, "native_window":samples,
        "criteria":{k:case["criteria"][k] for k in ("advective_check","wall_duty_mismatch","energy_imbalance")},
        "case_name":case["name"], "cp_j_kg_k":_CP, "h_datum_k":_T0, "source_transcript":"solve/fluent.trn",
        "sign":"k=+1 hot, -1 cold. Port mass and heat positive inward. Wall duty D = -k*W.",
        "identity":"D-G = (A-G) + k*cp*mi*((Ti_s-Ti_abs)-(To_s-To_abs)) + k*cp*(mi+mo)*(To_s-T0) + k*R + k*X - k*B",
        "definitions":{
            "G":"G3 sensible duty from native rounded mass and absolute-mass-weighted temperatures.",
            "A":"k*cp*mi*(Ti_abs-To_abs) from unrounded CFF face groups.",
            "R":"Sum of inward native total heat minus signed enthalpy over ports, grouped by direction.",
            "X":"Total inward heat on the owning fluid's exterior insulated walls.",
            "B":"Inward total port heat, W and X summed for that fluid domain.",
        },
        "limitations":[
            "V221 steady water only. Signed face groups exist for the terminal state, not previous iterations.",
            "An accounting identity is not a CFD acceptance or convergence criterion.",
            "R does not isolate heat conduction, backflow mechanisms or an error in Fluent.",
            "A reverse mass fraction is not reversed area or the volume with negative axial velocity.",
        ],
    }
    json.dumps(result, allow_nan=False)
    return result


def _render_nitrogen(result):
    from .report import _table, _wrap, _note, _percent
    if (result.get("source_status") != "passed" or result.get("qualified") is not True
            or result.get("failed_checks") != [] or result.get("verdict_changed") is not False
            or result.get("operating_pressure_pa") != 5_000_000):
        raise ValueError("A qualified nitrogen energy budget is required")
    labels = ("热侧", "冷侧")
    sides = [result["sides"][s] for s in SIDES]
    name = result["case_name"]
    body = (f'<header><small>FLUENT · V221　/　5 MPa 变物性氮</small><h1>壁面与端口能量账本</h1>'
            f'{escape(name)}　·　原始 G4 通过　·　逐面核算通过　·　第 {int(result["iteration"])} 步</header>')
    body += ('<h2>末步换热量</h2><p>下表统一按热侧放热、冷侧吸热为正。'
             '检查守恒时使用壁热和端口总热流。两种逐面焓流用来核对流体携带的热量。</p>')
    body += _table(["功率 / W", *labels], [
        [title, *[s[key] for s in sides]] for title, key in (
            ("壁面换热量 D", "wall_duty_w"), ("端口总热流 P", "total_ports_signed_w"),
            ("逐面静焓流 F", "signed_advective_w"), ("逐面比热积分 S", "sensible_signed_w"),
            ("相邻单元焓流 O", "owner_signed_w"), ("原生流量焓报告 G", "reported_advective_w"),
            ("壁热与报告差值 D − G", "gap_w"))])
    body += _table(["相对偏差", "热侧与壁热", "冷侧与壁热", "冷热两侧之间"], [
        [title, *[_percent(s[key]) for s in sides], _percent(result[pair])]
        for title, key, pair in (("逐面静焓流", "signed_wall_mismatch", "signed_advective_imbalance"),
                                 ("逐面比热积分", "sensible_wall_mismatch", "sensible_imbalance"))])
    body += _note("原生 Flow Rate Enthalpy 使用与端口面相邻的单元静焓。口面附近温度变化较大时，"
                  "相邻单元与边界面的焓流会有差异。原生总热流另由 Total Heat Transfer Rate 给出。")
    body += '<h2>壁热与原生流量焓差在哪里</h2>'
    body += _table(["差值分解 / W", *labels], [
        [title, *[s["components_w"][key] for s in sides]] for title, key in (
            ("原生报告舍入 O − G", "owner_display"), ("面与相邻单元的焓流差 F − O", "face_minus_owner"),
            ("端口总热流余项 P − F", "port_remainder"), ("壁热与总热流差 D − P", "negative_side_residual"))]
        + [["分项相加与 D − G 的差", *[s["closure_error_w"] for s in sides]]])
    body += ('<p>四项相加重建 D − G。仅凭余项 P − F 无法把差值全部归因于导热或回流。'
             '末步分解不改变求解、复开和守恒的原始判定。</p>')
    body += '<h2>静焓与逐面比热积分</h2>'
    body += (f'<p>将 {float(result["sensible_zero_k"]):g} K 作为显热零点，按每个面温度对分段线性比热表积分，'
             '再按有符号质量流量求和。原生静焓 SV_H 与表积分值允许有共同的常数偏移。'
             f'本档偏移中程值为 {float(result["enthalpy_datum_midrange_j_kg"]):.9g} J/kg，'
             f'全距为 {float(result["enthalpy_datum_spread_j_kg"]):.5g} J/kg。</p>')
    body += _table(["分项", *labels], [
        ["净流入质量流量 / (kg/s)", *[s["net_mass_inward_kg_s"] for s in sides]],
        ["焓零点与净质量残差项 / W", *[s["datum_mass_term_signed_w"] for s in sides]],
        ["F − S 扣除零点项后 / W", *[s["datum_corrected_difference_signed_w"] for s in sides]]])
    body += '<h2>原始端口通量</h2><p>下表保留流入流体域为正的符号，原生行号依次指向求解日志中的总热流和流量焓。</p>'
    body += _table(["端口", "质量 / (kg/s)", "总热流 / W", "面静焓 / W", "比热积分 / W",
                    "相邻单元焓 / W", "原生行号"], [
        [label+title, port["mass_inward_kg_s"], port["heat_inward_w"], port["enthalpy_inward_w"],
         port["sensible_inward_w"], port["owner_enthalpy_inward_w"],
         " / ".join(str(port["native"][field]["line"]) for field in ("heat_inward_w", "owner_enthalpy_inward_w"))]
        for label, side in zip(labels, sides) for role, title in (("inlet", "入口"), ("outlet", "出口"))
        for port in (side["ports"][role],)])
    body += '<h2>原生监控窗口</h2><p>只有末步保存了逐面数据。此前监控点保留原生壁热和相邻单元焓流。</p>'
    body += _table(["迭代", "热侧壁热 / W", "冷侧壁热 / W", "热侧报告 G / W", "冷侧报告 G / W"], [
        [row["iteration"], *[row[key][s] for key in ("wall_duty_w", "reported_owner_w") for s in SIDES]]
        for row in result["native_window"]])
    body += (f'<p>运行 <code>{escape(result["run_id"])}</code>　·　原生数据 <code>solve/fluent.trn</code></p>'
             f'<p>工况 SHA-256 <code>{escape(result["case_sha256"])}</code></p>')
    return _wrap(name+" · 氮气能量账本", body)


def render_budget(result):
    if result.get("schema") == _NITROGEN_BUDGET:
        return _render_nitrogen(result)
    from .report import _table, _wrap, _note, _percent
    sides = [result["sides"][s] for s in SIDES]
    criteria = result["criteria"]
    state = "原 G4 通过" if result["source_status"]=="passed" else "原 G3 拒绝"
    name = result["case_name"]
    body = (f'<header><small>FLUENT · V221　/　稳态常物性水</small><h1>壁热与端口显热为什么有差值</h1>'
            f'{escape(name)}　·　{state}　·　第 {result["iteration"]} 步</header>')
    body += _note("只读诊断。分项相加可以复原差值，不能证明数值收敛、实验精度或具体传热机理。原始验收结论保持不变。")
    requirement = "计入验收" if criteria["advective_check"]=="required" else "仅作诊断"
    body += f'<h2>同一末步，三种核算口径</h2><p>该工况的端口显热{requirement}。热侧放热为正，冷侧吸热为正。</p>'
    body += _table(["功率 / W","热侧","冷侧"],[[label,*[s[key] for s in sides]] for label,key in (
        ("流体侧壁热 D","wall_duty_w"),("原生显热 G","reported_advective_w"),("逐面有符号焓流","signed_advective_w"),
        ("差值 D − G","gap_w"))])
    body += _table(["相对偏差","热侧","冷侧","两侧之间"],[
        ["原生显热",*[_percent(s["reported_wall_mismatch"]) for s in sides],_percent(result["reported_advective_imbalance"])],
        ["有符号焓流",*[_percent(s["signed_wall_mismatch"]) for s in sides],_percent(result["signed_advective_imbalance"])]])
    body += ('<p>前两列比较各侧与壁热的差值。末列比较热、冷侧的端口热量。分母取被比较两数的绝对值较大者。'
             '原生显热采用质量流量绝对值加权的温度。逐面焓流保留进出方向。</p>')
    body += '<h2>重建 D − G</h2>' + _table(["分项 / W","热侧","冷侧","热侧 − 冷侧"],
        [[label,*[s["components_w"][k] for s in sides],sides[0]["components_w"][k]-sides[1]["components_w"][k]]
         for k,label in _TERMS.items()]+[["恒等式重建误差",*[s["closure_error_w"] for s in sides],"—"]])
    body += ('<p>各端口和外壁的原始流入量为正。功率分项采用热侧 +1、冷侧 −1 的符号。'
             '焓按 4182 J/(kg·K) 和 298.15 K 参考温度核算。末步分项以未裁剪的 CFF 数据计算。</p>')
    body += '<h2>端口余项出现在什么位置</h2>'+_table(["分组 / W","热侧","冷侧"],
        [[pname+" · "+label,*[s["port_groups_w"][p][group] for s in sides]]
         for p,pname in (("inlet","入口"),("outlet","出口"))
         for group,label in (("forward","正向"),("reverse","反向"),("zero_flux","零质量通量"))])
    body += _note("余项等于端口总热流减去有符号焓流。根据面组可定位差值，现有字段不足以把余项全部归因于导热或回流。")
    body += _table(["出口","反向质量占比","正向均温 / K","反向均温 / K","有符号均温 / K"],
        [[n,_percent(v["outlet_reverse_mass_fraction"]),v["t_out_forward_k"],v["t_out_reverse_k"],v["t_out_signed_k"]]
         for n,v in zip(("热侧","冷侧"),sides)])
    body += '<p>反向质量占比取反向质量流量除以正反向绝对值之和。不能将其读作回流面积或流体域内的逆轴体积分数。</p>'
    body += '<h2>原生监控窗口</h2>'
    body += '<p>各侧壁热与显热偏差上限 '+_percent(criteria["wall_duty_mismatch"])+'，两侧显热差上限 '+_percent(criteria["energy_imbalance"])+'。原判保留报告精度区间。</p>'
    body += _table(["迭代","热侧偏差","冷侧偏差","两侧显热差","该样本未过项"],
        [[row["iteration"],*[_percent(row["wall_mismatch"][s]) for s in SIDES],_percent(row["advective_error"]),
          "、".join(row["failed_checks"]) or "无"] for row in result["native_window"]])
    body += '<p>该窗口仅展示原生逐次样本。分项重建只对应最终保存的 Case/Data。</p>'
    body += '<p>运行 <code>'+escape(result["run_id"])+'</code>　·　工况 SHA-256 <code>'+escape(result["case_sha256"])+'</code></p>'
    return _wrap(name+" · 热量分解",body)
