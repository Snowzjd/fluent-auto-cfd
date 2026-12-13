"""Reproduce the pinned local 5 MPa N2 and NIST 316 property inputs. No solver calls."""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
from math import fsum, isfinite, log10
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "fluent-auto-cfd" if (ROOT / "fluent-auto-cfd/scripts").is_dir() else ROOT
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
from fluent_cfd.physics.material_library import Material
from fluent_cfd.physics.nitrogen import MATERIAL_SHA256

P_REF = 5_000_000
NAMES = ("density_kg_m3", "specific_heat_j_kg_k", "thermal_conductivity_w_m_k", "dynamic_viscosity_pa_s")
T_NODES = tuple(range(150, 301, 2))
STEEL_SOURCE = "https://trc.nist.gov/cryogenics/materials/316Stainless/316Stainless_rev.htm"
# NIST 316 stainless steel, log10(T) fit. Specific Heat 2 applies at 50–300 K.
K316 = (-1.4087, 1.3982, .2543, -.6260, .2334, .4256, -.4658, .1650, -.0199)
CP316 = (-1879.464,3643.198,76.70125,-6176.028,7437.6247,-4305.7217,1382.4627,-237.22704,17.05262)


def _fit(t, coeffs):
    if not 50 <= t <= 300:
        raise ValueError("Outside selected 316 fit interval")
    return 10**fsum(c * log10(t)**i for i, c in enumerate(coeffs))


def _sample(engine, t, p=P_REF):
    raw = engine.tp(float(t), float(p))
    if (raw["phase"] != "supercritical" or raw["temperature_k"] != t or raw["pressure_pa"] != p
            or raw["reference_state"] != "DEF" or raw["fluids"] != ["NITROGEN.FLD"]
            or raw["mole_fractions"] != [1.0] or raw["molecular_weight_g_mol"] != 28.01348):
        raise ValueError("Expected a pure supercritical N2 TP flash at the specified point")
    raw["specific_heat_j_kg_k"] = raw["cp_j_kg_k"]
    if any(not isfinite(raw[n]) or raw[n] <= 0 for n in (*NAMES,"prandtl")) or not isfinite(raw["enthalpy_j_kg"]):
        raise ValueError("Invalid REFPROP point")
    pr = raw["cp_j_kg_k"] * raw["dynamic_viscosity_pa_s"] / raw["thermal_conductivity_w_m_k"]
    if abs(pr/raw["prandtl"]-1) > 1.e-11:
        raise ValueError("Inconsistent property units")
    return raw


def _table(values):
    return {"temperature_k": list(T_NODES), "values": [float(format(x,".12g")) for x in values]}


def build(engine, root):
    points = [_sample(engine,t) for t in T_NODES]
    first = points[0]
    fluid = {"kind":"fluid","fluent_name":"scn2","valid_temperature_k":[150,220],
             "source":"NIST REFPROP "+first["refprop_version"]+" | NITROGEN.FLD | DEF | 5 MPa (absolute)",
             **{key:_table(row[key] for row in points) for key in NAMES}}
    solid = {"kind":"solid","fluent_name":"ss316","valid_temperature_k":[150,220],
             "source":"NIST cryogenic 316 k(T), cp(T) | nominal density 8000 kg/m3 for steady CHT",
             "density_kg_m3":8000.0,"specific_heat_j_kg_k":_table(_fit(t,CP316) for t in T_NODES),
             "thermal_conductivity_w_m_k":_table(_fit(t,K316) for t in T_NODES)}
    materials = {"fluid":fluid,"solid":solid}
    template = {"physics":{"model":"conjugate-heat-transfer","formulation":"pressure-based","energy":True,
                            "viscous":"laminar","operating_pressure_pa":P_REF,"gravity":False,
                            "exterior_heat_flux_w_m2":0.0},"materials":materials,
                "criteria":{"advective_check":"diagnostic"}}
    f, s = (Material.model_validate(obj) for obj in (fluid,solid))
    signature = sha256(json.dumps({"fluid":f.model_dump(mode="json"),"solid":s.model_dump(mode="json")},
                        sort_keys=True, allow_nan=False, separators=(",",":")).encode("utf8")).hexdigest()
    if signature != MATERIAL_SHA256:
        raise ValueError("Rebuilt tables differ from the qualified REFPROP 9.1 and NIST 316 material profile")
    max_abs = {name:0.0 for name in NAMES}
    max_p = max_abs.copy()
    max_ss = {name:0.0 for name in NAMES[1:3]}
    for i in range(1500,2201):
        t = i/10
        ref = _sample(engine,t)
        seen = f.at(t)
        for key in NAMES:
            max_abs[key] = max(max_abs[key],abs(seen[key]/ref[key]-1))
        for key, coeffs in zip(NAMES[1:3], (CP316,K316), strict=True):
            max_ss[key] = max(max_ss[key], abs(s.at(t)[key]/_fit(t,coeffs)-1))
        for p in (P_REF-1000,P_REF+1000):
            shifted = _sample(engine,t,p)
            for key in NAMES:
                max_p[key] = max(max_p[key],abs(shifted[key]/ref[key]-1))
    diff = _sample(engine,200)["enthalpy_j_kg"] - _sample(engine,160)["enthalpy_j_kg"]
    table_diff = f.enthalpy_delta(160,200)
    checks={"interpolation":max(max_abs.values()) < .003, "pressure_sensitivity":max(max_p.values()) < .001,
            "steel_fit_interpolation":max(max_ss.values()) < .001, "enthalpy_delta":abs(table_diff/diff-1) < .001}
    evidence = {"schema":"fluent-auto-cfd/scn2-property-audit-v1","passed":all(checks.values()),
        "material_sha256":signature,"checks":checks,"solver_started":False,
        "source":fluid["source"],"version_source":first["refprop_version_source"],
        "dll_sha256":sha256(Path(engine.dll_path).read_bytes()).hexdigest(),
        "fluid_sha256":sha256((root/"FLUIDS/NITROGEN.FLD").read_bytes()).hexdigest(),
        "pressure_pa":P_REF, "input_pair":"T [K], absolute P [Pa]", "temperature_nodes_k":T_NODES,
        "checked_temperature_interval_k":[150,220],"temperature_spacing_test_k":.1,"temperatures_compared":701,
        "pressure_offsets_pa":[-1000,1000],"maximum_interpolation_relative_error":max_abs,
        "maximum_isobaric_approximation_relative_error_at_offsets":max_p,
        "steel_source":STEEL_SOURCE,"steel_density_basis":"Nominal constant. No solid transient energy term.",
        "maximum_steel_interpolation_relative_error":max_ss,"steel_published_fit_error_fraction":.02,
        "reference_enthalpy_rise_160_to_200_j_kg":diff, "tabulated_cp_integral_160_to_200_j_kg":table_diff,
        "relative_enthalpy_rise_error":abs(table_diff/diff-1),
        "reference_points":[{n:r[n] for n in ("temperature_k", *NAMES, "prandtl", "enthalpy_j_kg")}
                            for r in points if r["temperature_k"] in (150,160,180,200,220)],
        "scope":"Model-to-table and pressure sensitivity checks only. No experimental validation or full p,T EOS."}
    if not all(checks.values()):
        raise ValueError(f"Property audit rejected: {checks}, {max_abs}, {max_p}, {max_ss}")
    return template, evidence


def _save(path, value, check):
    text = json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2)+"\n"
    if check:
        if path.read_bytes() != text.encode("utf-8"):
            raise ValueError(f"Reference differs: {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(text)


def _load_engine(refprop_root, api_script=None):
    if api_script is None:
        if __package__:
            from .refprop_nitrogen import RefpropNitrogen
        else:
            from refprop_nitrogen import RefpropNitrogen
        return RefpropNitrogen(refprop_root)
    spec = importlib.util.spec_from_file_location("local_refprop", api_script.resolve(strict=True))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LegacyRefprop(refprop_root, ["NITROGEN.FLD"], None)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refprop-root",type=Path,required=True,help="Local REFPROP 9.1 installation directory")
    cli.add_argument("--api-script",type=Path,help="Optional trusted legacy refprop_tp.py override")
    cli.add_argument("--template",type=Path,default=SKILL_ROOT/"templates/scn2-ss316.json")
    cli.add_argument("--audit",type=Path,default=ROOT/"docs/pche/properties.json")
    cli.add_argument("--check",action="store_true",help="Recompute and compare in memory without writing")
    args=cli.parse_args(argv)
    template_path, audit_path = args.template.resolve(), args.audit.resolve()
    if template_path == audit_path or template_path in audit_path.parents or audit_path in template_path.parents:
        cli.error("Template and audit need separate file paths")
    if not args.check and any(path.exists() or path.is_symlink() for path in (args.template, args.audit)):
        cli.error("Refusing to overwrite frozen material or audit. Choose fresh paths or use --check.")
    try:
        engine = _load_engine(args.refprop_root, args.api_script)
        template, audit = build(engine, args.refprop_root)
        _save(args.template,template,args.check)
        _save(args.audit,audit,args.check)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    print(json.dumps({key:audit[key] for key in ("passed","material_sha256","maximum_interpolation_relative_error",
                "maximum_isobaric_approximation_relative_error_at_offsets","relative_enthalpy_rise_error")}))


if __name__ == "__main__":
    main()
