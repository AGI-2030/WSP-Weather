#!/usr/bin/env python3
"""Reproduce all held-out 2020 benchmark and ablation tables directly from archived JSON outputs.

Usage:
    python3 results/reproduce_paper_tables.py
"""
import glob
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CAL = json.loads((HERE / "calibration" / "gate3_v4_2019_params.json").read_text())

NAMES = CAL["names"]
KINDS = np.array(CAL["kinds"])
IDX = {nm: i for i, nm in enumerate(NAMES)}
AREA_W = {k: np.array(v) for k, v in CAL["area_weights_NH_TR_SH"].items()}
Y0 = float(CAL["eval_year_y0"])

TR = {k: np.array(v, dtype=np.float64) for k, v in CAL["trend"].items()}
CO = {k: np.array(v, dtype=np.float64) for k, v in CAL["const"].items()}
PRED_TR = TR["a"] + TR["b"] * Y0
DENOM_TR = TR["sig"] * np.sqrt(1.0 + 1.0 / TR["neff"] + ((Y0 - TR["ybar"]) ** 2 / TR["sxx"]) * (TR["n"] / TR["neff"]))
DENOM_CO = CO["sig"] * np.sqrt(1.0 + 1.0 / CO["neff"])


def invert_z(zd):
    out = {}
    for nm, zv in zd.items():
        i = IDX[nm]
        out[nm] = float(CO["a"][i] + zv * DENOM_CO[i]) if KINDS[i] == "flat" else float(PRED_TR[i] + zv * DENOM_TR[i])
    return out


def load_members(paths):
    mems = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        if "panel" in d:
            mems.extend(d["panel"]["year"]["members"])
        elif "year" in d and "members" in d["year"]:
            mems.extend(d["year"]["members"])
        else:
            mems.append(d)
    return mems


def day5_from_files(paths, orig_rmse=None, summary_entry=None):
    if summary_entry is not None:
        ratios = summary_entry["day5_rmse_ratio"]
        return {v: orig_rmse[v] * ratios[v] for v in orig_rmse if v in ratios}
    for p in paths:
        d = json.loads(Path(p).read_text())
        rm = d.get("panel", {}).get("short", {}).get("rmse_mean", {})
        if rm and isinstance(next(iter(rm.values())), dict):
            return {v: rm[v]["20"] for v in rm if "20" in rm[v]}
    return {}


def annual_benchmarks(mems):
    horizons = [
        365.0 if (m.get("leave_step") is None and m.get("steps_run") == 1459)
        else (m.get("leave_step") or m.get("steps_run", 0)) / 4.0
        for m in mems
    ]
    ok = [m for m in mems if m.get("z") and m["z"].get("v4")]
    res = {"horizon_d": float(np.mean(horizons)), "n_surv": len(ok), "n_tot": len(mems)}
    if not ok:
        return res
    ss = [invert_z(m["z"]["v4"]) for m in ok]
    res["clim_z500"] = float(np.mean([np.sqrt(np.sum(AREA_W["z500"] * np.array([np.exp(s[f"F3r z500 {r}"]) ** 2 for r in ("NH", "TR", "SH")]))) for s in ss]))
    res["clim_t2m"]  = float(np.mean([np.sqrt(np.sum(AREA_W["t2m"]  * np.array([np.exp(s[f"F3r t2m {r}"]) ** 2  for r in ("NH", "TR", "SH")]))) for s in ss]))
    res["seas_t2m"]  = float(np.mean([np.sqrt(np.sum(AREA_W["t2m"]  * np.array([
        (s[f"R2 t2m {r} Ac"] - PRED_TR[IDX[f"R2 t2m {r} Ac"]]) ** 2 +
        (s[f"R2 t2m {r} As"] - PRED_TR[IDX[f"R2 t2m {r} As"]]) ** 2
        for r in ("NH", "TR", "SH")
    ]))) for s in ss]))
    res["wd_t2m"]    = float(np.mean([np.sum(AREA_W["t2m"] * np.array([np.exp(s[f"WD t2m {r}"]) for r in ("NH", "TR", "SH")])) for s in ss]))
    stk = [k for k in NAMES if k.startswith("F10 ")]
    res["storm_pct"] = float(np.mean([np.mean([abs(np.exp(s[k] - PRED_TR[IDX[k]]) - 1.0) * 100.0 for k in stk]) for s in ss]))
    f6k = [k for k in NAMES if k.startswith("F6 ")]
    res["ageo_pct"]  = float(np.mean([np.mean([abs(np.exp(s[k] - PRED_TR[IDX[k]]) - 1.0) * 100.0 for k in f6k]) for s in ss]))
    res["viol"]      = float(np.mean([m["gate3"]["v4"]["n_items_above_critical"] for m in ok]))
    res["T"]         = float(np.mean([m["gate3"]["v4"]["T"] for m in ok]))
    return res


HDR = (f"{'Model':9s} {'Method':22s} | {'5d Z500':>7s} {'5d T850':>7s} {'5d T2m':>6s} | {'Horizon':>7s} "
       f"{'ClimZ500':>8s} {'ClimT2m':>7s} {'SeasT2m':>7s} {'AnomW1':>7s} {'Storm%':>7s}")


def print_rows(rows):
    print(HDR)
    print("-" * len(HDR))
    for arch, meth, paths, orig_d5, sum_e in rows:
        d5 = day5_from_files(paths, orig_d5, sum_e)
        mems = sum_e["year"]["members"] if (sum_e and not paths) else load_members(paths)
        ann = annual_benchmarks(mems)
        star = "*" if 0 < ann["n_surv"] < ann["n_tot"] else ""
        z5 = f"{d5['z500']:7.1f}" if "z500" in d5 else "    ---"
        t8 = f"{d5['t850']:7.2f}" if "t850" in d5 else "    ---"
        t2 = f"{d5['t2m']:6.2f}"  if "t2m"  in d5 else "   ---"
        hz = f"{ann['horizon_d']:6.1f}{star}"
        if ann["n_surv"] > 0:
            cz = f"{ann['clim_z500']:7.1f}{star}"
            ct = f"{ann['clim_t2m']:6.2f}{star}"
            st = f"{ann['seas_t2m']:6.2f}{star}"
            wd = f"{ann['wd_t2m']:6.3f}{star}"
            sp = f"{ann['storm_pct']:6.1f}{star}"
        else:
            cz, ct, st, wd, sp = ("Diverged" if ann["horizon_d"] < 30 else "    ---"), "    ---", "    ---", "    ---", "    ---"
        print(f"{arch:9s} {meth:22s} | {z5} {t8} {t2} | {hz:>7s} {cz:>8s} {ct:>7s} {st:>7s} {wd:>7s} {sp:>7s}")


def print_table1():
    print("=" * 116)
    print("TABLE 1: Held-Out 2020 Cross-Architecture Evaluation (Pangu-6h: round-2 edit)")
    print("=" * 116)
    h20 = HERE / "heldout_2020"
    sfno_orig_d5 = day5_from_files([h20 / "sfno/original.json"])
    sfno_sum = json.loads((h20 / "sfno/wsp_summary.json").read_text())["Sb2_03"]
    fcn_orig_d5 = day5_from_files([h20 / "fcn_v0/original.json"])
    fcn_sum = json.loads((h20 / "fcn_v0/wsp_summary.json").read_text())["Sb5_01"]
    print_rows([
        ("SFNO",     "Original",              [h20 / "sfno/original.json"], None, None),
        ("SFNO",     "GD (Native Loss)",      sorted(glob.glob(str(h20 / "sfno/gd_native_s[0-2].json"))), None, None),
        ("SFNO",     "GD (Drift & Env. Reg.)",sorted(glob.glob(str(h20 / "sfno/gd_drift_reg_s[0-2].json"))), None, None),
        ("SFNO",     "WSP (Ours)",            sorted(glob.glob(str(h20 / "sfno/wsp_s[0-2].json"))), sfno_orig_d5, sfno_sum),
        ("Pangu-6h", "Original",              [h20 / "pangu6/original.json"], None, None),
        ("Pangu-6h", "GD (Native Loss)",      sorted(glob.glob(str(h20 / "pangu6/gd_native_s[0-2].json"))), None, None),
        ("Pangu-6h", "GD (Drift & Env. Reg.)",sorted(glob.glob(str(h20 / "pangu6/gd_drift_reg_s[0-2].json"))), None, None),
        ("Pangu-6h", "WSP (Ours)",            sorted(glob.glob(str(h20 / "pangu6/wsp_s[0-2].json"))), None, None),
        ("FCN v0",   "Original",              [h20 / "fcn_v0/original.json"], None, None),
        ("FCN v0",   "GD (Native Loss)",      [h20 / "fcn_v0/gd_native_all.json"], None, None),
        ("FCN v0",   "GD (Drift & Env. Reg.)",[h20 / "fcn_v0/gd_drift_reg_all.json"], None, None),
        ("FCN v0",   "WSP (Ours)",            [], fcn_orig_d5, fcn_sum),
    ])


def print_sinkhorn():
    print("\n" + "=" * 116)
    print("APPENDIX TABLE: Sinkhorn OT attractor baseline (tuned on 2016-2017), held-out 2020")
    print("=" * 116)
    h20 = HERE / "heldout_2020"
    print_rows([
        ("SFNO",     "GD (Sinkhorn OT)",      sorted(glob.glob(str(h20 / "sfno/gd_sinkhorn_ot_s[0-2].json"))), None, None),
        ("Pangu-6h", "GD (Sinkhorn OT)",      sorted(glob.glob(str(h20 / "pangu6/gd_sinkhorn_ot_s[0-2].json"))), None, None),
        ("FCN v0",   "GD (Sinkhorn OT)",      [h20 / "fcn_v0/gd_sinkhorn_ot_all.json"], None, None),
    ])


def print_pangu_round3():
    """the Pangu-6h round-3 edit the controller froze, quoted in the text (violations, T)"""
    print("\n" + "=" * 116)
    print("Pangu-6h round-3 edit frozen by the controller (held-out 2020)")
    print("=" * 116)
    ann = annual_benchmarks(load_members([HERE / "heldout_2020" / "pangu6" / "wsp_round3.json"]))
    print(f"violations={ann['viol']:.1f} | T={ann['T']:.1f}")


def short_readings(eval_dir, orig_rows):
    """48-start 2020 readings of one SFNO variant: day-5 mean RMSE ratio (WeatherBench 2 variables and msl, per start
    against Original), mean day-5 Z500 RMSE, 30-day |a1| and |hmsl| errors, day-5 KE ratios to ERA5 (NH 500 hPa)"""
    rows = [x for f in sorted(glob.glob(str(eval_dir / "test_*of4.json"))) for x in json.loads(Path(f).read_text())["rows"]]
    om = {x["start"]: x for x in orig_rows}
    vk = list(orig_rows[0]["rmse20"].keys())
    rel = float(np.mean([np.mean([x["rmse20"][v] / om[x["start"]]["rmse20"][v] for v in vk]) for x in rows]))
    z5 = float(np.mean([x["rmse20"]["z500"] for x in rows]))
    a1 = float(np.mean([abs(x["seas"]["120"]["a1_model"] - x["seas"]["120"]["a1_era"]) for x in rows if "120" in x["seas"]]))
    hm = float(np.mean([abs(x["seas"]["120"]["hmsl_model"] - x["seas"]["120"]["hmsl_era"]) for x in rows if "120" in x["seas"]]))
    ke = np.median(np.array([x["ke"]["20"]["NH"] for x in rows]), 0)
    ke_s = {s: float(np.mean([x["ke"]["20"]["NH"][2] for x in rows if int(x["month"]) in ms]))
            for s, ms in (("JJA", (6, 7, 8)), ("DJF", (12, 1, 2)))}
    return rel, z5, a1, hm, ke, ke_s


def print_table2_and_causal():
    print("\n" + "=" * 116)
    print("TABLE 2: SFNO Four-Way Ablation on Held-Out 2020 (gradient arms tuned on 2017-2018, as WSP)")
    print("=" * 116)
    ab = HERE / "ablations_2020"
    orig_rows = [x for f in sorted(glob.glob(str(ab / "sfno_4way" / "eval" / "original" / "test_*of4.json")))
                 for x in json.loads(Path(f).read_text())["rows"]]
    arms = [("Original", "original"), ("Adapter-GD", "adapter_gd"), ("Struct-GD", "struct_gd"), ("WSP (Ours)", "wsp")]
    for label, sub in arms:
        rel, z5, a1, hm, ke, ke_s = short_readings(ab / "sfno_4way" / "eval" / sub, orig_rows)
        print(f"{label:12s}: d5 rel={rel:.4f} | d5 Z500={z5:5.1f} | 30d |a1|={a1:.3f} | 30d |hmsl|={hm:5.1f} | "
              f"d5 KE/ERA5 bands 1-9,10-39,40-89,90+ = {' '.join(f'{v:.2f}' for v in ke)} | KE40-89 JJA/DJF={ke_s['JJA']:.2f}/{ke_s['DJF']:.2f}")
    for label, sub in arms:
        ann = annual_benchmarks(load_members(sorted(glob.glob(str(ab / "sfno_4way" / "year" / sub / "2020*.json")))))
        if ann["n_surv"] > 0:
            print(f"{label:12s}: Horizon={ann['horizon_d']:5.1f}d | ClimZ500={ann['clim_z500']:5.1f} | ClimT2m={ann['clim_t2m']:.2f} | "
                  f"SeasT2m={ann['seas_t2m']:.2f} | AgeoWind={ann['ageo_pct']:4.1f}% | StormTrack={ann['storm_pct']:4.1f}% | "
                  f"Viol={ann['viol']:.1f} | T={ann['T']:.1f}")
        else:
            print(f"{label:12s}: Horizon={ann['horizon_d']:5.1f}d | Diverged across all {ann['n_tot']} members")
    print("Sensitivity record, gradient arms tuned on 2016-2017 (same code and grid):")
    for label, sub in (("Adapter-GD", "adapter_gd"), ("Struct-GD", "struct_gd")):
        ann = annual_benchmarks(load_members(sorted(glob.glob(str(ab / "dev2016_2017" / "sfno_4way" / "year" / sub / "2020*.json")))))
        txt = (f"Horizon={ann['horizon_d']:5.1f}d | Viol={ann['viol']:.1f} | T={ann['T']:.1f}" if ann["n_surv"]
               else f"Horizon={ann['horizon_d']:5.1f}d | Diverged across all {ann['n_tot']} members")
        print(f"  {label:12s}: {txt}")

    print("\n" + "=" * 116)
    print("SFNO B1 Causal Reversal & No-LLM Closed-Form Control (Held-Out 2020; CLS fitted on 2017-2018)")
    print("=" * 116)
    bc = json.loads((ab / "sfno_b1_causal" / "b1_causal.json").read_text())
    p1, p2 = bc["part1_summary"], bc["part2_summary"]
    for k in ("original", "u_old_raw", "alpha_1.00", "alpha_0.75", "alpha_0.50", "alpha_0.25", "alpha_0.00", "u_ridge_r", "u_cls_2scalar"):
        s1 = p1.get(k, {})
        d5 = p2.get(k, {})
        if s1 or d5:
            da1 = f"{s1['da1_mean']:+.4f} K" if "da1_mean" in s1 else "  0.0000 K"
            dh  = f"{s1['dhmsl_mean']:+6.2f} Pa" if "dhmsl_mean" in s1 else " +0.00 Pa"
            print(f"{k:15s}: 1-step da1={da1}, dhmsl={dh} | 5d a1_err={d5.get('a1_err_mean', 0.0):+.3f} K, hmsl_bias={d5.get('hmsl_err_mean', 0.0):+6.2f} Pa, |hmsl|={d5.get('hmsl_abs_err_mean', 0.0):5.2f} Pa")
    snr = lambda k: abs(p1[k]["da1_mean"]) / abs(p1[k]["dhmsl_mean"])
    o, c = p2["original"], p2["u_cls_2scalar"]
    print(f"CLS: 1-step |da1|/|dhmsl| = {snr('u_cls_2scalar') / snr('u_old_raw'):.1f}x that of u_old | 5-day a1 error cut "
          f"{100 * (1 - abs(c['a1_err_mean']) / abs(o['a1_err_mean'])):.0f}% | 5-day |hmsl| = {c['hmsl_abs_err_mean'] / o['hmsl_abs_err_mean']:.3f}x Original")
    ann = annual_benchmarks(load_members(sorted(glob.glob(str(ab / "sfno_b1_causal" / "cls2scalar_s*.json")))))
    print(f"CLS 1-year: Horizon={ann['horizon_d']:5.1f}d | ClimZ500={ann['clim_z500']:5.1f} | ClimT2m={ann['clim_t2m']:.2f} | "
          f"SeasT2m={ann['seas_t2m']:.2f} | Viol={ann['viol']:.1f} | T={ann['T']:.1f}")


if __name__ == "__main__":
    print_table1()
    print_sinkhorn()
    print_pangu_round3()
    print_table2_and_causal()
