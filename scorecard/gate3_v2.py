"""Gate 3 v2: 190-item list, ERA5-only calibration and freeze.

Decision rule, z model and null are v1's unchanged (null_model.py: trend z with Santer n_eff, T = max_i |z_i| with
one-sided z_i for 'log1' items, critical T* = max of the 28 held-out ERA5 years, nested end-to-end false-alarm check,
alpha3 = 1/29). Only the statistic list changes. Chosen after an ERA5-only comparison of candidate lists.

List (190), in this frozen order:
  F1t  t2m annual mean of monthly zonal means, 6 v1 latitude bands                                   6   two-sided
  R1   annual mean of regional monthly means, 10 core channels x 3 regions                          30   two-sided
  R2   first annual harmonic A_c, A_s of the regional monthly means, 10 x 3 x 2                      60   two-sided
  F3r  log Gleckler space-time RMSE vs fit-set median monthly maps, 10 x 3                           30   one-sided
  WD   log mean over 12 months of W1(own-month anomalies, fit-set mean quantile function), 10 x 3   30   one-sided
  SW   log sliced W1 (32 fixed directions) of the standardised 10-channel anomaly vector, 3 regions   3   one-sided
  F5m  log 500 hPa zonal KE band energy, bands 1-9 / 10-39 / 40-89, NH/SH x DJF/JJA                 12   two-sided
  F6   log ageostrophic/geostrophic ratio, 850 and 500 hPa, 2 hemispheres x DJF/JJA (v1)             8   two-sided
  F8r  log hypsometric residual RMS, 3 regions x DJF/JJA, v1 850 hPa above-ground mask               6   two-sided
  F9   dry-air surface pressure in-year slope (v1, no trend fit)                                      1   two-sided
  F10  log band-pass z500 variance, NPac/NAtl x DJF/JJA (v1)                                          4   two-sided
core channels: dist_year.CORE; regions: NH 30-90N, TR 30S-30N, SH 30-90S (exact cell-area weights).
WD/SW reference for a year: mean quantile function of the fit set without that year (out of sample);
F3r reference: per-gridpoint median of the fit set's monthly maps (v1 convention).

  nice -n 15 python gate3_v2.py --root ROOT   -> ROOT/a2v2/null_T_v2.json, gate3_model_v2.npz, thresholds_v2.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as SS

import null_model as N
import stats as S
from dist_year import CORE, REGIONS
from spectra import band_energy

CORE_I = [S.CI[c] for c in CORE]
RN = list(REGIONS)
RW = [S.band_weights(hi, lo) for hi, lo in REGIONS.values()]
PH = 2 * np.pi * (np.arange(12) + 0.5) / 12
M_EXPECTED = 190

F1T_NAMES = [f'F1 t2m band{b}' for b in range(6)]
R12_NAMES = ([f'R1 {c} {r}' for c in CORE for r in RN] + [f'R2 {c} {r} Ac' for c in CORE for r in RN]
             + [f'R2 {c} {r} As' for c in CORE for r in RN])
F3R_NAMES = [f'F3r {c} {r}' for c in CORE for r in RN]
WD_NAMES = [f'WD {c} {r}' for c in CORE for r in RN]
SW_NAMES = [f'SW {r}' for r in RN]


def f1t2m(mm_core):
    return S.zonal_bands(mm_core[:, CORE.index('t2m')].astype(np.float64)).mean(0)


def r12(mm_core):
    rz = np.stack([S.area_mean(mm_core.astype(np.float64), roww=rw) for rw in RW], -1)     # [12, 10, 3]
    return np.concatenate([rz.mean(0).ravel(), (2 * (rz * np.cos(PH)[:, None, None]).mean(0)).ravel(),
                           (2 * (rz * np.sin(PH)[:, None, None]).mean(0)).ravel()])


def f3r(mm_core, ref_core):
    d2 = (mm_core.astype(np.float64) - ref_core) ** 2
    return np.log(np.sqrt(np.stack([S.area_mean(d2, roww=rw).mean(0) for rw in RW], -1))).ravel()


def wd(qa_y, bar):
    return np.log(np.abs(qa_y - bar).mean((0, 3))).ravel()


def sw(qs_y, bar):
    return np.log(np.abs(qs_y - bar).mean((0, 2, 3)))


def fixed_part(c, mask_in):
    """items that need no reference: F5m, F6, F8r, F9, F10"""
    names, vals, kinds = [], [], []

    def add(n, v, k):
        names.append(n), vals.append(float(v)), kinds.append(k)
    for h in ('NH', 'SH'):
        E = c['spec'][f'{h}_500']
        for s, ms in N.SEAS.items():
            be = band_energy(E[list(ms)].mean(0))
            for bn, v in (('1-9', be[0] + be[1]), ('10-39', be[2] + be[3]), ('40-89', be[4])):
                add(f'F5m {h}500 {s} {bn}', np.log(v), 'lin')
    geo, _, _ = S.masked_physics(c, mask_in, N.MIN_POINTS)
    for h in range(2):
        for li, p in ((1, 850), (2, 500)):
            for si, s in enumerate(('DJF', 'JJA')):
                add(f'F6 hem{h} {p} {s}', np.log(geo[h, li, si]), 'lin')
    m850 = S.above_ground(mask_in, 850)
    for r, rw in zip(RN, RW):
        mm = m850 & (rw > 0)[:, None]
        if mm.sum() < N.MIN_POINTS:
            raise SystemExit(f'F8r {r}: fewer than {N.MIN_POINTS} above-ground points')
        w = rw[:, None] * mm
        for si, s in enumerate(('DJF', 'JJA')):
            add(f'F8r {r} {s}', np.log(np.sqrt(np.nansum(w * c['hyps2_map'][si]) / w.sum())), 'lin')
    add('F9 dry_slope', c['dry_slope'], 'flat')
    st = S.storm_track(c)
    for ri, reg in enumerate(S.STORM_REGIONS):
        for si, s in enumerate(('DJF', 'JJA')):
            add(f'F10 {reg} {s}', st[ri, si], 'lin')
    return names, np.array(vals), kinds


def vector(mm_core, qa, qs, fixed_vals, ref_core, bar_a, bar_s):
    return np.concatenate([f1t2m(mm_core), r12(mm_core), f3r(mm_core, ref_core), wd(qa, bar_a), sw(qs, bar_s),
                           fixed_vals])


class Builder:
    def __init__(self, comps, mask_in, dist):
        self.years = sorted(comps)
        self.mm = {y: comps[y]['mm'][:, CORE_I] for y in self.years}
        self.fixed = {y: fixed_part(comps[y], mask_in) for y in self.years}
        self.qa = {y: dist[y]['qa'].astype(np.float64) for y in self.years}
        self.qs = {y: dist[y]['qs'].astype(np.float64) for y in self.years}
        fn, _, fk = self.fixed[self.years[0]]
        self.names = F1T_NAMES + R12_NAMES + F3R_NAMES + WD_NAMES + SW_NAMES + fn
        self.kinds = ['lin'] * 96 + ['log1'] * 63 + fk
        self.cache = {}

    def ref(self, fit):
        k = tuple(fit)
        if k not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[k] = np.median(np.stack([self.mm[y] for y in fit]), 0)
        return self.cache[k]

    def bars(self, years):
        return np.mean([self.qa[v] for v in years], 0), np.mean([self.qs[v] for v in years], 0)

    def vec(self, y, fit):
        ba, bs = self.bars([v for v in fit if v != y])
        return vector(self.mm[y], self.qa[y], self.qs[y], self.fixed[y][1], self.ref(fit), ba, bs)

    def matrix(self, fit):
        return np.stack([self.vec(y, fit) for y in fit])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def calibrate(root, log=print):
    years = list(range(1990, 2018))
    t0 = time.time()
    comps = N.load_components(root, years)
    dist = {y: np.load(root / 'v2check' / 'dist' / f'dist_{y}.npz') for y in years}
    dsha = {str(dist[y]['code_sha256']) for y in years}
    if dsha != {sha(Path(__file__).parent / 'dist_year.py')}:
        raise SystemExit(f'distribution files were made by different dist_year.py versions: {dsha}')
    mask_in = N.formal_mask_input(comps)
    B = Builder(comps, mask_in, dist)
    names, kinds = B.names, B.kinds
    allv = np.stack([B.vec(y, years) for y in years])
    if len(names) != M_EXPECTED or not np.all(np.isfinite(allv)):
        raise SystemExit(f'list check failed: m = {len(names)}, finite = {np.isfinite(allv).all()}')
    log(json.dumps({'m': len(names), 'load_s': round(time.time() - t0)}))
    T_out, Z_out = {}, {}
    for y in years:
        fit = [v for v in years if v not in N.excl(y, years)]
        z = N.zscores(B.vec(y, fit), y, B.matrix(fit), fit, kinds, 'trend')
        Z_out[y], T_out[y] = z, N.tstat(z, kinds)
    log(json.dumps({'outer_done_s': round(time.time() - t0)}))
    crit = {}
    for y in years:
        Ty = []
        for zy in years:
            if zy == y:
                continue
            fit = [v for v in years if v not in ({y} | N.excl(zy, years))]
            Ty.append(N.tstat(N.zscores(B.vec(zy, fit), zy, B.matrix(fit), fit, kinds, 'trend'), kinds))
        crit[y] = max(Ty)
        log(json.dumps({'nested_year': y, 'crit': crit[y], 'T': T_out[y], 's': round(time.time() - t0)}))
    flagged = [y for y in years if T_out[y] > crit[y]]
    Z = np.stack([Z_out[y] for y in years])
    pvals = np.array([SS.shapiro(Z[:, i]).pvalue for i in range(Z.shape[1])])
    # model-side frozen parameters (fit years exclude 2016, 2017; y0 = 2016.96)
    fit_m = [v for v in years if v not in N.MODEL_EXCLUDE]
    Vm = B.matrix(fit_m)
    Pm = N.fit_params(Vm, fit_m, 'trend')
    Pc = N.fit_params(Vm, fit_m, 'const')
    bar_a, bar_s = B.bars(fit_m)
    out = {'spec': 'gate 3 v2', 'mode': 'trend', 'years': years, 'm': len(names),
           'names': names, 'kinds': kinds,
           'T_out': {str(y): T_out[y] for y in years}, 'critical_for_model': float(max(T_out.values())),
           'argmax_year': int(max(T_out, key=T_out.get)), 'alpha3': 1 / (len(years) + 1),
           'nested_crit': {str(y): crit[y] for y in years}, 'end_to_end_flagged_gate3': flagged,
           'n_flagged_gate3': len(flagged),
           'normality': {'n_non_normal_p01': int((pvals < 0.01).sum()),
                         'non_normal': [names[i] for i in np.where(pvals < 0.01)[0]]},
           'top_stats_by_year': {str(y): [names[i] for i in np.argsort(-np.where(np.asarray(kinds) == 'log1', Z_out[y],
                                                                                np.abs(Z_out[y])))[:3]] for y in years},
           'stats_sha256_set': sorted({c['stats_sha256'] for c in comps.values()}),
           'dist_code_sha256': sorted(dsha),
           'dist_files_sha256': {str(y): sha(root / 'v2check' / 'dist' / f'dist_{y}.npz') for y in years},
           'scale_file_sha256': sha(root / 'v2check' / 'scale.json'),
           'seconds': round(time.time() - t0)}
    a2 = root / 'a2v2'
    a2.mkdir(exist_ok=True)
    np.savez(a2 / 'gate3_model_v2.npz', names=np.array(names), kinds=np.array(kinds), fit_years=np.array(fit_m),
             y0=np.array(N.MODEL_Y0), a=Pm['a'], b=Pm['b'], sig=Pm['sig'], neff=Pm['neff'], n=np.array(Pm['n']),
             ybar=np.array(Pm['ybar']), sxx=np.array(Pm['sxx']), res=Pm['res'], a_const=Pc['a'], sig_const=Pc['sig'],
             neff_const=Pc['neff'], flat=np.asarray(kinds) == 'flat', ref_monthly_maps_core=B.ref(fit_m).astype(np.float32),
             bar_qa=bar_a, bar_qs=bar_s, formal_mask_input=mask_in, critical=np.array(out['critical_for_model']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--freeze-only', action='store_true')
    a = ap.parse_args()
    root = Path(a.root)
    if a.freeze_only:
        return freeze(root)
    out = calibrate(root)
    txt = json.dumps(out, indent=1, default=float)
    (root / 'a2v2' / 'null_T_v2.json').write_text(txt)
    print(json.dumps({k: out[k] for k in ('m', 'critical_for_model', 'argmax_year', 'alpha3', 'n_flagged_gate3',
                                          'end_to_end_flagged_gate3', 'seconds')}, default=float))
    freeze(root)



def freeze(root):
    """thresholds_v2.json: gate 1 and gate 2 carried over unchanged from thresholds_v1, gate 3 replaced by v2"""
    here = Path(__file__).parent
    a2v2 = root / 'a2v2'
    v1 = json.loads((root / 'a2' / 'thresholds_v1.json').read_text())
    g3 = json.loads((a2v2 / 'null_T_v2.json').read_text())
    code = ['stats.py', 'spectra.py', 'null_model.py', 'gate1_calib.py', 'era5_year_stats.py', 'regrid.py', 'skill.py',
            'check_year.py', 'a2_finalize.py', 'dist_year.py', 'gate3_v2.py']
    thr = {'version': 'thresholds_v2', 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
           'basis': 'ERA5 1990-2017 only; no model output read; 2018 untouched',
           'supersedes': {'file': 'a2/thresholds_v1.json', 'sha256': sha(root / 'a2' / 'thresholds_v1.json'),
                          'what_changed': 'gate 3 statistic list only (477 -> 190); decision rule unchanged'},
           'spec': {'version': 'gate 3 v2'},
           'code_sha256': {f: sha(here / f) for f in code},
           'input_year_files_sha256': v1['input_year_files_sha256'],
           'gate1': dict(v1['gate1'], status='carried over unchanged from thresholds_v1; P1/P99 revision pending'),
           'gate2': v1['gate2'],
           'gate3': {'m': g3['m'], 'names_sha256': hashlib.sha256('\n'.join(g3['names']).encode()).hexdigest(),
                     'mode': 'trend', 'critical_T': g3['critical_for_model'], 'argmax_year': g3['argmax_year'],
                     'alpha3': g3['alpha3'],
                     'decision': 'deviates if T_model = max_i |z_i| (log1 kinds: z_i) > critical_T',
                     'end_to_end_flagged': g3['end_to_end_flagged_gate3'],
                     'n_non_normal_p01': g3['normality']['n_non_normal_p01'],
                     'formal_mask': v1['gate3']['formal_mask'],
                     'dist_code_sha256': g3['dist_code_sha256'], 'scale_file_sha256': g3['scale_file_sha256'],
                     'bh_listing': 'BH-FDR q = 0.10 for listing only, parametric p from t(n_eff - 2)',
                     'model_file': 'a2v2/gate3_model_v2.npz', 'model_file_sha256': sha(a2v2 / 'gate3_model_v2.npz'),
                     'null_file': 'a2v2/null_T_v2.json', 'null_file_sha256': sha(a2v2 / 'null_T_v2.json')},
           'diagnostic_1000hPa_geostrophic_ratio': v1['diagnostic_1000hPa_geostrophic_ratio'],
           'diagnostics_from_v1_list': 'F1 (other than t2m), F2, F3, F4, F5 at 850 hPa and 5-band split, F7, F8 by band: '
                                       'reported, not in any decision',
           'revision_rule': v1['revision_rule']}
    txt = json.dumps(thr, indent=1, ensure_ascii=False, default=float)
    (a2v2 / 'thresholds_v2.json').write_text(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    (a2v2 / 'thresholds_v2.json.sha256').write_text(h + '\n')
    print(json.dumps({'thresholds_v2_sha256': h, 'm': g3['m'], 'critical_T': g3['critical_for_model']}))


if __name__ == '__main__':
    main()
