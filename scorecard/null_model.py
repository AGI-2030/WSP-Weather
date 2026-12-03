"""Stage A2, gate 3: final statistic list, trend-aware null, nested leave-one-year-out max-T calibration
(scorecard v1, rev.1).

Formal list (pre-registered rule, decided on ERA5 coverage only): the 481 candidates of the spec minus every unit
that has fewer than 50 above-ground points under the formal mask -> m = 477 (the four F6 1000 hPa units drop out).
Formal mask: above ground at level p where min over the 28 ERA5 years of the yearly sp 1st percentile >= p + 10 hPa.
Diagnostic only (never in thresholds, FWER or pass/fail): F6 at 1000 hPa with the MEAN-surface-pressure mask
(28-year mean sp >= 1010 hPa), reported in null_T.json['diag_1000hPa'].

z of a test value s for target year y0, fit years F (n of them), per statistic (vectorised):
  trend mode (default): OLS s = a + b*year on F, residual sd sigma (n-2 dof), r1 = lag-1 autocorrelation of the
      residuals, n_eff = n (1-r1)/(1+r1) if r1 > 0 else n (min 3)  [Santer et al. 2000],
      z = (s - a - b*y0) / (sigma * sqrt(1 + 1/n_eff + (y0-ybar)^2/Sxx * n/n_eff))
  const mode (fallback step 1): b = 0, z = (s - mean) / (sd * sqrt(1 + 1/n_eff))
  rank mode (fallback step 2): residual of s against the trend fit, ranked among the fit residuals,
      z = Phi^-1((#{res_fit < res_s} + 0.5) / (n + 1))
  kind 'flat' (F9): always const mode.
T = max_i over the list of |z_i| (two-sided) or z_i (kind log1, one-sided: larger = worse).

Fit sets: E(y) = {y, y+1} (y = last year: {y-1, y}); model fit set = all \\ {2016, 2017}, y0 = 2016.96.
Null for the model: T_out(y) for the 28 held-out ERA5 years, fit on all \\ E(y) (26 years); critical T* = max_y T_out(y);
  alpha3 = 1/29 under exchangeability.
End-to-end (nested) false-alarm check: year y is flagged when T_out(y) > crit_y = max_{z != y} T_y(z), where T_y(z) is
  fitted on all \\ ({y} union E(z)), so year y never enters its own critical value.
F3/F4 references: per-gridpoint median of the fit years' monthly maps, recomputed for every fit set.

  python null_model.py calibrate --root ROOT [--mode trend]   -> ROOT/a2/null_T.json + gate3_model.npz
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as SS

import stats as S
from spectra import band_energy

CH20 = S.CH[:20]
WAVEB = 5
SEAS = {'DJF': (11, 0, 1), 'JJA': (5, 6, 7)}       # month indices into 12 calendar months
MODEL_EXCLUDE = (2016, 2017)
MODEL_Y0 = 2016.96
MIN_POINTS = 50


# ---------------------------------------------------------------- masks
def formal_mask_input(comps):
    """min over all years of the yearly sp 1st percentile (Pa)"""
    return np.min(np.stack([c['sp_p01'] for c in comps.values()]), 0)


def mean_sp(comps):
    return np.mean(np.stack([c['sp_mean'] for c in comps.values()]), 0)


# ---------------------------------------------------------------- per-year components (loaded once)
def load_components(root, years):
    comps = {}
    for y in years:
        d = np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')
        sp = np.load(root / 'spectra_ref' / f'spec_era5_{y}.npz')
        mm = d['monthly_map']
        comps[y] = {'mm': np.ascontiguousarray(mm[:, :20], dtype=np.float32),
                    'sp_mean': mm[:, S.CI['sp']].astype(np.float64).mean(0),
                    'monthly_zonal': d['monthly_zonal'], 'harm': d['harm'], 'dry_slope': float(d['dry_slope']),
                    'geo_g_map': d['geo_g_map'], 'geo_a_map': d['geo_a_map'], 'lapse_map': d['lapse_map'],
                    'hyps2_map': d['hyps2_map'], 'sp_p01': d['sp_p01'], 'storm_var_map': d['storm_var_map'],
                    'spec': {k: sp[k] for k in sp.files}, 'stats_sha256': str(d['stats_sha256'])}
    return comps


def fixed_part(c, mask_in):
    """everything except F3/F4 (which need a reference), in frozen order; returns names, values, kinds"""
    names, vals, kinds = [], [], []

    def add(n, v, k):
        names.append(n), vals.append(float(v)), kinds.append(k)
    mz = c['monthly_zonal'][:, :20]
    for ci in range(20):
        for b in range(6):
            add(f'F1 {CH20[ci]} band{b}', mz[:, ci, b].mean(), 'lin')
    for ci in range(20):
        for b in range(6):
            add(f'F2 {CH20[ci]} band{b} Ac', c['harm'][ci, b, 0], 'lin')
            add(f'F2 {CH20[ci]} band{b} As', c['harm'][ci, b, 1], 'lin')
    for h in ('NH', 'SH'):
        for p in (500, 850):
            E = c['spec'][f'{h}_{p}']
            for s, ms in SEAS.items():
                be = band_energy(E[list(ms)].mean(0))[:WAVEB]
                for k in range(WAVEB):
                    add(f'F5 {h} {p} {s} wb{k}', np.log(be[k]), 'lin')
    geo, lapse, hyps = S.masked_physics(c, mask_in, MIN_POINTS)
    for h in range(2):
        for li, p in enumerate((1000, 850, 500)):
            for si, s in enumerate(('DJF', 'JJA')):
                add(f'F6 hem{h} {p} {s}', np.log(geo[h, li, si]), 'lin')
    for b in range(6):
        for si, s in enumerate(('DJF', 'JJA')):
            add(f'F7 band{b} {s}', lapse[b, si], 'lin')
            add(f'F8 band{b} {s}', np.log(hyps[b, si]), 'lin')
    add('F9 dry_slope', c['dry_slope'], 'flat')
    st = S.storm_track(c)
    for r, reg in enumerate(S.STORM_REGIONS):
        for si, s in enumerate(('DJF', 'JJA')):
            add(f'F10 {reg} {s}', st[r, si], 'lin')
    return names, np.array(vals), kinds


def rmse_part(mm, ref):
    """F3 (Gleckler space-time RMSE over the 12 months) and F4 (time-mean spatial RMSE), log, per channel"""
    d = mm.astype(np.float64) - ref
    f3 = np.log(np.sqrt(S.area_mean(d ** 2).mean(0)))                        # [20]
    f4 = np.log(np.sqrt(S.area_mean(d.mean(0) ** 2)))                         # [20]
    return f3, f4


RMSE_NAMES = [f'F3 {c} gleckler' for c in CH20] + [f'F4 {c} timemean_rmse' for c in CH20]


def assemble(fixed_names, fixed_vals, fixed_kinds, f3, f4):
    """frozen order: F1, F2, F3, F4, F5, F6, F7, F8, F9, F10"""
    i5 = next(i for i, n in enumerate(fixed_names) if n.startswith('F5'))
    names = fixed_names[:i5] + RMSE_NAMES + fixed_names[i5:]
    vals = np.concatenate([fixed_vals[:i5], f3, f4, fixed_vals[i5:]])
    kinds = fixed_kinds[:i5] + ['log1'] * 40 + fixed_kinds[i5:]
    return names, vals, kinds


# ---------------------------------------------------------------- z scores (vectorised over statistics)
def fit_params(V, years, mode):
    """V [n, m] fit-year values -> dict of arrays for z computation"""
    Y = np.asarray(years, float)
    n = len(Y)
    ybar = Y.mean()
    sxx = ((Y - ybar) ** 2).sum()
    if mode == 'const':
        b = np.zeros(V.shape[1])
        a = V.mean(0)
        res = V - a
    else:
        b = ((Y - ybar)[:, None] * (V - V.mean(0))).sum(0) / sxx
        a = V.mean(0) - b * ybar
        res = V - (a + b * Y[:, None])
    dof = n - 1 if mode == 'const' else n - 2
    sig = np.sqrt((res ** 2).sum(0) / dof)
    r1 = (res[:-1] * res[1:]).sum(0) / np.maximum((res ** 2).sum(0), 1e-300)
    neff = np.where(r1 > 0, n * (1 - r1) / (1 + r1), n)
    neff = np.maximum(neff, 3.)
    return {'a': a, 'b': b, 'sig': sig, 'neff': neff, 'n': n, 'ybar': ybar, 'sxx': sxx, 'res': res, 'mode': mode}


def zscore(s, y0, P, kinds):
    kinds = np.asarray(kinds)
    pred = P['a'] + P['b'] * y0
    if P['mode'] == 'rank':
        r = s - pred
        cnt = (P['res'] < r[None]).sum(0)
        z = SS.norm.ppf((cnt + 0.5) / (P['n'] + 1))
    elif P['mode'] == 'const':
        z = (s - pred) / (P['sig'] * np.sqrt(1 + 1 / P['neff']))
    else:
        z = (s - pred) / (P['sig'] * np.sqrt(1 + 1 / P['neff'] + (y0 - P['ybar']) ** 2 / P['sxx'] * P['n'] / P['neff']))
    return z


def zscores(s, y0, V, years, kinds, mode):
    """F9 ('flat') always uses const mode; others use `mode` (trend | const | rank)"""
    kinds = np.asarray(kinds)
    flat = kinds == 'flat'
    pm = fit_params(V, years, 'const' if mode == 'const' else 'trend')
    if mode == 'rank':
        pm['mode'] = 'rank'
    z = zscore(s, y0, pm, kinds)
    if flat.any():
        pc = fit_params(V[:, flat], years, 'const')
        z[flat] = zscore(s[flat], y0, pc, kinds[flat])
    return z


def tstat(z, kinds):
    kinds = np.asarray(kinds)
    return float(np.max(np.where(kinds == 'log1', z, np.abs(z))))


# ---------------------------------------------------------------- calibration
class Builder:
    """holds per-year fixed parts and monthly maps; builds full vectors for any fit set (F3/F4 reference = median)"""

    def __init__(self, comps, mask_in):
        self.years = sorted(comps)
        self.mm = {y: comps[y]['mm'] for y in self.years}
        self.fixed = {y: fixed_part(comps[y], mask_in) for y in self.years}
        self.ref_cache = {}

    def ref(self, fit):
        key = tuple(fit)
        if key not in self.ref_cache:
            if len(self.ref_cache) > 64:
                self.ref_cache.clear()
            self.ref_cache[key] = np.median(np.stack([self.mm[y] for y in fit]), 0)
        return self.ref_cache[key]

    def vector(self, y, ref):
        fn, fv, fk = self.fixed[y]
        f3, f4 = rmse_part(self.mm[y], ref)
        return assemble(fn, fv, fk, f3, f4)

    def matrix(self, fit, keep):
        ref = self.ref(fit)
        rows = []
        for y in fit:
            names, v, kinds = self.vector(y, ref)
            rows.append(v[keep])
        return np.stack(rows), ref


def excl(y, years):
    last = years[-1]
    return {y, y + 1} if y < last else {y - 1, y}


def calibrate(root, mode='trend', log=print):
    years = sorted(int(p.stem.split('_')[-1]) for p in (root / 'stats_era5').glob('stats_era5_*.npz'))
    if len(years) != 28 or years != list(range(1990, 2018)):
        raise SystemExit(f'need ERA5 1990-2017 stats; found {years}')
    t0 = time.time()
    comps = load_components(root, years)
    shas = sorted({c['stats_sha256'] for c in comps.values()})
    mask_in = formal_mask_input(comps)
    B = Builder(comps, mask_in)
    # frozen list: drop units that are NaN in any year (fewer than MIN_POINTS above-ground points)
    allv = np.stack([B.vector(y, B.ref(years))[1] for y in years])
    names, _, kinds = B.vector(years[0], B.ref(years))
    keep = np.all(np.isfinite(allv), 0)
    dropped = [n for n, k in zip(names, keep) if not k]
    names = [n for n, k in zip(names, keep) if k]
    kinds = [k for k, kk in zip(kinds, keep) if kk]
    log(json.dumps({'candidates': len(keep), 'm': len(names), 'dropped': dropped}))
    # rev.1 (ERA5 coverage only): the formal list is the 481 candidates minus exactly the
    # four F6 1000 hPa units. Any other outcome means the data or the mask are not what the decision was based on: stop.
    expected = [f'F6 hem{h} 1000 {s}' for h in range(2) for s in ('DJF', 'JJA')]
    if sorted(dropped) != sorted(expected) or len(names) != 477:
        raise SystemExit(f'formal list mismatch: dropped {dropped}, m = {len(names)}; expected {expected}, m = 477')
    # outer T and z for every held-out year
    T_out, Z_out = {}, {}
    for y in years:
        fit = [v for v in years if v not in excl(y, years)]
        V, ref = B.matrix(fit, keep)
        s = B.vector(y, ref)[1][keep]
        z = zscores(s, y, V, fit, kinds, mode)
        Z_out[y], T_out[y] = z, tstat(z, kinds)
    log(json.dumps({'outer_done_s': round(time.time() - t0)}))
    # nested critical values
    crit = {}
    for y in years:
        Ty = []
        for zyr in years:
            if zyr == y:
                continue
            fit = [v for v in years if v not in ({y} | excl(zyr, years))]
            V, ref = B.matrix(fit, keep)
            s = B.vector(zyr, ref)[1][keep]
            Ty.append(tstat(zscores(s, zyr, V, fit, kinds, mode), kinds))
        crit[y] = max(Ty)
    log(json.dumps({'nested_done_s': round(time.time() - t0)}))
    flagged = [y for y in years if T_out[y] > crit[y]]
    # normality of the outer z (Shapiro-Wilk, p < 0.01)
    Z = np.stack([Z_out[y] for y in years])
    pvals = np.array([SS.shapiro(Z[:, i]).pvalue for i in range(Z.shape[1])])
    # model-side frozen parameters
    fit_m = [v for v in years if v not in MODEL_EXCLUDE]
    Vm, ref_m = B.matrix(fit_m, keep)
    Pm = fit_params(Vm, fit_m, 'const' if mode == 'const' else 'trend')
    Pc = fit_params(Vm, fit_m, 'const')
    # 1000 hPa diagnostic with the mean-sp mask (excluded from everything above)
    msp = mean_sp(comps)
    diag = {}
    hem = [S.band_weights(70, 30), S.band_weights(-30, -70)]
    above = msp >= (1000. + 10.) * 100.
    pts = [int((above & (hem[h] > 0)[:, None]).sum()) for h in range(2)]
    for y in years:
        c = comps[y]
        row = {}
        for h in range(2):
            w = hem[h][:, None] * (above & (hem[h] > 0)[:, None])
            for si, sname in enumerate(('DJF', 'JJA')):
                a, g = c['geo_a_map'][si, 0], c['geo_g_map'][si, 0]
                row[f'hem{h} {sname}'] = float(np.log(np.nansum(w * a) / np.nansum(w * g)))
        diag[y] = row
    formal_pts = {}
    for li, p in enumerate((1000, 850, 500)):
        m = S.above_ground(mask_in, p)
        formal_pts[p] = [int((m & (hem[h] > 0)[:, None]).sum()) for h in range(2)]
    out = {'spec': 'gate 3 v1', 'mode': mode, 'years': years, 'stats_sha256_set': shas,
           'candidates': int(len(keep)), 'm': len(names), 'dropped': dropped, 'names': names, 'kinds': kinds,
           'T_out': {str(y): T_out[y] for y in years}, 'critical_for_model': float(max(T_out.values())),
           'argmax_year': int(max(T_out, key=T_out.get)), 'alpha3': 1 / (len(years) + 1),
           'nested_crit': {str(y): crit[y] for y in years}, 'end_to_end_flagged_gate3': flagged,
           'n_flagged_gate3': len(flagged),
           'normality': {'shapiro_p': pvals.tolist(), 'n_non_normal_p01': int((pvals < 0.01).sum()),
                         'non_normal': [names[i] for i in np.where(pvals < 0.01)[0]]},
           'top_stats_by_year': {str(y): [names[i] for i in np.argsort(-np.where(np.asarray(kinds) == 'log1', Z_out[y],
                                                                                np.abs(Z_out[y])))[:3]] for y in years},
           'formal_mask': {'rule': 'above ground at p if min_{28 yr}(sp p01) >= p + 10 hPa; units with < 50 points dropped',
                           'points_30_70': {str(p): v for p, v in formal_pts.items()},
                           'mask_input_sha256': hashlib.sha256(mask_in.astype(np.float64).tobytes()).hexdigest()},
           'diag_1000hPa': {'status': 'diagnostic only: excluded from thresholds, FWER and pass/fail',
                            'mask': 'above ground at 1000 hPa if 28-year mean sp >= 1010 hPa', 'points_30_70': pts,
                            'log_ratio_by_year': {str(y): diag[y] for y in years},
                            'era5_mean': {k: float(np.mean([diag[y][k] for y in years])) for k in diag[years[0]]},
                            'era5_sd': {k: float(np.std([diag[y][k] for y in years], ddof=1)) for k in diag[years[0]]}},
           'seconds': round(time.time() - t0)}
    a2 = root / 'a2'
    a2.mkdir(exist_ok=True)
    flat = np.asarray(kinds) == 'flat'
    np.savez(a2 / 'gate3_model.npz', names=np.array(names), kinds=np.array(kinds), fit_years=np.array(fit_m),
             y0=np.array(MODEL_Y0), mode=np.array(mode), a=Pm['a'], b=Pm['b'], sig=Pm['sig'], neff=Pm['neff'],
             n=np.array(Pm['n']), ybar=np.array(Pm['ybar']), sxx=np.array(Pm['sxx']), res=Pm['res'],
             a_const=Pc['a'], sig_const=Pc['sig'], neff_const=Pc['neff'], flat=flat, keep=keep,
             ref_monthly_maps=ref_m.astype(np.float32), formal_mask_input=mask_in, mean_sp=msp,
             critical=np.array(out['critical_for_model']))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('calibrate')
    c.add_argument('--root', required=True)
    c.add_argument('--mode', default='trend', choices=['trend', 'const', 'rank'])
    a = ap.parse_args()
    root = Path(a.root)
    out = calibrate(root, a.mode)
    txt = json.dumps(out, indent=1, default=float)
    (root / 'a2').mkdir(exist_ok=True)
    (root / 'a2' / f'null_T_{a.mode}.json').write_text(txt)
    print(json.dumps({k: out[k] for k in ('m', 'dropped', 'critical_for_model', 'argmax_year', 'alpha3',
                                          'n_flagged_gate3', 'end_to_end_flagged_gate3', 'seconds')}, default=float))
    print('null_T sha256', hashlib.sha256(txt.encode()).hexdigest())


if __name__ == '__main__':
    main()
