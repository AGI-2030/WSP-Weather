"""Gate 3 v3: the 190-item list of v2, recalibrated on ERA5 1990-2018 (29 years)
with two model targets. Statistic definitions are imported unchanged from gate3_v2.py (that file is frozen in v2).

Changes from v2 (only these):
  years           1990-2018 (29 held-out years) -> critical T* = max of 29 null values, alpha3 = 1/30
  formal mask     same rule, minimum over the 29 years' sp 1st percentiles
  model targets   score year Y -> fit years = all \\ {Y, Y+1} (the held-out rule, N.excl, applied to the model):
                    2016: fit = 1990-2018 \\ {2016, 2017} (27 years), y0 = 2016.96
                    2019: fit = 1990-2018 (29 years; 2019, 2020 are not fit years anyway), y0 = 2019.96
                  y0 = mean valid-time year of the 12 one-year rollouts started on the 1st of each month of Y
                  (as v1/v2 for 2016). One critical T* serves both targets.
  report          ratio of the prediction-interval half-width, 2019 target vs 2016 target, per item

  nice -n 15 python gate3_v3.py --root ROOT   -> ROOT/a2v3/null_T_v3.json, gate3_v3_model.npz
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as SS

import null_model as N
import gate3_v2 as G2

YEARS = list(range(1990, 2019))
TARGETS = {'2016': {'exclude': (2016, 2017), 'y0': 2016.96}, '2019': {'exclude': (), 'y0': 2019.96}}
M_EXPECTED = 190


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def halfwidth(P, y0):
    """prediction-interval scale of the trend z (denominator of N.zscore, trend mode)"""
    return P['sig'] * np.sqrt(1 + 1 / P['neff'] + (y0 - P['ybar']) ** 2 / P['sxx'] * P['n'] / P['neff'])


def calibrate(root, log=print):
    years = YEARS
    t0 = time.time()
    comps = N.load_components(root, years)
    dist = {y: np.load(root / 'v2check' / 'dist' / f'dist_{y}.npz') for y in years}
    dsha = {str(dist[y]['code_sha256']) for y in years}
    if dsha != {sha(Path(__file__).parent / 'dist_year.py')}:
        raise SystemExit(f'distribution files were made by different dist_year.py versions: {dsha}')
    mask_in = N.formal_mask_input(comps)
    B = G2.Builder(comps, mask_in, dist)
    names, kinds = B.names, B.kinds
    allv = np.stack([B.vec(y, years) for y in years])
    if len(names) != M_EXPECTED or not np.all(np.isfinite(allv)):
        raise SystemExit(f'list check failed: m = {len(names)}, finite = {np.isfinite(allv).all()}')
    v2 = json.loads((root / 'a2v2' / 'null_T_v2.json').read_text())
    if names != v2['names']:
        raise SystemExit('statistic list differs from v2')
    log(json.dumps({'m': len(names), 'years': len(years), 'load_s': round(time.time() - t0)}))
    T_out, Z_out = {}, {}
    for y in years:
        fit = [v for v in years if v not in N.excl(y, years)]
        z = N.zscores(B.vec(y, fit), y, B.matrix(fit), fit, kinds, 'trend')
        Z_out[y], T_out[y] = z, N.tstat(z, kinds)
    log(json.dumps({'outer_done_s': round(time.time() - t0), 'crit': max(T_out.values())}))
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
    a2 = root / 'a2v3'
    a2.mkdir(exist_ok=True)
    model, save, hw = {}, {}, {}
    for tg, spec in TARGETS.items():
        fit = [v for v in years if v not in spec['exclude']]
        Vm = B.matrix(fit)
        Pm = N.fit_params(Vm, fit, 'trend')
        Pc = N.fit_params(Vm, fit, 'const')
        ba, bs = B.bars(fit)
        hw[tg] = halfwidth(Pm, spec['y0'])
        model[tg] = {'fit_years': fit, 'n_fit': len(fit), 'y0': spec['y0']}
        save.update({f'{k}_{tg}': v for k, v in {
            'fit_years': np.array(fit), 'y0': np.array(spec['y0']), 'a': Pm['a'], 'b': Pm['b'], 'sig': Pm['sig'],
            'neff': Pm['neff'], 'n': np.array(Pm['n']), 'ybar': np.array(Pm['ybar']), 'sxx': np.array(Pm['sxx']),
            'res': Pm['res'], 'a_const': Pc['a'], 'sig_const': Pc['sig'], 'neff_const': Pc['neff'],
            'ref_monthly_maps_core': B.ref(fit).astype(np.float32), 'bar_qa': ba, 'bar_qs': bs}.items()})
    # held-out-year half-widths for comparison (each outer year y under its own fit set)
    hw_out = []
    for y in years:
        fit = [v for v in years if v not in N.excl(y, years)]
        hw_out.append(halfwidth(N.fit_params(B.matrix(fit), fit, 'trend'), y))
    hw_out = np.stack(hw_out)
    ratio = hw['2019'] / hw['2016']
    out = {'spec': 'gate 3 v3', 'mode': 'trend', 'years': years, 'n_outer_years': len(years),
           'm': len(names), 'names': names, 'kinds': kinds,
           'T_out': {str(y): T_out[y] for y in years}, 'critical_for_model': float(max(T_out.values())),
           'argmax_year': int(max(T_out, key=T_out.get)), 'alpha3': 1 / (len(years) + 1),
           'nested_crit': {str(y): crit[y] for y in years}, 'end_to_end_flagged_gate3': flagged,
           'n_flagged_gate3': len(flagged),
           'normality': {'n_non_normal_p01': int((pvals < 0.01).sum()),
                         'non_normal': [names[i] for i in np.where(pvals < 0.01)[0]]},
           'top_stats_by_year': {str(y): [names[i] for i in np.argsort(-np.where(np.asarray(kinds) == 'log1', Z_out[y],
                                                                                np.abs(Z_out[y])))[:3]] for y in years},
           'model_targets': model,
           'pi_halfwidth_ratio_2019_over_2016': {
               'median': float(np.median(ratio)), 'p10': float(np.percentile(ratio, 10)),
               'p90': float(np.percentile(ratio, 90)), 'min': float(ratio.min()), 'max': float(ratio.max()),
               'note': 'per item; trend-z denominator sigma*sqrt(1+1/neff+(y0-ybar)^2/Sxx*n/neff) of each target'},
           'pi_halfwidth_ratio_2019_over_median_heldout': float(np.median(hw['2019'] / np.median(hw_out, 0))),
           'pi_halfwidth_ratio_2016_over_median_heldout': float(np.median(hw['2016'] / np.median(hw_out, 0))),
           'stats_sha256_set': sorted({c['stats_sha256'] for c in comps.values()}),
           'dist_code_sha256': sorted(dsha),
           'dist_files_sha256': {str(y): sha(root / 'v2check' / 'dist' / f'dist_{y}.npz') for y in years},
           'scale_file_sha256': sha(root / 'v2check' / 'scale.json'),
           'formal_mask_input_sha256': hashlib.sha256(mask_in.astype(np.float64).tobytes()).hexdigest(),
           'seconds': round(time.time() - t0)}
    np.savez(a2 / 'gate3_v3_model.npz', names=np.array(names), kinds=np.array(kinds),
             flat=np.asarray(kinds) == 'flat', formal_mask_input=mask_in,
             critical=np.array(out['critical_for_model']), **save)
    return out


def set_name(name='wl-v3-gate3'):
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def main():
    set_name()
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    out = calibrate(root)
    (root / 'a2v3' / 'null_T_v3.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ('m', 'n_outer_years', 'critical_for_model', 'argmax_year', 'alpha3',
                                          'n_flagged_gate3', 'end_to_end_flagged_gate3',
                                          'pi_halfwidth_ratio_2019_over_2016', 'seconds')}, default=float))


if __name__ == '__main__':
    main()
