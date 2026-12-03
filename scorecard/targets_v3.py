"""v3 addendum: model target year as a parameter, the 2022 target, and the full
ERA5 z tables that let a model's applicability subset get its own critical value. ERA5 1990-2018 only; no model output.

Nothing frozen in thresholds_v3 changes: same fit years 1990-2018, same 190 items, same gate-1 rules and areas.

Target year Y (any year):
  gate 3: fit years = 1990-2018 \\ {Y, Y+1} (null_model.excl rule applied to the model), y0 = Y + 0.96
          (mean valid-time year of the 12 one-year rollouts started on the 1st of each month of Y; 2016.96 as before)
  gate 1: bounds, f*_c, K and R-d windows from the same fit years (gate1_v3.py definitions)
  Y = 2016 and 2019 must reproduce the frozen gate3_v3_model.npz arrays exactly (checked here).
  Y = 2022: fit years = 1990-2018 (all 29; 2022, 2023 are not fit years) -> gate-1 parameters are identical to the
  2019 target (same fit set); gate-3 parameters differ from 2019 only in y0 (longer extrapolation, wider interval).

Z tables (for applicability subsets, section 14.3):
  Z_out[29, 190]          outer z of each held-out year (exactly the frozen gate3_v3 computation)
  Z_nest[29, 29, 190]     Z_nest[y, z] = z of year z under fit all \\ ({y} u excl(z)) (NaN on the diagonal)
  For a subset S of items: crit_S = max_y max_{i in S} t(Z_out[y, i]); nested crit_S(y) = max_{z != y} max_{i in S}
  t(Z_nest[y, z, i]); t = z for one-sided ('log1') items, |z| otherwise.

  nice -n 15 python targets_v3.py --root ROOT [--years 2022]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import null_model as N
import gate3_v2 as G2
import gate3_v3 as G3

YEARS = G3.YEARS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tvals(Z, kinds):
    return np.where(np.asarray(kinds) == 'log1', Z, np.abs(Z))


def fit_years_for(Y):
    return [v for v in YEARS if v not in (Y, Y + 1)]


def gate1_file_for(Y, a3):
    """frozen file for 2016/2019; the 2019 arrays for any target with the same fit years; else gate1_target_<Y>.npz"""
    if Y in (2016, 2019):
        return 'a2v3/gate1_v3_model.npz', str(Y)
    if fit_years_for(Y) == fit_years_for(2019):
        return 'a2v3/gate1_v3_model.npz', '2019'
    f = a3 / f'gate1_target_{Y}.npz'
    if not f.exists():
        raise SystemExit(f'gate-1 parameters for {Y} missing: run gate1_targets.py --years {Y} first')
    return f'a2v3/gate1_target_{Y}.npz', str(Y)


def target_params(B, Y):
    fit = fit_years_for(Y)
    y0 = round(Y + 0.96, 2)
    Vm = B.matrix(fit)
    Pm = N.fit_params(Vm, fit, 'trend')
    Pc = N.fit_params(Vm, fit, 'const')
    ba, bs = B.bars(fit)
    arr = {'fit_years': np.array(fit), 'y0': np.array(y0), 'a': Pm['a'], 'b': Pm['b'], 'sig': Pm['sig'],
           'neff': Pm['neff'], 'n': np.array(Pm['n']), 'ybar': np.array(Pm['ybar']), 'sxx': np.array(Pm['sxx']),
           'res': Pm['res'], 'a_const': Pc['a'], 'sig_const': Pc['sig'], 'neff_const': Pc['neff'],
           'ref_monthly_maps_core': B.ref(fit).astype(np.float32), 'bar_qa': ba, 'bar_qs': bs}
    return arr, Pm


def build_ztables(B, names, kinds, frozen, a3, t0):
    Z_out = np.zeros((len(YEARS), len(names)))
    for i, y in enumerate(YEARS):
        fit = [v for v in YEARS if v not in N.excl(y, YEARS)]
        Z_out[i] = N.zscores(B.vec(y, fit), y, B.matrix(fit), fit, kinds, 'trend')
    T_out = tvals(Z_out, kinds).max(1)
    d_out = max(abs(T_out[i] - frozen['T_out'][str(y)]) for i, y in enumerate(YEARS))
    print(json.dumps({'outer_reproduces_frozen_max_abs_diff': d_out, 's': round(time.time() - t0)}), flush=True)
    assert d_out == 0.0, d_out
    Z_nest = np.full((len(YEARS), len(YEARS), len(names)), np.nan)
    for i, y in enumerate(YEARS):
        for j, zy in enumerate(YEARS):
            if zy == y:
                continue
            fit = [v for v in YEARS if v not in ({y} | N.excl(zy, YEARS))]
            Z_nest[i, j] = N.zscores(B.vec(zy, fit), zy, B.matrix(fit), fit, kinds, 'trend')
        c = float(np.nanmax(tvals(Z_nest[i], kinds)))
        assert c == frozen['nested_crit'][str(y)], (y, c, frozen['nested_crit'][str(y)])
        print(json.dumps({'nested_year': y, 'crit_reproduced': c, 's': round(time.time() - t0)}), flush=True)
    np.savez(a3 / 'gate3_v3_ztables.npz', names=np.array(names), kinds=np.array(kinds), years=np.array(YEARS),
             Z_out=Z_out, Z_nest=Z_nest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--years', default='2017,2018,2022')
    ap.add_argument('--skip-ztables', action='store_true', help='reuse a2v3/gate3_v3_ztables.npz after verifying it')
    a = ap.parse_args()
    root = Path(a.root)
    a3 = root / 'a2v3'
    t0 = time.time()
    comps = N.load_components(root, YEARS)
    dist = {y: np.load(root / 'v2check' / 'dist' / f'dist_{y}.npz') for y in YEARS}
    mask_in = N.formal_mask_input(comps)
    B = G2.Builder(comps, mask_in, dist)
    names, kinds = B.names, B.kinds
    frozen = json.loads((a3 / 'null_T_v3.json').read_text())
    assert names == frozen['names']
    # ---- z tables
    zf = a3 / 'gate3_v3_ztables.npz'
    if a.skip_ztables and zf.exists():
        zt = np.load(zf)
        To = tvals(zt['Z_out'], kinds).max(1)
        assert max(abs(To[i] - frozen['T_out'][str(y)]) for i, y in enumerate(YEARS)) == 0.0
        for i, y in enumerate(YEARS):
            assert float(np.nanmax(tvals(zt['Z_nest'][i], kinds))) == frozen['nested_crit'][str(y)]
        print(json.dumps({'ztables_reused_and_verified': True}), flush=True)
    else:
        build_ztables(B, names, kinds, frozen, a3, t0)
    # ---- targets: 2016 and 2019 must reproduce the frozen model arrays; then the new years
    fm = np.load(a3 / 'gate3_v3_model.npz')
    checks = {}
    for Y in (2016, 2019):
        arr, _ = target_params(B, Y)
        bad = [k for k, v in arr.items() if not np.array_equal(np.asarray(v), fm[f'{k}_{Y}'])]
        checks[str(Y)] = bad
        assert not bad, (Y, bad)
    print(json.dumps({'frozen_targets_reproduced': checks}), flush=True)
    _, P19 = target_params(B, 2019)
    out = {'version': 'thresholds_v3 addendum 1 (target year as parameter; 2017, 2018, 2022)',
           'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
           'declaration': 'ERA5 1990-2018 only; no model output read; ERA5 2019-2023 not read',
           'base': {'file': 'a2v3/thresholds_v3.json', 'sha256': sha(a3 / 'thresholds_v3.json')},
           'unchanged': 'fit years 1990-2018, 190 items, critical T* = %.4f, alpha3 = 1/30, gate-1 rules and areas'
                        % frozen['critical_for_model'],
           'target_rule': 'score year Y: fit years = 1990-2018 \\ {Y, Y+1}; y0 = Y + 0.96',
           'frozen_targets_reproduced': {'2016': True, '2019': True},
           'targets': {}}
    hw19 = G3.halfwidth(P19, 2019.96)
    for Y in [int(v) for v in a.years.split(',')]:
        arr, Pm = target_params(B, Y)
        np.savez(a3 / f'gate3_target_{Y}.npz', names=np.array(names), kinds=np.array(kinds),
                 flat=np.asarray(kinds) == 'flat', formal_mask_input=mask_in,
                 critical=np.array(frozen['critical_for_model']), **{f'{k}_{Y}': v for k, v in arr.items()})
        r = G3.halfwidth(Pm, float(arr['y0'])) / hw19
        fam = np.array([n.split()[0] for n in names])
        out['targets'][str(Y)] = {
            'fit_years': [int(v) for v in arr['fit_years']], 'n_fit': int(len(arr['fit_years'])), 'y0': float(arr['y0']),
            'gate1': dict(zip(('file', 'suffix'), gate1_file_for(Y, a3))),
            'gate3_file': f'a2v3/gate3_target_{Y}.npz', 'gate3_file_sha256': sha(a3 / f'gate3_target_{Y}.npz'),
            'pi_halfwidth_ratio_vs_2019': {'median': float(np.median(r)), 'p10': float(np.percentile(r, 10)),
                                           'p90': float(np.percentile(r, 90)), 'min': float(r.min()),
                                           'max': float(r.max()),
                                           'by_family_median': {f: float(np.median(r[fam == f])) for f in sorted(set(fam))},
                                           'per_item': dict(zip(names, r.tolist()))}}
    out['ztables'] = {'file': 'a2v3/gate3_v3_ztables.npz', 'sha256': sha(a3 / 'gate3_v3_ztables.npz')}
    out['code_sha256'] = {f: sha(Path(__file__).parent / f) for f in ('targets_v3.py', 'gate3_v3.py', 'gate3_v2.py',
                                                                       'null_model.py', 'stats.py', 'dist_year.py')}
    out['seconds'] = round(time.time() - t0)
    txt = json.dumps(out, indent=1, default=float)
    (a3 / 'addendum_v3_targets.json').write_text(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    (a3 / 'addendum_v3_targets.json.sha256').write_text(h + '\n')
    print(json.dumps({'addendum_sha256': h, 'ratio_2022_vs_2019': {k: v['pi_halfwidth_ratio_vs_2019']['median']
                                                                   for k, v in out['targets'].items()}}), flush=True)


if __name__ == '__main__':
    main()
