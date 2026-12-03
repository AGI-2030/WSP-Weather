"""Gate-1 model-side parameters for any target year. ERA5 1990-2018 only.

Same definitions as gate1_v3.py (frozen in thresholds_v3); only the target year is a parameter:
  E(Y)       = {Y, Y+1} intersected with the fit years 1990-2018
  fit(Y)     = 1990-2018 \\ E(Y)
  R-c bounds = pooled [P1, P99] of fit(Y), per month / channel / gridpoint
  f*_c       = max(mult_c * max_{z in fit(Y)} max_t rollmin_{K_c}(frac of z under bounds(fit(Y) \\ {z})), 1e-4)
               with (K_c, mult_c) the rung adopted in thresholds_v3 (unchanged)
  R-d        = [min - f_rd r, max + f_rd r] of fit(Y)'s same-month global mean / std, f_rd of the adopted rung
Targets 2016 and 2019 are recomputed and must equal the frozen arrays of a2v3/gate1_v3_model.npz exactly.

  nice -n 15 python gate1_targets.py --root ROOT --years 2016,2019,2017,2018 --procs 2
  -> ROOT/a2v3/gate1_target_<Y>.npz (for Y not in the frozen file) and a JSON summary on stdout
"""
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import gate1_v3 as G
import stats as S

JOBS = None


def excl_of(Y):
    return [v for v in (Y, Y + 1) if v in G.YEARS]


def per_z(args):
    """max over time of the rolling-min exceedance of year z under bounds(fit \\ {z}) for every requested target"""
    z, targets = args
    x = np.ascontiguousarray(np.load(G.ROOT / 'era5_1p5' / f'era5_1p5_{z}.npy', mmap_mode='r')[:, :G.NCH])
    mon = G.month_of_steps(z, x.shape[0])
    out = {}
    for Y in targets:
        E = excl_of(Y)
        if z in E:
            continue
        f = G.frac_outside(x, mon, *G.bounds(E + [z]))
        out[Y] = {K: G.rolling_min(f, K).max(0) for K in G.KS}
    return z, out


def main():
    G.set_name('wl-v3-g1tgt')
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--years', default='2016,2019,2017,2018')
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args()
    root = Path(a.root)
    G.ROOT = root
    a3 = root / 'a2v3'
    targets = [int(v) for v in a.years.split(',')]
    t0 = time.time()
    P = np.load(a3 / 'pooled_tails.npz')
    G.POOL = (P['top_v'], P['top_l'], P['bot_v'], P['bot_l'], P['counts'])
    cal = json.loads((a3 / 'gate1_v3_calib.json').read_text())
    CH = S.CH[:G.NCH]
    adopt = {r: {ch: (None if v is None else v - 1) for ch, v in d.items()} for r, d in cal['adopted_rung'].items()}
    res = {}
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context('fork')) as pool:
        for z, r in pool.map(per_z, [(z, targets) for z in G.YEARS]):
            res[z] = r
            print(json.dumps({'z_done': z, 's': round(time.time() - t0)}), flush=True)
    gsy = {}
    for y in G.YEARS:
        d = np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')
        gsy[y] = (d['gmean'][:, :G.NCH], d['gstd'][:, :G.NCH], G.month_of_steps(y, d['gmean'].shape[0]))
    frozen = np.load(a3 / 'gate1_v3_model.npz')
    summary = {'checks': {}, 'targets': {}}
    for Y in targets:
        E = excl_of(Y)
        fit = [y for y in G.YEARS if y not in E]
        fstar, Kc = np.full(G.NCH, np.nan), np.zeros(G.NCH, int)
        for c, ch in enumerate(CH):
            ri = adopt['R-c'][ch]
            K, mult, _ = G.LADDER[ri if ri is not None else 2]
            g = max(float(res[z][Y][K][c]) for z in fit)
            fstar[c], Kc[c] = max(mult * g, G.FMIN), K
        lo, hi = G.bounds(E)
        win = {}
        for c, ch in enumerate(CH):
            ri = adopt['R-d'][ch]
            win[ch] = G.global_windows(gsy, set(E), G.LADDER[ri if ri is not None else 2][2])
        arr = {'rc_lo': lo, 'rc_hi': hi, 'fstar': fstar, 'K_rc': Kc, 'fit_years': np.array(fit)}
        for j, nm in enumerate(('rd_gmean_lo', 'rd_gmean_hi', 'rd_gstd_lo', 'rd_gstd_hi')):
            arr[nm] = np.stack([win[ch][j][:, c] for c, ch in enumerate(CH)], 1)
        if f'rc_lo_{Y}' in frozen.files:
            bad = [k for k, v in arr.items() if not np.array_equal(np.asarray(v), frozen[f'{k}_{Y}'])]
            summary['checks'][str(Y)] = {'reproduces_frozen': not bad, 'differs': bad}
            if bad:
                raise SystemExit(f'target {Y} does not reproduce the frozen gate-1 arrays: {bad}')
        else:
            np.savez(a3 / f'gate1_target_{Y}.npz', K_rd=frozen['K_rd'], rc_formal=frozen['rc_formal'],
                     rd_formal=frozen['rd_formal'], **{f'{k}_{Y}': v for k, v in arr.items()})
        summary['targets'][str(Y)] = {'fit_years': fit, 'n_fit': len(fit),
                                      'fstar': dict(zip(CH, fstar.tolist())), 'K_rc': dict(zip(CH, Kc.tolist()))}
        print(json.dumps({'target': Y, 'n_fit': len(fit), 'fstar_z500': float(fstar[S.CI['z500']])}), flush=True)
    summary['seconds'] = round(time.time() - t0)
    (a3 / 'gate1_targets_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({'checks': summary['checks'], 'seconds': summary['seconds']}), flush=True)


if __name__ == '__main__':
    main()
