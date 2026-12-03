"""Stage A2, gate 1 (v1): nested leave-one-year-out calibration of R-c and R-d. ERA5 only.

R-c, per channel c, calendar month, gridpoint: bounds from fit years F are [min_F - 0.1 range_F, max_F + 0.1 range_F],
min_F / max_F over all 6-hourly samples of the fit years in that month. Exceedance of a year under F: per step, the
exact-cell-area fraction of channel c outside the bounds. Trigger: fraction > f*_c for K consecutive steps.
  inner (for outer test year y): g_c(y) = max_{z != y} max_t rollmin_K( frac of z under bounds(all \\ {y, z}) )
                                f*_c(y) = max(mult * g_c(y), 1e-4)
  outer: year y under bounds(all \\ {y}) and f*_c(y) -> trigger or not. f*_c(y) never uses year y.
  model: bounds(all \\ {2016, 2017}); f*_c = max(mult * max_{z not in {2016,2017}} max_t rollmin_K(frac of z under
         bounds(all \\ {2016, 2017, z})), 1e-4)
R-d, per channel: global mean and global std (exact cell areas) outside [min - f_rd range, max + f_rd range] of the
  fit years' same-month values for K consecutive steps. Outer window: all \\ {y}; model window: all \\ {2016, 2017}.
  (R-d has no data-driven parameter, so its inner level is empty.)
R-a (non-finite) needs no calibration.
Pre-written ladder (ERA5 only), stop at the first rung with zero outer triggers:
  rung 1: K = 8,  mult = 2, f_rd = 0.5
  rung 2: K = 8,  mult = 4, f_rd = 1.0
  rung 3: K = 28, mult = 4, f_rd = 1.0
  if rung 3 still triggers: the rules (R-c per channel, R-d per channel) that trigger in any outer year are downgraded
  to diagnostics in the frozen thresholds; all other rules stay formal with the rung-3 parameters.
Since F always excludes at most 3 years, min_F / max_F is among the 4 smallest yearly minima / largest maxima.

  nice python gate1_calib.py --root ROOT [--procs 2]   -> ROOT/a2/gate1_calib.json, ROOT/a2/gate1_model.npz
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import stats as S

NKEEP = 4
FMIN = 1e-4
LADDER = [(8, 2., 0.5), (8, 4., 1.0), (28, 4., 1.0)]
RANGE_EXT = 0.1
MODEL_EXCLUDE = (2016, 2017)
EXT = None
YEARS = None
ROOT = None


def month_of_steps(year, n):
    t0 = dt.datetime(year, 1, 1)
    return np.array([(t0 + dt.timedelta(hours=6 * i)).month - 1 for i in range(n)])


def extremes(root, years):
    """NKEEP smallest yearly minima / largest maxima per [12, 20, 121, 240], with their year indices (int8)"""
    mins = np.stack([np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')['monthly_min'][:, :20] for y in years])
    io = np.argsort(mins, 0, kind='stable')[:NKEEP].astype(np.int8)
    lo = np.take_along_axis(mins, io.astype(np.int64), 0)
    del mins
    maxs = np.stack([np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')['monthly_max'][:, :20] for y in years])
    ia = np.argsort(-maxs, 0, kind='stable')[:NKEEP].astype(np.int8)
    hi = np.take_along_axis(maxs, ia.astype(np.int64), 0)
    return lo, io, hi, ia


def _first_kept(vals, idx, excl):
    out = vals[-1].copy()
    for k in range(NKEEP - 1, -1, -1):
        ok = ~np.isin(idx[k], excl)
        out = np.where(ok, vals[k], out)
    return out


def bounds_excl(ext, excl_idx, ext_factor=RANGE_EXT):
    """bounds from all years except excl_idx (at most NKEEP-1 of them)"""
    assert len(excl_idx) < NKEEP
    lo3, ilo, hi3, ihi = ext
    lo = _first_kept(lo3, ilo, list(excl_idx))
    hi = _first_kept(hi3, ihi, list(excl_idx))
    r = hi - lo
    return lo - ext_factor * r, hi + ext_factor * r


AREA = S.CELL / S.CELL.sum()


def frac_outside(x, mon, lo, hi):
    """x [T, 20, 121, 240] -> exact-area fraction outside per step and channel [T, 20]"""
    out = np.zeros(x.shape[:2])
    for m in range(12):
        idx = np.where(mon == m)[0]
        if len(idx) == 0:
            continue
        for j in range(0, len(idx), 40):
            ii = idx[j:j + 40]
            bad = (x[ii] < lo[m][None]) | (x[ii] > hi[m][None])
            out[ii] = (bad.mean(-1) * AREA).sum(-1)
    return out


def rolling_min(a, K):
    return sliding_window_view(a, K, axis=0).min(-1)


def load_year(z):
    x = np.load(ROOT / 'era5_1p5' / f'era5_1p5_{z}.npy', mmap_mode='r')
    return np.ascontiguousarray(x[:, :20]), month_of_steps(z, x.shape[0])


def per_z(args):
    """for one inner year z: rolling-min maxima of z's exceedance under bounds(all \\ ({y} u {z})) for every y != z,
    and under the model bounds(all \\ {2016, 2017, z}) if z is not 2016/2017; for every K in the ladder"""
    z, = args
    x, mon = load_year(z)
    zi = YEARS.index(z)
    Ks = sorted({k for k, _, _ in LADDER})
    res = {}
    for y in YEARS:
        if y == z:
            continue
        lo, hi = bounds_excl(EXT, [YEARS.index(y), zi])
        f = frac_outside(x, mon, lo, hi)
        res[('inner', y)] = {K: rolling_min(f, K).max(0) for K in Ks}
    if z not in MODEL_EXCLUDE:
        lo, hi = bounds_excl(EXT, [YEARS.index(v) for v in MODEL_EXCLUDE] + [zi])
        f = frac_outside(x, mon, lo, hi)
        res[('model', None)] = {K: rolling_min(f, K).max(0) for K in Ks}
    # outer: z itself as the test year, bounds(all \ {z}); keep the full fraction series for any f*
    lo, hi = bounds_excl(EXT, [zi])
    res[('outer', None)] = {K: rolling_min(frac_outside(x, mon, lo, hi), K) for K in Ks}
    return z, res


def global_windows(stats_by_year, excl, f_rd):
    gm = {m: [] for m in range(12)}
    gs = {m: [] for m in range(12)}
    for y, (g, s, mon) in stats_by_year.items():
        if y in excl:
            continue
        for m in range(12):
            gm[m].append((g[mon == m].min(0), g[mon == m].max(0)))
            gs[m].append((s[mon == m].min(0), s[mon == m].max(0)))

    def bnd(d):
        lo = np.stack([np.min([p[0] for p in d[m]], 0) for m in range(12)])
        hi = np.stack([np.max([p[1] for p in d[m]], 0) for m in range(12)])
        r = hi - lo
        return lo - f_rd * r, hi + f_rd * r
    return bnd(gm), bnd(gs)


def rd_bad(g, s, mon, wins):
    (mlo, mhi), (slo, shi) = wins
    return ((g < mlo[mon]) | (g > mhi[mon]) | (s < slo[mon]) | (s > shi[mon])).astype(float)


def main():
    global EXT, YEARS, ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args()
    ROOT = Path(a.root)
    YEARS = sorted(int(p.stem.split('_')[-1]) for p in (ROOT / 'stats_era5').glob('stats_era5_*.npz'))
    assert YEARS == list(range(1990, 2018)), YEARS
    t0 = time.time()
    EXT = extremes(ROOT, YEARS)
    print(json.dumps({'extremes_s': round(time.time() - t0)}), flush=True)
    ctx = mp.get_context('fork')
    allres = {}
    with ProcessPoolExecutor(a.procs, mp_context=ctx) as pool:
        for z, r in pool.map(per_z, [(z,) for z in YEARS]):
            allres[z] = r
            print(json.dumps({'z_done': z, 's': round(time.time() - t0)}), flush=True)
    stats_by_year = {}
    for y in YEARS:
        d = np.load(ROOT / 'stats_era5' / f'stats_era5_{y}.npz')
        stats_by_year[y] = (d['gmean'][:, :20], d['gstd'][:, :20], month_of_steps(y, d['gmean'].shape[0]))
    ladder_out = []
    final = None
    for K, mult, f_rd in LADDER:
        rc_trig, fstar_outer = {}, {}
        for y in YEARS:
            g = np.zeros(20)
            for z in YEARS:
                if z != y:
                    g = np.maximum(g, allres[z][('inner', y)][K])
            fs = np.maximum(mult * g, FMIN)
            fstar_outer[y] = fs
            trig = (allres[y][('outer', None)][K] > fs[None]).any(0)
            rc_trig[y] = [S.CH[c] for c in np.where(trig)[0]]
        rd_trig = {}
        for y in YEARS:
            g, s, mon = stats_by_year[y]
            wins = global_windows(stats_by_year, {y}, f_rd)
            bad = rolling_min(rd_bad(g, s, mon, wins), K)
            rd_trig[y] = [S.CH[c] for c in np.where((bad > 0).any(0))[0]]
        gm = np.zeros(20)
        for z in YEARS:
            if z not in MODEL_EXCLUDE:
                gm = np.maximum(gm, allres[z][('model', None)][K])
        fstar_model = np.maximum(mult * gm, FMIN)
        rung = {'K': K, 'fstar_mult': mult, 'rd_factor': f_rd, 'range_ext': RANGE_EXT,
                'outer_rc_triggers': {str(y): v for y, v in rc_trig.items() if v},
                'outer_rd_triggers': {str(y): v for y, v in rd_trig.items() if v},
                'n_years_triggered': len({y for y in YEARS if rc_trig[y] or rd_trig[y]}),
                'fstar_model': dict(zip(S.CH[:20], fstar_model.tolist())),
                'fstar_outer_max': dict(zip(S.CH[:20], np.max(np.stack(list(fstar_outer.values())), 0).tolist()))}
        ladder_out.append(rung)
        print(json.dumps({k: rung[k] for k in ('K', 'fstar_mult', 'rd_factor', 'n_years_triggered')}), flush=True)
        final = rung
        if rung['n_years_triggered'] == 0:
            break
    downgraded = {'R-c': sorted({c for v in final['outer_rc_triggers'].values() for c in v}),
                  'R-d': sorted({c for v in final['outer_rd_triggers'].values() for c in v})}
    passed = final['n_years_triggered'] == 0
    out = {'years': YEARS, 'ladder': ladder_out, 'final_rung': len(ladder_out), 'final': final,
           'passed_without_downgrade': passed, 'downgraded_to_diagnostic': downgraded if not passed else {'R-c': [], 'R-d': []},
           'seconds': round(time.time() - t0)}
    (ROOT / 'a2').mkdir(exist_ok=True)
    (ROOT / 'a2' / 'gate1_calib.json').write_text(json.dumps(out, indent=1, default=float))
    lo, hi = bounds_excl(EXT, [YEARS.index(v) for v in MODEL_EXCLUDE])
    (mlo, mhi), (slo, shi) = global_windows(stats_by_year, set(MODEL_EXCLUDE), final['rd_factor'])
    np.savez(ROOT / 'a2' / 'gate1_model.npz', rc_lo=lo, rc_hi=hi,
             fstar=np.array([final['fstar_model'][c] for c in S.CH[:20]]), K=np.array(final['K']),
             rd_gmean_lo=mlo, rd_gmean_hi=mhi, rd_gstd_lo=slo, rd_gstd_hi=shi,
             rc_formal=np.array([c not in out['downgraded_to_diagnostic']['R-c'] for c in S.CH[:20]]),
             rd_formal=np.array([c not in out['downgraded_to_diagnostic']['R-d'] for c in S.CH[:20]]),
             fit_years=np.array([y for y in YEARS if y not in MODEL_EXCLUDE]))
    print(json.dumps({'final_rung': out['final_rung'], 'passed_without_downgrade': passed,
                      'downgraded': out['downgraded_to_diagnostic'], 'seconds': out['seconds']}), flush=True)


if __name__ == '__main__':
    main()
