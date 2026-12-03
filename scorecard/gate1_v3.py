"""Gate 1 v3: R-c with pooled P1/P99 bounds, per-(rule, channel) relaxation.
ERA5 1990-2018 only; no model output is read.

R-a  any non-finite value -> unstable (no calibration).
R-c  per channel c, calendar month m, gridpoint: bounds = [P1, P99] of the POOLED 6-hourly samples of the fit years in
     month m (numpy 'linear' quantile, exact, from the per-year 40-value tails of tails_year.py).
     Per step: exact-cell-area fraction of channel c outside the bounds. Trigger: fraction > f*_c for K consecutive steps.
R-d  per channel: global mean or global std (exact cell areas) outside [min - f_rd r, max + f_rd r] of the fit years'
     same-month values for K consecutive steps (form unchanged from v1: a percentile window on a smooth global series
     would be exceeded by ERA5 itself for weeks at a time).
Nested leave-one-year-out over the 29 years (as v1):
  inner, outer year y: g_c(y) = max_{z != y} max_t rollmin_K(frac of z under bounds(all \\ {y, z}))
                       f*_c(y) = max(mult * g_c(y), 1e-4);   outer: y under bounds(all \\ {y}) and f*_c(y)
  R-d outer window: all \\ {y}
Pre-written ladder (unchanged from v1), applied PER (rule, channel): (K, mult, f_rd) =
  rung 1 (8, 2, 0.5), rung 2 (8, 4, 1.0), rung 3 (28, 4, 1.0).
  Each (rule, channel) adopts the first rung with zero outer triggers over the 29 years; if rung 3 still triggers,
  that (rule, channel) is downgraded to a diagnostic. R-c uses (K, mult), R-d uses (K, f_rd).
Model targets (fit-year rule of section 13: score year Y -> fit years = all \\ {Y, Y+1}):
  2016: fit = 1990-2018 \\ {2016, 2017} (27 years);  f*_c = max(mult * max_{z in fit} rollmin max of z under
        bounds(fit \\ {z}), 1e-4)
  2019: fit = 1990-2018 (29 years);  same with bounds(all \\ {z})
Proxy test (ERA5 held-out years, synthetic departures; written before the run): see DEPARTURES. Year z is perturbed and
  tested under bounds(all \\ {z}); v3 uses the nested f*_c(z) of the adopted rung (out of sample), v1 uses the v1 form
  ([min - 0.1 r, max + 0.1 r] of all \\ {z}, K = 28, R-d f_rd = 1) with the frozen v1 model f*_c (no nested v1 f* is
  recomputed on 29 years; this favours v1 slightly on 'none').

  nice -n 15 python gate1_v3.py pool --root ROOT          -> ROOT/a2v3/pooled_tails.npz
  nice -n 15 python gate1_v3.py calib --root ROOT --procs 2 -> ROOT/a2v3/gate1_v3_calib.json, gate1_v3_model.npz
"""
import argparse
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import stats as S

YEARS = list(range(1990, 2019))
NCH = 20
D = 160                       # pooled depth kept: 37 needed + 3 excluded years x 40
LADDER = [(8, 2., 0.5), (8, 4., 1.0), (28, 4., 1.0)]
KS = (8, 28)
FMIN = 1e-4
QLO, QHI = 0.01, 0.99
TARGETS = {'2016': (2016, 2017), '2019': ()}
AREA = S.CELL / S.CELL.sum()
V1 = {'K': 28, 'range_ext': 0.1, 'rd_factor': 1.0}     # frozen v1 gate 1 (thresholds_v1.json), for the proxy test
# synthetic departures of a held-out ERA5 year (mu, sigma: that year's own per-gridpoint, per-month mean and sd)
DEPARTURES = ['none', 'bias+0.5sd', 'bias+1.0sd', 'var x1.5', 'var x0.7', 'drift to +3sd', 'blowup tau=30d from 1 Jul']

POOL = None
ROOT = None


def month_of_steps(year, n):
    t0 = dt.datetime(year, 1, 1)
    return np.array([(t0 + dt.timedelta(hours=6 * i)).month - 1 for i in range(n)])


# ---------------------------------------------------------------- pooled tails
def build_pool(root, years):
    """merge the per-year 40-value tails into the D most extreme pooled values per (month, channel, gridpoint),
    with the year index of each value; exact (every year contributes its own sorted extremes)"""
    counts = np.zeros((len(years), 12), np.int64)
    shas = set()
    out = {}
    t0 = time.time()
    for key, sign in (('top', -1.), ('bot', 1.)):
        per = []
        for yi, y in enumerate(years):
            d = np.load(root / 'tails' / f'tails_{y}.npz')
            per.append(d[key])
            counts[yi] = d['count']
            shas.add(str(d['code_sha256']))
        vals = np.empty((12, D, NCH, 121, 240), np.float32)
        labs = np.empty((12, D, NCH, 121, 240), np.int8)
        lab_all = np.repeat(np.arange(len(years), dtype=np.int8), per[0].shape[1])
        for m in range(12):
            v = np.concatenate([a[m] for a in per], 0)                                   # [29*40, 20, 121, 240]
            idx = np.argpartition(sign * v, D - 1, axis=0)[:D]
            vv = np.take_along_axis(v, idx, 0)
            o = np.argsort(sign * vv, axis=0, kind='stable')
            vals[m] = np.take_along_axis(vv, o, 0)
            labs[m] = lab_all[np.take_along_axis(idx, o, 0)]
            del v, idx, vv, o
            print(json.dumps({'pooled': key, 'month': m + 1, 's': round(time.time() - t0)}), flush=True)
        del per
        out[key] = (vals, labs)
    if len(shas) != 1:
        raise SystemExit(f'tails made by different code versions: {shas}')
    return out['top'][0], out['top'][1], out['bot'][0], out['bot'][1], counts, shas.pop()


def _cum(labs, excl):
    keep = labs >= 0
    for e in excl:
        keep &= labs != e
    return np.cumsum(keep, axis=0, dtype=np.uint8)


def kth(vals, labs, excl, k, cum=None):
    """k-th (0-indexed) element of the pooled sorted list after removing years in excl; vals/labs [D, ...]"""
    cum = _cum(labs, excl) if cum is None else cum
    if np.any(cum[-1] < k + 1):
        raise RuntimeError('pooled depth too small')
    pos = np.argmax(cum >= k + 1, axis=0)
    return np.take_along_axis(vals, pos[None], 0)[0]


SHALLOW = 72


def quantile_fast(vals, labs, excl, n, q, descending):
    """quantile_from on the first SHALLOW rows where that is enough, full depth elsewhere (identical result)"""
    h = q * (n - 1)
    need = (n - 1 - int(np.floor(h)) if descending else int(np.floor(h)) + 1) + 1
    cs = _cum(labs[:SHALLOW], excl)
    ok = cs[-1] >= need
    out = np.empty(vals.shape[1:], np.float32)
    out[ok] = quantile_from(vals[:SHALLOW][:, ok], labs[:SHALLOW][:, ok], excl, n, q, descending)
    if not ok.all():
        out[~ok] = quantile_from(vals[:, ~ok], labs[:, ~ok], excl, n, q, descending)
    return out


def quantile_from(vals, labs, excl, n, q, descending):
    """numpy 'linear' quantile q of the pooled sample (size n) from its sorted tail list (top if descending)"""
    cum = _cum(labs, excl)
    h = q * (n - 1)
    i0 = int(np.floor(h))
    fr = h - i0
    if descending:                       # sorted ascending a[i] = top[n-1-i]
        r = n - 1 - i0
        a0 = kth(vals, labs, excl, r, cum)
        a1 = kth(vals, labs, excl, r - 1, cum) if fr > 0 else a0
    else:
        a0 = kth(vals, labs, excl, i0, cum)
        a1 = kth(vals, labs, excl, i0 + 1, cum) if fr > 0 else a0
    return a0 + fr * (a1 - a0)


def bounds(excl_years, kind='p'):
    """[12, 20, 121, 240] lo, hi for fit = YEARS \\ excl_years. kind 'p': pooled P1/P99 (v3);
    kind 'ext': v1 form [min - 0.1 r, max + 0.1 r] of the fit years (for the proxy comparison)"""
    tv, tl, bv, bl, counts = POOL
    ex = [YEARS.index(y) for y in excl_years]
    keep_years = [i for i in range(len(YEARS)) if i not in ex]
    lo = np.empty((12, NCH, 121, 240), np.float32)
    hi = np.empty_like(lo)
    for m in range(12):
        n = int(counts[keep_years, m].sum())
        if kind == 'p':
            hi[m] = quantile_fast(tv[m], tl[m], ex, n, QHI, True)
            lo[m] = quantile_fast(bv[m], bl[m], ex, n, QLO, False)
        else:
            mx = kth(tv[m], tl[m], ex, 0)
            mn = kth(bv[m], bl[m], ex, 0)
            r = mx - mn
            lo[m], hi[m] = mn - V1['range_ext'] * r, mx + V1['range_ext'] * r
    return lo, hi


def frac_outside(x, mon, lo, hi):
    out = np.zeros(x.shape[:2])
    for m in range(12):
        idx = np.where(mon == m)[0]
        for j in range(0, len(idx), 40):
            ii = idx[j:j + 40]
            bad = (x[ii] < lo[m][None]) | (x[ii] > hi[m][None])
            out[ii] = (bad.mean(-1) * AREA).sum(-1)
    return out


def rolling_min(a, K):
    return sliding_window_view(a, K, axis=0).min(-1)


def gstats(x):
    gm = np.concatenate([S.area_mean(x[i:i + 200].astype(np.float64)) for i in range(0, len(x), 200)])
    gs = np.concatenate([np.sqrt(S.area_mean((x[i:i + 200].astype(np.float64) - gm[i:i + 200, :, None, None]) ** 2))
                         for i in range(0, len(x), 200)])
    return gm, gs


def depart(x, mon, name):
    if name == 'none':
        return x
    mu = np.empty((12,) + x.shape[1:], np.float32)
    sd = np.empty_like(mu)
    for m in range(12):
        xm = x[mon == m]
        mu[m] = xm.mean(0)
        sd[m] = xm.std(0)
    T = len(x)
    t = np.arange(T, dtype=np.float32)[:, None, None, None]
    if name == 'bias+0.5sd':
        return x + 0.5 * sd[mon]
    if name == 'bias+1.0sd':
        return x + 1.0 * sd[mon]
    if name == 'var x1.5':
        return mu[mon] + 1.5 * (x - mu[mon])
    if name == 'var x0.7':
        return mu[mon] + 0.7 * (x - mu[mon])
    if name == 'drift to +3sd':
        return x + (t / (T - 1)) * 3.0 * sd[mon]
    if name == 'blowup tau=30d from 1 Jul':
        t0 = int(np.argmax(mon == 6))
        g = np.exp(np.clip(t - t0, 0, None) / 120.) - 1.
        return x + g * (x - mu[mon])
    raise ValueError(name)


def per_z(args):
    z, = args
    x = np.ascontiguousarray(np.load(ROOT / 'era5_1p5' / f'era5_1p5_{z}.npy', mmap_mode='r')[:, :NCH])
    mon = month_of_steps(z, x.shape[0])
    res = {}

    def stat(lo, hi, xx=None):
        f = frac_outside(x if xx is None else xx, mon, lo, hi)
        return {K: rolling_min(f, K) for K in KS}
    for y in YEARS:
        if y != z:
            r = stat(*bounds([y, z]))
            res[('inner', y)] = {K: v.max(0) for K, v in r.items()}
    for tg, ex in TARGETS.items():
        if z not in ex and ex:
            r = stat(*bounds(list(ex) + [z]))
            res[('model', tg)] = {K: v.max(0) for K, v in r.items()}
    blo, bhi = bounds([z])
    vlo, vhi = bounds([z], kind='ext')
    res[('outer', None)] = stat(blo, bhi)            # also the 2019 model statistic (bounds(all \ {z}))
    prox = {}
    for name in DEPARTURES:
        xx = depart(x, mon, name)
        gm, gs = gstats(xx)
        prox[name] = {'v3': {K: v.max(0) for K, v in stat(blo, bhi, xx).items()},
                      'v1': {K: v.max(0) for K, v in stat(vlo, vhi, xx).items()},
                      'gm': gm, 'gs': gs}
        del xx
    res[('proxy', None)] = prox
    return z, res


# ---------------------------------------------------------------- R-d windows
def global_windows(gstats_by_year, excl, f_rd):
    lo_m, hi_m, lo_s, hi_s = [], [], [], []
    for m in range(12):
        gm = [g[mon == m] for y, (g, s, mon) in gstats_by_year.items() if y not in excl]
        gs = [s[mon == m] for y, (g, s, mon) in gstats_by_year.items() if y not in excl]
        a, b = np.min([v.min(0) for v in gm], 0), np.max([v.max(0) for v in gm], 0)
        c, d = np.min([v.min(0) for v in gs], 0), np.max([v.max(0) for v in gs], 0)
        lo_m.append(a - f_rd * (b - a)), hi_m.append(b + f_rd * (b - a))
        lo_s.append(c - f_rd * (d - c)), hi_s.append(d + f_rd * (d - c))
    return np.stack(lo_m), np.stack(hi_m), np.stack(lo_s), np.stack(hi_s)


def rd_bad(g, s, mon, w):
    lo_m, hi_m, lo_s, hi_s = w
    return ((g < lo_m[mon]) | (g > hi_m[mon]) | (s < lo_s[mon]) | (s > hi_s[mon])).astype(float)


def calib(root, procs):
    global POOL, ROOT
    ROOT = root
    a2 = root / 'a2v3'
    t0 = time.time()
    P = np.load(a2 / 'pooled_tails.npz')
    POOL = (P['top_v'], P['top_l'], P['bot_v'], P['bot_l'], P['counts'])
    assert list(P['years']) == YEARS
    print(json.dumps({'pool_loaded_s': round(time.time() - t0)}), flush=True)
    allres = {}
    with ProcessPoolExecutor(procs, mp_context=mp.get_context('fork')) as pool:
        for z, r in pool.map(per_z, [(z,) for z in YEARS]):
            allres[z] = r
            print(json.dumps({'z_done': z, 's': round(time.time() - t0)}), flush=True)
    gsy = {}
    for y in YEARS:
        d = np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')
        gsy[y] = (d['gmean'][:, :NCH], d['gstd'][:, :NCH], month_of_steps(y, d['gmean'].shape[0]))
    CH = S.CH[:NCH]
    # per-rung outer triggers, per (rule, channel)
    rungs = []
    for K, mult, f_rd in LADDER:
        rc = np.zeros((len(YEARS), NCH), bool)
        rd = np.zeros((len(YEARS), NCH), bool)
        fouter = np.zeros((len(YEARS), NCH))
        for i, y in enumerate(YEARS):
            g = np.max([allres[z][('inner', y)][K] for z in YEARS if z != y], 0)
            fs = np.maximum(mult * g, FMIN)
            fouter[i] = fs
            rc[i] = (allres[y][('outer', None)][K] > fs[None]).any(0)
            gm, gs, mon = gsy[y]
            rd[i] = (rolling_min(rd_bad(gm, gs, mon, global_windows(gsy, {y}, f_rd)), K) > 0).any(0)
        rungs.append({'K': K, 'mult': mult, 'f_rd': f_rd, 'rc': rc, 'rd': rd, 'fouter': fouter})
    adopt = {'R-c': {}, 'R-d': {}}
    for c, ch in enumerate(CH):
        for rule, key in (('R-c', 'rc'), ('R-d', 'rd')):
            r_ok = next((i for i, r in enumerate(rungs) if not r[key][:, c].any()), None)
            adopt[rule][ch] = r_ok           # None -> downgraded to diagnostic
    # model-side f* and windows per target
    model = {}
    for tg, ex in TARGETS.items():
        fit = [y for y in YEARS if y not in ex]
        fstar, Kc = np.full(NCH, np.nan), np.zeros(NCH, int)
        for c, ch in enumerate(CH):
            ri = adopt['R-c'][ch]
            rr = LADDER[ri if ri is not None else 2]
            K, mult = rr[0], rr[1]
            key = ('model', tg) if ex else ('outer', None)
            g = max(float((allres[z][key][K] if ex else allres[z][key][K].max(0))[c]) for z in fit)
            fstar[c], Kc[c] = max(mult * g, FMIN), K
        model[tg] = {'fit_years': fit, 'fstar': fstar, 'K_rc': Kc}
    # proxy test: v3 with the 2019-target f*/K per channel (bounds all \ {z}); v1 with frozen v1 f*, K = 28, f_rd = 1
    v1thr = json.loads((root / 'a2' / 'thresholds_v1.json').read_text())['gate1']
    f1 = np.array([v1thr['fstar_model'][ch] for ch in CH])
    prox = {}
    for name in DEPARTURES:
        n1 = n3 = 0
        rules3, rules1 = {}, {}
        for i, z in enumerate(YEARS):
            p = allres[z][('proxy', None)][name]
            gsx = dict(gsy)
            _, _, mon = gsy[z]
            # v3
            hit3 = []
            for c, ch in enumerate(CH):
                ri = adopt['R-c'][ch]
                if ri is not None:
                    K = LADDER[ri][0]
                    if p['v3'][K][c] > rungs[ri]['fouter'][i, c]:
                        hit3.append(f'R-c {ch}')
                ri = adopt['R-d'][ch]
                if ri is not None:
                    K, _, f_rd = LADDER[ri]
                    w = global_windows(gsx, {z}, f_rd)
                    if (rolling_min(rd_bad(p['gm'][:, c:c + 1], p['gs'][:, c:c + 1], mon,
                                           tuple(v[:, c:c + 1] for v in w)), K) > 0).any():
                        hit3.append(f'R-d {ch}')
            hit1 = [f'R-c {ch}' for c, ch in enumerate(CH) if p['v1'][V1['K']][c] > f1[c]]
            w1 = global_windows(gsx, {z}, V1['rd_factor'])
            bad1 = (rolling_min(rd_bad(p['gm'], p['gs'], mon, w1), V1['K']) > 0).any(0)
            hit1 += [f'R-d {ch}' for c, ch in enumerate(CH) if bad1[c]]
            n3 += bool(hit3)
            n1 += bool(hit1)
            for h in hit3:
                rules3[h] = rules3.get(h, 0) + 1
            for h in hit1:
                rules1[h] = rules1.get(h, 0) + 1
        prox[name] = {'v1_flagged': n1, 'v3_flagged': n3, 'n_years': len(YEARS),
                      'v3_rules': dict(sorted(rules3.items(), key=lambda kv: -kv[1])[:6]),
                      'v1_rules': dict(sorted(rules1.items(), key=lambda kv: -kv[1])[:6])}
        print(json.dumps({'proxy': name, 'v1': n1, 'v3': n3}), flush=True)
    out = {'years': YEARS, 'n_outer_years': len(YEARS),
           'ladder': [{'K': r['K'], 'mult': r['mult'], 'f_rd': r['f_rd'],
                       'rc_trigger_years': {ch: [YEARS[i] for i in np.where(r['rc'][:, c])[0]] for c, ch in enumerate(CH)
                                            if r['rc'][:, c].any()},
                       'rd_trigger_years': {ch: [YEARS[i] for i in np.where(r['rd'][:, c])[0]] for c, ch in enumerate(CH)
                                            if r['rd'][:, c].any()}} for r in rungs],
           'adopted_rung': {rule: {ch: (None if v is None else v + 1) for ch, v in d.items()} for rule, d in adopt.items()},
           'downgraded_to_diagnostic': {rule: [ch for ch, v in d.items() if v is None] for rule, d in adopt.items()},
           'outer_triggers_after_adoption': 0,
           'alpha1_upper95': 3 / len(YEARS),
           'model': {tg: {'fit_years': m['fit_years'], 'fstar': dict(zip(CH, m['fstar'].tolist())),
                          'K_rc': dict(zip(CH, m['K_rc'].tolist()))} for tg, m in model.items()},
           'v1_fstar_model': dict(zip(CH, f1.tolist())),
           'proxy': prox, 'seconds': round(time.time() - t0)}
    (a2 / 'gate1_v3_calib.json').write_text(json.dumps(out, indent=1, default=float))
    sv = {}
    for tg, ex in TARGETS.items():
        lo, hi = bounds(list(ex))
        w = {}
        for c, ch in enumerate(CH):
            ri = adopt['R-d'][ch]
            w[ch] = global_windows(gsy, set(ex), LADDER[ri if ri is not None else 2][2])
        sv[f'rc_lo_{tg}'], sv[f'rc_hi_{tg}'] = lo, hi
        sv[f'fstar_{tg}'], sv[f'K_rc_{tg}'] = model[tg]['fstar'], model[tg]['K_rc']
        for j, nm in enumerate(('rd_gmean_lo', 'rd_gmean_hi', 'rd_gstd_lo', 'rd_gstd_hi')):
            sv[f'{nm}_{tg}'] = np.stack([w[ch][j][:, c] for c, ch in enumerate(CH)], 1)
        sv[f'fit_years_{tg}'] = np.array([y for y in YEARS if y not in ex])
    sv['K_rd'] = np.array([LADDER[adopt['R-d'][ch] if adopt['R-d'][ch] is not None else 2][0] for ch in CH])
    sv['rc_formal'] = np.array([adopt['R-c'][ch] is not None for ch in CH])
    sv['rd_formal'] = np.array([adopt['R-d'][ch] is not None for ch in CH])
    np.savez(a2 / 'gate1_v3_model.npz', **sv)
    print(json.dumps({'adopted': out['adopted_rung'], 'downgraded': out['downgraded_to_diagnostic'],
                      'seconds': out['seconds']}), flush=True)


def set_name(name='wl-v3-gate1'):
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def main():
    set_name()
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pool', 'calib'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args()
    root = Path(a.root)
    (root / 'a2v3').mkdir(exist_ok=True)
    if a.cmd == 'pool':
        tv, tl, bv, bl, counts, sha = build_pool(root, YEARS)
        np.savez(root / 'a2v3' / 'pooled_tails.npz', top_v=tv, top_l=tl, bot_v=bv, bot_l=bl, counts=counts,
                 years=np.array(YEARS), tails_code_sha256=np.array(sha))
        print(json.dumps({'pool_written': True}), flush=True)
    else:
        calib(root, a.procs)


if __name__ == '__main__':
    main()
