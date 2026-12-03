"""IMPACT MEASUREMENT, ERA5 side: what gate 1 (v3) would become if the R-c area
fraction and the R-d global mean / std of pressure-level channels were taken over above-ground cells only.
NOT a recalibration and NOT a threshold file: no ladder, no nested leave-one-year-out, nothing frozen is touched.

For target year Y (fit years = 1990-2018 without Y, Y+1), with the rung adopted in thresholds_v3 for every channel:
  f*_all     recomputed exactly as gate1_targets.py           -> must EQUAL the frozen f* (known answer)
  f*_masked  the same with frac = outside-area over above-ground cells / above-ground area
  R-d windows of the masked global mean / std (same form, f_rd of the adopted rung)
  python gate1_mask_impact.py --root ROOT --years 2017,2018 --procs 6 -> ROOT/a2v4/gate1_mask_impact.npz / .json
ERA5 1990-2018 only.
"""
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import gate1_v3 as G
import gate3_v4 as G4
import g1mask_lib as GL
import stats as S

CH = S.CH[:G.NCH]
MASK = None


def excl_of(Y):
    return [v for v in (Y, Y + 1) if v in G.YEARS]


def frac_both(x, mon, lo, hi, M, areaM):
    fa, fm = np.zeros(x.shape[:2]), np.zeros(x.shape[:2])
    for m in range(12):
        idx = np.where(mon == m)[0]
        for j in range(0, len(idx), 40):
            ii = idx[j:j + 40]
            bad = (x[ii] < lo[m][None]) | (x[ii] > hi[m][None])
            fa[ii] = (bad.mean(-1) * G.AREA).sum(-1)
            with np.errstate(invalid='ignore', divide='ignore'):
                fm[ii] = ((bad & M[None]).mean(-1) * G.AREA).sum(-1) / areaM
    return fa, fm


def masked_gstats(x, M):
    W = G.AREA[:, None] * M / 240.
    nrm = W.sum((1, 2))
    gm, gs = np.empty(x.shape[:2]), np.empty(x.shape[:2])
    with np.errstate(invalid='ignore', divide='ignore'):
        for i in range(0, len(x), 100):
            xx = x[i:i + 100].astype(np.float64)
            g = (xx * W).sum((2, 3)) / nrm
            gm[i:i + 100] = g
            gs[i:i + 100] = np.sqrt((((xx - g[:, :, None, None]) ** 2) * W).sum((2, 3)) / nrm)
    return gm, gs


def per_z(args):
    z, targets = args
    t0 = time.time()
    f = G4.SeqYear(G.ROOT / 'era5_1p5' / f'era5_1p5_{z}.npy')
    x = np.ascontiguousarray(f[0:f.shape[0]][:, :G.NCH])
    mon = G.month_of_steps(z, x.shape[0])
    M = MASK
    areaM = (M.mean(-1) * G.AREA).sum(-1)
    gm, gs = masked_gstats(x, M)
    out = {'gm_m': gm, 'gs_m': gs, 'mon': mon}
    for Y in targets:
        E = excl_of(Y)
        if z in E:
            continue
        fa, fm = frac_both(x, mon, *G.bounds(E + [z]), M, areaM)
        out[Y] = {'all': {K: G.rolling_min(fa, K).max(0) for K in G.KS}, 'masked': {K: G.rolling_min(fm, K).max(0) for K in G.KS}}
    return z, out, round(time.time() - t0)


def main():
    global MASK
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--years', default='2017,2018')
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    root = Path(a.root)
    G.ROOT = root
    a3, a4 = root / 'a2v3', root / 'a2v4'
    targets = [int(v) for v in a.years.split(',')]
    t0 = time.time()
    mask_in = np.load(a3 / 'gate3_v3_model.npz')['formal_mask_input']
    MASK = GL.masks(mask_in, CH)
    areaM = (MASK.mean(-1) * G.AREA).sum(-1)
    P = np.load(a3 / 'pooled_tails.npz')
    G.POOL = (P['top_v'], P['top_l'], P['bot_v'], P['bot_l'], P['counts'])
    print(json.dumps({'pool_loaded_s': round(time.time() - t0), 'area_above_ground': dict(zip(CH, np.round(areaM, 4).tolist()))}), flush=True)
    cal = json.loads((a3 / 'gate1_v3_calib.json').read_text())
    adopt = {r: {ch: (None if v is None else v - 1) for ch, v in d.items()} for r, d in cal['adopted_rung'].items()}
    res = {}
    with ProcessPoolExecutor(a.procs, mp_context=mp.get_context('fork')) as pool:
        for z, r, s in pool.map(per_z, [(z, targets) for z in G.YEARS]):
            res[z] = r
            print(json.dumps({'z_done': z, 'seconds': s, 's': round(time.time() - t0)}), flush=True)
    gsy_m = {y: (res[y]['gm_m'], res[y]['gs_m'], res[y]['mon']) for y in G.YEARS}
    gsy = {}
    for y in G.YEARS:
        d = np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')
        gsy[y] = (d['gmean'][:, :G.NCH], d['gstd'][:, :G.NCH], res[y]['mon'])
    save, summ = {'masks': MASK, 'area_above_ground': areaM}, {'area_above_ground': dict(zip(CH, areaM.tolist())), 'targets': {}}
    for Y in targets:
        E = excl_of(Y)
        fit = [y for y in G.YEARS if y not in E]
        fa, fm, Kc = np.full(G.NCH, np.nan), np.full(G.NCH, np.nan), np.zeros(G.NCH, int)
        for c, ch in enumerate(CH):
            ri = adopt['R-c'][ch]
            K, mult, _ = G.LADDER[ri if ri is not None else 2]
            fa[c] = max(mult * max(float(res[z][Y]['all'][K][c]) for z in fit), G.FMIN)
            v = [float(res[z][Y]['masked'][K][c]) for z in fit]
            fm[c] = max(mult * max(v), G.FMIN) if np.all(np.isfinite(v)) else np.nan
            Kc[c] = K
        frozen = np.load(a3 / (f'gate1_target_{Y}.npz' if (a3 / f'gate1_target_{Y}.npz').exists() else 'gate1_v3_model.npz'))
        win_m, win = {}, {}
        for c, ch in enumerate(CH):
            ri = adopt['R-d'][ch]
            f_rd = G.LADDER[ri if ri is not None else 2][2]
            win_m[ch], win[ch] = G.global_windows(gsy_m, set(E), f_rd), G.global_windows(gsy, set(E), f_rd)
        names = ('rd_gmean_lo', 'rd_gmean_hi', 'rd_gstd_lo', 'rd_gstd_hi')
        wm = {nm: np.stack([win_m[ch][j][:, c] for c, ch in enumerate(CH)], 1) for j, nm in enumerate(names)}
        wa = {nm: np.stack([win[ch][j][:, c] for c, ch in enumerate(CH)], 1) for j, nm in enumerate(names)}
        save.update({f'fstar_all_{Y}': fa, f'fstar_masked_{Y}': fm, f'K_rc_{Y}': Kc, **{f'{nm}_masked_{Y}': v for nm, v in wm.items()}})
        full = [c for c in range(G.NCH) if MASK[c].all()]
        summ['targets'][str(Y)] = {
            'fit_years': fit,
            'known_answer_fstar_all_equals_frozen': bool(np.array_equal(fa, frozen[f'fstar_{Y}'])),
            'max_abs_diff_fstar_all_vs_frozen': float(np.abs(fa - frozen[f'fstar_{Y}']).max()),
            'known_answer_rd_windows_recomputed_equal_frozen': bool(all(np.array_equal(wa[nm], frozen[f'{nm}_{Y}']) for nm in names)),
            'unmasked_channels_masked_window_vs_frozen_max_rel_diff': float(max(np.abs(wm[nm][:, full] / frozen[f'{nm}_{Y}'][:, full] - 1).max() for nm in names)),
            'fstar': {ch: {'v3': float(frozen[f'fstar_{Y}'][c]), 'masked': (None if not np.isfinite(fm[c]) else float(fm[c]))} for c, ch in enumerate(CH)}}
        print(json.dumps({'target': Y, **{k: v for k, v in summ['targets'][str(Y)].items() if k.startswith(('known', 'max', 'unmasked'))}}), flush=True)
    summ['seconds'] = round(time.time() - t0)
    np.savez(a4 / 'gate1_mask_impact.npz', **save)
    (a4 / 'gate1_mask_impact.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps({'IMPACT_ERA5_DONE': True, 'seconds': summ['seconds']}), flush=True)


if __name__ == '__main__':
    main()
