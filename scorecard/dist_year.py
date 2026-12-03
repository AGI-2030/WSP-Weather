"""v2 check (ERA5 only, not part of the frozen v1): per-year distribution summaries for the proposed slimmed gate 3.

Definitions (draft, written before any model output exists):
  core channels  t2m msl t850 z500 u850 v850 u500 tcwv r850 z50 (10)
  regions        NH 30-90N, TR 30S-30N, SH 30-90S (exact cell-area weights, boundary rows split; stats.band_weights)
  anomaly        x(t, i, j) minus the same year's own calendar-month mean at that gridpoint
                 (removes the mean state and the seasonal cycle, which F3 covers; leaves intramonthly variability,
                 diurnal cycle and tails)
  qa[m, c, r, :] area-weighted quantile function of the anomalies of core channel c over region r and all 6-hourly
                 steps of calendar month m, at levels u_j = (j + 0.5) / Q, Q = 100
  qs[m, r, l, :] same for the projection of the 10-channel standardised anomaly vector onto fixed unit direction l
                 (L = 32 directions, numpy default_rng(20261118) normal, rows normalised); standardisation by fixed
                 per-channel scale constants (global area-weighted anomaly sd of ERA5 2003, computed once by
                 --make-scale, before any distance is computed; any fixed diagonal scaling gives a valid metric)
  The distance W1 between two quantile functions on this grid is mean_j |Q1(u_j) - Q2(u_j)| (1-D Wasserstein-1);
  sliced W1 averages it over the L directions (Bonneel et al. 2015, J. Math. Imaging Vis. 51, 22-45).

  python dist_year.py --root ROOT --make-scale 2003
  python dist_year.py --root ROOT --years 1990-2017 --worker 0 --nworkers 2
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stats as S  # noqa: E402

CORE = ['t2m', 'msl', 't850', 'z500', 'u850', 'v850', 'u500', 'tcwv', 'r850', 'z50']
CORE_I = [S.CI[c] for c in CORE]
REGIONS = {'NH': (90, 30), 'TR': (30, -30), 'SH': (-30, -90)}
Q = 100
U = (np.arange(Q) + 0.5) / Q
L = 32
SEED = 20261118


def directions():
    d = np.random.default_rng(SEED).standard_normal((L, len(CORE)))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def region_cells():
    """per region: (row indices, per-cell weight vector over rows x 240 lon, flattened)"""
    out = {}
    for r, (hi, lo) in REGIONS.items():
        rw = S.band_weights(hi, lo)
        rows = np.where(rw > 0)[0]
        out[r] = (rows, np.repeat(rw[rows], 240))
    return out


def wquant(v, w):
    """weighted quantiles of 1-D v at levels U (mid-point cumulative weights)"""
    o = np.argsort(v, kind='stable')
    vs, ws = v[o], w[o]
    cw = np.cumsum(ws, dtype=np.float64)
    cw = (cw - 0.5 * ws) / cw[-1]
    return np.interp(U, cw, vs)


def wquant_cols(P, w):
    """weighted quantiles of every column of P [N, K] (same weights per row) -> [K, Q]"""
    o = np.argsort(P, axis=0)
    out = np.empty((P.shape[1], Q))
    for k in range(P.shape[1]):
        ok = o[:, k]
        vs, ws = P[ok, k], w[ok]
        cw = np.cumsum(ws, dtype=np.float64)
        cw = (cw - 0.5 * ws) / cw[-1]
        out[k] = np.interp(U, cw, vs)
    return out


def month_slices(year, n):
    t0 = dt.datetime(year, 1, 1)
    mon = np.array([(t0 + dt.timedelta(hours=6 * i)).month - 1 for i in range(n)])
    return [np.where(mon == m)[0] for m in range(12)]


def make_scale(root, year, out):
    x = np.load(root / 'era5_1p5' / f'era5_1p5_{year}.npy', mmap_mode='r')
    acc = np.zeros(len(CORE))
    tot = 0.
    for idx in month_slices(year, x.shape[0]):
        xm = np.asarray(x[idx[0]:idx[-1] + 1][:, CORE_I], dtype=np.float64)
        a = xm - xm.mean(0)
        acc += S.area_mean(a ** 2).sum(0)
        tot += len(idx)
    scale = np.sqrt(acc / tot)
    rec = {'year': year, 'channels': CORE, 'scale': scale.tolist(),
           'definition': 'sqrt of time-mean global cell-area-weighted mean of squared own-month anomalies'}
    out.write_text(json.dumps(rec, indent=1))
    return rec


def one_year(root, y, scale, D, cells, outdir):
    t0 = time.time()
    x = np.load(root / 'era5_1p5' / f'era5_1p5_{y}.npy', mmap_mode='r')
    qa = np.zeros((12, len(CORE), len(REGIONS), Q), np.float32)
    qs = np.zeros((12, len(REGIONS), L, Q), np.float32)
    for m, idx in enumerate(month_slices(y, x.shape[0])):
        xm = np.asarray(x[idx[0]:idx[-1] + 1][:, CORE_I], dtype=np.float32)     # [t, 10, 121, 240]
        a = xm - xm.mean(0, dtype=np.float64).astype(np.float32)
        del xm
        for ri, (r, (rows, wcell)) in enumerate(cells.items()):
            ar = a[:, :, rows, :]                                               # [t, 10, nr, 240]
            w = np.tile(wcell, ar.shape[0])
            for ci in range(len(CORE)):
                qa[m, ci, ri] = wquant(ar[:, ci].reshape(-1), w)
            z = (ar.transpose(0, 2, 3, 1).reshape(-1, len(CORE)) / scale).astype(np.float32)
            qs[m, ri] = wquant_cols(z @ D.T.astype(np.float32), w)
            del ar, z
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tmp = outdir / f'dist_{y}.tmp.npz'
    np.savez(tmp, qa=qa, qs=qs, year=np.array(y), code_sha256=np.array(sha), scale=scale, directions=D)
    tmp.rename(outdir / f'dist_{y}.npz')
    return round(time.time() - t0, 1)


def set_name(name='wl-v2check'):
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def main():
    set_name()
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--make-scale', type=int)
    ap.add_argument('--years', default='1990-2017')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    outdir = root / 'v2check' / 'dist'
    outdir.mkdir(parents=True, exist_ok=True)
    sfile = root / 'v2check' / 'scale.json'
    if a.make_scale:
        print(json.dumps(make_scale(root, a.make_scale, sfile)), flush=True)
        return
    scale = np.array(json.loads(sfile.read_text())['scale'], dtype=np.float32)
    D = directions()
    cells = region_cells()
    y0, y1 = (int(v) for v in a.years.split('-'))
    for i, y in enumerate(range(y0, y1 + 1)):
        if i % a.nworkers != a.worker or (outdir / f'dist_{y}.npz').exists():
            continue
        s = one_year(root, y, scale, D, cells, outdir)
        print(json.dumps({'year': y, 'seconds': s}), flush=True)


if __name__ == '__main__':
    main()
