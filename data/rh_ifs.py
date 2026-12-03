"""Recompute ERA5-style relative humidity (IFS mixed-phase definition) from WeatherBench2 temperature and specific
humidity, for the r500 / r850 channels of FourCastNet frames.

Why: WB2's `relative_humidity` differs from the CDS ERA5 `r` that FourCastNet was trained on (normalization-stat check:
WB2 r500 mean 40.1 vs FourCastNet 49.95, std 26.2 vs 33.5). ERA5's `r` is relative to water above 0 C, to ice below
-23 C, and a quadratic mix in between (IFS documentation, Part IV, section 7.2.1); a pure-water definition gives lower
RH in cold air, which matches the sign of the shift.

  e_sat(T) = a1 * exp(a3 * (T - T0) / (T - a4))       a1 = 611.21 Pa, T0 = 273.16 K
     water: a3 = 17.502, a4 = 32.19 ;  ice: a3 = 22.587, a4 = -0.7
  alpha(T) = 0 if T <= Tice, 1 if T >= T0, ((T - Tice) / (T0 - Tice))**2 otherwise   (Tice = 250.16 K)
  e_sat_mixed = alpha * e_sat_water + (1 - alpha) * e_sat_ice
  RH[%] = 100 * p * q / (eps + (1 - eps) * q) / e_sat_mixed,   eps = Rd / Rv = 0.621981

  python rh_ifs.py --frames DIR --out DIR --times T1,T2,...   rewrite channels 17/18 of the given frames
  python rh_ifs.py --stats                                     compare mean/std with FourCastNet's stats (sample)
"""
import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_era5 import B, T0 as TREF, get

ROOT = Path(__file__).resolve().parent.parent
LEVELS = {500: 7, 850: 10}


def esat_mixed(T):
    T0, Tice, a1 = 273.16, 250.16, 611.21
    ew = a1 * np.exp(17.502 * (T - T0) / (T - 32.19))
    ei = a1 * np.exp(22.587 * (T - T0) / (T + 0.7))
    alpha = np.clip((T - Tice) / (T0 - Tice), 0, 1) ** 2
    return alpha * ew + (1 - alpha) * ei


def rh_ifs(T, q, p_pa):
    eps = 0.621981
    e = p_pa * q / (eps + (1 - eps) * q)
    return 100. * e / esat_mixed(T)


def fetch_Tq(t, meta, pool):
    idx = int((t - TREF).total_seconds() // 21600)
    out = {}
    for v in ('temperature', 'specific_humidity'):
        a = meta[v + '/.zarray']
        out[v] = pool.submit(get, f'{B}/{v}/{idx}.0.0.0'), a
    res = {}
    for v, (fut, a) in out.items():
        raw = numcodecs.get_codec(a['compressor']).decode(fut.result())
        res[v] = np.frombuffer(raw, dtype=a['dtype']).reshape(a['chunks'][1:])
    return res['temperature'], res['specific_humidity']


def rh_pair(t, meta, pool):
    T, q = fetch_Tq(t, meta, pool)
    return {lev: rh_ifs(T[i].astype(np.float64), q[i].astype(np.float64), lev * 100.).astype(np.float32)
            for lev, i in LEVELS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames')
    ap.add_argument('--out')
    ap.add_argument('--times', default='')
    ap.add_argument('--stats', action='store_true')
    a = ap.parse_args()
    meta = json.loads(get(f'{B}/.zmetadata'))['metadata']
    pool = ThreadPoolExecutor(8)
    if a.stats:
        gm = np.load(ROOT / 'dl_weights' / 'global_means.npy').ravel()
        gs = np.load(ROOT / 'dl_weights' / 'global_stds.npy').ravel()
        times = [dt.datetime(y, m, 1, h) for y in range(1980, 2016, 3) for m, h in ((1, 0), (4, 6), (7, 12), (10, 18))]
        vals = {500: [], 850: []}
        for t in times:
            r = rh_pair(t, meta, pool)
            for lev in vals:
                vals[lev].append((r[lev][:720].mean(), r[lev][:720].std()))
        for lev, ch in ((500, 17), (850, 18)):
            v = np.array(vals[lev])
            print(f'r{lev}: IFS-RH from WB2 T,q  mean {v[:, 0].mean():.2f} std {v[:, 1].mean():.2f}  |  '
                  f'FourCastNet stats mean {gm[ch]:.2f} std {gs[ch]:.2f}   (n={len(times)} frames)')
        return
    src, dst = Path(a.frames), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    for s in a.times.split(','):
        t = dt.datetime.strptime(s, '%Y%m%d%H')
        x = np.load(src / f'{s}.npy')
        r = rh_pair(t, meta, pool)
        x[17], x[18] = r[500], r[850]
        tmp = dst / f'{s}.tmp.npy'
        np.save(tmp, x)
        tmp.rename(dst / f'{s}.npy')
        print(s, 'r500', round(float(x[17].mean()), 2), 'r850', round(float(x[18].mean()), 2), flush=True)


if __name__ == '__main__':
    main()
