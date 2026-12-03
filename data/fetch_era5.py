"""Fetch ERA5 frames from the public WeatherBench2 zarr (GCS, anonymous HTTPS) and assemble FourCastNet v0's
20 input channels, in the exact order of FourCastNet/data_process/parallel_copy_small_set.py:

  0 u10   1 v10   2 t2m   3 sp   4 msl   5 t850   6 u1000  7 v1000  8 z1000   9 u850  10 v850  11 z850
  12 u500 13 v500 14 z500  15 t500* 16 z50  17 r500  18 r850  19 tcwv
* Channel 15 is t500 as in the upstream preprocessing script. Its global_means/stds (202.87 K / 11.55 K) look like
  t100, but an empirical one-step test (initial condition 2018-01-02 00Z) decides it: with t500 the model's error is
  0.27x persistence (median over channels), with t100 it is 55x. The model was trained with these stats, so they are
  used unchanged. Relative humidity: WB2 stores a fraction, the model expects percent (stats 49.95 / 33.5), so r500
  and r850 are multiplied by 100 (with fractions the RH channels' error is 150-230x persistence).

Grid: WB2 0.25 deg, 721 x 1440, latitude 90 -> -90, longitude 0 -> 359.75 (same orientation as CDS ERA5).
One output file per 6-hourly time step: <out>/<YYYYmmddHH>.npy, float32 [20, 721, 1440] (the model later crops
to 720 rows).
Each chunk is retried; a frame is written atomically only when all 11 source chunks decoded.
"""
import argparse
import datetime as dt
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numcodecs
import numpy as np

B = 'https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr'
T0 = dt.datetime(1959, 1, 1)
LEV = {50: 0, 500: 7, 850: 10, 1000: 12}
SURF = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_temperature', 'surface_pressure',
        'mean_sea_level_pressure', 'total_column_water_vapour']
PL = ['u_component_of_wind', 'v_component_of_wind', 'geopotential', 'temperature', 'specific_humidity']
# r500 / r850 are recomputed from T and q with the IFS mixed-phase definition (scripts/rh_ifs.py), which matches
# FourCastNet v0's normalization stats (r500 mean/std 50.2/33.6 vs 49.95/33.5); WB2's own relative_humidity does not.
# channel -> (variable, level or None)
CHANNELS = [('10m_u_component_of_wind', None), ('10m_v_component_of_wind', None), ('2m_temperature', None),
            ('surface_pressure', None), ('mean_sea_level_pressure', None), ('temperature', 850),
            ('u_component_of_wind', 1000), ('v_component_of_wind', 1000), ('geopotential', 1000),
            ('u_component_of_wind', 850), ('v_component_of_wind', 850), ('geopotential', 850),
            ('u_component_of_wind', 500), ('v_component_of_wind', 500), ('geopotential', 500),
            ('temperature', 500), ('geopotential', 50), ('relative_humidity', 500), ('relative_humidity', 850),
            ('total_column_water_vapour', None)]


def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def fetch_frame(t_idx, meta, pool):
    jobs = {}
    for v in SURF:
        jobs[pool.submit(get, f'{B}/{v}/{t_idx}.0.0')] = v
    for v in PL:
        jobs[pool.submit(get, f'{B}/{v}/{t_idx}.0.0.0')] = v
    arrs = {}
    for f in as_completed(jobs):
        v = jobs[f]
        a = meta[v + '/.zarray']
        raw = numcodecs.get_codec(a['compressor']).decode(f.result())
        arrs[v] = np.frombuffer(raw, dtype=a['dtype']).reshape(a['chunks'][1:])
    out = np.empty((20, 721, 1440), np.float32)
    for c, (v, lev) in enumerate(CHANNELS):
        if v == 'relative_humidity':
            from rh_ifs import rh_ifs
            i = LEV[lev]
            out[c] = rh_ifs(arrs['temperature'][i].astype(np.float64), arrs['specific_humidity'][i].astype(np.float64),
                            lev * 100.).astype(np.float32)
        else:
            out[c] = arrs[v] if lev is None else arrs[v][LEV[lev]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--times', required=True, help='comma list of YYYYmmddHH or ranges A:B (inclusive, 6h step)')
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(get(f'{B}/.zmetadata'))['metadata']
    times = []
    for item in a.times.split(','):
        if ':' in item:
            s, e = (dt.datetime.strptime(x, '%Y%m%d%H') for x in item.split(':'))
            while s <= e:
                times.append(s)
                s += dt.timedelta(hours=6)
        else:
            times.append(dt.datetime.strptime(item, '%Y%m%d%H'))
    pool = ThreadPoolExecutor(a.workers)
    t_start = time.time()
    for n, t in enumerate(times):
        name = out / f'{t:%Y%m%d%H}.npy'
        if name.exists():
            continue
        idx = int((t - T0).total_seconds() // 21600)
        x = fetch_frame(idx, meta, pool)
        assert np.isfinite(x).all(), f'non-finite values at {t}'
        tmp = name.with_suffix('.tmp.npy')
        np.save(tmp, x)
        tmp.rename(name)
        el = time.time() - t_start
        print(json.dumps({'t': f'{t:%Y%m%d%H}', 'n': n + 1, 'of': len(times), 'sec': round(el),
                          'eta_min': round(el / (n + 1) * (len(times) - n - 1) / 60, 1)}), flush=True)


if __name__ == '__main__':
    main()
