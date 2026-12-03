"""One ERA5 year at 1.5 deg (WeatherBench 2, 240x121 with poles, conservative), 6-hourly, as the
22 scorecard channels, written atomically as <out>/era5_1p5_<year>.npy  float32 [T, 22, 121, 240].

Channels (FourCastNet v0 order, then two extra):
  0 u10 1 v10 2 t2m 3 sp 4 msl 5 t850 6 u1000 7 v1000 8 z1000 9 u850 10 v850 11 z850 12 u500 13 v500 14 z500
  15 t500 16 z50 17 r500 18 r850 19 tcwv | 20 q500 21 q850
Grid: latitude 90 -> -90 (121 rows, flipped from WB2's ascending order), longitude 0 -> 358.5 (240 columns).
RH: recomputed from T and q with the IFS mixed-phase definition (same formula as data/rh_ifs.py, which
matches FourCastNet v0's r500 normalization statistics).
Units as in ERA5 (z: geopotential m2 s-2; sp, msl: Pa; t: K; tcwv: kg m-2; r: percent; q: kg kg-1).

Parallel curl is much faster than Python urllib for these stores.
Raw chunks are downloaded with `curl --parallel` (retried), decoded, and deleted; the year file is written only if
every chunk decoded.

  python fetch_year.py --year 1990 --out DIR [--workers 32]
"""
import argparse
import datetime as dt
import json
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np

B = 'https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr'
TREF = dt.datetime(1959, 1, 1)
T_FIRST_HOURS = 24                     # time[0] = 1959-01-02 00Z (verified: time chunk starts at 24 h)
CHUNK_T = 8
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LI = {p: i for i, p in enumerate(LEVELS)}
SURF = {'10m_u_component_of_wind': 0, '10m_v_component_of_wind': 1, '2m_temperature': 2, 'surface_pressure': 3,
        'mean_sea_level_pressure': 4, 'total_column_water_vapour': 19}
# 3-D variable -> [(level, channel)]
PL = {'u_component_of_wind': [(1000, 6), (850, 9), (500, 12)],
      'v_component_of_wind': [(1000, 7), (850, 10), (500, 13)],
      'geopotential': [(1000, 8), (850, 11), (500, 14), (50, 16)],
      'temperature': [(850, 5), (500, 15)],
      'specific_humidity': [(500, 20), (850, 21)]}
NCH = 22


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


def get(url, tries=8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(min(60, 4 * (i + 1)))


def curl_all(urls, dest, par):
    """download every url into dest/<name> with parallel curl (Python's urllib gets ~0.4 MB/s from GCS here, curl ~5-7)"""
    dest.mkdir(parents=True, exist_ok=True)
    from hybrid_dl import have
    todo = [u for u in urls if not have(dest, u)]
    for attempt in range(6):
        if not todo:
            return
        lst = dest / '.urls'
        lst.write_text('\n'.join(f'url = "{u}"\noutput = "{dest / (name_of(u) + ".part")}"' for u in todo) + '\n')
        subprocess.run(['curl', '-s', '--fail', '--retry', '5', '--retry-delay', '3', '-m', '1800', '--speed-limit', '2000',
                        '--speed-time', '120', '--parallel',
                        '--parallel-max', str(par), '-K', str(lst)], check=False)
        from hybrid_dl import blosc_complete
        for u in todo:
            part = dest / (name_of(u) + '.part')
            if part.exists() and blosc_complete(part):
                part.rename(dest / name_of(u))
            else:
                part.unlink(missing_ok=True)
        todo = [u for u in todo if not have(dest, u)]
        if todo:
            time.sleep(10 * (attempt + 1))
    if todo:
        raise SystemExit(f'{len(todo)} chunks failed after retries, e.g. {todo[:2]}')


def name_of(url):
    v, c = url.rsplit('/', 2)[-2:]
    return f'{v}__{c}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--hybrid', action='store_true', help='split chunks between direct and the optional proxy route (WSP_HTTP_PROXY)')
    ap.add_argument('--dl-log', default=None, help='append per-year download accounting (JSON lines)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f'era5_1p5_{a.year}.npy'
    if dst.exists():
        print(json.dumps({'year': a.year, 'skip': 'exists'}))
        return
    meta = json.loads(get(f'{B}/.zmetadata'))['metadata']
    codec = numcodecs.get_codec(meta['temperature/.zarray']['compressor'])
    t_start = int(((dt.datetime(a.year, 1, 1) - TREF).total_seconds() / 3600 - T_FIRST_HOURS) / 6)
    t_end = int(((dt.datetime(a.year + 1, 1, 1) - TREF).total_seconds() / 3600 - T_FIRST_HOURS) / 6)
    nT = t_end - t_start
    c0, c1 = t_start // CHUNK_T, (t_end - 1) // CHUNK_T
    arr = np.full((nT, NCH, 121, 240), np.nan, dtype=np.float32)
    jobs = []
    for c in range(c0, c1 + 1):
        for v in SURF:
            jobs.append((v, c, f'{B}/{v}/{c}.0.0'))
        for v in PL:
            jobs.append((v, c, f'{B}/{v}/{c}.0.0.0'))
    t0 = time.time()
    raw_dir = out / f'.raw_{a.year}'
    dl = None
    if a.hybrid:
        import hybrid_dl
        dl = hybrid_dl.download([u for _, _, u in jobs], raw_dir)
    else:
        curl_all([u for _, _, u in jobs], raw_dir, a.workers)
    t_dl = time.time() - t0

    def work(job):
        v, c, url = job
        raw = codec.decode((raw_dir / name_of(url)).read_bytes())
        lo = c * CHUNK_T
        if v in SURF:
            x = np.frombuffer(raw, dtype='<f4').reshape(CHUNK_T, 240, 121)
        else:
            x = np.frombuffer(raw, dtype='<f4').reshape(CHUNK_T, 13, 240, 121)
        for k in range(CHUNK_T):
            ti = lo + k - t_start
            if not 0 <= ti < nT:
                continue
            if v in SURF:
                arr[ti, SURF[v]] = x[k].T[::-1]                 # (lon, lat asc) -> (lat desc, lon)
            else:
                for p, ch in PL[v]:
                    arr[ti, ch] = x[k, LI[p]].T[::-1]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, jobs))
    # RH (IFS mixed phase) from T and q
    for p, ch_t, ch_q, ch_r in ((500, 15, 20, 17), (850, 5, 21, 18)):
        arr[:, ch_r] = rh_ifs(arr[:, ch_t].astype(np.float64), arr[:, ch_q].astype(np.float64), p * 100.).astype(np.float32)
    bad = int(np.isnan(arr).sum())
    if bad:
        raise SystemExit(f'{a.year}: {bad} NaN values remain (missing chunks); not writing')
    tmp = out / f'.era5_1p5_{a.year}.npy.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    tmp.rename(dst)
    shutil.rmtree(raw_dir)
    rec = {'year': a.year, 'written': str(dst), 'shape': list(arr.shape), 'download_min': round(t_dl / 60, 1),
           'total_min': round((time.time() - t0) / 60, 1), 'first_time_index': t_start, 'hybrid': a.hybrid}
    if dl:
        rec.update(dl)
    if a.dl_log:
        with open(a.dl_log, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
