"""1.5 deg ERA5 for any time range from the WeatherBench 2 store that runs to 2023-01-10 18Z, in the same 22-channel
layout as data/fetch_year.py (float32 [T, 22, 121, 240], latitude 90 -> -90, RH recomputed with the IFS
mixed-phase formula). Needed because the store fetch_year.py reads ends at
2021-12-31 18Z.

Differences from fetch_year.py, and nothing else:
  * store: 1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr
  * the time index is looked up in the store's own time coordinate (this store starts at 1959-01-01 00Z, the old
    one at 1959-01-02 00Z, so the same time is 4 steps later here); nothing is assumed about the offset
  * transfers go through hybrid_dl with the proxy switched off (direct only), or with --seg through seg_dl.py,
    for slow links
Channel map, level list, array orientation and the RH formula are imported from fetch_year.py.

  python fetch_1p5.py --start 2022-01-01T00 --end 2023-01-01T00 --out FILE.npy --raw DIR [--slots 24] [--log F]
  (--end is exclusive)
"""
import argparse
import datetime as dt
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_year as FY  # noqa: E402
import hybrid_dl  # noqa: E402

B = ('https://storage.googleapis.com/weatherbench2/datasets/era5/'
     '1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr')
CHUNK_T = 8
# direct is the only route here, so it must never be switched off (same setting as fetch_frames.py)
hybrid_dl.ROUTE_FAIL_STREAK = 10 ** 9


def time_axis(meta):
    """hours since 1959-01-01 for every step of the store, read from the store"""
    za, at = meta['time/.zarray'], meta['time/.zattrs']
    if at.get('units') != 'hours since 1959-01-01' or len(za['shape']) != 1:
        raise SystemExit(f'unexpected time coordinate: {at.get("units")} {za["shape"]}')
    codec = numcodecs.get_codec(za['compressor']) if za['compressor'] else None
    parts = []
    for c in range(-(-za['shape'][0] // za['chunks'][0])):
        raw = FY.get(f'{B}/time/{c}')
        parts.append(np.frombuffer(codec.decode(raw) if codec else raw, dtype=za['dtype']))
    t = np.concatenate(parts)[:za['shape'][0]]
    if not (np.diff(t) == 6).all():
        raise SystemExit('time coordinate is not a regular 6-hourly axis')
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', required=True, help='first time, e.g. 2022-01-01T00')
    ap.add_argument('--end', required=True, help='end time, exclusive')
    ap.add_argument('--out', required=True)
    ap.add_argument('--raw', required=True, help='directory for the downloaded chunks (removed at the end)')
    ap.add_argument('--slots', type=int, default=24)
    ap.add_argument('--log', default=None)
    ap.add_argument('--seg', action='store_true', help='use seg_dl (byte ranges on fresh connections; for slow links)')
    a = ap.parse_args()
    dst = Path(a.out)
    if dst.exists():
        print(json.dumps({'out': str(dst), 'skip': 'exists'}))
        return
    t_a, t_b = (dt.datetime.strptime(s, '%Y-%m-%dT%H') for s in (a.start, a.end))
    meta = json.loads(FY.get(f'{B}/.zmetadata'))['metadata']
    for v in list(FY.SURF) + list(FY.PL):
        za = meta[v + '/.zarray']
        want = [CHUNK_T, 240, 121] if v in FY.SURF else [CHUNK_T, 13, 240, 121]
        if za['chunks'] != want or za['dtype'] != '<f4':
            raise SystemExit(f'{v}: chunks {za["chunks"]} dtype {za["dtype"]}, expected {want} <f4')
    zl = meta['level/.zarray']
    raw_l = FY.get(f'{B}/level/0')
    lev = np.frombuffer(numcodecs.get_codec(zl['compressor']).decode(raw_l) if zl['compressor'] else raw_l,
                        dtype=zl['dtype'])
    if [int(v) for v in lev] != FY.LEVELS:
        raise SystemExit(f'level coordinate {list(lev)} differs from fetch_year.LEVELS')
    for v in FY.SURF:                    # same axis order as the old store, which the transposes below rely on
        if meta[v + '/.zattrs'].get('_ARRAY_DIMENSIONS') != ['time', 'longitude', 'latitude']:
            raise SystemExit(f'{v}: unexpected dimension order')
    for v in FY.PL:
        if meta[v + '/.zattrs'].get('_ARRAY_DIMENSIONS') != ['time', 'level', 'longitude', 'latitude']:
            raise SystemExit(f'{v}: unexpected dimension order')
    hours = time_axis(meta)
    h_a, h_b = ((t - FY.TREF).total_seconds() / 3600 for t in (t_a, t_b))
    i_a = int(np.searchsorted(hours, h_a))
    nT = int(round((h_b - h_a) / 6))
    if i_a + nT > len(hours) or hours[i_a] != h_a or hours[i_a + nT - 1] != h_b - 6:
        raise SystemExit(f'requested range is not in the store (store ends at hour {int(hours[-1])})')
    codec = numcodecs.get_codec(meta['temperature/.zarray']['compressor'])
    c0, c1 = i_a // CHUNK_T, (i_a + nT - 1) // CHUNK_T
    jobs = []
    for c in range(c0, c1 + 1):
        jobs += [(v, c, f'{B}/{v}/{c}.0.0') for v in FY.SURF] + [(v, c, f'{B}/{v}/{c}.0.0.0') for v in FY.PL]
    raw = Path(a.raw)
    t0 = time.time()
    if a.seg:
        import seg_dl
    dl = (seg_dl if a.seg else hybrid_dl).download([u for _, _, u in jobs], raw, log=a.log,
                                                   slots={'direct': a.slots, 'proxy': 0}, proxy_share=0.0)
    arr = np.full((nT, FY.NCH, 121, 240), np.nan, dtype=np.float32)

    def work(job):
        v, c, url = job
        x = np.frombuffer(codec.decode((raw / FY.name_of(url)).read_bytes()), dtype='<f4')
        x = x.reshape(CHUNK_T, 240, 121) if v in FY.SURF else x.reshape(CHUNK_T, 13, 240, 121)
        for k in range(CHUNK_T):
            ti = c * CHUNK_T + k - i_a
            if not 0 <= ti < nT:
                continue
            if v in FY.SURF:
                arr[ti, FY.SURF[v]] = x[k].T[::-1]              # (lon, lat asc) -> (lat desc, lon), as fetch_year
            else:
                for p, ch in FY.PL[v]:
                    arr[ti, ch] = x[k, FY.LI[p]].T[::-1]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, jobs))
    for p, ch_t, ch_q, ch_r in ((500, 15, 20, 17), (850, 5, 21, 18)):
        arr[:, ch_r] = FY.rh_ifs(arr[:, ch_t].astype(np.float64), arr[:, ch_q].astype(np.float64),
                                 p * 100.).astype(np.float32)
    bad = int(np.isnan(arr).sum())
    if bad:
        raise SystemExit(f'{bad} NaN values remain; not writing')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f'.{dst.name}.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    tmp.rename(dst)
    shutil.rmtree(raw)
    rec = {'written': str(dst), 'shape': list(arr.shape), 'store': B.rsplit('/', 1)[1], 'start': a.start,
           'end_exclusive': a.end, 'first_time_index': i_a, 'first_hour': int(hours[i_a]),
           'last_hour': int(hours[i_a + nT - 1]), 'download_MBps': dl.get('MBps'), 'total_MB': dl.get('total_MB'),
           'direct_failed': dl.get('direct_failed'), 'total_min': round((time.time() - t0) / 60, 1)}
    print(json.dumps(rec), flush=True)
    Path(str(dst) + '.json').write_text(json.dumps(rec, indent=1) + '\n')


if __name__ == '__main__':
    main()
