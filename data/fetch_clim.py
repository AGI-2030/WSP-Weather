"""WeatherBench 2 ERA5 6-hourly climatology 1990-2017 on the 1.5 deg grid, for the short-range ACC (WeatherBench 2 definition:
anomalies are taken against the climatology at the VALID time, day of year + hour).

Fetched: z500, t850, t2m, u10 (the four gate-2 variables) -> clim_wb2_1990-2017_6h_1p5.npz
  z500, t850, t2m, u10   float32 [4, 366, 121, 240]   (hour index, day-of-year index, latitude 90 -> -90, longitude)
  hour, dayofyear, level, latitude, longitude          coordinate values as stored (latitude flipped like the fields)
Same orientation as data/fetch_year.py (WB2 stores (longitude, latitude ascending)).

  python fetch_clim.py --out DATA/clim
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numcodecs
import numpy as np

B = 'https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/1990-2017_6h_240x121_equiangular_with_poles_conservative.zarr'
WANT = {'z500': ('geopotential', 500), 't850': ('temperature', 850), 't2m': ('2m_temperature', None),
        'u10': ('10m_u_component_of_wind', None)}


def get(url, dst):
    if dst.exists() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix('.part')
    for attempt in range(8):
        r = subprocess.run(['curl', '-s', '--fail', '--noproxy', '*', '-m', '900', '--connect-timeout', '20',
                            '--speed-limit', '20000', '--speed-time', '60', '-o', str(tmp), url])
        if r.returncode == 0:
            tmp.rename(dst)
            return
    raise SystemExit(f'failed: {url}')


def dec(meta, name, path):
    a = meta[name + '/.zarray']
    c = numcodecs.get_codec(a['compressor']) if a['compressor'] else None
    raw = path.read_bytes()
    return np.frombuffer(c.decode(raw) if c else raw, dtype=a['dtype'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    raw = out / '.raw'
    raw.mkdir(parents=True, exist_ok=True)
    get(f'{B}/.zmetadata', raw / 'zmetadata.json')
    meta = json.loads((raw / 'zmetadata.json').read_text())['metadata']
    coords = {}
    for c in ('hour', 'dayofyear', 'level', 'latitude', 'longitude'):
        get(f'{B}/{c}/0', raw / f'{c}__0')
        coords[c] = dec(meta, c, raw / f'{c}__0').copy()
    assert coords['latitude'][0] < coords['latitude'][-1], 'expected ascending latitude in the store'
    res = {}
    for key, (v, lev) in WANT.items():
        z = meta[v + '/.zarray']
        dims = meta[v + '/.zattrs']['_ARRAY_DIMENSIONS']
        ch = z['chunks']
        full = np.full(z['shape'] if lev is None else [4, 366, 240, 121], np.nan, np.float32)
        if lev is None:
            assert dims == ['hour', 'dayofyear', 'longitude', 'latitude'], dims
            n_d = -(-z['shape'][1] // ch[1])
            for d in range(n_d):
                f = raw / f'{v}__0.{d}.0.0'
                get(f'{B}/{v}/0.{d}.0.0', f)
                x = dec(meta, v, f).reshape(ch)
                lo = d * ch[1]
                hi = min(lo + ch[1], 366)
                full[:, lo:hi] = x[:, :hi - lo]
        else:
            assert dims == ['hour', 'dayofyear', 'level', 'longitude', 'latitude'], dims
            li = int(np.where(coords['level'] == lev)[0][0])
            lc, lo_l = li // ch[2], li % ch[2]
            n_d = -(-z['shape'][1] // ch[1])
            for d in range(n_d):
                f = raw / f'{v}__0.{d}.{lc}.0.0'
                get(f'{B}/{v}/0.{d}.{lc}.0.0', f)
                x = dec(meta, v, f).reshape(ch)
                lo = d * ch[1]
                hi = min(lo + ch[1], 366)
                full[:, lo:hi] = x[:, :hi - lo, lo_l]
        if not np.isfinite(full).all():
            raise SystemExit(f'{key}: non-finite values')
        res[key] = np.ascontiguousarray(np.swapaxes(full, -1, -2)[..., ::-1, :])    # (lon, lat asc) -> (lat desc, lon)
        print(json.dumps({'var': key, 'shape': list(res[key].shape), 'global_mean': float(res[key].mean())}), flush=True)
    res.update(hour=coords['hour'], dayofyear=coords['dayofyear'], level=coords['level'],
               latitude=coords['latitude'][::-1].copy(), longitude=coords['longitude'])
    tmp = out / '.clim.tmp.npz'
    np.savez(tmp, **res)
    tmp.rename(out / 'clim_wb2_1990-2017_6h_1p5.npz')
    print(json.dumps({'written': str(out / 'clim_wb2_1990-2017_6h_1p5.npz')}), flush=True)


if __name__ == '__main__':
    sys.exit(main())
