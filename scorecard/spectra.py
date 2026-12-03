"""Zonal kinetic-energy spectra on the 0.25 deg grid . Shared by ERA5 and the models.

  E_j(k) = 1/2 c_k (|u^_j(k)|^2 + |v^_j(k)|^2),  u^_j(k) = (1/N) sum_n u_j(n) exp(-2 pi i k n / N),  N = 1440
  c_0 = 1, c_k = 2 for 1 <= k < N/2, c_{N/2} = 1   ->  sum_k E_j(k) = 1/2 mean_n(u^2 + v^2)   (Parseval)
  band mean: E(k) = sum_j cos(phi_j) E_j(k) / sum_j cos(phi_j) over 30-60N and 30-60S
  wavelength: lambda(k) = 2 pi a cos(45 deg) / k

ERA5 reference fetch:
  python spectra.py fetch --years 1990-2017 --out DIR     u, v at 500/850 hPa, 15th of every month 00Z -> spectra npz
"""
import argparse
import datetime as dt
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

B25 = 'https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr'
TREF = dt.datetime(1959, 1, 1)
LEV25 = {500: 7, 850: 10}            # level index in the 13-level 0.25 deg store (verified in fetch_era5.py)
A_EARTH = 1000 * (6357 + 6378) / 2   # m, WB2 schema.EARTH_RADIUS_M (same as stats.py)
N = 1440
LAT25 = np.linspace(90, -90, 721)
BANDS_SPEC = {'NH': (30, 60), 'SH': (-60, -30)}
WAVEBANDS = [(1, 3), (4, 9), (10, 19), (20, 39), (40, 89), (90, 720)]


def zonal_ke_spectrum(u, v, lat=LAT25):
    """u, v [..., nlat, 1440] -> {'NH': [..., 721], 'SH': [..., 721]} band-mean one-sided KE spectra"""
    uh = np.fft.rfft(u, axis=-1) / N
    vh = np.fft.rfft(v, axis=-1) / N
    c = np.full(N // 2 + 1, 2.0)
    c[0] = c[-1] = 1.0
    E = 0.5 * c * (np.abs(uh) ** 2 + np.abs(vh) ** 2)                        # [..., nlat, 721]
    out = {}
    for name, (lo, hi) in BANDS_SPEC.items():
        m = (lat >= lo) & (lat <= hi)
        w = np.cos(np.deg2rad(lat[m]))
        out[name] = (E[..., m, :] * w[:, None]).sum(-2) / w.sum()
    return out


def band_energy(E):
    return np.stack([E[..., a:b + 1].sum(-1) for a, b in WAVEBANDS], -1)


def wavelength_km(k):
    return 2 * np.pi * A_EARTH * np.cos(np.deg2rad(45)) / np.asarray(k) / 1000.


def effective_wavenumber(E_model, E_ref, theta=0.5, k_min=10, run=5, half=2):
    """smallest k >= k_min from which `run` consecutive wavenumbers have the 5-point smoothed ratio < theta"""
    k = np.arange(E_model.shape[-1])
    num = np.convolve(E_model, np.ones(2 * half + 1), 'same')
    den = np.convolve(E_ref, np.ones(2 * half + 1), 'same')
    r = num / np.maximum(den, 1e-30)
    below = (r < theta) & (k >= k_min) & (k <= len(k) - 1 - half)
    for i in range(len(k) - run + 1):
        if below[i:i + run].all():
            return int(k[i])
    return None


def _get(url, tries=8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(min(60, 4 * (i + 1)))


def fetch(years, out, workers=16, batch=4, log=None):
    """0.25 deg u/v at 500/850 hPa, 15th of each month 00Z -> spec_era5_<y>.npz. Chunks are fetched with the hybrid
    direct/proxy curl downloader (hybrid_dl) in batches of `batch` years, decoded, reduced to spectra and deleted."""
    import shutil
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data'))   # the release's data/ downloaders
    import hybrid_dl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    import numcodecs          # only the ERA5 fetch needs it
    meta = json.loads(_get(f'{B25}/.zmetadata'))['metadata']
    codec = numcodecs.get_codec(meta['u_component_of_wind/.zarray']['compressor'])
    todo = [y for y in years if not (out / f'spec_era5_{y}.npz').exists()]
    for i in range(0, len(todo), batch):
        ys = todo[i:i + batch]
        url = {}
        for y in ys:
            for m in range(12):
                idx = int((dt.datetime(y, m + 1, 15, 0) - TREF).total_seconds() // 21600)
                for v in ('u_component_of_wind', 'v_component_of_wind'):
                    url[(y, m, v)] = f'{B25}/{v}/{idx}.0.0.0'
        raw = out / '.raw_spec'
        rec = hybrid_dl.download(list(url.values()), raw)
        rec.update({'spectra_years': ys})
        if log:
            with open(log, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        for y in ys:
            res = {f'{h}_{p}': np.zeros((12, 721)) for h in BANDS_SPEC for p in LEV25}
            for m in range(12):
                uv = {v: np.frombuffer(codec.decode((raw / hybrid_dl.name_of(url[(y, m, v)])).read_bytes()),
                                       dtype='<f4').reshape(13, 721, 1440)
                      for v in ('u_component_of_wind', 'v_component_of_wind')}
                for p, li in LEV25.items():
                    sp = zonal_ke_spectrum(uv['u_component_of_wind'][li].astype(np.float64),
                                           uv['v_component_of_wind'][li].astype(np.float64))
                    for h in BANDS_SPEC:
                        res[f'{h}_{p}'][m] = sp[h]
            if not all(np.isfinite(v).all() for v in res.values()):
                raise SystemExit(f'non-finite spectrum for {y}')
            np.savez(out / f'spec_era5_{y}.npz', **res)
            print(json.dumps({'year': y, 'spec': 'written'}), flush=True)
        shutil.rmtree(raw)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch')
    f.add_argument('--years', default='1990-2017')
    f.add_argument('--out', required=True)
    f.add_argument('--workers', type=int, default=8)
    f.add_argument('--log', default=None)
    a = ap.parse_args()
    y0, y1 = (int(s) for s in a.years.split('-'))
    fetch(range(y0, y1 + 1), a.out, a.workers, log=a.log)


if __name__ == '__main__':
    main()
