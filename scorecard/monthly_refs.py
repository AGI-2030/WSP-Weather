"""Monthly ERA5 references for the per-month readings. ERA5 1990-2018 only; no model output.

For a target year Y (fit years = 1990-2018 \\ {Y, Y+1}, as every target), per calendar month m:
  R1m   regional monthly mean of the 10 core channels (NH 30-90N, TR 30S-30N, SH 30-90S): every fit year's value,
        their median, min, max and (trend-free) sd -> the model's monthly value is reported as the standardised
        anomaly (x - median) / sd and its rank among the fit years. 30 values per month.
  WDm   per-month Wasserstein-1 of the core channels' own-month anomalies to the fit set's mean quantile function,
        for every fit year (leave-that-year-out mean, as gate 3), log; median, min, max. 30 per month.
  SWm   the same for the sliced W1 of the standardised 10-channel anomaly vector, 3 per month.
  F5mm  log band energy of the 500 hPa zonal KE spectrum on the 15th 00Z of month m (bands 1-9, 10-39, 40-89), NH/SH,
        every fit year; median, min, max. 6 per month.
These are readings, not gate-3 z values (no trend fit, no family maximum, no critical value): "where does this month
lie among the fit years". The formal gate 3 still needs a whole calendar year (section 16).

  nice -n 15 python monthly_refs.py --root ROOT --years 2016,2017,2018,2019,2022 -> ROOT/a2v3/monthly_ref_<Y>.npz
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import stats as S
from dist_year import CORE, REGIONS
from spectra import band_energy

YEARS = list(range(1990, 2019))
CORE_I = [S.CI[c] for c in CORE]
RW = [S.band_weights(hi, lo) for hi, lo in REGIONS.values()]


def fit_years_for(Y):
    return [v for v in YEARS if v not in (Y, Y + 1)]


def regional_monthly(mm):
    """monthly maps [12, >=20, 121, 240] -> [12, 10 core, 3 regions]"""
    return np.stack([S.area_mean(np.asarray(mm[:, CORE_I], np.float64), roww=rw) for rw in RW], -1)


def f5_monthly(spec):
    """{'NH_500','SH_500'} [12, 721] -> [12, 2 hemispheres, 3 bands] log energy"""
    out = np.full((12, 2, 3), np.nan)
    for h, key in enumerate(('NH_500', 'SH_500')):
        be = band_energy(np.asarray(spec[key], np.float64))                    # [12, 6]
        out[:, h] = np.log(np.stack([be[:, 0] + be[:, 1], be[:, 2] + be[:, 3], be[:, 4]], -1))
    return out


def wd_monthly(qa_y, bar):
    """[12, 10, 3, Q] vs bar -> [12, 30] log W1 per month"""
    return np.log(np.abs(qa_y - bar).mean(-1)).reshape(12, -1)


def sw_monthly(qs_y, bar):
    """[12, 3, L, Q] vs bar -> [12, 3] log sliced W1 per month"""
    return np.log(np.abs(qs_y - bar).mean((-2, -1)))


def build(root, Y):
    fit = fit_years_for(Y)
    r1 = np.stack([regional_monthly(np.load(root / 'stats_era5' / f'stats_era5_{y}.npz')['monthly_map']) for y in fit])
    f5 = np.stack([f5_monthly(np.load(root / 'spectra_ref' / f'spec_era5_{y}.npz')) for y in fit])
    qa = {y: np.load(root / 'v2check' / 'dist' / f'dist_{y}.npz')['qa'].astype(np.float64) for y in fit}
    qs = {y: np.load(root / 'v2check' / 'dist' / f'dist_{y}.npz')['qs'].astype(np.float64) for y in fit}
    bar_a = np.mean([qa[y] for y in fit], 0)
    bar_s = np.mean([qs[y] for y in fit], 0)
    wd = np.stack([wd_monthly(qa[y], np.mean([qa[v] for v in fit if v != y], 0)) for y in fit])
    sw = np.stack([sw_monthly(qs[y], np.mean([qs[v] for v in fit if v != y], 0)) for y in fit])
    out = {'fit_years': np.array(fit), 'R1m_years': r1, 'F5mm_years': f5, 'WDm_years': wd, 'SWm_years': sw,
           'bar_qa': bar_a, 'bar_qs': bar_s}
    for k in ('R1m', 'F5mm', 'WDm', 'SWm'):
        v = out[f'{k}_years']
        out[f'{k}_median'], out[f'{k}_min'], out[f'{k}_max'] = np.median(v, 0), v.min(0), v.max(0)
        out[f'{k}_sd'] = v.std(0, ddof=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--years', default='2016,2017,2018,2019,2022')
    a = ap.parse_args()
    root = Path(a.root)
    rec = {}
    for Y in [int(v) for v in a.years.split(',')]:
        o = build(root, Y)
        f = root / 'a2v3' / f'monthly_ref_{Y}.npz'
        np.savez(f, **o)
        rec[str(Y)] = {'file': str(f.relative_to(root)), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest(),
                       'n_fit': int(len(o['fit_years']))}
    rec['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (root / 'a2v3' / 'monthly_refs.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
