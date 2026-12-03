"""Integrity check of a fetched 1.5 deg ERA5 year file (fatal errors vs numeric warnings).

FATAL (exit 1 under --strict; the driver stops):
  missing / unreadable file, wrong shape, NaN or Inf anywhere, pattern mismatch against independent 0.25 deg frames
  (when such frames exist for the year), and WIDESPREAD envelope exceedance:
    * any single time step: one channel has more than FRAC_STEP of its gridpoints outside the envelope
      (default 1e-3, i.e. > 29 of 29,040 points), or
    * whole year: one channel has more than FRAC_YEAR of its year's values outside the envelope
      (default 1e-5, i.e. > ~424 of 42.4 M values).
  (SHA mismatch and decompression failure are checked by the driver's upload step and by hybrid_dl, not here.)
WARNING (exit 0, recorded): isolated envelope exceedances below both thresholds. Every exceeding value is written, up to
  MAX_RECORDS per year, to <status>/anomaly_<year>.json and appended to <status>/anomalies.jsonl, with year, variable,
  channel, time index, UTC time, lat, lon, value, the bound it crossed, and the per-step / per-year counts and totals.

The envelope is a blunt corruption check (about 10% wider than ERA5 extremes), not the water-level bounds. History:
z850 upper 17000 tripped on the 2016 Azores high (17091), z500 lower 43000 on the 1992 Ross Sea low (42977), r850
upper 200% on 1995-05-18 06Z at 75S 285E (209.36%, recomputed from T850 and q850 with the IFS mixed-phase formula:
real near-surface supersaturation over ice where 850 hPa is ~25 hPa above the ground). The first two led to widened
limits; from v2 on such cases are warnings instead.

  python check_year.py --year-file F --frames DIR [--strict] [--status DIR] [--frac-step 1e-3] [--frac-year 1e-5]
"""
import argparse
import calendar
import datetime as dt
import json
from pathlib import Path

import numpy as np

CH = 'u10 v10 t2m sp msl t850 u1000 v1000 z1000 u850 v850 z850 u500 v500 z500 t500 z50 r500 r850 tcwv q500 q850'.split()
LIMS = {2: (170, 340), 3: (40000, 110000), 4: (85000, 110000), 5: (190, 320), 15: (190, 290), 8: (-8000, 6000),
        11: (4000, 18500), 14: (40000, 61000), 16: (165000, 220000), 17: (-20, 200), 18: (-20, 200), 19: (-1, 100),
        20: (-0.001, 0.04), 21: (-0.001, 0.04)}
FRAC_STEP = 1e-3
FRAC_YEAR = 1e-5
MAX_RECORDS = 2000
LAT = np.linspace(90, -90, 121)
LON = np.arange(240) * 1.5


def coarsen(f25):
    """[20, 721, 1440] (90 -> -90) -> [20, 121, 240]: cos-weighted cell around each 1.5 deg point"""
    lat25 = np.linspace(90, -90, 721)
    out = np.zeros((f25.shape[0], 121, 240))
    w = np.cos(np.deg2rad(lat25))
    for i, la in enumerate(LAT):
        m = np.abs(lat25 - la) <= 0.75 + 1e-9
        ww = w[m] if w[m].sum() > 0 else np.ones(m.sum())
        rows = (f25[:, m, :] * ww[None, :, None]).sum(1) / ww.sum()
        rr = np.roll(rows, 3, axis=-1)
        out[:, i, :] = rr.reshape(f25.shape[0], 240, 6).mean(-1)
    return out


def check(path, frames, frac_step=FRAC_STEP, frac_year=FRAC_YEAR):
    """returns (fatal: list[str], warnings: list[dict], summary: dict)"""
    fatal, warns = [], []
    p = Path(path)
    if not p.exists():
        return [f'file missing: {p}'], [], {}
    try:
        x = np.load(p, mmap_mode='r')
    except Exception as e:
        return [f'unreadable: {type(e).__name__}: {e}'], [], {}
    year = int(p.stem.split('_')[-1])
    nT = (366 if calendar.isleap(year) else 365) * 4
    if tuple(x.shape) != (nT, 22, 121, 240):
        return [f'shape {x.shape} != {(nT, 22, 121, 240)}'], [], {}
    npts = 121 * 240
    nonfin = 0
    year_cnt = {c: 0 for c in LIMS}
    step_max = {c: 0 for c in LIMS}
    t0 = dt.datetime(year, 1, 1)
    for i in range(0, nT, 120):
        blk = np.asarray(x[i:i + 120])
        nonfin += int((~np.isfinite(blk)).sum())
        for c, (lo, hi) in LIMS.items():
            bad = (blk[:, c] < lo) | (blk[:, c] > hi)
            per_step = bad.reshape(bad.shape[0], -1).sum(1)
            year_cnt[c] += int(per_step.sum())
            step_max[c] = max(step_max[c], int(per_step.max()))
            if per_step.any() and len(warns) < MAX_RECORDS:
                for s, la, lo_ in zip(*np.where(bad)):
                    v = float(blk[s, c, la, lo_])
                    warns.append({'year': year, 'variable': CH[c], 'channel': c, 'time_index': int(i + s),
                                  'utc': (t0 + dt.timedelta(hours=6 * int(i + s))).strftime('%Y-%m-%dT%H:%MZ'),
                                  'lat': float(LAT[la]), 'lon': float(LON[lo_]), 'lat_index': int(la),
                                  'lon_index': int(lo_), 'value': v, 'bound': hi if v > hi else lo,
                                  'side': 'above' if v > hi else 'below', 'envelope': [lo, hi],
                                  'n_exceed_this_step': int(per_step[s]), 'n_points_per_step': npts})
                    if len(warns) >= MAX_RECORDS:
                        break
    if nonfin:
        fatal.append(f'{nonfin} non-finite values')
    for c in LIMS:
        if step_max[c] > frac_step * npts:
            fatal.append(f'widespread: {CH[c]} has {step_max[c]} of {npts} points outside {LIMS[c]} in one step '
                         f'(> {frac_step:g})')
        if year_cnt[c] > frac_year * nT * npts:
            fatal.append(f'widespread: {CH[c]} has {year_cnt[c]} of {nT * npts} values outside {LIMS[c]} in the year '
                         f'(> {frac_year:g})')
    for w in warns:
        w['n_exceed_year'] = year_cnt[w['channel']]
        w['n_values_year'] = nT * npts
    # independent 0.25 deg frames (only some years have them)
    pattern = {}
    files = sorted(Path(frames).glob(f'{year}*.npy'))[::7][:6] if frames else []
    for f in files:
        t = dt.datetime.strptime(f.stem, '%Y%m%d%H')
        ti = int((t - t0).total_seconds() // 21600)
        ref = coarsen(np.load(f).astype(np.float64))
        got = x[ti, :20].astype(np.float64)
        for c in range(20):
            a1, b1 = got[c] - got[c].mean(), ref[c] - ref[c].mean()
            corr = (a1 * b1).sum() / np.sqrt((a1 ** 2).sum() * (b1 ** 2).sum())
            rel = abs(got[c].mean() - ref[c].mean()) / (ref[c].std() + 1e-12)
            w = pattern.setdefault(CH[c], [1.0, 0.0])
            w[0], w[1] = min(w[0], corr), max(w[1], rel)
    bad_pat = [c for c, (corr, rel) in pattern.items() if not (corr > 0.99 and rel < 0.05)]
    if bad_pat:
        fatal.append(f'pattern mismatch vs 0.25 deg frames: {bad_pat}')
    summary = {'year': year, 'shape': list(x.shape), 'non_finite': nonfin,
               'exceed_year': {CH[c]: n for c, n in year_cnt.items() if n},
               'exceed_max_per_step': {CH[c]: n for c, n in step_max.items() if n},
               'thresholds': {'frac_step': frac_step, 'frac_year': frac_year,
                              'max_points_per_step': int(frac_step * npts), 'max_values_per_year': int(frac_year * nT * npts)},
               'pattern_check': {c: [round(v[0], 5), round(v[1], 5)] for c, v in pattern.items()} or 'no frames for this year',
               'n_warnings': len(warns), 'warnings_truncated': len(warns) >= MAX_RECORDS}
    return fatal, warns, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year-file', required=True)
    ap.add_argument('--frames', default='')
    ap.add_argument('--strict', action='store_true', help='exit 1 on any FATAL error (warnings never fail)')
    ap.add_argument('--status', default='', help='write anomaly_<year>.json and append anomalies.jsonl here')
    ap.add_argument('--frac-step', type=float, default=FRAC_STEP)
    ap.add_argument('--frac-year', type=float, default=FRAC_YEAR)
    ap.add_argument('--write-ok', action='store_true', help='on no FATAL error, write <year-file>.ok (its sha256)')
    a = ap.parse_args()
    fatal, warns, summary = check(a.year_file, a.frames, a.frac_step, a.frac_year)
    print(json.dumps(summary))
    for w in warns[:20]:
        print('WARNING', json.dumps(w))
    if a.status and summary:
        st = Path(a.status)
        st.mkdir(parents=True, exist_ok=True)
        (st / f'anomaly_{summary["year"]}.json').write_text(json.dumps({'summary': summary, 'fatal': fatal,
                                                                        'warnings': warns}, indent=1))
        with open(st / 'anomalies.jsonl', 'a') as f:
            for w in warns:
                f.write(json.dumps(w) + '\n')
    if fatal:
        print('FATAL: ' + '; '.join(fatal))
    elif warns:
        print(f'ALL OK WITH {len(warns)} WARNING(S)')
    else:
        print('ALL OK')
    if a.strict and fatal:
        raise SystemExit(1)
    if a.write_ok and not fatal:   # the per-year statistics step reads only years that have this file
        import hashlib
        h = hashlib.sha256()
        with open(a.year_file, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 24), b''):
                h.update(blk)
        Path(a.year_file + '.ok').write_text(h.hexdigest() + '\n')


if __name__ == '__main__':
    main()
