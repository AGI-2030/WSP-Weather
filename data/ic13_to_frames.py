"""FourCastNet v0 frames [20, 721, 1440] float32 from the raw 13-level ERA5 chunks of an initial-condition set
(weather/ic13_<set>/, written by data/fetch_ic13_sets.py),
with the arithmetic of fetch_frames.assemble (the builder of every existing frame set), read from disk: no download.
Used for the held-out year 2020 of FourCastNet v0: weather/ic13_2020 holds the 2020 starts from the same
WeatherBench 2 store that the frame sets come from.

  check   python ic13_to_frames.py --ic weather/ic13_2019 --compare weather/frames_score2019 --times 2019010100,...
          builds the frames of the given times and compares them with the existing set: bit for bit, or the largest
          difference per channel
  build   python ic13_to_frames.py --ic weather/ic13_2020 --out weather/frames_score2020
          every time in the ic directory -> <out>/<YYYYmmddHH>.npy, SHA256SUMS, MANIFEST.json (how they were made)
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numcodecs
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_era5 as FE  # noqa: E402
from rh_ifs import rh_ifs  # noqa: E402


def zarray(ic, v):
    """the WB2 store's .zarray of variable v, from the ic directory's saved store metadata"""
    meta = json.loads((ic / 'meta' / 'wb2.zmetadata').read_text())['metadata']
    return meta[v + '/.zarray']


def chunk(ic, v, idx, meta_cache):
    a = meta_cache.setdefault(v, zarray(ic, v))
    suffix = '.0.0.0' if v in FE.PL else '.0.0'
    raw = (ic / 'wb2' / f'{v}__{idx}{suffix}').read_bytes()
    b = numcodecs.get_codec(a['compressor']).decode(raw)
    return np.frombuffer(b, dtype=a['dtype']).reshape(a['chunks'][1:])


def frame(ic, t, meta_cache):
    """fetch_frames.assemble, with the chunks read from ic/wb2/"""
    idx = int((t - FE.T0).total_seconds() // 21600)
    arrs = {v: chunk(ic, v, idx, meta_cache) for v in FE.SURF + FE.PL}
    out = np.empty((20, 721, 1440), np.float32)
    for c, (v, lev) in enumerate(FE.CHANNELS):
        if v == 'relative_humidity':
            i = FE.LEV[lev]
            out[c] = rh_ifs(arrs['temperature'][i].astype(np.float64), arrs['specific_humidity'][i].astype(np.float64),
                            lev * 100.).astype(np.float32)
        else:
            out[c] = arrs[v] if lev is None else arrs[v][FE.LEV[lev]]
    return out


def times_of(ic):
    return sorted({dt.datetime.strptime(f['time'], '%Y%m%d%H') for f in json.loads((ic / 'MANIFEST.json').read_text())['files']
                   if f.get('sub') == 'wb2' and f.get('kind') == 'ic'})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ic', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--compare', default='')
    ap.add_argument('--times', default='')
    a = ap.parse_args()
    ic = Path(a.ic)
    times = [dt.datetime.strptime(s, '%Y%m%d%H') for s in a.times.split(',')] if a.times else times_of(ic)
    cache = {}
    if a.compare:
        ref = Path(a.compare)
        res = []
        for t in times:
            x = frame(ic, t, cache)
            y = np.load(ref / f'{t:%Y%m%d%H}.npy')
            d = np.abs(x.astype(np.float64) - y.astype(np.float64)).reshape(20, -1).max(1)
            res.append({'time': f'{t:%Y%m%d%H}', 'bit_identical': bool(np.array_equal(x, y)),
                        'max_abs_diff_by_channel': [float(v) for v in d],
                        'channels_differing': [FE.CHANNELS[c][0] + (f'@{FE.CHANNELS[c][1]}' if FE.CHANNELS[c][1] else '')
                                               for c in range(20) if d[c] > 0]})
            print(json.dumps(res[-1]), flush=True)
        ok = all(r['bit_identical'] for r in res)
        print(json.dumps({'compare': str(ref), 'times': len(res), 'all_bit_identical': ok}), flush=True)
        sys.exit(0 if ok else 2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in times:
        name = out / f'{t:%Y%m%d%H}.npy'
        x = frame(ic, t, cache)
        if not np.isfinite(x).all():
            raise SystemExit(f'non-finite values at {t}')
        tmp = out / f'.{t:%Y%m%d%H}.tmp'
        with open(tmp, 'wb') as f:
            np.save(f, x)
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.rename(name)
        rows.append((sha, name.name))
        print(json.dumps({'frame': name.name, 'sha256': sha[:16]}), flush=True)
    (out / 'SHA256SUMS').write_text(''.join(f'{s}  {n}\n' for s, n in rows))
    (out / 'MANIFEST.json').write_text(json.dumps({
        'made': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'from': str(ic.resolve()),
        'how': 'data/ic13_to_frames.py: fetch_frames.assemble arithmetic on the raw WB2 chunks of the ic directory '
               '(same store, same chunks, RH by rh_ifs); checked bit for bit against frames_score2019 and frames_score2022',
        'times': [n[:-4] for _, n in rows]}, indent=1))
    print(json.dumps({'built': len(rows), 'out': str(out)}), flush=True)


if __name__ == '__main__':
    main()
