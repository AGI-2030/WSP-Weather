"""Per-year ERA5 statistics (stage 3), the scorecard specification.

For each year with a verified file (era5_1p5_<y>.npy + .ok) and no stats yet: stats_era5_<y>.npz via stats.year_stats.
No mask is applied here: each year stores its unmasked season maps and its own sp 1st percentile; the merged
underground mask is formed only in null_model.py once all 28 years exist (v4 froze the mask from whatever years were
present at first run; fixed in spec v1).

The output records spec_version, the stats.py sha256 and the input file sha256 (from .ok) so a later spec change can
detect and recompute stale years.

  nice -n 15 python era5_year_stats.py --root ROOT [--years 1990-2017] [--once]
  without --once: loops, every LOOP_S seconds, until all years in the range are done (or STOP exists)
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

import stats as S

SPEC_VERSION = 'v1'
LOOP_S = 300


def times_of(year, n):
    t0 = dt.datetime(year, 1, 1)
    return [t0 + dt.timedelta(hours=6 * i) for i in range(n)]


def code_sha():
    return hashlib.sha256((Path(__file__).parent / 'stats.py').read_bytes()).hexdigest()


def stale(dst, sha):
    try:
        m = np.load(dst)
        return str(m['spec_version']) != SPEC_VERSION or str(m['stats_sha256']) != sha
    except Exception:
        return True


def one(root, y, sha, log):
    src = root / 'era5_1p5' / f'era5_1p5_{y}.npy'
    ok = root / 'era5_1p5' / f'era5_1p5_{y}.npy.ok'
    dst = root / 'stats_era5' / f'stats_era5_{y}.npz'
    if not ok.exists():
        return 'not_ready'
    if dst.exists() and not stale(dst, sha):
        return 'up_to_date'
    t0 = time.time()
    x = np.load(src, mmap_mode='r')
    st = S.year_stats(np.asarray(x), times_of(y, x.shape[0]))
    st['spec_version'] = np.array(SPEC_VERSION)
    st['stats_sha256'] = np.array(sha)
    st['input_sha256'] = np.array(ok.read_text().strip())
    tmp = dst.with_name(dst.stem + '.tmp.npz')
    S.save_year(tmp, st)
    tmp.rename(dst)
    rec = {'year': y, 'seconds': round(time.time() - t0, 1), 'spec': SPEC_VERSION, 'stats_sha256': sha[:12],
           't': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    with open(log, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return f'written in {rec["seconds"]} s'


def set_name(name='wl-stats-era5'):
    """process name visible in ps/top (comm, 15 chars) so colleagues on the shared node can see whose job this is"""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def main():
    set_name()
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--years', default='1990-2017')
    ap.add_argument('--once', action='store_true')
    a = ap.parse_args()
    root = Path(a.root)
    (root / 'stats_era5').mkdir(exist_ok=True)
    log = root / 'stats_era5' / 'stats_log.jsonl'
    y0, y1 = (int(v) for v in a.years.split('-'))
    years = list(range(y0, y1 + 1))
    while True:
        sha = code_sha()
        pending = []
        for y in years:
            if (root / 'stats_era5' / 'STOP').exists():
                print('STOP file found; exiting', flush=True)
                return
            try:
                r = one(root, y, sha, log)
            except Exception as e:
                r = f'error: {type(e).__name__}: {e}'
                with open(root / 'stats_era5' / 'errors.log', 'a') as f:
                    f.write(f'{time.strftime("%FT%T")} {y}\n{traceback.format_exc()}\n')
            if r not in ('up_to_date',):
                print(json.dumps({'year': y, 'result': r}), flush=True)
            if r in ('not_ready',) or r.startswith('error'):
                pending.append(y)
        if a.once or not pending:
            return
        time.sleep(LOOP_S)


if __name__ == '__main__':
    main()
