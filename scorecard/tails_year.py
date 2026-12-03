"""Gate 1 v3 input: per-year tails of every gridpoint. ERA5 only.

For year y, calendar month m, channel c (the 20 v0 channels), gridpoint (i, j): the NT = 40 largest and 40 smallest
6-hourly values of that month, sorted (largest first / smallest first), plus the number of samples in the month.
Pooled over any set of up to 29 fit years, the numpy-'linear' P99 / P1 of the pooled sample needs at most the 37th
largest / smallest pooled value (29 years x 124 steps = 3596: position 0.99 * 3595 = 3559.05 -> 36th and 37th largest),
and one year can contribute at most 37 of those, so 40 per year is exact for every fit set used.

  nice -n 15 python tails_year.py --root ROOT --years 1990-2018 [--worker 0 --nworkers 2]
  -> ROOT/tails/tails_<y>.npz : top [12, 40, 20, 121, 240] f4 (descending), bot [12, 40, 20, 121, 240] f4 (ascending),
                                count [12] i4, code_sha256, input_sha256
"""
import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np

NT = 40
NCH = 20


def month_index(year, n):
    t0 = dt.datetime(year, 1, 1)
    return np.array([(t0 + dt.timedelta(hours=6 * i)).month - 1 for i in range(n)])


def tails_of(x, mon):
    """x [T, >=20, 121, 240] -> top, bot [12, NT, 20, 121, 240], count [12]"""
    top = np.empty((12, NT, NCH) + x.shape[2:], np.float32)
    bot = np.empty_like(top)
    cnt = np.zeros(12, np.int32)
    for m in range(12):
        idx = np.where(mon == m)[0]
        xm = np.asarray(x[idx[0]:idx[-1] + 1, :NCH], dtype=np.float32)
        assert xm.shape[0] == len(idx) and len(idx) >= NT
        s = np.sort(xm, axis=0)
        bot[m] = s[:NT]
        top[m] = s[::-1][:NT]
        cnt[m] = len(idx)
        del xm, s
    return top, bot, cnt


def set_name(name='wl-v3-tails'):
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def main():
    set_name()
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--years', default='1990-2018')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / 'tails'
    out.mkdir(exist_ok=True)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    y0, y1 = (int(v) for v in a.years.split('-'))
    for i, y in enumerate(range(y0, y1 + 1)):
        dst = out / f'tails_{y}.npz'
        if i % a.nworkers != a.worker or dst.exists():
            continue
        t0 = time.time()
        src = root / 'era5_1p5' / f'era5_1p5_{y}.npy'
        x = np.load(src, mmap_mode='r')
        top, bot, cnt = tails_of(x, month_index(y, x.shape[0]))
        tmp = out / f'tails_{y}.tmp.npz'
        np.savez(tmp, top=top, bot=bot, count=cnt, code_sha256=np.array(sha),
                 input_sha256=np.array((root / 'era5_1p5' / f'era5_1p5_{y}.npy.ok').read_text().strip()))
        tmp.rename(dst)
        print(json.dumps({'year': y, 'seconds': round(time.time() - t0, 1)}), flush=True)


if __name__ == '__main__':
    main()
