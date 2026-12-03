"""Fetch 0.25 deg ERA5 frames in FourCastNet v0's 20-channel layout (same assembly as data/fetch_era5.py,
RH recomputed with the IFS mixed-phase formula), using data/hybrid_dl.py for the transfers.

Sets:
  score2016 / score2019   00Z every 2nd day from 1 Jan (183) plus 00Z on the 1st of every month
  dev1718                 2017 and 2018: every 2nd day one PAIR of consecutive frames (t, t + 6 h); the start hour
                          cycles 00, 06, 12, 18 Z from pair to pair so that one-step statistics cover the diurnal cycle
One file per time: <out>/<YYYYmmddHH>.npy float32 [20, 721, 1440]; sha256 appended to <out>/LOCAL.sha256.
With --no-upload the frames stay in --out (the usual case: run where the frames are kept).

  python fetch_frames.py --set score2016 --out DATA/weather/frames_score2016 --status DIR [--limit N]
"""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numcodecs
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_era5 as FE  # noqa: E402
import hybrid_dl  # noqa: E402
from rh_ifs import rh_ifs  # noqa: E402

# 0.25 deg chunk sizes (one time step: 3-D 29-43 MB, 2-D 2.2-3.3 MB); hybrid_dl's own estimate is for the 1.5 deg
# store and would make its proxy-share cap far too tight or too loose
hybrid_dl.est_size = lambda u: 36e6 if u.endswith('.0.0.0') else 2.8e6
SLOTS = {'direct': 48, 'proxy': 12}
PROXY_SHARE = 0.45          # share of bytes allowed through the optional proxy route
# never let hybrid_dl switch a route off: with a proxy share below 100% a disabled direct route would stall forever.
# A dead link then shows up as a chunk failing MAX_TRIES times, which ends the batch and is retried below.
hybrid_dl.ROUTE_FAIL_STREAK = 10 ** 9
BATCH = 16
MAC_MIN_GB = 20.0
MAX_PENDING_GB = 25.0       # frames waiting for upload; fetching pauses above this


def times_of(name):
    def score(year):
        d0 = dt.datetime(year, 1, 1)
        n = (dt.datetime(year + 1, 1, 1) - d0).days
        ts = {d0 + dt.timedelta(days=k) for k in range(0, n, 2)} | {dt.datetime(year, m, 1) for m in range(1, 13)}
        return sorted(ts)
    if name.startswith('score') and name[5:].isdigit():      # score2016, score2019, score2022
        return score(int(name[5:]))
    if name == 'dev1718':
        out = []
        for year in (2017, 2018):
            d0 = dt.datetime(year, 1, 1)
            n = (dt.datetime(year + 1, 1, 1) - d0).days
            for j, k in enumerate(range(0, n, 2)):
                t = d0 + dt.timedelta(days=k, hours=6 * (j % 4))
                out += [t, t + dt.timedelta(hours=6)]
        return sorted(set(out))
    raise SystemExit(f'unknown set {name}')


def urls_of(idx):
    return [f'{FE.B}/{v}/{idx}.0.0' for v in FE.SURF] + [f'{FE.B}/{v}/{idx}.0.0.0' for v in FE.PL]


def assemble(idx, raw, meta):
    """same arithmetic as fetch_era5.fetch_frame, reading the chunks from disk"""
    arrs = {}
    for u in urls_of(idx):
        v = u.rsplit('/', 2)[-2]
        a = meta[v + '/.zarray']
        b = numcodecs.get_codec(a['compressor']).decode((raw / hybrid_dl.name_of(u)).read_bytes())
        arrs[v] = np.frombuffer(b, dtype=a['dtype']).reshape(a['chunks'][1:])
    out = np.empty((20, 721, 1440), np.float32)
    for c, (v, lev) in enumerate(FE.CHANNELS):
        if v == 'relative_humidity':
            i = FE.LEV[lev]
            out[c] = rh_ifs(arrs['temperature'][i].astype(np.float64), arrs['specific_humidity'][i].astype(np.float64),
                            lev * 100.).astype(np.float32)
        else:
            out[c] = arrs[v] if lev is None else arrs[v][FE.LEV[lev]]
    return out


def proxy_state():
    """'ok' when an optional HTTP proxy is configured (WSP_HTTP_PROXY), else 'off' (direct only)"""
    return 'ok' if hybrid_dl.PROXY else 'off'


def free_gb(p):
    return shutil.disk_usage(p).free / 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--status', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--list', action='store_true', help='print the time list and exit')
    ap.add_argument('--no-upload', action='store_true',
                    help='run where the frames are kept: --out is the final directory, no uploader follows, '
                         'the checksums go to SHA256SUMS and the upload backlog limit does not apply')
    ap.add_argument('--direct-slots', type=int, default=SLOTS['direct'])
    ap.add_argument('--seg', action='store_true', help='use seg_dl.py instead of hybrid_dl (direct only; for slow links where long connections throttle)')
    ap.add_argument('--min-free-gb', type=float, default=MAC_MIN_GB)
    a = ap.parse_args()
    SLOTS['direct'] = a.direct_slots
    if a.seg:
        import seg_dl
    times = times_of(a.set)
    if a.list:
        print(json.dumps({'set': a.set, 'n': len(times), 'first': f'{times[0]:%Y%m%d%H}', 'last': f'{times[-1]:%Y%m%d%H}'}))
        return
    out, status = Path(a.out), Path(a.status)
    out.mkdir(parents=True, exist_ok=True)
    status.mkdir(parents=True, exist_ok=True)
    done_file = status / f'uploaded_{a.set}.txt'
    log = status / f'fetch_{a.set}.jsonl'
    meta = json.loads(FE.get(f'{FE.B}/.zmetadata'))['metadata']
    if a.limit:
        times = times[:a.limit]
    t0, n_new = time.time(), 0
    pf_cum = df_cum = pc_cum = 0
    while True:
        up = set(done_file.read_text().split()) if done_file.exists() else set()
        todo = [t for t in times if f'{t:%Y%m%d%H}' not in up and not (out / f'{t:%Y%m%d%H}.npy').exists()]
        if not todo:
            break
        pend = sum(f.stat().st_size for f in out.glob('??????????.npy')) / 2 ** 30
        if a.no_upload and free_gb(out) < a.min_free_gb:
            raise SystemExit(f'free space {free_gb(out):.0f} GB < {a.min_free_gb:.0f} GB: stopping')
        if not a.no_upload and (pend > MAX_PENDING_GB or free_gb(out) < a.min_free_gb):
            print(json.dumps({'wait': 'upload backlog or low disk', 'pending_GB': round(pend, 1),
                              'mac_free_GB': round(free_gb(out), 1)}), flush=True)
            time.sleep(120)
            continue
        ps = proxy_state()
        off = status / 'PROXY_OFF'
        share = PROXY_SHARE if ps == 'ok' and not off.exists() else 0.0
        slots = SLOTS if share > 0 else {'direct': SLOTS['direct'], 'proxy': 0}
        # live tuning without a restart: a number in <status>/DIRECT_SLOTS replaces the direct connection count from
        # the next batch on
        ov = status / 'DIRECT_SLOTS'
        if ov.exists() and ov.read_text().strip().isdigit() and int(ov.read_text()) > 0:
            slots = dict(slots, direct=int(ov.read_text()))
        batch = todo[:BATCH]
        idx = {t: int((t - FE.T0).total_seconds() // 21600) for t in batch}
        raw = out / '.raw'
        rec = None
        for attempt in range(1, 4):
            try:
                if a.seg:
                    share, slots = 0.0, {'direct': slots['direct'], 'proxy': 0}
                rec = (seg_dl if a.seg else hybrid_dl).download([u for t in batch for u in urls_of(idx[t])], raw,
                                         log=str(status / f'dl_{a.set}.jsonl'), slots=slots, proxy_share=share)
                break
            except SystemExit as e:
                print(json.dumps({'batch_retry': attempt, 'error': str(e)[:200]}), flush=True)
                time.sleep(60 * attempt)
        if rec is None:
            raise SystemExit('batch failed 3 times')
        # a proxy that fails clearly more often than the direct
        # route is dropped. Here it is dropped for the rest of all frame sets (marker file; delete it to re-enable)
        # instead of stopping the download.
        pf_cum += rec.get('proxy_failed', 0)
        df_cum += rec.get('direct_failed', 0)
        pc_cum += rec.get('proxy_chunks', 0)
        if share > 0 and pc_cum + pf_cum >= 60 and pf_cum > 3 * max(df_cum, 1) and pf_cum > 0.05 * (pc_cum + pf_cum):
            off.write_text(json.dumps({'t': time.strftime('%FT%TZ', time.gmtime()), 'set': a.set, 'proxy_failed': pf_cum,
                                       'direct_failed': df_cum, 'proxy_chunks': pc_cum}))
            print(json.dumps({'proxy': 'switched off for the remaining frames', 'proxy_failed': pf_cum,
                              'direct_failed': df_cum, 'proxy_chunks': pc_cum}), flush=True)
        for t in batch:
            x = assemble(idx[t], raw, meta)
            if not np.isfinite(x).all():
                raise SystemExit(f'non-finite values at {t}')
            name = out / f'{t:%Y%m%d%H}.npy'
            tmp = out / f'.{t:%Y%m%d%H}.tmp'
            with open(tmp, 'wb') as f:
                np.save(f, x)
            sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
            with open(out / ('SHA256SUMS' if a.no_upload else 'LOCAL.sha256'), 'a') as f:
                f.write(f'{sha}  {name.name}\n')
            tmp.rename(name)
            for u in urls_of(idx[t]):
                (raw / hybrid_dl.name_of(u)).unlink(missing_ok=True)
            n_new += 1
        el = time.time() - t0
        line = {'set': a.set, 'new': n_new, 'left': len(todo) - len(batch), 'MBps': rec.get('MBps'),
                'proxy_share_used': rec.get('proxy_share_of_downloaded'),                 'proxy': ps, 'direct_slots': slots['direct'], 'direct_failed': rec.get('direct_failed'),
                'elapsed_min': round(el / 60, 1),
                'eta_min': round(el / n_new * (len(todo) - len(batch)) / 60, 1)}
        print(json.dumps(line, ensure_ascii=False), flush=True)
        with open(log, 'a') as f:
            f.write(json.dumps(line, ensure_ascii=False) + '\n')
    if a.no_upload and (out / '.raw').exists() and not any((out / '.raw').iterdir()):
        (out / '.raw').rmdir()
    (status / f'fetch_{a.set}.done').write_text(time.strftime('%FT%TZ', time.gmtime()))
    print(json.dumps({'set': a.set, 'fetch': 'done', 'new': n_new}), flush=True)


if __name__ == '__main__':
    main()
