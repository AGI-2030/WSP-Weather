"""Fetch the RAW (undecoded) zarr chunks that Pangu-Weather and SFNO need as initial conditions, straight from GCS to
a remote server, with a total rate cap. Standard library only (runs with the system python3; decoding happens later, in ic13.py).

What is fetched (2016 only; nothing from 2022 is ever requested - asserted below):
  ic     12 times, 00Z on the 1st of each month of 2016
           WB2 0.25 deg store: 5 pressure-level chunks (u, v, z, t, q; 13 levels each) + 6 surface chunks
           ARCO-ERA5 store:    100m_u/v_component_of_wind (SFNO only)
  truth  for the smoke test only (2 initial conditions, 2016-01-01 and 2016-07-01):
           IC + 6 h : everything (per-channel one-step check of the channel order)
           IC + 5 d : geopotential and temperature only (z500, t850 RMSE)
Chunks are stored byte-for-byte as served, named <variable>__<chunk key>, in
  <out>/wb2/   <out>/arco/   <out>/truth/wb2/   <out>/truth/arco/   <out>/meta/ (store metadata + coordinate arrays)
MANIFEST.json lists every file with its url, size, sha256 and valid time; SHA256SUMS is the same in sha256sum format.

Transfers (v2). v1 used one connection per chunk, 24 at a time: the first 10 s gave 1.7 MB/s but
the sustained rate was 0.55 MB/s (23 kB/s per connection), because a connection to GCS starts fast and decays
(single flow, measured: ~280 kB/s in seconds 2-6, ~70 kB/s in seconds 30-40; see README). v2 therefore splits every chunk into SEG-byte HTTP range
requests, each on a fresh connection (one curl per segment, --noproxy '*': direct, the node's proxy is never used),
SLOTS at a time, each limited to CAP / SLOTS bytes/s so that the total can never exceed CAP. A chunk is assembled by
concatenating its segments in order and accepted only if it is one complete blosc frame of the size the server
announced. A sampler thread logs the bytes received every 10 s (speed.jsonl): the measured throughput.

  python3 fetch_ic13.py --out /path/to/data/weather/ic13_2016 [--cap-mbps 5] [--slots 24]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import struct
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WB2 = 'https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr'
ARCO = 'https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
WB2_T0 = dt.datetime(1959, 1, 1)          # 6-hourly; verified against the time coordinate in ic13.verify_time_axes()
ARCO_T0 = dt.datetime(1900, 1, 1)         # hourly ("hours since 1900-01-01"); verified the same way
PL = ['u_component_of_wind', 'v_component_of_wind', 'geopotential', 'temperature', 'specific_humidity']
SURF = ['10m_u_component_of_wind', '10m_v_component_of_wind', '2m_temperature', 'surface_pressure',
        'mean_sea_level_pressure', 'total_column_water_vapour']
W100 = ['100m_u_component_of_wind', '100m_v_component_of_wind']
IC_TIMES = [dt.datetime(2016, m, 1) for m in range(1, 13)]
SMOKE_ICS = [dt.datetime(2016, 1, 1), dt.datetime(2016, 7, 1)]
MAX_TRIES = 12
SEG = 3_000_000


def wb2_idx(t):
    return int((t - WB2_T0).total_seconds() // 21600)


def arco_idx(t):
    return int((t - ARCO_T0).total_seconds() // 3600)


def plan():
    """-> list of dicts {url, sub, name, time, kind}"""
    jobs = []

    def add(store, var, key, sub, t, kind):
        assert t is None or t.year == 2016, f'only 2016 may be fetched here, got {t}'
        jobs.append({'url': f'{store}/{var}/{key}', 'sub': sub, 'name': f'{var}__{key}',
                     'time': None if t is None else f'{t:%Y%m%d%H}', 'kind': kind})
    for t in IC_TIMES:
        for v in PL:
            add(WB2, v, f'{wb2_idx(t)}.0.0.0', 'wb2', t, 'ic')
        for v in SURF:
            add(WB2, v, f'{wb2_idx(t)}.0.0', 'wb2', t, 'ic')
        for v in W100:
            add(ARCO, v, f'{arco_idx(t)}.0.0', 'arco', t, 'ic')
    for t0 in SMOKE_ICS:
        t = t0 + dt.timedelta(hours=6)
        for v in PL:
            add(WB2, v, f'{wb2_idx(t)}.0.0.0', 'truth/wb2', t, 'truth+6h')
        for v in SURF:
            add(WB2, v, f'{wb2_idx(t)}.0.0', 'truth/wb2', t, 'truth+6h')
        for v in W100:
            add(ARCO, v, f'{arco_idx(t)}.0.0', 'truth/arco', t, 'truth+6h')
        t = t0 + dt.timedelta(days=5)
        for v in ('geopotential', 'temperature'):
            add(WB2, v, f'{wb2_idx(t)}.0.0.0', 'truth/wb2', t, 'truth+5d')
    return jobs


# ARCO time chunks hold 67706 hours each; chunk 15 = hours 1015590 .. 1083295 since 1900, which contains all of 2016
META = [(WB2, '.zmetadata', 'wb2.zmetadata'), (WB2, 'time/0', 'wb2.time__0'), (WB2, 'time/.zarray', 'wb2.time.zarray'),
        (WB2, 'time/.zattrs', 'wb2.time.zattrs'),
        (WB2, 'latitude/0', 'wb2.latitude__0'), (WB2, 'longitude/0', 'wb2.longitude__0'), (WB2, 'level/0', 'wb2.level__0'),
        (ARCO, '.zattrs', 'arco.zattrs'), (ARCO, 'latitude/0', 'arco.latitude__0'), (ARCO, 'longitude/0', 'arco.longitude__0'),
        (ARCO, 'latitude/.zarray', 'arco.latitude.zarray'), (ARCO, 'longitude/.zarray', 'arco.longitude.zarray'),
        (ARCO, 'time/.zarray', 'arco.time.zarray'), (ARCO, 'time/.zattrs', 'arco.time.zattrs'),
        (ARCO, 'time/15', 'arco.time__15')] + \
       [(ARCO, f'{v}/{f}', f'arco.{v}{f}') for v in W100 for f in ('.zarray', '.zattrs')]


def blosc_complete(path):
    """True if the file is one complete blosc frame (header cbytes == file size, nbytes > 0); as waterlevel/hybrid_dl.py"""
    try:
        with open(path, 'rb') as f:
            h = f.read(16)
        if len(h) < 16:
            return False
        nbytes, cbytes = struct.unpack('<I', h[4:8])[0], struct.unpack('<I', h[12:16])[0]
        return cbytes == os.path.getsize(path) and nbytes > 0
    except OSError:
        return False


def curl(url, dest, rate=None, max_time=600, byte_range=None):
    cmd = ['curl', '-s', '--fail', '--noproxy', '*', '-m', str(max_time), '--connect-timeout', '20',
           '--speed-limit', '5000', '--speed-time', '60', '-o', str(dest), url]
    if rate:
        cmd[1:1] = ['--limit-rate', str(int(rate))]
    if byte_range:
        cmd[1:1] = ['-r', f'{byte_range[0]}-{byte_range[1]}']
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def remote_size(url):
    for i in range(6):
        r = subprocess.run(['curl', '-s', '-I', '--fail', '--noproxy', '*', '-m', '30', url], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.lower().startswith('content-length:'):
                return int(line.split(':')[1])
        time.sleep(2 * (i + 1))
    raise SystemExit(f'no size for {url}')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cap-mbps', type=float, default=5.0)
    ap.add_argument('--slots', type=int, default=24)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    jobs = plan()
    if a.list:
        print(json.dumps({'n': len(jobs), 'ic': sum(j['kind'] == 'ic' for j in jobs)}))
        return
    out = Path(a.out)
    for sub in ('wb2', 'arco', 'truth/wb2', 'truth/arco', 'meta'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for store, key, name in META:
        dest = out / 'meta' / name
        if not dest.exists():
            tmp = dest.with_name(dest.name + '.tmp')
            if curl(f'{store}/{key}', tmp, max_time=120).wait() != 0:
                raise SystemExit(f'metadata fetch failed: {store}/{key}')
            tmp.rename(dest)
    todo = [j for j in jobs if not blosc_complete(out / j['sub'] / j['name'])]
    sizes_file = out / 'meta' / 'remote_sizes.json'
    sizes = json.loads(sizes_file.read_text()) if sizes_file.exists() else {}
    need = [j['url'] for j in todo if j['url'] not in sizes]
    with ThreadPoolExecutor(16) as ex:
        for u, n in zip(need, ex.map(remote_size, need)):
            sizes[u] = n
    sizes_file.write_text(json.dumps(sizes, indent=0))
    # segments: (job, k, start, end). A v1 leftover '<name>.part' is a valid prefix of the chunk: it becomes segment 0.
    segs, pre_bytes = [], 0
    for j in todo:
        d, n = out / j['sub'], sizes[j['url']]
        old = d / (j['name'] + '.part')
        start = 0
        if old.exists():
            got = min(old.stat().st_size, n)
            if got > 0:
                with open(old, 'rb+') as f:
                    f.truncate(got)
                old.rename(d / f'{j["name"]}.seg.0-{got - 1}')
                start = got
            else:
                old.unlink()
        have = sorted((int(p.name.rsplit('.seg.', 1)[1].split('-')[0]), int(p.name.rsplit('-', 1)[1]), p)
                      for p in d.glob(j['name'] + '.seg.*') if not p.name.endswith('.tmp'))
        # keep only a contiguous run of complete segments from offset 0
        pos, kept = 0, []
        for s, e, p in have:
            if s == pos and p.stat().st_size == e - s + 1:
                kept.append((s, e))
                pos = e + 1
            else:
                p.unlink()
        pre_bytes += pos
        j['segs'] = list(kept)
        while pos < n:
            e = min(pos + SEG, n) - 1
            j['segs'].append((pos, e))
            segs.append((j, pos, e))
            pos = e + 1
        j['left'] = sum(1 for s in segs if s[0] is j)
    for p in out.rglob('*.tmp'):
        p.unlink()
    # big chunks first so the tail is made of small ones; segments of one chunk stay together
    segs.sort(key=lambda s: (not s[0]['name'].endswith('.0.0.0'), s[0]['sub'], s[0]['name'], s[1]))
    rate = a.cap_mbps * 1e6 / a.slots
    stop = threading.Event()
    t0 = time.time()
    done_bytes = [0]
    live = {}                                         # key -> (proc, tmp, seg, t_start)

    def sampler():
        last_t, last_b = t0, 0
        with open(out / 'speed.jsonl', 'a') as f:
            f.write(json.dumps({'run_start_utc': time.strftime('%FT%TZ', time.gmtime()), 'mode': 'v2 range segments',
                                'slots': a.slots, 'cap_MBps': a.cap_mbps, 'seg_bytes': SEG,
                                'kept_from_earlier_runs_MB': round(pre_bytes / 1e6, 1)}) + '\n')
            while not stop.wait(10):
                cur = done_bytes[0]
                for _, tmp, _, _ in list(live.values()):
                    try:
                        cur += tmp.stat().st_size
                    except OSError:
                        pass
                now = time.time()
                f.write(json.dumps({'t': round(now - t0, 1), 'utc': time.strftime('%FT%TZ', time.gmtime()),
                                    'active': len(live), 'MBps': round((cur - last_b) / 1e6 / (now - last_t), 3),
                                    'total_MB': round(cur / 1e6, 1)}) + '\n')
                f.flush()
                last_t, last_b = now, cur
    threading.Thread(target=sampler, daemon=True).start()

    def finish(j):
        d = out / j['sub']
        tmp = d / (j['name'] + '.asm.tmp')
        with open(tmp, 'wb') as f:
            for s, e in sorted(j['segs']):
                f.write((d / f'{j["name"]}.seg.{s}-{e}').read_bytes())
        if not (blosc_complete(tmp) and tmp.stat().st_size == sizes[j['url']]):
            tmp.unlink()
            raise SystemExit(f'assembled chunk is not a complete blosc frame: {j["url"]}')
        tmp.rename(d / j['name'])
        for s, e in j['segs']:
            (d / f'{j["name"]}.seg.{s}-{e}').unlink()

    for j in todo:
        if j['left'] == 0:
            finish(j)
    tries, seg_log, failed, n_chunks = {}, [], 0, 0
    queue = list(segs)
    while queue or live:
        for key in list(live):
            p, tmp, sg, ts = live[key]
            rc = p.poll()
            if rc is None:
                continue
            j, s, e = sg
            n = tmp.stat().st_size if tmp.exists() else 0
            if rc == 0 and n == e - s + 1:
                done_bytes[0] += n
                del live[key]
                tmp.rename(tmp.with_name(tmp.name[:-4]))
                seg_log.append((n, round(time.time() - ts, 2)))
                j['left'] -= 1
                if j['left'] == 0:
                    finish(j)
                    n_chunks += 1
            else:
                del live[key]
                failed += 1
                tmp.unlink(missing_ok=True)
                tries[key] = tries.get(key, 0) + 1
                if tries[key] > MAX_TRIES:
                    stop.set()
                    raise SystemExit(f'segment failed {MAX_TRIES} times: {j["url"]} {s}-{e}')
                queue.append(sg)
        while queue and len(live) < a.slots:
            sg = queue.pop(0)
            j, s, e = sg
            tmp = out / j['sub'] / f'{j["name"]}.seg.{s}-{e}.tmp'
            live[f'{j["sub"]}/{j["name"]}:{s}'] = (curl(j['url'], tmp, rate, byte_range=(s, e)), tmp, sg, time.time())
        time.sleep(0.5)
    stop.set()
    wall = time.time() - t0
    # manifest over everything that is on disk for the plan (not only this run)
    man, sums = [], []
    for j in jobs:
        f = out / j['sub'] / j['name']
        s = sha256(f)
        man.append({k: j[k] for k in ('url', 'sub', 'name', 'time', 'kind')} |
                   {'path': f'{j["sub"]}/{j["name"]}', 'bytes': f.stat().st_size, 'sha256': s})
        sums.append(f'{s}  {j["sub"]}/{j["name"]}')
    for _, _, name in META:
        sums.append(f'{sha256(out / "meta" / name)}  meta/{name}')
    (out / 'MANIFEST.json').write_text(json.dumps({'wb2_store': WB2, 'arco_store': ARCO, 'files': man}, indent=1))
    (out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    tot = sum(n for n, _ in seg_log)
    secs = sorted(t for _, t in seg_log)
    summary = {'finished_utc': time.strftime('%FT%TZ', time.gmtime()), 'mode': 'v2 range segments',
               'chunks_completed_this_run': n_chunks, 'segments_this_run': len(seg_log),
               'failed_attempts': failed, 'bytes_this_run': tot, 'wall_seconds': round(wall, 1),
               'mean_MBps_this_run': round(tot / 1e6 / max(wall, 1e-9), 3), 'cap_MBps': a.cap_mbps, 'slots': a.slots,
               'per_connection_cap_kBps': round(rate / 1e3, 1), 'seg_bytes': SEG,
               'segment_seconds_median': secs[len(secs) // 2] if secs else None,
               'segment_seconds_p90': secs[int(len(secs) * 0.9)] if secs else None,
               'kept_from_earlier_runs_MB': round(pre_bytes / 1e6, 1),
               'total_bytes_on_disk': sum(m['bytes'] for m in man), 'n_files': len(man)}
    with open(out / 'fetch_summary.jsonl', 'a') as f:
        f.write(json.dumps(summary) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
