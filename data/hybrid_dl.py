"""Download of GCS chunks with a shared work queue over up to two routes: direct, and an optional HTTP proxy
(environment variable WSP_HTTP_PROXY; direct only when it is unset).

Behaviour:
  * one curl process per chunk; each route has SLOTS concurrent transfers; a finished chunk is validated (complete blosc
    frame) and renamed at once;
  * shared queue: whichever route has a free slot takes the next chunk (largest first, so the tail is made of small
    chunks), so a slow route no longer holds a fixed half of the work;
  * proxy cap (at most PROXY_SHARE of the bytes via the proxy): the proxy only takes new work while
    proxy_bytes_downloaded + proxy_bytes_in_flight <= PROXY_SHARE * total bytes of this call (all proxy bytes count,
    including cancelled hedges);
  * per-transfer stall control: curl --speed-limit 20000 --speed-time 60 (< 20 kB/s for 60 s -> abort and requeue),
    -m 900 hard cap; failed or truncated chunks go back to the queue (retry count per chunk, max 12);
  * tail hedging: when the queue is empty and a route has free slots, it duplicates the in-flight transfer with the
    longest expected remaining time (remaining bytes / its current rate, total size from the blosc header) if a fresh
    copy is expected to finish sooner. At most 2 live copies per chunk. The first complete copy wins and the others are
    killed. Proxy hedges obey the proxy cap. A direct straggler can be hedged on a fresh direct connection.
  * broken route: 25 consecutive failures on a route (no success in between) disable it for the rest of the call
    and the other route takes everything (reported as routes_disabled / moved_to_direct);
  * resumable: complete chunks are kept, complete *.part files left by an interrupted run are salvaged, the rest of
    the .part files are deleted.

Accounting (returned and appended to log): bytes / chunks / transfer-seconds per route, failed attempts per route,
hedges launched / won per route, bytes wasted on cancelled copies, wall seconds, MB/s, tail seconds (time from the
queue running empty to the last chunk).
"""
import json
import os
import struct
import subprocess
import time
from pathlib import Path

CURL = os.environ.get('WSP_CURL', 'curl')
PROXY = os.environ.get('WSP_HTTP_PROXY', '')   # optional second route, e.g. http://host:port; empty = direct only
SLOTS = {'direct': 48, 'proxy': 48 if PROXY else 0}
PROXY_SHARE = 0.50 if PROXY else 0.0
MAX_TRIES = 12
ROUTE_FAIL_STREAK = 25        # this many failures in a row on one route (no success between) -> stop using it
POLL = 1.0


def blosc_complete(path):
    """True if the file is a complete blosc frame: header cbytes == file size and nbytes > 0."""
    try:
        with open(path, 'rb') as f:
            h = f.read(16)
        if len(h) < 16:
            return False
        nbytes, cbytes = struct.unpack('<I', h[4:8])[0], struct.unpack('<I', h[12:16])[0]
        return cbytes == os.path.getsize(path) and nbytes > 0
    except OSError:
        return False


def blosc_total(path):
    """compressed size announced by the blosc header (None until 16 bytes have arrived)"""
    try:
        with open(path, 'rb') as f:
            h = f.read(16)
        return struct.unpack('<I', h[12:16])[0] if len(h) == 16 else None
    except OSError:
        return None


def have(dest, url):
    f = dest / name_of(url)
    if f.exists() and not blosc_complete(f):
        f.unlink()
    return f.exists()


def name_of(url):
    v, c = url.rsplit('/', 2)[-2:]
    return f'{v}__{c}'


def est_size(url):
    """rough size for ordering and the proxy cap before the header arrives (3-D chunks ~7.8 MB, 2-D ~0.6 MB)"""
    return 7.8e6 if url.endswith('.0.0.0') else 0.6e6


class Transfer:
    _n = 0

    def __init__(self, url, route, dest, hedge=False):
        Transfer._n += 1
        self.url, self.route, self.hedge = url, route, hedge
        self.part = dest / f'{name_of(url)}.{route}.{Transfer._n}.part'
        net = ['--noproxy', '*'] if route == 'direct' else ['--proxy', PROXY]
        self.p = subprocess.Popen([CURL, '-s', '--fail', '-m', '900', '--connect-timeout', '20', '--speed-limit', '20000',
                                   '--speed-time', '60', *net, '-o', str(self.part), url],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.t0 = time.time()

    def got(self):
        try:
            return self.part.stat().st_size
        except OSError:
            return 0

    def expected_remaining(self):
        tot = blosc_total(self.part) or est_size(self.url)
        el = max(time.time() - self.t0, 1e-3)
        rate = self.got() / el
        return (tot - self.got()) / rate if rate > 0 else float('inf')

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        n = self.got()
        self.part.unlink(missing_ok=True)
        return n


def download(urls, dest, log=None, slots=None, proxy_share=PROXY_SHARE):
    slots = dict(slots or SLOTS)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    urls = sorted(set(urls), key=lambda u: (-est_size(u), u))       # big chunks first: the tail is small chunks
    # resume: salvage complete parts left by an interrupted run, drop the rest
    salvaged = 0
    for p in dest.glob('*.part'):
        base = p.name.split('.direct')[0].split('.proxy')[0].split('.part')[0]
        final = dest / base
        if not final.exists() and blosc_complete(p):
            p.rename(final)
            salvaged += 1
        else:
            p.unlink(missing_ok=True)
    queue = [u for u in urls if not have(dest, u)]
    total_bytes = sum(est_size(u) for u in queue)
    st = {r: {'bytes': 0, 'chunks': 0, 'transfer_seconds': 0., 'failed': 0, 'hedges': 0, 'hedges_won': 0, 'wasted': 0}
          for r in ('direct', 'proxy')}
    tries = {u: 0 for u in queue}
    live = {}                                       # url -> [Transfer]
    streak = {'direct': 0, 'proxy': 0}              # consecutive failed transfers per route
    disabled = []
    t0, t_tail = time.time(), None
    proxy_spent = 0                                  # every byte that went through the proxy (incl. cancelled)
    while queue or live:
        # 1) reap finished transfers
        for u in list(live):
            for tr in list(live[u]):
                if tr not in live[u]:                          # already cancelled by a winning copy
                    continue
                rc = tr.p.poll()
                if rc is None:
                    continue
                live[u].remove(tr)
                n = tr.got()
                st[tr.route]['transfer_seconds'] += time.time() - tr.t0
                if tr.route == 'proxy':
                    proxy_spent += n
                if rc == 0 and blosc_complete(tr.part) and not (dest / name_of(u)).exists():
                    tr.part.rename(dest / name_of(u))
                    st[tr.route]['bytes'] += n
                    st[tr.route]['chunks'] += 1
                    if tr.hedge:
                        st[tr.route]['hedges_won'] += 1
                    for other in live[u]:                     # cancel the losing copies
                        w = other.kill()
                        st[other.route]['wasted'] += w
                        st[other.route]['transfer_seconds'] += time.time() - other.t0
                        if other.route == 'proxy':
                            proxy_spent += w
                    live[u] = []
                    streak[tr.route] = 0
                else:
                    st[tr.route]['failed'] += 1
                    st[tr.route]['wasted'] += n
                    tr.part.unlink(missing_ok=True)
                    streak[tr.route] += 1
                    if streak[tr.route] >= ROUTE_FAIL_STREAK and slots[tr.route] > 0 and \
                            slots['direct' if tr.route == 'proxy' else 'proxy'] > 0:
                        slots[tr.route] = 0                    # route broken: hand everything to the other one
                        disabled.append({'route': tr.route, 't': round(time.time() - t0, 1)})
                    if not live[u] and not (dest / name_of(u)).exists():
                        tries[u] += 1
                        if tries[u] > MAX_TRIES:
                            raise SystemExit(f'chunk failed {MAX_TRIES} times: {u}')
                        queue.append(u)                       # requeue at the end
            if not live[u]:
                del live[u]
        # 2) fill free slots from the queue
        inflight = {r: sum(1 for ts in live.values() for t in ts if t.route == r) for r in slots}
        proxy_inflight = sum(est_size(t.url) for ts in live.values() for t in ts if t.route == 'proxy')

        def proxy_ok(u):
            return proxy_spent + proxy_inflight + est_size(u) <= proxy_share * total_bytes
        for r in ('direct', 'proxy'):
            while queue and inflight[r] < slots[r]:
                if r == 'proxy' and not proxy_ok(queue[0]):
                    break
                u = queue.pop(0)
                live.setdefault(u, []).append(Transfer(u, r, dest))
                inflight[r] += 1
                if r == 'proxy':
                    proxy_inflight += est_size(u)
        # 3) tail hedging: queue empty, a route has a free slot -> duplicate the worst straggler
        if not queue and live:
            t_tail = t_tail or time.time()
            done_rates = {r: (st[r]['bytes'] / st[r]['transfer_seconds'] if st[r]['transfer_seconds'] > 0 else None)
                          for r in st}
            for r in ('direct', 'proxy'):
                while inflight[r] < slots[r]:
                    # only real stragglers: running > 60 s and expected to need > 60 s more
                    cands = [(ts[0].expected_remaining(), u) for u, ts in live.items()
                             if len(ts) < 2 and time.time() - ts[0].t0 > 60]
                    cands = [c for c in cands if c[0] > 60]
                    if not cands:
                        break
                    rem, u = max(cands)
                    if r == 'proxy' and not proxy_ok(u):
                        break
                    # per-transfer rate on this route ~ route rate / its slots; hedge only if a fresh copy should win
                    rate = (done_rates[r] or 1e5)
                    fresh = (blosc_total(live[u][0].part) or est_size(u)) / max(rate, 1e3)
                    if fresh >= 0.5 * rem:                      # hedge only if a fresh copy is clearly faster
                        break
                    live[u].append(Transfer(u, r, dest, hedge=True))
                    st[r]['hedges'] += 1
                    inflight[r] += 1
                    if r == 'proxy':
                        proxy_inflight += est_size(u)
        time.sleep(POLL)
    wall = time.time() - t0
    missing = [u for u in urls if not have(dest, u)]
    tot = st['direct']['bytes'] + st['proxy']['bytes']
    out = {'n_urls': len(urls), 'missing': len(missing), 'salvaged_parts': salvaged, 'wall_seconds': round(wall, 1),
           'tail_seconds': round(time.time() - t_tail, 1) if t_tail else 0.,
           'total_MB': round(tot / 1e6, 1), 'MBps': round(tot / 1e6 / max(wall, 1e-9), 2),
           'proxy_spent_bytes': proxy_spent, 'proxy_share_of_downloaded': round(proxy_spent / max(tot + st['direct']['wasted'] + st['proxy']['wasted'], 1), 3)}
    for r in st:
        for k, v in st[r].items():
            out[f'{r}_{k}'] = round(v, 1) if isinstance(v, float) else v
    # backward-compatible names used by the driver and monitor
    out['proxy_bytes'] = proxy_spent
    out['direct_curl_retries'] = st['direct']['failed']
    out['proxy_curl_retries'] = st['proxy']['failed']
    out['direct_failed_transfers'] = st['direct']['failed']
    out['proxy_failed_transfers'] = st['proxy']['failed']
    out['direct_seconds'] = out['direct_transfer_seconds']
    out['proxy_seconds'] = out['proxy_transfer_seconds']
    out['routes_disabled'] = disabled
    out['moved_to_direct'] = int(any(d['route'] == 'proxy' for d in disabled))
    out['pass_retries'] = 0
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(out) + '\n')
    if missing:
        raise SystemExit(f'{len(missing)} chunks still missing, e.g. {missing[:2]}')
    return out
