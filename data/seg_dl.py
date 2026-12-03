"""Segmented downloader for slow links. Same call as hybrid_dl.download, direct route only.

Why: on some links to the data source a connection is fast for its first seconds and then slows down. On one such
link, 4 fresh connections together gave 580 kB/s in their first 10 s and 75-100 kB/s after 40 s; 48 long
whole-chunk transfers together gave 0.75-0.9 MB/s, while 64 workers fetching 1 MB byte ranges, each on a new
connection, gave 2.3 MB/s at the same time. So every chunk is fetched as byte ranges of SEG bytes, one connection
per range, and put together afterwards.

Integrity: the object's size and MD5 are read from the server's response headers (x-goog-hash) before the download;
the assembled chunk must match both, and hybrid_dl's blosc header check as well. Chunks that are already in <dest>
are checked against the server's MD5 too and fetched again if they differ.

  rec = seg_dl.download(urls, dest, log=None, slots={'direct': 64})
"""
import base64
import hashlib
import json
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hybrid_dl import blosc_complete, name_of  # noqa: E402

SEG = 1_000_000
WORKERS = 64
SEG_TRIES = 30
URL_TRIES = 4
CURL = ['curl', '-s', '--fail', '--noproxy', '*', '--connect-timeout', '20']


def head(url):
    """(size, md5 hex) from the response headers"""
    for i in range(8):
        r = subprocess.run(CURL + ['-I', '-m', '40', url], capture_output=True, text=True)
        size = md5 = None
        for l in r.stdout.splitlines():
            k, _, v = l.partition(':')
            k, v = k.strip().lower(), v.strip()
            if k == 'content-length':
                size = int(v)
            elif k == 'x-goog-hash' and v.startswith('md5='):
                md5 = base64.b64decode(v[4:]).hex()
        if r.returncode == 0 and size and md5:
            return size, md5
        time.sleep(2 * (i + 1))
    raise SystemExit(f'no size / md5 header for {url}')


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def download(urls, dest, log=None, slots=None, proxy_share=0.0):
    dest = Path(dest)
    seg_dir = dest / '.seg'
    seg_dir.mkdir(parents=True, exist_ok=True)
    workers = int((slots or {}).get('direct', WORKERS))
    urls = sorted(set(urls))
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        info = dict(zip(urls, pool.map(head, urls)))
    for p in dest.glob('*.part'):                      # leftovers of hybrid_dl runs
        p.unlink(missing_ok=True)
    kept = replaced = 0
    todo = []
    for u in urls:
        f = dest / name_of(u)
        if f.exists():
            if f.stat().st_size == info[u][0] and md5_of(f) == info[u][1]:
                kept += 1
                continue
            f.unlink()
            replaced += 1
        todo.append(u)
    todo.sort(key=lambda u: (-info[u][0], u))          # big chunks first, as hybrid_dl
    nseg = {u: -(-info[u][0] // SEG) for u in todo}
    q = queue.Queue()
    for u in todo:
        for j in range(nseg[u]):
            q.put((u, j, 0))
    left = {u: nseg[u] for u in todo}
    url_tries = {u: 0 for u in todo}
    st = {'bytes': 0, 'failed': 0, 'done': 0, 'md5_retries': 0}
    lock = threading.Lock()
    fatal = []

    def seg_path(u, j):
        return seg_dir / f'{name_of(u)}.{j:04d}'

    def finish(u):
        """all ranges of u are on disk: join, check, rename; on a mismatch fetch the whole chunk again"""
        tmp = dest / (name_of(u) + '.joining')
        h = hashlib.md5()
        with open(tmp, 'wb') as g:
            for j in range(nseg[u]):
                b = seg_path(u, j).read_bytes()
                h.update(b)
                g.write(b)
        for j in range(nseg[u]):
            seg_path(u, j).unlink(missing_ok=True)
        if h.hexdigest() == info[u][1] and tmp.stat().st_size == info[u][0] and blosc_complete(tmp):
            tmp.rename(dest / name_of(u))
            with lock:
                st['done'] += 1
            return
        tmp.unlink(missing_ok=True)
        with lock:
            st['md5_retries'] += 1
            url_tries[u] += 1
            if url_tries[u] > URL_TRIES:
                fatal.append(f'checksum mismatch {URL_TRIES} times: {u}')
                return
            left[u] = nseg[u]
        for j in range(nseg[u]):
            q.put((u, j, 0))

    def work():
        while not fatal:
            try:
                u, j, tries = q.get(timeout=2)
            except queue.Empty:
                with lock:
                    if not any(left.values()):
                        return
                continue
            a = j * SEG
            b = min(a + SEG, info[u][0]) - 1
            sp = seg_path(u, j)
            ok = sp.exists() and sp.stat().st_size == b - a + 1          # range left by an interrupted run
            if not ok:
                tmp = sp.with_name(sp.name + f'.{threading.get_ident()}.tmp')
                r = subprocess.run(CURL + ['-m', '120', '--speed-limit', '4000', '--speed-time', '30', '-r', f'{a}-{b}',
                                           '-o', str(tmp), u], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                ok = r.returncode == 0 and tmp.exists() and tmp.stat().st_size == b - a + 1
                if ok:
                    tmp.rename(sp)
                    with lock:
                        st['bytes'] += b - a + 1
                else:
                    tmp.unlink(missing_ok=True)
            if not ok:
                with lock:
                    st['failed'] += 1
                if tries + 1 >= SEG_TRIES:
                    fatal.append(f'range failed {SEG_TRIES} times: {u} bytes {a}-{b}')
                    return
                time.sleep(min(2 * (tries + 1), 20))
                q.put((u, j, tries + 1))
                continue
            with lock:
                left[u] -= 1
                last = left[u] == 0
            if last:
                finish(u)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for p in seg_dir.glob('*.tmp'):
        p.unlink(missing_ok=True)
    if fatal:
        raise SystemExit(fatal[0])
    missing = [u for u in urls if not (dest / name_of(u)).exists()]
    if missing:
        raise SystemExit(f'{len(missing)} chunks missing after the download, e.g. {missing[0]}')
    if not any(seg_dir.iterdir()):
        seg_dir.rmdir()
    wall = time.time() - t0
    out = {'n_urls': len(urls), 'missing': 0, 'kept_existing_md5_ok': kept, 'replaced_existing_md5_bad': replaced,
           'wall_seconds': round(wall, 1), 'total_MB': round(st['bytes'] / 1e6, 1),
           'MBps': round(st['bytes'] / 1e6 / max(wall, 1e-9), 2), 'workers': workers, 'segment_bytes': SEG,
           'direct_failed': st['failed'], 'md5_retries': st['md5_retries'], 'direct_chunks': st['done'],
           'direct_bytes': st['bytes'], 'proxy_bytes': 0, 'proxy_chunks': 0, 'proxy_failed': 0,
           'proxy_share_of_downloaded': 0.0, 'method': 'seg_dl'}
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(out) + '\n')
    return out
