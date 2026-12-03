"""Download of the 13-level ERA5 initial conditions that Pangu-Weather and SFNO start from (direct connections only).

Batches. A batch is fetched only if it is NAMED on the command line (--batches), and a
valid time is requested only if it is in that batch's own list; nothing else can be fetched by this script.
  A1  2019, 00Z on the 1st of each month   12 times  + 100 m wind   -> weather/ic13_2019/
  A2  2020, 00Z on the 1st of each month   12 times  + 100 m wind   -> weather/ic13_2020/
  A3  2022, 00Z on the 1st of each month   12 times  + 100 m wind   -> weather/ic13_2022/
  B   every time in weather/frames_dev1718   732 times, no 100 m wind -> weather/ic13_dev1718/
  C   the other times of weather/frames_score2022  177 times + 100 m wind -> weather/ic13_2022/
Time lists are READ FROM THE FRAME DIRECTORIES' FILE NAMES (so that both models start from exactly v0's frames); only
A2 is generated, because there is no frame directory for 2020. No truth chunks are fetched.

Per valid time, exactly as weather/ic13_2016: the WB2 0.25 deg store's 5 pressure-level chunks (u, v, z, t, q; 13
levels) and 6 surface chunks (u10, v10, t2m, sp, msl, tcwv), and where wanted ARCO-ERA5's 100 m u and v. Chunks are
kept byte-for-byte as served (not decoded), named <variable>__<chunk key> in <dir>/wb2 and <dir>/arco, with
<dir>/meta (store metadata and coordinate arrays), MANIFEST.json and SHA256SUMS in the layout of ic13_2016, so that
models/ic13.py reads any of these directories after ic13.use(<name>).
2022 is the final scoring year: its chunks are downloaded and checksummed here and nothing in this file decodes them.

Transfer: data/seg_dl.download (1 MB byte ranges, every range
on a new connection, object size and MD5 from the server's headers checked on the assembled chunk). The only thing
set from here is a per-connection --limit-rate of CAP / WORKERS appended to its curl command, so that the total can
never exceed CAP (default 6 MB/s, for a shared link).

Before a batch is fetched, every one of its valid times is looked up in the stores' own time coordinates (WB2 and,
if 100 m wind is wanted, ARCO): the chunk index is not extrapolated from 2016.

Resumable: finished chunks are recorded in <dir>/fetch_state.jsonl (size, md5, sha256) and skipped on a re-run; byte
ranges of an interrupted chunk are reused by seg_dl. Stop: touch <status>/STOP (acts between groups of --group times,
a few minutes), or kill the process (same effect on a re-run). Stops by itself when the data disk has less than
--min-free-gb left, and says in which batch. A group that fails is retried; if it keeps failing its times are tried
one by one, and what still fails is recorded as missing and the run goes on.

After each batch: every time of the batch has all its chunks, the directory holds no time outside its lists, every
chunk is a blosc frame of the expected uncompressed size, and sha256sum -c SHA256SUMS passes. Result in the log and in
<dir>/VERIFY-<batch>.json.

Log, one JSON object per line: <status>/fetch.log (default status directory: models/ic13_status).

  nice -n 10 python data/fetch_ic13_sets.py --batches A1,A2,A3,B,C
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('LLMA_ROOT', HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'models'))
from fetch_ic13 import ARCO, ARCO_T0, PL, SURF, W100, WB2, WB2_T0, arco_idx, wb2_idx  # noqa: E402

WEATHER = Path(os.environ.get('WSP_WEATHER_DIR', ROOT / 'weather'))
NBYTES = {4: 13 * 721 * 1440 * 4, 3: 721 * 1440 * 4}
EST_MB = {'wb2': 192.0, 'arco': 6.6}                # per valid time, measured on ic13_2016
MAX_NEW_GB = float(os.environ.get('WSP_MAX_NEW_GB', 192.0))   # safety ceiling on new bytes per run
H6 = dt.timedelta(hours=6)


def month_starts(year):
    return [dt.datetime(year, m, 1) for m in range(1, 13)]


def frame_times(name):
    d = WEATHER / name
    return sorted(dt.datetime.strptime(f[:10], '%Y%m%d%H') for f in os.listdir(d) if re.fullmatch(r'\d{10}\.npy', f))


def _a1():
    return [t for t in frame_times('frames_score2019') if t.year == 2019 and t.day == 1 and t.hour == 0]


def _a3():
    return [t for t in frame_times('frames_score2022') if t.year == 2022 and t.day == 1 and t.hour == 0]


def _c():
    a3 = set(_a3())
    return [t for t in frame_times('frames_score2022') if t not in a3]


BATCHES = {
    'A1': {'dir': 'ic13_2019', 'frames': ('frames_score2019', 'subset'), 'years': {2019}, 'arco': True, 'n': 12, 'times': _a1,
           'source': 'file names in weather/frames_score2019 (1st of month, 00Z)'},
    'A2': {'dir': 'ic13_2020', 'years': {2020}, 'arco': True, 'n': 12, 'times': lambda: month_starts(2020),
           'source': 'generated: 00Z on the 1st of each month of 2020 (there is no frame directory for 2020)'},
    'A3': {'dir': 'ic13_2022', 'frames': ('frames_score2022', 'subset'), 'years': {2022}, 'arco': True, 'n': 12, 'times': _a3,
           'source': 'file names in weather/frames_score2022 (1st of month, 00Z)'},
    'B': {'dir': 'ic13_dev1718', 'frames': ('frames_dev1718', 'equal'), 'years': {2017, 2018}, 'arco': False, 'n': 732,
          'times': lambda: frame_times('frames_dev1718'), 'source': 'every file name in weather/frames_dev1718'},
    'C': {'dir': 'ic13_2022', 'frames': ('frames_score2022', 'equal'), 'years': {2022}, 'arco': True, 'n': 177, 'times': _c,
          'source': 'file names in weather/frames_score2022 other than the 12 month starts'},
    'D': {'dir': 'ic13_2020x', 'years': {2020}, 'arco': True, 'n': 36,
          'times': lambda: [dt.datetime(2020, m, d) for m in range(1, 13) for d in (8, 15, 22)],
          'source': 'generated: 00Z on the 8th, 15th, 22nd of each month of 2020 (extra held-out starts of the SFNO ablation)'},
}
README = {
    'ic13_2020x': 'Raw ERA5 chunks (13 levels + surface + 100 m wind), 00Z on the 8th, 15th, 22nd of each month of 2020.\n'
                  'Held-out starts of the SFNO ablation. NOT FOR THE AGENT.\n',
    'ic13_2019': 'Raw ERA5 chunks (13 levels + surface + 100 m wind), 00Z on the 1st of each month of 2019.\n'
                 'Candidate year for the Pangu procedure check. NOT FOR THE AGENT: this directory must never be mounted\n'
                 'into an agent sandbox or shown to an agent.\n',
    'ic13_2020': 'Raw ERA5 chunks (13 levels + surface + 100 m wind), 00Z on the 1st of each month of 2020.\n'
                 'Candidate year for the Pangu procedure check. NOT FOR THE AGENT: this directory must never be mounted\n'
                 'into an agent sandbox or shown to an agent.\n',
    'ic13_2022': 'Raw ERA5 chunks (13 levels + surface + 100 m wind) of 2022, the FINAL SCORING YEAR.\n'
                 'NOT FOR THE AGENT: this directory must never be mounted into an agent sandbox or shown to an agent.\n'
                 'Downloaded and checksummed only. Do not decode these chunks or run any model from them\n'
                 'before the final scoring; models/ic13.py refuses to decode year 2022.\n',
    'ic13_dev1718': 'Raw ERA5 chunks (13 levels + surface, no 100 m wind) for every valid time of weather/frames_dev1718\n'
                    '(development years 2017-2018). Agent-visible, like frames_dev1718.\n',
}
README_TAIL = ('\nLayout as weather/ic13_2016: wb2/ and arco/ hold undecoded zarr chunks named <variable>__<chunk key>;\n'
               'meta/ the store metadata; MANIFEST.json and SHA256SUMS list every file. Decode with models/ic13.py after\n'
               'ic13.use(<this directory name>). Written by data/fetch_ic13_sets.py; see docs/DATA-PREPARATION.md.\n')


def set_name(name):
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def now():
    u = dt.datetime.utcnow()
    return {'utc': u.strftime('%FT%TZ'), 'sgt': (u + dt.timedelta(hours=8)).strftime('%m-%d %H:%M:%S')}


class Run:
    def __init__(self, a):
        self.a = a
        self.status = Path(a.status)
        self.status.mkdir(parents=True, exist_ok=True)
        self.logf = self.status / 'fetch.log'
        self.t0 = time.time()
        self.new_bytes = 0                           # downloaded by this process
        self.missing = {}                            # batch -> [time strings]
        import seg_dl
        self.seg = seg_dl
        self.rate = int(a.cap_mbps * 1e6 / a.workers)
        seg_dl.CURL = list(seg_dl.CURL) + ['--limit-rate', str(self.rate)]

    def log(self, d):
        line = json.dumps({**now(), **d}, ensure_ascii=False)
        with open(self.logf, 'a') as f:
            f.write(line + '\n')
        print(line, flush=True)

    def free_gb(self):
        return shutil.disk_usage(WEATHER).free / 2 ** 30

    def must_stop(self, where):
        if (self.status / 'STOP').exists():
            self.log({'stop': 'STOP file', **where})
            return 'stop'
        fg = self.free_gb()
        if fg < self.a.min_free_gb:
            self.log({'stop': f'free space {fg:.1f} GB is below {self.a.min_free_gb:.0f} GB', **where})
            return 'disk'
        if self.new_bytes / 1e9 > MAX_NEW_GB:
            self.log({'stop': f'this run has downloaded more than {MAX_NEW_GB:.0f} GB', **where})
            return 'cap'
        return None

    # ------------------------------------------------------------ plan
    @staticmethod
    def chunks_of(t, arco):
        """[(sub, variable, key, url)] of one valid time"""
        out = [('wb2', v, f'{wb2_idx(t)}.0.0.0', f'{WB2}/{v}/{wb2_idx(t)}.0.0.0') for v in PL]
        out += [('wb2', v, f'{wb2_idx(t)}.0.0', f'{WB2}/{v}/{wb2_idx(t)}.0.0') for v in SURF]
        if arco:
            out += [('arco', v, f'{arco_idx(t)}.0.0', f'{ARCO}/{v}/{arco_idx(t)}.0.0') for v in W100]
        return out

    # ------------------------------------------------------------ metadata and time axes
    def fetch_meta(self, d, times, arco):
        """store metadata + the time-coordinate chunks that hold `times`; -> list of meta file names"""
        m = d / 'meta'
        m.mkdir(parents=True, exist_ok=True)

        def get(url, name):
            dest = m / name
            if dest.exists() and dest.stat().st_size > 0:
                return
            tmp = m / (name + '.tmp')
            for i in range(8):
                r = subprocess.run(['curl', '-s', '--fail', '--noproxy', '*', '-m', '180', '--connect-timeout', '20',
                                    '-o', str(tmp), url])
                if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                    tmp.rename(dest)
                    return
                time.sleep(5 * (i + 1))
            raise RuntimeError(f'metadata fetch failed: {url}')
        base = [(WB2, '.zmetadata', 'wb2.zmetadata'), (WB2, 'time/.zarray', 'wb2.time.zarray'), (WB2, 'time/.zattrs', 'wb2.time.zattrs'),
                (WB2, 'latitude/0', 'wb2.latitude__0'), (WB2, 'longitude/0', 'wb2.longitude__0'), (WB2, 'level/0', 'wb2.level__0'),
                (WB2, 'geopotential_at_surface/0.0', 'wb2.geopotential_at_surface__0.0'), (WB2, 'land_sea_mask/0.0', 'wb2.land_sea_mask__0.0'),
                (ARCO, '.zattrs', 'arco.zattrs'), (ARCO, 'latitude/0', 'arco.latitude__0'), (ARCO, 'longitude/0', 'arco.longitude__0'),
                (ARCO, 'latitude/.zarray', 'arco.latitude.zarray'), (ARCO, 'longitude/.zarray', 'arco.longitude.zarray'),
                (ARCO, 'time/.zarray', 'arco.time.zarray'), (ARCO, 'time/.zattrs', 'arco.time.zattrs')] + \
               [(ARCO, f'{v}/{f}', f'arco.{v}{f}') for v in W100 for f in ('.zarray', '.zattrs')]
        for store, key, name in base:
            get(f'{store}/{key}', name)
        import numcodecs
        import numpy as np
        dec = numcodecs.Blosc().decode
        res = {}
        zm = json.loads((m / 'wb2.zmetadata').read_text())['metadata']
        assert zm['time/.zattrs']['units'] == 'hours since 1959-01-01', zm['time/.zattrs']
        per, tot = zm['time/.zarray']['chunks'][0], zm['time/.zarray']['shape'][0]
        cache = {}
        for t in times:
            i = wb2_idx(t)
            assert 0 <= i < tot, (t, i)
            k = i // per
            if k not in cache:
                get(f'{WB2}/time/{k}', f'wb2.time__{k}')
                cache[k] = np.frombuffer(dec((m / f'wb2.time__{k}').read_bytes()), '<i8')
                assert len(cache[k]) == min(per, tot - k * per)
            got = WB2_T0 + dt.timedelta(hours=int(cache[k][i % per]))
            if got != t:
                raise RuntimeError(f'WB2 time axis: index {i} is {got}, wanted {t}')
        res['wb2_time_chunks'] = sorted(cache)
        res['wb2_times_checked'] = len(times)
        if arco:
            ta = json.loads((m / 'arco.time.zarray').read_text())
            assert json.loads((m / 'arco.time.zattrs').read_text())['units'] == 'hours since 1900-01-01 00:00:00'
            per, tot = ta['chunks'][0], ta['shape'][0]
            va = json.loads((m / f'arco.{W100[0]}.zarray').read_text())
            assert va['chunks'] == [1, 721, 1440] and va['shape'][0] == tot and va['dtype'] == '<f4', va
            stop = json.loads((m / 'arco.zattrs').read_text())['valid_time_stop']
            cache = {}
            for t in times:
                assert t.date() <= dt.date.fromisoformat(stop), f'{t} is after the ARCO valid_time_stop {stop}'
                j = arco_idx(t)
                assert 0 <= j < tot, (t, j)
                k = j // per
                if k not in cache:
                    get(f'{ARCO}/time/{k}', f'arco.time__{k}')
                    cache[k] = np.frombuffer(dec((m / f'arco.time__{k}').read_bytes()), '<i8')
                    assert len(cache[k]) == min(per, tot - k * per)
                got = ARCO_T0 + dt.timedelta(hours=int(cache[k][j % per]))
                if got != t:
                    raise RuntimeError(f'ARCO time axis: index {j} is {got}, wanted {t}')
            res['arco_time_chunks'] = sorted(cache)
            res['arco_times_checked'] = len(times)
            res['arco_valid_time_stop'] = stop
        return res

    # ------------------------------------------------------------ state, manifest
    @staticmethod
    def load_state(d):
        st = {}
        f = d / 'fetch_state.jsonl'
        if f.exists():
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    st[r['path']] = r
        return st

    @staticmethod
    def hash_file(p):
        s, m = hashlib.sha256(), hashlib.md5()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                s.update(b)
                m.update(b)
        return s.hexdigest(), m.hexdigest()

    def record(self, d, st, t, arco, batch):
        """hash the chunks of valid time t that are on disk and not yet recorded; -> True if t is complete"""
        ok = True
        with open(d / 'fetch_state.jsonl', 'a') as f:
            for sub, v, key, url in self.chunks_of(t, arco):
                path = f'{sub}/{v}__{key}'
                p = d / path
                if path in st and p.exists() and p.stat().st_size == st[path]['bytes']:
                    continue
                if not p.exists():
                    ok = False
                    continue
                sha, md5 = self.hash_file(p)
                st[path] = {'path': path, 'sub': sub, 'name': f'{v}__{key}', 'url': url, 'time': f'{t:%Y%m%d%H}',
                            'kind': 'ic', 'bytes': p.stat().st_size, 'sha256': sha, 'md5': md5, 'batch': batch,
                            'utc': now()['utc']}
                f.write(json.dumps(st[path]) + '\n')
            f.flush()
            os.fsync(f.fileno())
        return ok

    def complete(self, d, st, t, arco):
        for sub, v, key, _ in self.chunks_of(t, arco):
            path = f'{sub}/{v}__{key}'
            p = d / path
            if path not in st or not p.exists() or p.stat().st_size != st[path]['bytes']:
                return False
        return True

    @staticmethod
    def write_manifest(d, st):
        files = sorted(st.values(), key=lambda r: (r['time'], r['sub'] != 'wb2', r['name']))
        tmp = d / 'MANIFEST.json.tmp'
        tmp.write_text(json.dumps({'wb2_store': WB2, 'arco_store': ARCO, 'files': files}, indent=1))
        tmp.rename(d / 'MANIFEST.json')

    def write_sums(self, d, st):
        lines = [f'{r["sha256"]}  {r["path"]}' for r in sorted(st.values(), key=lambda r: (r['time'], r['sub'] != 'wb2', r['name']))]
        for p in sorted((d / 'meta').iterdir()):
            if p.is_file() and not p.name.endswith('.tmp'):
                lines.append(f'{self.hash_file(p)[0]}  meta/{p.name}')
        tmp = d / 'SHA256SUMS.tmp'
        tmp.write_text('\n'.join(lines) + '\n')
        tmp.rename(d / 'SHA256SUMS')
        return len(lines)

    # ------------------------------------------------------------ transfers
    def download(self, d, times, arco):
        """one seg_dl call per store for the given times; raises on failure; -> (bytes, seconds)"""
        nb, t0 = 0, time.time()
        for sub in ('wb2', 'arco') if arco else ('wb2',):
            urls = [u for t in times for s, _, _, u in self.chunks_of(t, arco) if s == sub]
            rec = self.seg.download(urls, d / sub, log=str(self.status / 'seg_dl.jsonl'), slots={'direct': self.a.workers})
            nb += rec['direct_bytes']
            self.new_bytes += rec['direct_bytes']
        return nb, time.time() - t0

    def fetch_group(self, d, times, arco, where):
        """-> (bytes, seconds, [times that could not be fetched]) or None if stopped"""
        err = None
        for attempt in (1, 2, 3):
            try:
                nb, sec = self.download(d, times, arco)
                return nb, sec, []
            except (SystemExit, Exception) as e:               # seg_dl reports a fatal chunk with SystemExit
                err = repr(e)[:300]
                self.log({**where, 'group_retry': attempt, 'error': err})
                time.sleep(60 * attempt)
                if self.must_stop(where):
                    return None
        bad, nb, t0 = [], 0, time.time()
        for t in times:                                         # one by one, so that one bad chunk costs one time only
            for attempt in (1, 2):
                try:
                    nb += self.download(d, [t], arco)[0]
                    break
                except (SystemExit, Exception) as e:
                    err = repr(e)[:300]
                    time.sleep(30)
            else:
                bad.append(t)
                self.log({**where, 'time_failed': f'{t:%Y%m%d%H}', 'error': err})
            if self.must_stop(where):
                return None
        return nb, time.time() - t0, bad

    # ------------------------------------------------------------ verification
    def verify(self, batch, d, times, arco):
        st = self.load_state(d)
        allowed = set()
        for b, c in BATCHES.items():
            if c['dir'] == d.name:
                allowed |= {f'{t:%Y%m%d%H}' for t in c['times']()}
        have = {}
        for r in st.values():
            have.setdefault(r['time'], []).append(r)
        incomplete, bad_blosc = [], []
        for t in times:
            if not self.complete(d, st, t, arco):
                incomplete.append(f'{t:%Y%m%d%H}')
        for r in st.values():
            p = d / r['path']
            want = NBYTES[4 if r['name'].endswith('.0.0.0') else 3]
            try:
                with open(p, 'rb') as f:
                    h = f.read(16)
                if struct.unpack('<I', h[4:8])[0] != want or struct.unpack('<I', h[12:16])[0] != p.stat().st_size:
                    bad_blosc.append(r['path'])
            except OSError:
                bad_blosc.append(r['path'])
        # the directory against the frame directory it mirrors, and against what is actually on disk
        fr = BATCHES[batch].get('frames')
        frame_cmp = None
        if fr:
            ft = {f'{t:%Y%m%d%H}' for t in frame_times(fr[0])}
            frame_cmp = {'frame_directory': f'weather/{fr[0]}', 'frames': len(ft), 'times_here': len(have), 'relation_expected': fr[1],
                         'holds': (set(have) == ft) if fr[1] == 'equal' else
                                  (set(have) <= ft and {f'{t:%Y%m%d%H}' for t in times} <= set(have))}
        on_disk = {f'{sub}/{p.name}' for sub in ('wb2', 'arco') if (d / sub).is_dir() for p in (d / sub).iterdir() if p.is_file()}
        stray = sorted(on_disk - set(st))
        n_sums = self.write_sums(d, st)
        self.write_manifest(d, st)
        r = subprocess.run(['nice', '-n', '10', 'sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=d, capture_output=True, text=True)
        n_expect = 11 + (2 if arco else 0)
        res = {'batch': batch, 'directory': str(d), 'times_expected': len(times),
               'times_complete': len(times) - len(incomplete), 'times_incomplete': incomplete[:40],
               'chunks_per_time_expected': n_expect,
               'times_in_directory': len(have), 'times_outside_the_lists': sorted(set(have) - allowed)[:20],
               'frame_directory_check': frame_cmp, 'files_on_disk_not_in_manifest': stray[:20],
               'chunks_in_directory': len(st), 'bytes_in_directory': sum(x['bytes'] for x in st.values()),
               'blosc_header_bad': bad_blosc[:20], 'sha256sums_lines': n_sums, 'sha256sum_check_rc': r.returncode,
               'sha256sum_check_output': (r.stdout + r.stderr)[-400:],
               'missing_after_retries': self.missing.get(batch, [])}
        res['ok'] = (not incomplete and not bad_blosc and r.returncode == 0 and not res['times_outside_the_lists']
                     and not stray and (frame_cmp is None or frame_cmp['holds']))
        (d / f'VERIFY-{batch}.json').write_text(json.dumps({**now(), **res}, indent=1))
        return res

    # ------------------------------------------------------------ one batch
    def run_batch(self, batch):
        cfg = BATCHES[batch]
        d = WEATHER / cfg['dir']
        times = cfg['times']()
        allowed = set(times)
        bad_year = [t for t in times if t.year not in cfg['years']]
        if len(times) != cfg['n'] or bad_year or len(allowed) != len(times):
            self.log({'batch': batch, 'skipped': 'time list does not match the batch definition', 'n': len(times), 'n_expected': cfg['n'],
                      'wrong_year': [f'{t:%Y%m%d%H}' for t in bad_year[:5]]})
            return 'bad list'
        hours = {}
        for t in times:
            hours[f'{t:%H}'] = hours.get(f'{t:%H}', 0) + 1
        d.mkdir(parents=True, exist_ok=True)
        (d / 'README').write_text(README[cfg['dir']] + README_TAIL)
        try:
            axes = self.fetch_meta(d, times, cfg['arco'])
        except Exception as e:
            self.log({'batch': batch, 'skipped': 'metadata / time-axis check failed', 'error': repr(e)[:400]})
            return 'axes'
        st = self.load_state(d)
        todo = [t for t in times if not self.complete(d, st, t, cfg['arco'])]
        per_time = EST_MB['wb2'] + (EST_MB['arco'] if cfg['arco'] else 0)
        self.log({'batch': batch, 'start': True, 'directory': str(d), 'times': len(times), 'already_complete': len(times) - len(todo),
                  'hours_of_day': hours, 'time_list_from': cfg['source'], 'first': f'{times[0]:%Y%m%d%H}', 'last': f'{times[-1]:%Y%m%d%H}',
                  'time_axes': axes, 'estimated_GB_to_fetch': round(len(todo) * per_time / 1e3, 1), 'free_GB': round(self.free_gb(), 1),
                  'workers': self.a.workers, 'cap_MBps': self.a.cap_mbps, 'per_connection_limit_Bps': self.rate})
        tb, done_b, n_done = time.time(), 0, 0
        g = self.a.group
        for i in range(0, len(todo), g):
            grp = todo[i:i + g]
            assert all(t in allowed for t in grp)
            where = {'batch': batch, 'group': f'{i // g + 1}/{-(-len(todo) // g)}'}
            why = self.must_stop(where)
            if why:
                self.write_manifest(d, st)
                return why
            out = self.fetch_group(d, grp, cfg['arco'], where)
            if out is None:
                self.write_manifest(d, st)
                return 'stop'
            nb, sec, bad = out
            for t in grp:
                self.record(d, st, t, cfg['arco'], batch)
            self.write_manifest(d, st)
            if bad:
                self.missing.setdefault(batch, []).extend(f'{t:%Y%m%d%H}' for t in bad)
            done_b += nb
            n_done += len(grp) - len(bad)
            el = time.time() - tb
            left = len(todo) - i - len(grp)
            rate = done_b / 1e6 / max(el, 1e-9)
            self.log({**where, 'times_done': len(times) - len(todo) + n_done, 'of': len(times), 'group_MB': round(nb / 1e6, 1),
                      'group_MBps': round(nb / 1e6 / max(sec, 1e-9), 2), 'batch_MBps_incl_hashing': round(rate, 2),
                      'batch_GB': round(done_b / 1e9, 2), 'free_GB': round(self.free_gb(), 1),
                      'batch_eta_min': round(left * per_time / max(rate, 1e-6) / 60, 1), 'failed_times': len(bad)})
            if batch == 'B' and self.a.spotcheck and not (self.status / 'spotcheck_B.json').exists():
                self.spotcheck('B', cfg['dir'], 'frames_dev1718', grp, hours_wanted=('06', '18', '12'))
        res = self.verify(batch, d, times, cfg['arco'])
        self.log({'batch': batch, 'verify': res, 'batch_minutes': round((time.time() - tb) / 60, 1)})
        if res['ok']:
            (self.status / f'{batch}.done').write_text(json.dumps(now()))
        if self.a.spotcheck and res['ok'] and batch in ('A1', 'A2'):
            self.spotcheck(batch, cfg['dir'], 'frames_score2019' if batch == 'A1' else None, times[:1], arco_xcheck=times[6])
        return 'ok' if res['ok'] else 'verify failed'

    def spotcheck(self, batch, dname, frames, cand, hours_wanted=None, arco_xcheck=None):
        """decode check in a separate process (never for 2022): models/ic13_spotcheck.py"""
        pick = []
        if hours_wanted:
            for h in hours_wanted:
                pick += [t for t in cand if f'{t:%H}' == h][:1]
        else:
            pick = list(cand)
        if any(t.year == 2022 for t in pick) or (arco_xcheck is not None and arco_xcheck.year == 2022):
            return
        cmd = ['nice', '-n', '10', sys.executable, str(HERE / 'ic13_spotcheck.py'), '--dir', dname, '--out', str(self.status / f'spotcheck_{batch}.json')]
        if frames and pick:
            cmd += ['--frames', frames, '--times', ','.join(f'{t:%Y%m%d%H}' for t in pick)]
        if arco_xcheck is not None:
            cmd += ['--arco-xcheck', f'{arco_xcheck:%Y%m%d%H}']
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            out = json.loads((self.status / f'spotcheck_{batch}.json').read_text())
        except Exception:
            out = {'error': (r.stdout + r.stderr)[-600:]}
        self.log({'batch': batch, 'spotcheck': out, 'rc': r.returncode})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batches', required=True, help='comma list out of A1,A2,A3,B,C,D; only these are fetched, in this order')
    ap.add_argument('--status', default=str(HERE / 'ic13_status'))
    ap.add_argument('--cap-mbps', type=float, default=5.9, help='hard total: per-connection limit = cap / workers')
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--group', type=int, default=8, help='valid times per seg_dl call (STOP is checked between groups)')
    ap.add_argument('--min-free-gb', type=float, default=150.0)
    ap.add_argument('--no-spotcheck', dest='spotcheck', action='store_false')
    ap.add_argument('--list', action='store_true', help='print the batches\' time lists and exit')
    a = ap.parse_args()
    names = [b.strip() for b in a.batches.split(',') if b.strip()]
    assert names and all(b in BATCHES for b in names), names
    assert a.cap_mbps <= 6.0, 'the shared link: at most 6 MB/s in total'
    if a.list:
        for b in names:
            ts = BATCHES[b]['times']()
            print(json.dumps({'batch': b, 'n': len(ts), 'first': f'{ts[0]:%Y%m%d%H}', 'last': f'{ts[-1]:%Y%m%d%H}',
                              'years': sorted({t.year for t in ts}), 'source': BATCHES[b]['source']}))
        return
    set_name('wsp-ic13-fetch')
    run = Run(a)
    pidf = run.status / 'fetch.pid'
    if pidf.exists():
        try:
            old = int(pidf.read_text())
            if old != os.getpid() and Path(f'/proc/{old}/comm').read_text().strip() == 'wsp-ic13-fetch':
                raise SystemExit(f'already running (pid {old})')
        except (ValueError, OSError):
            pass
    pidf.write_text(str(os.getpid()))
    run.log({'run': 'start', 'pid': os.getpid(), 'batches': names, 'free_GB': round(run.free_gb(), 1), 'python': sys.version.split()[0],
             'seg_dl': str(Path(run.seg.__file__)), 'seg_dl_sha256': hashlib.sha256(Path(run.seg.__file__).read_bytes()).hexdigest(),
             'curl': run.seg.CURL})
    results = {}
    for b in names:
        if (run.status / f'{b}.done').exists():
            run.log({'batch': b, 'skip': 'done (remove the .done file in the status directory to check it again)'})
            results[b] = 'done before'
            continue
        for attempt in (1, 2, 3):                   # an unexpected error must not end an unattended night run
            try:
                results[b] = run.run_batch(b)
                break
            except Exception:
                import traceback
                results[b] = 'error'
                run.log({'batch': b, 'unexpected_error': traceback.format_exc()[-1500:], 'attempt': attempt})
                time.sleep(120 * attempt)
                if run.must_stop({'batch': b}):
                    results[b] = 'stop'
                    break
        if results[b] in ('stop', 'disk', 'cap'):
            break
    run.log({'run': 'end', 'results': results, 'missing': run.missing, 'downloaded_GB_this_run': round(run.new_bytes / 1e9, 2),
             'hours': round((time.time() - run.t0) / 3600, 2), 'free_GB': round(run.free_gb(), 1)})
    pidf.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
