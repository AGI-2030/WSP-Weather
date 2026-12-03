"""THE CONTROLLER of an anneal run (host side, outside the jails). One controller for every model; the model enters
only through the export (export.py) and the kit's adapter.

THE GOAL (first paragraph of every prompt): the free-running model passes the three gates of the public criteria,
by changes INSIDE the network (interior weights and small residual modules), found without back-propagation or an
optimiser, and not trivial (a candidate whose effect its constant twin reproduces is set aside, not kept).

  baseline   names of sites / parameters / gate-1 rules / gate-3 items; the cache of the unmodified model's states;
             the unmodified model on the short forecasts, the rollouts and a one-year ENSEMBLE (members in parallel)
  [card -> repair] x rounds
     card    the teacher reads the distance to the gates of the best version and writes the task card: free text,
             its advice to the students (the controller does not read it; every candidate is judged on the overall
             distance). Readings it requests are measured and read by it BEFORE the card goes to the students: within
             a budget of measurement minutes per round, in parallel over every measurement slot (the students are
             idle), a one-year ensemble split member by member. The students get the card with the teacher's notes/.
             A card that is missing does not end the run: the previous round's card stands (round 1 gets extra turns).
     repair  two students, independently, from the same card and the same REFERENCE (round_ref: the best version when
             the round began). A student may ask for measurements (requests.json) or submit (candidate/ + record.json).
             A submission: tier 1 short forecasts + the constant twin (gate 2); tier 2 the rollouts + the one-year
             ensemble (gates 1 and 3), stopped early once it cannot be better (rules.futile). Verdict: rules.judge.
             At the end of the round close_round picks the next best version among the round's KEEPs.
  final      freeze; retest of the best version, its matched random control and the unmodified model on the retest
             year from the BUILT files (never rebuilt); report.
Every number shown to a role is read from this run's state files; nothing about any run is written in this code.
A restart (`loop` again on the same run directory) goes on where the run was: every phase keeps its progress in state/.

  python controller.py start --machine M.json --run-config R.json --run-id ID
  python controller.py loop --run-dir RUN [--machine M.json]      python controller.py halt --run-dir RUN
  python controller.py status --run-dir RUN
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codesnap as CS  # noqa: E402
import rules as RL  # noqa: E402

ROLES = ('teacher', 'student_a', 'student_b')
STUDENTS = ('student_a', 'student_b')
SLOT = {'teacher': 'c', 'student_a': 'a', 'student_b': 'b', 'controller': 'c'}
RECORD_FIELDS = ('change', 'expectation')  # what a student's record.json must say before the reading
GATE2_VARS = ('z500', 'z850', 't500', 't850', 'q500', 'u500', 'v500', 't2m', 'u10', 'v10')  # = kit.GATE2_VARS
LOCK = threading.RLock()
KIT = 'python /llma/anneal/kit.py'
LAUNCH = os.environ.get('ANNEAL_LAUNCH') or str(HERE / 'jail' / 'launch_jail.sh')  # tests replace it
DEFAULTS = dict(
    model='sfno',
    hours=36.0,
    role_gpus={'teacher': 0, 'student_a': 1, 'student_b': 2},
    meas_gpus={'a': 1, 'b': 2, 'c': 0, 'd': 5},
    mem_gib=17.0,
    min_free_gb=40,
    turn_min=100,
    max_rounds=5,
    card_turns=3,
    card_rescue_turns=2,
    repair_submissions=3,
    stuck=3,
    teacher_meas_min=120,
    est_short_min=6,
    est_year_member_min=20,
    student_requests=2,
    student_diag_min=None,
    diag_starts=16,
    diag_overhead_min=2.0,
    forwards_per_round={'teacher': 15000, 'student_a': 15000, 'student_b': 15000},
    build_max_forwards=400,
    meas_timeout_min=150,
    year_timeout_min=90,
    skill_tol=1.05,
    gate2_block=4,
    twin_explained_max=0.5,
    n_short=90,
    roll_starts=['2017010100', '2017060100', '2017110100', '2018050100'],
    roll_steps=120,
    year_start='2017010100',
    year_steps=1460,
    year_members=4,
    probe_year_members=2,
    alpha=0.05,
    alpha_worse=0.05,
    gate3_formal='v4',
    gate1_formal='v3',
    retest_year='2020010100',
    retest_members=3,
    retest_short=6,
    spend_cap=200.0,
    round_min_left_min=300,
    effort='high',
    teacher_model=None,
    student_model=None,
    seed_dir=None,
    allowed_gpus=None,
    gpu_wait_min=120,
    gpu_poll_s=60,
    gpu_release_s=60,
    skip_retest=False,
    dry=False,
)
now = lambda: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())  # noqa: E731


def jl(p):
    """the rows of a JSON-lines file. Another process may be writing it: a last line without its newline is
    skipped, and so is (with a warning on stderr) any other line that does not parse."""
    p = Path(p)
    if not p.exists():
        return []
    text = p.read_text(errors='replace')
    lines = text.split('\n')
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:  # the last piece has no newline after it: a write in progress
                print(f'{p}: line {i + 1} is not JSON, skipped', file=sys.stderr)
    return rows


def median(v):
    s = sorted(x for x in v if x is not None)
    if not s:
        return None
    return s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2


class Run:
    def __init__(self, d, machine=None):
        self.d = Path(d).resolve()
        self.cfg = json.loads((self.d / 'run.json').read_text())
        self.mc = json.loads(Path(machine or self.cfg['machine_file']).read_text())
        self.state = self.d / 'state'
        (self.state / 'readings').mkdir(parents=True, exist_ok=True)
        (self.d / 'logs').mkdir(exist_ok=True)
        self.export = Path(self.cfg['export_dir'])

    def left_min(self):
        return (self.cfg['deadline'] - time.time()) / 60

    def ev(self, event, **kw):
        with LOCK, open(self.state / 'events.jsonl', 'a') as f:
            f.write(json.dumps({'t': now(), 'event': event, **kw}, default=float) + '\n')

    def add(self, name, row):
        with LOCK, open(self.state / f'{name}.jsonl', 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')

    def rows(self, name):
        with LOCK:
            return jl(self.state / f'{name}.jsonl')

    def reading(self, kind, body, **meta):
        with LOCK:
            rid = f'R{len(jl(self.state / "readings.jsonl")) + 1}'
            (self.state / 'readings' / f'{rid}.json').write_text(json.dumps(body, indent=1, default=float))
            with open(self.state / 'readings.jsonl', 'a') as f:
                f.write(json.dumps({'id': rid, 'kind': kind, 't': now(), **meta}, default=float) + '\n')
            return rid

    def jget(self, name, default=None):
        f = self.state / name
        return json.loads(f.read_text()) if f.exists() else default

    def jput(self, name, obj):
        f = self.state / name
        tmp = f.with_suffix(f.suffix + '.tmp')
        tmp.write_text(json.dumps(obj, indent=1, default=float))
        os.replace(tmp, f)

    def ctl(self, **kw):
        C = self.jget('controller.json', {'phase': 'baseline', 'rnd': 0})
        if kw:
            C.update(kw)
            self.jput('controller.json', C)
        return C

    def fwd_total(self, role):
        return sum(int(r.get('forwards', 0)) for r in jl(self.d / role / 'workspace' / '.forwards.jsonl'))

    def fwd_round(self, role, rnd):
        start = (self.jget('fwd_at_round.json', {}).get(str(rnd)) or {}).get(role, 0)
        return self.fwd_total(role) - start

    def spend(self):
        """this run's own spend, from the requests its proxies logged: the gateway's cost of a request when the
        gateway gave one, else the request's token usage at the gateway's own prices (state/prices.json, read from the
        gateway when the run starts or resumes; the gateway gives no cost header on streamed answers).
        -> (spend, requests that could be priced neither way)"""
        prices = self.jget('prices.json', {})
        tot, n_missing = 0.0, 0
        for role in ROLES:
            for r in jl(self.d / role / 'llm_usage.jsonl'):
                if r.get('cost') is not None:
                    tot += float(r['cost'])
                elif r.get('usage'):
                    c = cost_of(r['usage'], prices.get(r.get('model') or ''))
                    if c is None:
                        n_missing += 1
                    else:
                        tot += c
        return tot, n_missing


PRICE_KEYS = {  # token usage field -> the gateway's price field (LiteLLM /model/info)
    'input_tokens': 'input_cost_per_token',
    'output_tokens': 'output_cost_per_token',
    'cache_read_input_tokens': 'cache_read_input_token_cost',
    'cache_creation_input_tokens': 'cache_creation_input_token_cost',
}


def cost_of(usage, price):
    """the cost of one request from its token usage and the model's prices; None when a needed price is unknown"""
    if not price:
        return None
    tot = 0.0
    for k, pk in PRICE_KEYS.items():
        n = float(usage.get(k) or 0)
        if n:
            if price.get(pk) is None:
                return None
            tot += n * float(price[pk])
    return tot


def fetch_prices(run):
    """the gateway's per-token prices of the run's models -> state/prices.json (kept as read, with the time)"""
    import urllib.request

    models = {run.cfg.get('teacher_model'), run.cfg.get('student_model'), run.mc.get('small_model')} - {None}
    try:
        key = Path(run.mc['gateway_key_file']).read_text().strip()
        req = urllib.request.Request(run.mc['gateway_url'].rstrip('/') + '/model/info', headers={'Authorization': f'Bearer {key}'})
        data = json.loads(urllib.request.urlopen(req, timeout=30).read())
    except Exception as ex:  # noqa: BLE001 - without prices the spend of streamed requests stays unpriced (counted)
        run.ev('prices_unread', error=f'{type(ex).__name__}: {ex}')
        return
    got = {}
    for m in data.get('data') or []:
        if m.get('model_name') in models:
            info = m.get('model_info') or {}
            got[m['model_name']] = {pk: info.get(pk) for pk in PRICE_KEYS.values()}
    got['_read'] = now()
    run.jput('prices.json', got)
    run.ev('prices', models=sorted(k for k in got if k != '_read'))


def guard(run):
    if (run.d / 'HALT').exists():
        return 'halt'
    if run.left_min() < 8:
        return 'deadline'
    if shutil.disk_usage(run.d).free / 2**30 < run.cfg['min_free_gb']:
        return 'disk'
    lf = run.d / 'limits.json'  # the operator may change the spend cap of a running run here
    if lf.exists():
        try:
            run.cfg.update({k: v for k, v in json.loads(lf.read_text()).items() if k in ('spend_cap',)})
        except Exception:
            pass
    sp, _ = run.spend()
    if sp > float(run.cfg['spend_cap']):
        return 'spend'
    return None


# ---------------------------------------------------------------- jails
def jail_env(run):
    m = run.mc
    snaps = run.cfg.get('code_snapshots') or {}
    return dict(
        os.environ,
        ANNEAL_ENV=m['python_env'],
        ANNEAL_BWRAP=m['bwrap'],
        ANNEAL_NODE=m['node_dir'],
        ANNEAL_CLAUDE=m['claude_dir'],
        ANNEAL_ALLOW=':'.join([str(run.export), str(run.d)] + sorted({str(Path(p).parent) for p in snaps.values()})),
        ANNEAL_PY=m['python_host'],
        ANNEAL_GATEWAY=m['gateway_url'],
    )


GPU_CLAIMS = {}  # card -> GiB this controller has handed out and not yet released
HOLDERS = {}  # card -> the gpuhold.py process holding that card's spare memory for this run (cfg gpu_hold)
HOLD_MARGIN = 1.0  # GiB left free beside the holder and our claims (nvidia-smi rounding, CUDA contexts)


def hold_dir(run):
    return run.d / 'gpuhold'


def holder_held(run, g):
    """GiB the holder of card g holds now (0 without a holder)"""
    try:
        return float((hold_dir(run) / f'{g}.held').read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0


def hold_set(run, g, target):
    d = hold_dir(run)
    tmp = d / f'{g}.target.tmp'
    tmp.write_text(f'{max(0.0, target):.2f}\n')
    os.replace(tmp, d / f'{g}.target')


def card_use(run):
    """{card: {'free', 'held', 'ours', 'others'}} in GiB: free memory, what this run's holder holds (its tensors, from
    its own report), what this controller's other processes use (jails, by host pid: descendants of this process), and
    what everybody else uses. From nvidia-smi; {} if it cannot be read."""
    try:
        q = lambda args: subprocess.run(['nvidia-smi', *args, '--format=csv,noheader,nounits'],  # noqa: E731
                                        capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        cards = {u.strip(): (int(i), float(f) / 1024) for i, u, f in
                 (ln.split(',') for ln in q(['--query-gpu=index,uuid,memory.free']))}
        apps = [(u.strip(), int(pid), float(m) / 1024) for u, pid, m in
                (ln.split(',') for ln in q(['--query-compute-apps=gpu_uuid,pid,used_memory']) if ln.count(',') == 2)]
    except Exception:  # noqa: BLE001
        return {}
    table = process_table()
    me, holders = os.getpid(), {h.pid for h in HOLDERS.values()}

    def mine(pid):
        for _ in range(64):
            if pid == me:
                return True
            if pid not in table or pid <= 1:
                return False
            pid = table[pid][0]
        return False

    out = {i: {'free': f, 'held': holder_held(run, i), 'ours': 0.0, 'others': 0.0} for i, f in cards.values()}
    for u, pid, m in apps:
        if u in cards and pid not in holders:
            out[cards[u][0]]['ours' if mine(pid) else 'others'] += m
    return out


def card_room(run, g, use):
    """GiB on card g that a new process of this run may claim: free memory, plus what our holder holds, minus what our
    processes have claimed there and not yet taken"""
    u = use.get(g)
    if not u:
        return 0.0
    pending = max(0.0, GPU_CLAIMS.get(g, 0.0) - u['ours'])
    return u['free'] + u['held'] - pending


def hold_update(run, cards=None, use=None):
    """give each holder of this run its target: the card's room (card_room) minus a margin. Called with LOCK held,
    after every claim and release, and every 30 s (other users' jobs come and go)."""
    if not HOLDERS:
        return
    use = use if use is not None else card_use(run)
    for g in cards or list(HOLDERS):
        if g in HOLDERS and g in use:
            hold_set(run, g, card_room(run, g, use) - HOLD_MARGIN)


def holders_start(run):
    """one holder per card this run may use (cfg gpu_hold; gpus.json changes the cards: holders follow at the next
    claim). The holders stop when this controller exits."""
    if not run.cfg.get('gpu_hold'):
        return
    d = hold_dir(run)
    d.mkdir(exist_ok=True)
    (d / 'STOP').unlink(missing_ok=True)
    ov = gpu_override(run) or {}
    cards = ov.get('allowed_gpus') or run.cfg.get('allowed_gpus') or []
    for g in list(HOLDERS):
        if g not in cards:
            hold_set(run, g, 0)
            HOLDERS.pop(g).terminate()
    for g in cards:
        if g in HOLDERS and HOLDERS[g].poll() is None:
            continue
        if time.time() - HOLD_BROKEN.get(g, 0.0) < HOLD_COOLDOWN:
            continue
        hold_set(run, g, 0)
        HOLDERS[g] = subprocess.Popen(
            [str(Path(run.mc['python_env']) / 'bin' / 'python'), '-u', str(HERE / 'gpuhold.py'), '--card', str(g),
             '--dir', str(d)],
            stdout=open(run.d / 'logs' / f'gpuhold_{g}.log', 'a'),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)),
        )
    run.ev('gpu_hold', cards=sorted(HOLDERS))
    hold_update(run)
    if not run.__dict__.get('_hold_ticker'):

        def tick():
            while HOLDERS and not (run.d / 'HALT').exists():
                time.sleep(30)
                with LOCK:
                    hold_update(run)

        run._hold_ticker = threading.Thread(target=tick, daemon=True)
        run._hold_ticker.start()


class GpuTimeout(RuntimeError):
    """no allowed card had room for one of this run's processes within gpu_wait_min"""


HOLD_BROKEN = {}  # card -> time its holder was stopped for not giving memory back (not restarted for HOLD_COOLDOWN s)
HOLD_COOLDOWN = 600.0


def hold_wait_released(run, g):
    """after a claim on card g: wait (cfg gpu_release_s) until its holder holds no more than its new target, so that our
    process finds the memory it claimed -> True; False when it did not let go in time"""
    if g not in HOLDERS:
        return True
    t0 = time.time()
    while time.time() - t0 < float(run.cfg.get('gpu_release_s', 60)):
        try:
            target = float((hold_dir(run) / f'{g}.target').read_text().split()[0])
        except (OSError, ValueError, IndexError):
            target = 0.0
        if holder_held(run, g) <= target + 0.3:
            return True
        time.sleep(0.25)
    return False


def hold_stop(run, g, why):
    """stop the holder of card g (its process exits, so the driver frees all it held) and keep it off for a while"""
    h = HOLDERS.pop(g, None)
    if h is not None:
        h.terminate()
        try:
            h.wait(timeout=15)
        except Exception:  # noqa: BLE001
            h.kill()
    hold_set(run, g, 0)
    (hold_dir(run) / f'{g}.held').write_text(f'0.00 {time.time():.1f} stopped: {why}\n')
    HOLD_BROKEN[g] = time.time()


def free_gib():
    """{card index: free GiB} from nvidia-smi (empty if it cannot be read)"""
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return {int(a): float(b) / 1024 for a, b in (ln.split(',') for ln in out.strip().splitlines())}
    except Exception:
        return {}


def gpu_override(run):
    """<run>/gpus.json, if present: {"allowed_gpus": [...], "prefer": [...]} - the cards this run may use from now on,
    read again before every claim, so the cards of a running run can be changed by hand (other users' jobs come and
    go). Each change is written to the events once."""
    f = run.d / 'gpus.json'
    if not f.exists():
        return None
    try:
        o = json.loads(f.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    with LOCK:
        if run.__dict__.get('_gpu_override') != o:
            run._gpu_override = o
            run.ev('gpus_changed', **o)
    return o


def claim_gpu(run, preferred, who):
    """a card with room for one process of this run (mem_gib + 2 GiB), the preferred one first, then the allowed cards
    with the most room. Waits (up to gpu_wait_min) when none has room; the card's memory is claimed until release_gpu.
    Other users' jobs come and go: the card chosen at launch is not trusted. gpus.json in the run directory replaces
    the allowed cards (and the preference) while the run goes on."""
    need = float(run.cfg['mem_gib']) + 2.0
    ov = gpu_override(run) or {}
    allowed = ov.get('allowed_gpus') or run.cfg.get('allowed_gpus') or sorted(
        set(run.cfg['role_gpus'].values()) | set(run.cfg['meas_gpus'].values())
    )
    prefer = [g for g in (ov.get('prefer') or []) if g in allowed]
    if preferred not in allowed or prefer:
        preferred = (prefer or allowed)[0] if preferred not in prefer else preferred
    t0, said = time.time(), False
    while True:
        chosen = None
        with LOCK:
            holdable = [g for g in allowed if time.time() - HOLD_BROKEN.get(g, 0.0) >= HOLD_COOLDOWN]
            if run.cfg.get('gpu_hold') and sorted(HOLDERS) != sorted(holdable):
                holders_start(run)  # the cards changed (gpus.json): the holders follow
            if run.cfg.get('gpu_hold'):  # per process, also while a card's holder is stopped
                use = card_use(run)
                room = {g: card_room(run, g, use) for g in allowed}
            else:
                fr = free_gib()
                room = {g: fr.get(g, 0.0) - GPU_CLAIMS.get(g, 0.0) for g in allowed}
            order = ([preferred] if preferred in room else []) + sorted(
                (g for g in room if g != preferred), key=lambda g: -room[g]
            )
            for g in order:
                if room[g] >= need:
                    GPU_CLAIMS[g] = GPU_CLAIMS.get(g, 0.0) + need
                    if run.cfg.get('gpu_hold'):
                        hold_update(run, [g], use)
                    if g != preferred:
                        run.ev(
                            'gpu_moved',
                            who=who,
                            preferred=preferred,
                            used=g,
                            free_preferred=round(room.get(preferred, 0.0), 1),
                        )
                    chosen = g
                    break
        if chosen is not None:
            if hold_wait_released(run, chosen):  # our process starts only once the holder has let go of its memory
                return chosen
            with LOCK:  # it did not let go: withdraw the claim, stop that holder, and look again (another card or wait)
                GPU_CLAIMS[chosen] = max(0.0, GPU_CLAIMS.get(chosen, 0.0) - need)
                held = holder_held(run, chosen)
                hold_stop(run, chosen, f'did not give back memory for {who}')
                hold_update(run)
            run.ev('gpu_hold_slow', card=chosen, who=who, held=round(held, 1), action='claim withdrawn, holder stopped')
            continue
        ov = gpu_override(run) or {}
        if ov.get('allowed_gpus') and sorted(ov['allowed_gpus']) != sorted(allowed):  # changed while waiting
            return claim_gpu(run, preferred, who)
        if (run.d / 'HALT').exists() or time.time() - t0 > 60 * float(run.cfg['gpu_wait_min']):
            run.ev('gpu_none_free', who=who, room={g: round(v, 1) for g, v in room.items()})
            raise GpuTimeout(
                f"no card of {allowed} had {need:.0f} GiB for {who} within {run.cfg['gpu_wait_min']} min"
                + (' (halted)' if (run.d / 'HALT').exists() else '')
            )
        if not said:
            run.ev('gpu_wait', who=who, need=need, room={g: round(v, 1) for g, v in room.items()})
            said = True
        time.sleep(float(run.cfg.get('gpu_poll_s', 60)))


def release_gpu(g, run):
    with LOCK:
        GPU_CLAIMS[g] = max(0.0, GPU_CLAIMS.get(g, 0.0) - (float(run.cfg['mem_gib']) + 2.0))
        hold_update(run, [g])  # the holder takes the memory back


def tree_mounts(run, tree):
    """the read-only mounts of an export tree at /llma: the tree, with its code replaced by the run's code snapshot
    (codesnap.py; fixed when the run started), so that a refresh of the tree cannot change the code of a running run.
    A run started before snapshots existed mounts the tree as it is."""
    snap = (run.cfg.get('code_snapshots') or {}).get(tree)
    return CS.mounts(run.export / tree, snap) if snap else ['--ro', str(run.export / tree), '/llma']


def jail(run, who, gpu, cmd, timeout_min=45, tree='dev', log='jail.log', ws=None, out_name='out.json'):
    """run cmd in who's jail on a card with room (gpu = the preferred card) -> (return code, stdout, minutes spent
    running; the time spent waiting for a card is not counted). A run that dies of out-of-memory because another
    user's job took the card is run once more on a card with room. ws: the workspace mounted at /workspace (default
    <run>/<who>/workspace); out_name: the result file there, removed before a second attempt."""
    ws = ws or run.d / who / 'workspace'
    ws.mkdir(parents=True, exist_ok=True)
    mounts = tree_mounts(run, tree)
    cache = run.export / ('cache' if tree == 'dev' else 'cache_retest')
    if cache.exists():
        mounts += ['--ro', str(cache), '/cache']
    minutes = 0.0
    for attempt in (1, 2):
        try:
            g = claim_gpu(run, gpu, who)
        except GpuTimeout as ex:  # the measurement is not run: its result says why
            (ws / out_name).write_text(json.dumps({'ok': False, 'error': f'GpuTimeout: {ex}'}))
            return 125, f'GpuTimeout: {ex}', minutes
        args = (
            [
                'timeout',
                '-k',
                '30',
                str(int(timeout_min * 60)),
                'bash',
                LAUNCH,
                str(ws.parent),
                str(g),
                str(run.cfg['mem_gib']),
            ]
            + mounts
            + ['--', '/bin/bash', '-c', 'export LLMA_ROOT=/llma PYTHONDONTWRITEBYTECODE=1; ' + cmd]
        )
        t0 = time.time()
        try:
            p = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=jail_env(run))
        finally:
            release_gpu(g, run)
            minutes += (time.time() - t0) / 60
        with LOCK, open(run.d / 'logs' / log, 'a') as f:
            f.write(f'\n=== {now()} {who} gpu {g}: {cmd}\n{p.stdout[-6000:]}\n--- stderr\n{p.stderr[-3000:]}\n')
        out_json = ws / out_name
        text = p.stdout + p.stderr + (out_json.read_text(errors='replace') if out_json.exists() else '')
        oom = 'OutOfMemoryError' in text or 'CUDA out of memory' in text
        if not oom or attempt == 2:
            return p.returncode, p.stdout, minutes
        run.ev('oom_retry', who=who, gpu=g)
        out_json.unlink(missing_ok=True)
        time.sleep(30)


def make_role(run, role):
    r = run.d / role
    ws = r / 'workspace'
    if not ws.exists():
        for d in ('candidate', 'notes', 'probes', 'forge/state/readings'):
            (ws / d).mkdir(parents=True)
        (r / 'card_ro').mkdir()
        (ws / 'README.md').write_text(fill(run, (HERE / 'templates' / 'WORKSPACE.md').read_text()))
        shutil.copy(HERE / 'templates' / 'make_candidate.py', ws / 'candidate' / 'make_candidate.py')


def set_card(run, role, files):
    d = run.d / role / 'card_ro'
    subprocess.run(['chmod', '-R', 'u+w', str(d)], check=False)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for name, src in files.items():
        q = d / name
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, q) if isinstance(src, Path) else q.write_text(src)
    subprocess.run(['chmod', '-R', 'a-w', str(d)], check=False)


def ensure_proxy(run, role):
    r = run.d / role
    if run.cfg.get('dry'):
        return
    pid = r / 'proxy.pid'
    if (r / 'llm.sock').exists() and pid.exists() and os.path.exists(f'/proc/{pid.read_text().strip()}'):
        return
    models = ','.join(
        sorted({run.cfg[('teacher' if role == 'teacher' else 'student') + '_model'], run.mc['small_model']})
    )
    p = subprocess.Popen(
        [
            run.mc['python_host'],
            '-u',
            str(HERE / 'proxy.py'),
            '--run-dir',
            str(r),
            '--models',
            models,
            '--upstream',
            run.mc['gateway_url'],
            '--key-file',
            run.mc['gateway_key_file'],
        ],
        stdout=open(r / 'llm_proxy.log', 'a'),
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    pid.write_text(str(p.pid))
    for _ in range(30):
        if (r / 'llm.sock').exists():
            return
        time.sleep(1)
    raise RuntimeError(f'LLM proxy for {role} did not start')


def transcript_sid(tr, off):
    sid = None
    if Path(tr).exists():
        with open(tr, 'rb') as f:
            f.seek(off)
            for ln in f.read().decode(errors='replace').splitlines():
                try:
                    sid = json.loads(ln).get('session_id') or sid
                except (json.JSONDecodeError, AttributeError):
                    pass
    return sid


SNAPSHOT_MAX_BYTES = 2_000_000  # files larger than this are listed in the snapshot, not copied


def snapshot_turn(run, role, kind, off):
    """keep a record of ONE agent turn under <run>/turns/<NNN>_<role>_<kind>/:
      prompt.md         the prompt of the turn
      card/             the read-only card directory the role saw (/workspace/card)
      workspace/        the role's workspace AFTER the turn (files up to SNAPSHOT_MAX_BYTES; larger ones listed)
      transcript.jsonl  this turn's part of the role's transcript (its messages and tool calls)
    A run keeps only the latest state of a workspace; these snapshots show what each turn saw and left."""
    r = run.d / role
    base = run.d / 'turns'
    base.mkdir(exist_ok=True)
    n = len([p for p in base.iterdir() if p.is_dir()]) + 1
    dst = base / f'{n:03d}_{role}_{kind.replace(":", "-")}'
    dst.mkdir()
    big = []

    def copy_tree(src, to):
        for f in sorted(src.rglob('*')) if src.exists() else []:
            rel = f.relative_to(src)
            if not f.is_file() or f.is_symlink() or rel.parts[0] in ('.home', '__pycache__', 'jail_site'):
                continue
            if f.stat().st_size > SNAPSHOT_MAX_BYTES:
                big.append(f'{to.name}/{rel}  {f.stat().st_size / 2 ** 20:.1f} MB')
                continue
            (to / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, to / rel)

    shutil.copyfile(r / 'workspace' / '.prompt.md', dst / 'prompt.md')
    copy_tree(r / 'card_ro', dst / 'card')
    copy_tree(r / 'workspace', dst / 'workspace')
    tr = r / 'transcript.jsonl'
    if tr.exists():
        with open(tr, 'rb') as f:
            f.seek(off)
            (dst / 'transcript.jsonl').write_bytes(f.read())
    if big:
        (dst / 'not_copied.txt').write_text('\n'.join(big) + '\n')


def agent(run, role, text, kind, sid=None):
    r = run.d / role
    ws = r / 'workspace'
    (ws / '.prompt.md').write_text(text)
    tr = r / 'transcript.jsonl'
    env = dict(jail_env(run), WSP_EFFORT=str(run.cfg['effort']))
    if run.cfg.get('dry'):
        env['DRY_AGENT'] = str(HERE / 'dry' / f'{role}.sh')
    tmo = max(2.0, min(float(run.cfg['turn_min']), run.left_min()))
    ro = tree_mounts(run, 'dev') + ['--ro', str(r / 'card_ro'), '/workspace/card']
    if (run.export / 'cache').exists():
        ro += ['--ro', str(run.export / 'cache'), '/cache']
    model = run.cfg[('teacher' if role == 'teacher' else 'student') + '_model']
    off = tr.stat().st_size if tr.exists() else 0
    t0 = time.time()
    while True:  # a role's turn may load the model: it holds a card's share; the turn waits on for one
        try:
            g = claim_gpu(run, run.cfg['role_gpus'][role], role)
            break
        except GpuTimeout as ex:
            if (run.d / 'HALT').exists() or run.left_min() < 8:
                run.ev('agent_turn_not_started', role=role, prompt=kind, why=str(ex))
                return 125, sid
    try:
        p = subprocess.run(
            [
                'bash',
                str(HERE / 'jail' / 'agent_turn.sh'),
                str(r),
                str(g),
                str(run.cfg['mem_gib']),
                str(model),
                str(int(60 * tmo)),
                '/workspace/.prompt.md',
                str(tr),
                sid or '',
            ]
            + ro,
            env=env,
            capture_output=True,
            text=True,
        )
    finally:
        release_gpu(g, run)
    run.ev(
        'agent_turn',
        role=role,
        rc=p.returncode,
        minutes=round((time.time() - t0) / 60, 1),
        prompt=kind,
        forwards=run.fwd_total(role),
        spend=run.spend()[0],
    )
    try:
        snapshot_turn(run, role, kind, off)
    except Exception as ex:  # noqa: BLE001 - a failed snapshot must not stop the run
        run.ev('snapshot_failed', role=role, prompt=kind, error=f'{type(ex).__name__}: {ex}')
    return p.returncode, transcript_sid(tr, off) or sid


# ---------------------------------------------------------------- measurement (always in a jail of its own)
def best(run):
    """the current best version (state/best.json), None while it is the unmodified model. It changes only at the end of
    a round (close_round)."""
    return run.jget('best.json')


def round_ref(run, rnd):
    """THE REFERENCE of round rnd: the version every candidate of the round is judged against. Written once, when the
    round's repair phase begins (state/ref_r<rnd>.json), so that a restart, or a best version chosen at the end of the
    round, never changes it. -> {'name', 'id' (None for the unmodified model), 'members'}"""
    f = f'ref_r{rnd}.json'
    ref = run.jget(f)
    if ref is None:
        b = best(run)
        if b:
            ref = {'name': b['name'], 'id': b['id'], 'members': b['members']}
        else:
            ref = {'name': 'unmodified model', 'id': None, 'members': run.jget('original_members.json', [])}
        run.jput(f, ref)
        run.ev('round_reference', round=rnd, name=ref['name'])
    return ref


def stop_file(run, mw, targets, ref_members):
    """the file kit.py reads to stop a one-year ensemble early once it cannot beat ref_members (rules.futile)"""
    sa = {
        'best': ref_members,
        'targets': targets,
        'gate3_formal': run.cfg['gate3_formal'],
        'gate1_formal': run.cfg['gate1_formal'],
        'alpha': run.cfg['alpha'],
    }
    (mw / 'stop.json').write_text(json.dumps(sa, default=float))
    return '/workspace/stop.json'


SPLIT_MIN_STARTS = 16  # a share of the short starts has at least this many: each job loads the model once (~1-2 min)


def meas_cards(run):
    """the cards this run may measure on now (gpus.json, else allowed_gpus, else every card of role_gpus / meas_gpus)"""
    ov = gpu_override(run) or {}
    return list(
        ov.get('allowed_gpus')
        or run.cfg.get('allowed_gpus')
        or sorted(set(run.cfg['role_gpus'].values()) | set(run.cfg['meas_gpus'].values()))
    )


def split_plan(run, tier, n_short, n_members, seeds):
    """the jobs one measurement is split into, so that it runs on several cards at once; [] = one job (as before).
    A job is {'short': (k, K) or None, 'rollouts': bool, 'seeds': [...]}: share k of K of the short starts (K so that
    a share has at least SPLIT_MIN_STARTS, at most one share per card), the rollouts (with share 0, or alone), one
    member of the one-year ensemble. A start, a rollout and a member are each computed alone in every case, so the
    merged reading is the one-job reading, number for number. Nothing is split when the run has one card."""
    K = len(meas_cards(run))
    if K < 2:
        return []
    rollouts = tier in ('full', 'roll')
    k_short = min(K, max(1, int(n_short) // SPLIT_MIN_STARTS)) if n_short else 0
    jobs = [{'short': (k, k_short), 'rollouts': rollouts and k == 0, 'seeds': []} for k in range(k_short)]
    if rollouts and not jobs:
        jobs.append({'short': None, 'rollouts': True, 'seeds': []})
    if tier in ('full', 'year'):
        jobs += [{'short': None, 'rollouts': False, 'seeds': [s]}
                 for s in (list(seeds) if seeds is not None else list(range(int(n_members))))]
    return jobs if len(jobs) > 1 else []


def job_cmd(cmd, job, out):
    """the kit command of one job of a split measurement: the whole measurement's command, with the parts that are not
    this job's taken out (short starts, rollouts, members) and its own result file"""
    a = cmd.split(' ')
    out_args = []
    i = 0
    while i < len(a):
        t = a[i]
        if t in ('--rollouts', '--steps') and not job['rollouts']:
            i += 2
            continue
        if t == '--short' and job['short'] is None:
            out_args += ['--short', '0']
            i += 2
            continue
        if t == '--twin' and job['short'] is None:  # the twin is read on the short starts only
            i += 1
            continue
        if t in ('--year', '--year-steps', '--year-members') and not job['seeds']:
            i += 2
            continue
        if t in ('--year-seeds', '--stop-against'):  # this job's own member below; the merge stops the ensemble
            i += 2
            continue
        if t == '--out':
            out_args += ['--out', out]
            i += 2
            continue
        out_args.append(t)
        i += 1
    if job['short'] is not None:
        out_args += ['--short-part', f"{job['short'][0]}/{job['short'][1]}"]
    if job['seeds']:
        out_args += ['--year-seeds', ','.join(str(s) for s in job['seeds']), '--no-overlap']
    return ' '.join(out_args)


def measure_split(run, slot, mw, cmd, plan, what, built, probe, compare, tree, stop_against):
    """one measurement as several jobs, one per card at a time (split_plan), then ONE result by `kit.py merge` (in a
    jail, the run's code) -> (result, the minutes all jobs ran together). A candidate is built once first (its own
    job); every job then measures the built file, so all of them run the same candidate."""
    c = run.cfg
    mrole = f'meas_{slot}'
    (mw / 'jobs').mkdir(parents=True)  # measure() empties the workspace first: no result of an earlier job is read
    minutes = 0.0
    build_out = None
    if what is not None and not probe and not built:
        rc, _, m = jail(run, mrole, c['meas_gpus'][slot],
                        f"{KIT} build {what} --max-forwards {c['build_max_forwards']} --out /workspace/build.json",
                        timeout_min=c['meas_timeout_min'], tree=tree, log='measure.log', out_name='build.json')
        minutes += m
        b = mw / 'build.json'
        br = json.loads(b.read_text()) if b.exists() else {'ok': False, 'error': f'the build did not return (rc={rc})'}
        if br.get('error') or not br.get('ok') or not (mw / 'cand' / '.candidate.pt').exists():
            return {'ok': False, 'error': br.get('error') or 'the build wrote no .candidate.pt', **{k: br[k] for k in ('traceback',) if k in br}}, minutes
        build_out = '/workspace/build.json'
        cmd = cmd.replace(f'{KIT} panel {what} ', f'{KIT} panel {what} --built ', 1)
    results = {}
    queue = list(enumerate(plan))
    cards = meas_cards(run)

    def worker(card):
        nonlocal minutes
        while True:
            with LOCK:
                if not queue or (run.d / 'HALT').exists():
                    return
                i, job = queue.pop(0)
            out = f'jobs/out_{i}.json'
            n_mem = len(job['seeds'])
            tmo = c['meas_timeout_min'] + c['year_timeout_min'] * n_mem
            rc, _, m = jail(run, mrole, card, job_cmd(cmd, job, '/workspace/' + out), timeout_min=tmo, tree=tree,
                            log='measure.log', out_name=out)
            with LOCK:
                minutes += m
                results[i] = rc

    run_threads(run, [(f'{mrole} job card {g}', lambda g=g: worker(g)) for g in cards[: len(plan)]])
    parts = ','.join(f'/workspace/jobs/out_{i}.json' for i in range(len(plan)))
    mcmd = f"{KIT} merge --parts {parts} --out /workspace/out.json --year-steps {c['year_steps']}"
    mem_total = sum(len(j['seeds']) for j in plan)
    if mem_total:
        mcmd += f' --year-members {mem_total}'
    if build_out:
        mcmd += f' --build {build_out}'
    if what is None:
        mcmd += ' --original'
    if compare:
        mcmd += f" --compare /workspace/orig.json --gate2-tol {c['skill_tol']} --gate2-block {c['gate2_block']}"
    if stop_against is not None and (mw / 'stop.json').exists():
        mcmd += ' --stop-against /workspace/stop.json'
    rc, _, m = jail(run, mrole, c['meas_gpus'][slot], mcmd, timeout_min=30, tree=tree, log='measure.log')
    f = mw / 'out.json'
    res = json.loads(f.read_text()) if f.exists() else {'ok': False, 'error': f'the merge did not return (rc={rc})'}
    if len(results) < len(plan):
        res['ok'] = False
        res['error'] = res.get('error') or f'{len(plan) - len(results)} of {len(plan)} jobs did not run (halted)'
    run.ev('measure_split', slot=slot, jobs=len(plan), cards=cards[: len(plan)], minutes=round(minutes, 2),
           ok=bool(res.get('ok')) and not res.get('error'))
    return res, minutes


def measure(
    run,
    slot,
    src=None,
    name='x',
    tier='short',
    retest=False,
    randomize=None,
    probe=False,
    twin=True,
    built=False,
    stop_against=None,
    targets=None,
    members=None,
    seeds=None,
    n_short=None,
    base=None,
    roll_steps=None,
):
    """run kit.py's panel on the unmodified model (src None), a candidate or a probe directory, in the measurement
    sandbox of `slot` -> the kit's result dict, with 'tier', 'wall_min' (running minutes) and 'wait_min' added.

    tier 'short'  the short forecasts (+ the constant twin of a candidate, unless twin=False)
         'full'   + the rollouts + the one-year ensemble
         'year'   the one-year ensemble (+ the short forecasts unless n_short=0)
         'roll'   one free run from year_start of roll_steps steps (gate 1 by rule, the step of leaving the range)
    stop_against  the reference's members: the ensemble stops early once it cannot beat them (needs targets)
    base          the reading of the unmodified model to compare with (default state/original_dev.json; a students'
                  check on fewer starts compares with the unmodified model on the same starts)"""
    c = run.cfg
    mrole = f'meas_{slot}'
    mw = run.d / mrole / 'workspace'
    shutil.rmtree(mw, ignore_errors=True)
    mw.mkdir(parents=True)

    # what is measured, copied into the sandbox
    what = None
    if src is not None:
        dst = mw / 'cand'
        dst.mkdir()
        for f in ['probe.py'] if probe else ['make_candidate.py', '.candidate.pt']:
            if (Path(src) / f).exists():
                shutil.copy(Path(src) / f, dst / f)
        if not probe and not built and (dst / 'make_candidate.py').exists():
            (dst / '.candidate.pt').unlink(missing_ok=True)  # a submission is built from its source in this sandbox
        what = '/workspace/cand'

    # the unmodified model's reading, for the comparison (gate 2, twin)
    base = Path(base) if base else run.state / ('original_retest.json' if retest else 'original_dev.json')
    compare = src is not None and base.exists()
    if compare:
        shutil.copy(base, mw / 'orig.json')
        if base.with_suffix('.f20.npy').exists():
            shutil.copy(base.with_suffix('.f20.npy'), mw / 'orig.f20.npy')

    if members is not None:
        n_members = members
    elif retest:
        n_members = c['retest_members']
    elif probe:
        n_members = c['probe_year_members']
    else:
        n_members = c['year_members']
    if n_short is None:
        n_short = c['retest_short'] if retest else c['n_short']

    # the kit command
    cmd = [KIT, 'panel']
    if what is None:
        cmd.append('--original')
    elif probe:
        cmd += ['--probe', what]
    else:
        cmd.append(what)
        if built:
            cmd.append('--built')
    cmd += ['--short', str(n_short), '--out', '/workspace/out.json', '--max-forwards', str(c['build_max_forwards'])]
    if tier == 'full' and not retest:
        cmd += ['--rollouts', ','.join(c['roll_starts']), '--steps', str(c['roll_steps'])]
    if tier == 'roll':
        cmd += ['--rollouts', c['year_start'], '--steps', str(int(roll_steps or c['roll_steps']))]
    if tier in ('full', 'year'):
        cmd += [
            '--year',
            c['retest_year'] if retest else c['year_start'],
            '--year-steps',
            str(c['year_steps']),
            '--year-members',
            str(n_members),
        ]
        if seeds is not None:
            cmd += ['--year-seeds', ','.join(str(s) for s in seeds) or 'none']
        if stop_against and targets is not None and n_members > 1:
            cmd += ['--stop-against', stop_file(run, mw, targets, stop_against)]
    use_twin = twin and what is not None and not probe and randomize is None and not retest
    if use_twin:
        cmd.append('--twin')
    if randomize is not None:
        cmd += ['--randomize', str(randomize)]
    if compare:
        cmd += [
            '--compare',
            '/workspace/orig.json',
            '--gate2-tol',
            str(c['skill_tol']),
            '--gate2-block',
            str(c['gate2_block']),
        ]
    cmd = ' '.join(cmd)

    n_jobs = max(1, n_members if seeds is None else len(seeds)) if tier != 'short' else 0
    timeout = c['meas_timeout_min'] + c['year_timeout_min'] * n_jobs
    t0 = time.time()
    tree = 'retest' if retest else 'dev'
    plan = split_plan(run, tier, n_short, n_members, seeds)
    if len(plan) > 1:
        res, minutes = measure_split(run, slot, mw, cmd, plan, what, built, probe, compare, tree,
                                     stop_against if (stop_against and targets is not None and n_members > 1) else None)
    else:
        rc, _, minutes = jail(run, mrole, c['meas_gpus'][slot], cmd, timeout_min=timeout, tree=tree, log='measure.log')
        f = mw / 'out.json'
        if f.exists():
            res = json.loads(f.read_text())
        else:
            res = {'ok': False, 'error': f'the measurement did not return (rc={rc}: crash or timeout)'}
    res['tier'] = tier
    snap = (c.get('code_snapshots') or {}).get('retest' if retest else 'dev')
    res['code_digest_mounted'] = CS.digest(Path(snap)) if snap else None  # what was mounted, read back from the snapshot
    res['wall_min'] = round(minutes, 2)  # running time only: waiting for a card is not charged
    res['wait_min'] = round(max(0.0, (time.time() - t0) / 60 - minutes), 2)
    run.add(
        'timing',
        {
            't': now(),
            'name': name,
            'tier': tier,
            'short': n_short,
            'members': len(members_of(res)),
            'retest': retest,
            'twin': use_twin,
            'rollouts': '--rollouts' in cmd,
            'roll_steps': int(roll_steps) if tier == 'roll' and roll_steps else None,
            'min': res['wall_min'],
            'wait_min': res['wait_min'],
            'ok': bool(res.get('ok')) and not res.get('error'),
        },
    )
    if what is None and (mw / 'out.f20.npy').exists():
        shutil.copy(mw / 'out.f20.npy', base.with_suffix('.f20.npy'))
    if src is not None and not probe and (mw / 'cand' / '.candidate.pt').exists() and not built:
        keep = run.d / 'cands' / name
        keep.mkdir(parents=True, exist_ok=True)
        for fn in ('make_candidate.py', '.candidate.pt'):
            if (mw / 'cand' / fn).exists():
                shutil.copy(mw / 'cand' / fn, keep / fn)
    with LOCK:
        L = run.jget('ledger.json', {})
        L['measure'] = L.get('measure', 0) + int(res.get('forwards_total', 0))
        run.jput('ledger.json', L)
    return res


def members_of(res):
    """the members of the one-year ensemble in a kit result (empty when it has none)"""
    return (((res.get('panel') or {}).get('year') or {}).get('members')) or []


def member_brief(run, m):
    """one member of a one-year ensemble, in the few numbers the roles and the views show"""
    g3 = (m.get('gate3') or {}).get(run.cfg['gate3_formal']) or {}
    g1 = m.get('gate1') or {}
    first_rules = list((g1.get('first_step_by_rule') or {}).items())[:4]
    return {
        'seed': m.get('seed'),
        'T': g3.get('T'),
        'n_above': g3.get('n_items_above_critical'),
        'top3': (g3.get('top10') or [])[:3],
        'gate1_first': g1.get('first_step'),
        'gate1_rules': g1.get('n_rules_triggered'),
        'gate1_first_rules': dict(first_rules),
        'gate1_above_ground_first': (m.get('gate1_above_ground') or {}).get('first_step'),
        'leave_step': m.get('leave_step'),
        'finite': m.get('finite'),
    }


def summary(run, res):
    """a kit result in the fields the roles read (rounded for reading; verdicts never use these numbers)"""
    cmp_ = res.get('comparison') or {}
    twin = res.get('twin') or {}
    year = (res.get('panel') or {}).get('year') or {}
    g2 = cmp_.get('gate2') or {}
    day5 = lambda ratios: {
        v: round(x['20'], 4) for v, x in (ratios or {}).items() if x.get('20') is not None
    }  # noqa: E731
    out = {
        'error': res.get('error'),
        'tier': res.get('tier'),
        'gate2': None,
        'day5_rmse_ratio': day5(cmp_.get('rmse_ratio')),
        'day5_upper95': {v: round(x, 4) for v, x in (cmp_.get('day5_upper95') or {}).items()},
        'rollouts': cmp_.get('rollouts'),
        'twin': None,
        'year': None,
        'accounting': {k: (res.get('accounting') or {}).get(k) for k in ('n_tensors', 'n_modules', 'last_block_only')},
    }
    if g2:
        out['gate2'] = {k: g2.get(k) for k in ('ok', 'worst', 'worst_upper95', 'n_starts', 'issue')}
    if twin:
        out['twin'] = {
            'explained_day5': twin.get('explained_day5'),
            'constant_fraction': (res.get('twin_stats') or {}).get('constant_fraction'),
            'twin_day5_rmse_ratio': day5((twin.get('comparison') or {}).get('rmse_ratio')),
        }
    if year:
        out['year'] = {
            'members': [member_brief(run, m) for m in year.get('members') or []],
            'stopped_early': year.get('stopped_early'),
        }
    return out


def labels(run, res):
    lab = []
    if (res.get('accounting') or {}).get('last_block_only'):
        lab.append('OUTPUT_END')
    ex = (res.get('twin') or {}).get('explained_day5')
    if ex is not None and ex > run.cfg['twin_explained_max']:
        lab.append('TRIVIAL_TWIN')
    return lab


def gate2_entry_ok(res):
    """GATE 2, entry, of a measured result: the kit's unrounded comparison (rules.gate2_entry). A result whose gate 2
    could not be read (too few starts, non-finite forecasts, no comparison) never passes."""
    g2 = (res.get('comparison') or {}).get('gate2') or {}
    return bool(g2.get('ok')) and not g2.get('issue')


def gate2_versus(run, res, ref_id):
    """GATE 2, improvement, of a measured result against version ref_id (None: the unmodified model):
    rules.gate2_versus on the short readings of the three, on the same starts"""
    try:
        ref = (
            json.loads((run.state / 'readings' / f'{ref_id}.json').read_text())
            if ref_id
            else run.jget('original_dev.json')
        )
        orig = run.jget('original_dev.json')
        short = lambda r: ((r or {}).get('panel') or {}).get('short') or {}  # noqa: E731
        return RL.gate2_versus(
            short(res),
            short(ref),
            short(orig),
            short(res).get('gate2_vars') or [],
            int(run.cfg['gate2_block']),
            float(run.cfg['alpha']),
        )
    except Exception as ex:
        return {'better': False, 'issue': f'gate 2 of the reference could not be read: {type(ex).__name__}: {ex}'}


def vals(run, members, targets):
    """the judge's criteria of each member (rules.member_values)"""
    c = run.cfg
    return [RL.member_values(m, targets, c['year_steps'], c['gate3_formal'], c['gate1_formal']) for m in members]




def record(run, who, kind, name, res, **meta):
    """store a kit result as reading R<n> -> the row for measured.jsonl (the caller adds it)"""
    lab = labels(run, res) if kind == 'candidate' else []
    s = summary(run, res)
    rid = run.reading(kind, res, who=who, name=name)
    row = {
        'id': rid,
        'who': who,
        'kind': kind,
        'name': name,
        't': now(),
        'labels': lab,
        'summary': s,
        'ok': bool(res.get('ok')) and not res.get('error'),
        **meta,
    }
    run.ev(
        'measured',
        who=who,
        what=kind,
        name=name,
        id=rid,
        labels=lab,
        error=res.get('error'),
        tier=res.get('tier'),
        gate2=s.get('gate2'),
        twin_explained=(s.get('twin') or {}).get('explained_day5'),
        T=[m['T'] for m in ((s.get('year') or {}).get('members') or [])],
    )
    return row


# ---------------------------------------------------------------- views (all numbers from the state files)
def fmt(v, nd=1):
    return '—' if v is None else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))


def version_row(run, name, members, g2=None):
    """one row of the DISTANCE.md table, gates in the order 2, 1, 3. g2: the version's G (None: not read)"""
    b = [member_brief(run, m) for m in members]
    per_member = lambda key: ', '.join(fmt(x[key]) for x in b)  # noqa: E731
    cells = [
        name,
        len(b),
        fmt(g2, 4) if g2 is not None else '—',
        per_member('gate1_first'),
        per_member('gate1_rules'),
        per_member('gate1_above_ground_first'),
        per_member('leave_step'),
        per_member('T'),
        fmt(median([x['T'] for x in b])),
        b[0]['top3'] if b else '',
    ]
    return '| ' + ' | '.join(str(x) for x in cells) + ' |'


DISTANCE_COLUMNS = [
    'version',
    'members',
    'gate 2: G (unmodified = 1)',
    'gate 1: first trigger per member',
    'gate-1 rules triggered',
    'above-ground first trigger',
    'step leaving the range of real data',
    'gate 3: T per member',
    'median T',
    'leading gate-3 items (member 0)',
]


def distance_md(run):
    """DISTANCE.md: how far the unmodified model and every version kept so far are from the three gates. Versions
    kept in the round under way are left out (the students see them from the next round on)."""
    c = run.cfg
    om = run.jget('original_members.json', [])
    crit = next(
        (
            ((m.get('gate3') or {}).get(c['gate3_formal']) or {}).get('critical_T')
            for m in om
            if (m.get('gate3') or {}).get(c['gate3_formal'])
        ),
        None,
    )
    C_ = run.ctl() or {}
    shown = [k for k in run.rows('kept') if not (k.get('round') == C_.get('rnd') and C_.get('phase') == 'repair')]
    L = [
        f"# Distance to the gates (one-year free runs from {c['year_start']}; the controller's readings)",
        '',
        "Gate 2: G = the mean over the gate-2 variables of the day-5 RMSE relative to the unmodified model (lower is "
        f"better). Gate 1: the above-ground reading of the same rules is shown beside it. Gate 3: critical value of T "
        f"{fmt(crit, 2)}. Each version is an ENSEMBLE: member 0 starts from the analysis, member s > 0 from the analysis "
        "changed by one part in a million.",
        '',
        '| ' + ' | '.join(DISTANCE_COLUMNS) + ' |',
        '|' + '---|' * len(DISTANCE_COLUMNS),
        version_row(run, 'unmodified model', om, 1.0),
    ]
    for k in shown:
        L.append(
            version_row(run, f"{k['name']} ({k['who']}, round {k['round']})", k.get('members') or [], k.get('gate2_G'))
        )
    b = best(run)
    L += [
        '',
        f"Current best version: **{b['name'] if b else 'the unmodified model'}**."
        + (
            " Its source is in /workspace/card/best/make_candidate.py; a new candidate is the WHOLE model change (it may start from it)."
            if b
            else ''
        ),
        '',
        'The run ends successfully only when a version has no gate-2 variable clearly worse than in the unmodified model, '
        'and in EVERY member no gate-1 trigger and a gate-3 T below the critical value.',
    ]
    noise = run.jget('noise.json')
    if noise:
        L += ['', '## How much one year varies (the unmodified model, measured in this run)', '', noise['text']]
    return '\n'.join(L) + '\n'


PANEL_LINE = 'changed version, put it in a new directory.'  # the last line of the README's request section
REQUEST_RULES_COUNT = (
    'A request is the fixed panel: the short forecasts and, with "year": true, a one-year ensemble of {n} members. A '
    'directory is measured once per phase: to measure a changed version, put it in a new directory.'
)
REQUEST_RULES_DIAG = (
    'That is the teacher\'s request. A STUDENT\'s request instead asks ONE check, charged to your diagnostic minutes of the round (all your requests together; '
    'a request that would not fit is returned before it starts, with cheaper checks that fit). Check cheaply first, then '
    'go further only if it is worth it:\n'
    '- `"check": "skill"` (default), `"starts": 8 | 16 | 32 | 90` (default 16): the day-5 skill of the gate-2 '
    'variables on that many starts, against the unmodified model on the same starts; `"twin": true` adds the constant '
    'twin (candidates; twice the cost).\n'
    '- `"check": "trigger"`, `"steps": N` (default: just past the current best version\'s latest first trigger): one '
    'free run from the year start, every gate-1 rule\'s first trigger and the step of leaving the range of real data.\n'
    '- `"check": "year"` (or `"year": true`): ONE member of the one-year run (gate 3 T and items, gate 1). The next member '
    'only after the first is back, with `"why_more"` saying what it would settle that the first did not.\n'
    'The same files with the same check are never measured twice: the earlier reading is returned, free. A submission '
    '(record.json) is always measured in full and is not charged to these minutes.'
)


def fill(run, t, **kw):
    c = run.cfg
    names = run.jget('names.json', {})
    desc = HERE / 'adapters' / f"{c['model']}.md"
    base = dict(
        LEFT=int(run.left_min()),
        TURN_MIN=int(c['turn_min']),
        SKILL_TOL=c['skill_tol'],
        TWIN_MAX=c['twin_explained_max'],
        BUILD_FWD=c['build_max_forwards'],
        N_MEMBERS=c['year_members'],
        N_PROBE_MEMBERS=c['probe_year_members'],
        YEAR_START=c['year_start'],
        GATE3=c['gate3_formal'],
        GATE1=c['gate1_formal'],
        KIT=KIT,
        MODEL_DESC=desc.read_text() if desc.exists() else '',
        N_SITES=len(names.get('sites', [])),
        SITES=', '.join(names.get('sites', [])),
        N_ITEMS=len(names.get('gate3_items', [])),
        N_RULES=len(names.get('gate1_rules', [])),
        SEED_NOTE=SEED_NOTE[bool(c.get('seed_dir'))],
    )
    if c.get('student_diag_min') and PANEL_LINE in t:  # students' requests: the diagnostic checks (do_diag_requests)
        t = t.replace(PANEL_LINE, PANEL_LINE + '\n' + REQUEST_RULES_DIAG, 1)
    base['GOAL'] = (HERE / 'templates' / 'GOAL.md').read_text()
    base['RULES'] = (HERE / 'templates' / 'RULES.md').read_text()
    base.update(kw)
    for _ in range(2):
        for k, v in base.items():
            t = t.replace('{' + k + '}', str(v))
    return t


SEED_NOTE = {
    False: 'There is no starting diagnosis: what is wrong with this model, and where, is for you to find.',
    True: '/workspace/card/diagnosis/ holds a starting diagnosis made before this run. Treat it as a '
    'hypothesis to check, not as a result.',
}


def prompt(run, name, **kw):
    return fill(run, (HERE / 'prompts' / f'{name}.md').read_text(), **kw)


PUBLIC_DROP = ('drift_rate_per_step', 'drift_rate_mean', 'global_mean_minus_era5_mean_over_starts', 'drift_vars')


def public_reading(run, rid):
    """a reading as a role gets it (the full JSON), without the drift of the global means: a quantity an output offset
    repairs, so shown after every measurement it points at the trivial change the run sets aside. The run's own copy
    keeps it; a role computes it itself if it wants it."""
    o = json.loads((run.state / 'readings' / f'{rid}.json').read_text())
    for part in [o.get('panel') or {}] + [o.get('twin') or {}]:
        for k in PUBLIC_DROP:
            (part.get('short') or {}).pop(k, None)
    for part in [o.get('comparison') or {}, (o.get('twin') or {}).get('comparison') or {}]:
        part.pop('drift_rate', None)
    return json.dumps(o, indent=1, default=float)


PUBLIC_WHAT = {
    'original': 'the unmodified model: day-5 skill of the gate-2 variables and the one-year ensemble (the distance to the gates)'
}


def public_summary(sm):
    """the summary of a public reading as shown: day-5 RMSE of the gate-2 variables, the one-year members; no drift"""
    sm = {k: v for k, v in sm.items() if k not in PUBLIC_DROP}
    if 'rmse_mean' in sm:
        sm['day5_rmse'] = {v: r.get('20', r.get(20)) for v, r in (sm.pop('rmse_mean') or {}).items() if v in GATE2_VARS}
        sm = {'day5_rmse': sm.pop('day5_rmse'), **sm}
    return sm


def refresh(run, extra=None, only=None):
    """rebuild the read-only card directory of one role (`only`) or of all (never while that role is inside a turn)"""
    with LOCK:
        pub = {
            'public/README.md': (HERE / 'templates' / 'PUBLIC.md').read_text()
            + '\n'
            + '\n'.join(
                f"## {r['id']}: {PUBLIC_WHAT.get(r['tag'], r['what'])}\n\n```\n"
                f"{json.dumps(public_summary(r['summary']), indent=1, default=float)[:4000]}\n```\n"
                for r in run.rows('public')
            ),
            'DISTANCE.md': distance_md(run),
            'names.json': run.state / 'names.json',
        }
        for r in run.rows('public'):
            pub[f"public/readings/{r['id']}_{r['tag']}.json"] = public_reading(run, r['id'])
        sd = run.state / 'seed'
        for f in sorted(sd.rglob('*')) if sd.exists() else []:
            if f.is_file():
                pub['diagnosis/' + str(f.relative_to(sd))] = f
        b = best(run)
        if b and (run.d / 'cands' / b['name'] / 'make_candidate.py').exists():
            pub['best/make_candidate.py'] = run.d / 'cands' / b['name'] / 'make_candidate.py'
            pub['best/reading.json'] = public_reading(run, b['id'])
        cards = sorted(run.state.glob('taskcard_r*.md'), key=lambda p: int(re.findall(r'\d+', p.stem)[-1]))
        for role in [only] if only else ROLES:
            files = dict(pub)
            if cards and role != 'teacher':
                files['taskcard.md'] = cards[-1]
                sc = run.state / 'card_notes' / f"r{re.findall(r'[0-9]+', cards[-1].stem)[-1]}"
                for f in sorted(sc.rglob('*')) if sc.exists() else []:
                    if f.is_file():
                        files['teacher_notes/' + str(f.relative_to(sc))] = f
            for cf in cards if role == 'teacher' else []:
                files[f'cards/{cf.name}'] = cf
            files.update((extra or {}).get(role, {}))
            set_card(run, role, files)
            (run.d / role / 'workspace' / 'README.md').write_text(
                fill(run, (HERE / 'templates' / 'WORKSPACE.md').read_text())
            )
            st = run.d / role / 'workspace' / 'forge' / 'state'
            mine = [m for m in run.rows('measured') if m['who'] == role]
            (st / 'my_readings.md').write_text(
                '# Your requests and submissions, as the controller measured them\n\n'
                + '\n'.join(
                    f"- {m['id']} {m['kind']} `{m['name']}` round {m.get('round', '')} labels {m.get('labels')} verdict {m.get('verdict', '')} "
                    f"({str(m.get('verdict_why', ''))[:600]}): {json.dumps(m['summary'], default=float)[:2500]}"
                    for m in mine
                )
                + '\n'
            )
            for m in mine:
                if not (st / 'readings' / f"{m['id']}.json").exists():
                    (st / 'readings' / f"{m['id']}.json").write_text(public_reading(run, m['id']))


# ---------------------------------------------------------------- phases
def check_gate2_vars(run):
    """the gate-2 variables this model has (from names.json). None: the run cannot judge gate 2 and stops. Fewer than
    all ten (FourCastNet v0 has no q500): the run goes on with those it has, and run.json records which."""
    have = run.jget('names.json', {}).get('gate2_vars') or []
    if not have:
        run.ev('gate2_no_variables')
        raise SystemExit(f'the model has none of the gate-2 variables {list(GATE2_VARS)}: gate 2 cannot be judged')
    missing = [v for v in GATE2_VARS if v not in have]
    if run.cfg.get('gate2_vars') != have:
        run.cfg['gate2_vars'] = have
        run.cfg['gate2_vars_missing'] = missing
        cfg = json.loads((run.d / 'run.json').read_text())
        cfg.update(gate2_vars=have, gate2_vars_missing=missing)
        (run.d / 'run.json').write_text(json.dumps(cfg, indent=1))
        if missing:
            print(
                f'NOTE: gate 2 is judged on {len(have)} of {len(GATE2_VARS)} variables; this model has no {missing}',
                file=sys.stderr,
            )
            run.ev('gate2_variables_missing', used=have, missing=missing)


def run_threads(run, jobs):
    """run each (name, function) in its own thread and wait for all. An exception in a thread is not lost: it is
    written to the events and returned -> {name: 'error: ...'} for the jobs that raised"""
    errors = {}

    def wrap(name, fn):
        try:
            fn()
        except BaseException as ex:  # noqa: BLE001 - a thread must not die silently
            import traceback

            errors[name] = f'error: {type(ex).__name__}: {ex}'
            run.ev('thread_error', job=name, error=errors[name], traceback=traceback.format_exc()[-2000:])

    ts = [threading.Thread(target=wrap, args=(name, fn)) for name, fn in jobs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errors


def phase_baseline(run):
    c = run.cfg
    mw = run.d / 'meas_c' / 'workspace'
    if not (run.state / 'names.json').exists():
        mw.mkdir(parents=True, exist_ok=True)
        jail(run, 'meas_c', c['meas_gpus']['c'], f'{KIT} names --out /workspace/names.json', timeout_min=15)
        nm = json.loads((mw / 'names.json').read_text())
        run.jput('names.json', nm)
    check_gate2_vars(run)
    cdir = run.export / 'cache'
    if not (cdir / 'starts.json').exists():
        shutil.rmtree(mw, ignore_errors=True)
        mw.mkdir(parents=True, exist_ok=True)
        rc, _, _ = jail(run, 'meas_c', c['meas_gpus']['c'], f'{KIT} cache /workspace/cache', timeout_min=90)
        if not (mw / 'cache' / 'starts.json').exists():
            raise SystemExit(f'the cache of the unmodified model could not be built (rc={rc}); see logs/jail.log')
        shutil.rmtree(cdir, ignore_errors=True)
        shutil.move(str(mw / 'cache'), str(cdir))
        run.ev('cache_built', starts=json.loads((cdir / 'starts.json').read_text()))
    cr = run.export / 'cache_retest'  # the retest reads the same range bounds, nothing else of the cache
    if not (cr / 'blowup.json').exists():
        cr.mkdir(exist_ok=True)
        shutil.copy(cdir / 'blowup.json', cr / 'blowup.json')
    sd = c.get('seed_dir')
    if sd and not (run.state / 'seed').exists():
        shutil.copytree(sd, run.state / 'seed')
    if not run.jget('original_members.json'):
        # the unmodified model: short + rollouts in one slot, the year ensemble split over the measurement slots
        slots = list(c['meas_gpus'])
        seeds = list(range(int(c['year_members'])))
        parts = {s: [x for i, x in enumerate(seeds) if i % len(slots) == j] for j, s in enumerate(slots)}
        out = {}

        def go(slot):
            sh = parts[slot]
            if not sh and slot != 'c':
                return
            out[slot] = measure(
                run,
                slot,
                None,
                'original',
                tier='full' if slot == 'c' else 'year',
                seeds=sh,
                n_short=c['n_short'] if slot == 'c' else 0,
            )

        run_threads(run, [(f'baseline {s}', lambda s=s: go(s)) for s in slots])
        o = out.get('c') or {}
        if not o.get('ok') or o.get('error'):
            raise SystemExit(f"the unmodified model could not be measured: {o.get('error')}")
        mem = []
        for s in slots:
            mem += members_of(out.get(s) or {})
        missing = sorted(set(seeds) - {m['seed'] for m in mem})
        if missing:  # a slot failed: run its members again, one slot, before going on
            run.ev('baseline_members_missing', seeds=missing)
            r2 = measure(run, 'c', None, 'original', tier='year', seeds=missing, n_short=0)
            mem += members_of(r2)
        mem.sort(key=lambda m: m['seed'])
        if len(mem) < len(seeds):
            raise SystemExit(
                f'the unmodified model\'s ensemble is incomplete ({len(mem)} of {len(seeds)} members); see logs/measure.log'
            )
        o['panel'].setdefault('year', {})['members'] = mem
        run.jput('original_dev.json', o)
        run.jput('original_members.json', mem)
        rid = run.reading('baseline', o, who='controller', name='original')
        run.add(
            'public',
            {
                'id': rid,
                'tag': 'original',
                'what': PUBLIC_WHAT['original'],
                'summary': {
                    'rmse_mean': o['panel']['short']['rmse_mean'],
                    'year': [member_brief(run, m) for m in mem],
                    'gate3_by_family_member0': (
                        ((mem[0].get('gate3') or {}).get(c['gate3_formal']) or {}).get('max_z_by_family')
                        if mem
                        else None
                    ),
                    'seasonal_cycle_member0': (
                        ((mem[0].get('gate3') or {}).get(c['gate3_formal']) or {}).get('seasonal_cycle')
                        if mem
                        else None
                    ),
                },
            },
        )
        Ts = [member_brief(run, m)['T'] for m in mem]
        fs = [member_brief(run, m)['gate1_first'] for m in mem]
        ok = [t for t in Ts if t is not None]
        run.jput(
            'noise.json',
            {
                'T': Ts,
                'first': fs,
                'text': (
                    f"The {len(mem)} members of the unmodified model give gate-3 T = {', '.join(fmt(t) for t in Ts)} "
                    f"(spread {fmt(max(ok) - min(ok)) if ok else '—'}) and first gate-1 triggers at {', '.join(fmt(f) for f in fs)}. "
                    "A difference between two versions smaller than this spread is not a difference unless the ensembles separate."
                ),
            },
        )


def est_min(run, year):
    """estimated measurement minutes of one request: the short forecasts, plus the probe's one-year members when `year`.
    From this run's own timings (state/timing.jsonl) once there are any, else the configured defaults."""
    c = run.cfg
    T = [
        r
        for r in run.rows('timing')
        if r.get('ok')
        and not r.get('retest')
        and not r.get('twin')
        and not r.get('rollouts')
        and r.get('min') is not None
    ]
    sh = median([r['min'] for r in T if r.get('short') and not r.get('members')]) or float(c['est_short_min'])
    mem = median([r['min'] / r['members'] for r in T if r.get('members') and not r.get('short')]) or float(
        c['est_year_member_min']
    )
    return round(sh + (int(c['probe_year_members']) * mem if year else 0.0), 1)


def merge_parts(parts):
    """one request measured as several jobs, one per member of the one-year ensemble -> one result: the first job's
    (it holds the short forecasts) with the members of every job. If any job failed, the result is a failure that
    names the members it lacks (a partial ensemble is not a reading). wall_min = the minutes of all jobs together."""
    res = dict(parts[0][1])
    if len(parts) > 1:
        mem, errs = [], []
        for s, r in parts:
            mem += members_of(r)
            if r.get('error') or not r.get('ok'):
                errs.append(f"member {s}: {r.get('error')}")
        y = res.setdefault('panel', {}).setdefault('year', {})
        y['members'] = sorted(mem, key=lambda m: m.get('seed', 0))
        y['stopped_early'] = None
        if errs:
            res['year_member_errors'] = errs
            res['ok'] = False
            res['error'] = res.get('error') or f'{len(errs)} of {len(parts)} members failed: ' + '; '.join(errs)[:500]
    res['wall_min'] = round(sum(float(r.get('wall_min') or 0) for _, r in parts), 2)
    return res


def do_requests(run, role, phase, rnd=None, left=None, budget=None, slots=None):
    """measure what <workspace>/requests.json asks for. Limits: at most `left` requests, and/or `budget` measurement
    minutes (a request is admitted by its estimate, est_min, and charged the minutes it actually used). The admitted
    requests run in parallel over `slots` (default: the role's own slot); a one-year ensemble is split member by member.
    A request measured before a restart is skipped. -> (number measured, notes on the requests not measured)"""
    ws = run.d / role / 'workspace'
    c = run.cfg
    try:
        req = json.loads((ws / 'requests.json').read_text())
    except Exception as ex:
        req = None
        done = [{'error': f'requests.json is not a JSON list: {ex}'}]
    else:
        done = [] if isinstance(req, list) else [{'error': 'requests.json must be a JSON list of requests'}]
    todo, room, base = [], budget, len(run.rows('measured'))
    for q in req if isinstance(req, list) else []:
        if not isinstance(q, dict):
            done.append({'error': f'not a request: {str(q)[:100]}'})
            continue
        src = (ws / str(q.get('dir', ''))).resolve()
        kind = q.get('kind')
        if (
            ws.resolve() not in src.parents
            or kind not in ('probe', 'candidate')
            or not (src / ('probe.py' if kind == 'probe' else 'make_candidate.py')).exists()
        ):
            done.append(
                {
                    'dir': q.get('dir'),
                    'error': 'needs kind "probe" (dir with probe.py) or "candidate" (dir with make_candidate.py) inside /workspace',
                }
            )
            continue
        prior = next(
            (
                m['id']
                for m in run.rows('measured')
                if m['who'] == role and m.get('phase') == phase and m.get('dir') == str(q.get('dir'))
            ),
            None,
        )
        if prior:
            done.append(
                {
                    'dir': q.get('dir'),
                    'refused': f'already measured in this phase as {prior}; to measure a changed version, put it in a new directory',
                }
            )
            continue
        if left is not None and len(todo) >= left:
            done.append({'dir': q.get('dir'), 'refused': 'no requests left in this round'})
            continue
        e = est_min(run, bool(q.get('year')))
        if room is not None and e > room:
            done.append(
                {
                    'dir': q.get('dir'),
                    'refused': f'over the measurement budget: estimated {e} min, {round(room, 1)} min left',
                }
            )
            continue
        room = None if room is None else room - e
        seeds = list(range(int(c['probe_year_members']))) if q.get('year') else [None]
        todo.append(
            {
                'q': q,
                'src': src,
                'kind': kind,
                'est': e,
                'seeds': seeds,
                'name': f"{'t' if role == 'teacher' else role[-1]}_{phase}_{base + len(todo) + 1}",
            }
        )
    queue = [(i, s) for i, t in enumerate(todo) for s in t['seeds']]
    results = {}

    def worker(slot):
        while True:
            with LOCK:
                if not queue or (run.d / 'HALT').exists():
                    return
                i, s = queue.pop(0)
            t = todo[i]
            first = s is None or s == t['seeds'][0]
            if s is None:
                r = measure(run, slot, t['src'], t['name'], tier='short', probe=t['kind'] == 'probe')
            else:  # member s of the one-year ensemble; the first job also runs the short forecasts
                r = measure(
                    run,
                    slot,
                    t['src'],
                    t['name'] if first else f"{t['name']}_m{s}",
                    tier='year',
                    probe=t['kind'] == 'probe',
                    members=len(t['seeds']),
                    seeds=[s],
                    n_short=None if first else 0,
                    twin=first,
                )
            with LOCK:
                results[(i, s)] = r

    errors = run_threads(
        run, [(f'requests {role} slot {sl}', lambda sl=sl: worker(sl)) for sl in (slots or [SLOT[role]])]
    )
    taken = 0
    for i, t in enumerate(todo):
        parts = [(s, results.get((i, s))) for s in t['seeds']]
        if any(r is None for _, r in parts):
            why = 'the run was halted' if (run.d / 'HALT').exists() else f'a measurement worker failed: {errors}'
            done.append({'dir': t['q'].get('dir'), 'refused': f'not measured: {why}'})
            continue
        res = merge_parts(parts)
        if (run.d / 'HALT').exists() and (res.get('error') or not res.get('ok')):
            break
        row = record(
            run,
            role,
            t['kind'],
            t['name'],
            res,
            phase=phase,
            round=rnd,
            why=str(t['q'].get('why', ''))[:600],
            dir=str(t['q'].get('dir')),
            meas_min=res['wall_min'],
            est_min=t['est'],
            year_member_errors=res.get('year_member_errors'),
        )
        run.add('measured', row)
        taken += 1
        done.append(
            {
                'dir': t['q'].get('dir'),
                'reading': row['id'],
                'minutes': row['meas_min'],
                'labels': row['labels'],
                'summary': row['summary'],
            }
        )
    if done:
        (ws / 'forge' / 'state' / 'last_requests.json').write_text(json.dumps(done, indent=1, default=float))
    if not (run.d / 'HALT').exists():
        (ws / 'requests.json').unlink(missing_ok=True)
    return taken, [d for d in done if 'reading' not in d]


# ---------------------------------------------------------------- students' diagnostic measurements (cfg student_diag_min)
DIAG_STARTS = (8, 16, 32, 90)  # the start counts a skill check may use (each has its own reading of the unmodified model)


def dir_digest(src):
    """SHA-256 (16 hex) of every file in a probe or candidate directory (names and contents): the same digest = the
    same candidate or probe"""
    import hashlib

    h = hashlib.sha256()
    for f in sorted(Path(src).rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and f.name != '.candidate.pt':
            h.update(str(f.relative_to(src)).encode() + b'\0' + f.read_bytes() + b'\0')
    return h.hexdigest()[:16]


def diag_rates(run):
    """measurement minutes on this machine, from this run's own timings (configured defaults until there are any):
    per start of the short forecasts (no twin), per member of a one-year run, fixed cost of a job (model load)"""
    c = run.cfg
    T = [r for r in run.rows('timing') if r.get('ok') and not r.get('retest') and r.get('min') is not None]
    per_start = median(
        [r['min'] / r['short'] for r in T if r.get('short') and not r.get('members') and not r.get('twin') and not r.get('rollouts')]
    ) or float(c['est_short_min']) / max(1, int(c['n_short']))
    per_member = median([r['min'] / r['members'] for r in T if r.get('members') and not r.get('short')]) or float(
        c['est_year_member_min']
    )
    return {'per_start': per_start, 'per_member': per_member, 'per_step': per_member / int(c['year_steps']),
            'overhead': float(c.get('diag_overhead_min', 2.0))}


def est_diag(run, job):
    r = diag_rates(run)
    if job['check'] == 'skill':
        return round(r['overhead'] + job['starts'] * r['per_start'] * (2 if job.get('twin') else 1), 1)
    if job['check'] == 'trigger':
        return round(r['overhead'] + job['steps'] * r['per_step'], 1)
    return round(r['overhead'] + r['per_member'], 1)  # year: one member


def trigger_steps_default(run, rnd):
    """steps for a first-trigger check: past the latest first gate-1 trigger of the round's reference (25 % + 20
    steps more), at most a year; a year when the reference has no trigger"""
    firsts = [member_brief(run, m)['gate1_first'] for m in (round_ref(run, rnd).get('members') or [])]
    firsts = [f for f in firsts if f is not None]
    cap = int(run.cfg['year_steps'])
    return min(cap, int(max(firsts) * 1.25) + 20) if firsts else cap


def diag_used(run, role, rnd):
    """diagnostic minutes this student has used in round rnd: every measured request of the round, whatever its form,
    since the budget came into force (cfg diag_since, UTC; requests measured before it were under the old rules)"""
    since = run.cfg.get('diag_since') or ''
    return sum(float(m.get('meas_min') or 0) for m in run.rows('measured')
               if m['who'] == role and m.get('round') == rnd and m.get('phase') == f'repair{rnd}' and m.get('t', '') >= since)


def diag_text(run, role, rnd):
    """the request line of a student's prompt in a run with a diagnostic budget"""
    b = float(run.cfg['student_diag_min'])
    return f"{round(max(0.0, b - diag_used(run, role, rnd)))} of {round(b)} diagnostic minutes (README)"


def small_base(run, n, slot):
    """the unmodified model's short forecasts on n starts (DIAG_STARTS), measured once per run (by the controller,
    not charged to a student) -> its path; n = n_short: the baseline's own reading"""
    if n == int(run.cfg['n_short']):
        return run.state / 'original_dev.json'
    f = run.state / f'original_dev_s{n}.json'
    with LOCK:
        lk = run.__dict__.setdefault('_small_base_locks', {}).setdefault(n, threading.Lock())
    with lk:
        if not f.exists():
            r = measure(run, slot, None, f'original_s{n}', tier='short', n_short=n, base=f)
            if not r.get('ok') or r.get('error'):
                raise RuntimeError(f'the unmodified model on {n} starts could not be measured: {r.get("error")}')
            run.jput(f.name, r)
            run.ev('small_base', starts=n, minutes=r.get('wall_min'))
    return f


def do_diag_requests(run, role, rnd):
    """measure the requests.json of a student in a run with a diagnostic budget (cfg student_diag_min): each request
    is ONE check (diag_plan), admitted by its estimate against what is left of the student's budget of the round (all
    its requests together, measured minutes charged), refused BEFORE it starts when it does not fit, with cheaper
    checks that do. A reading already made for the same files and check is returned again, free. The admitted checks
    run one after the other in the student's slot; each is returned at the student's next turn.
    -> (number measured or reused, notes on the requests not measured)"""
    ws = run.d / role / 'workspace'
    phase = f'repair{rnd}'
    budget = float(run.cfg['student_diag_min'])
    try:
        req = json.loads((ws / 'requests.json').read_text())
        req = req if isinstance(req, list) else None
    except Exception:  # noqa: BLE001
        req = None
    done, taken = [], 0
    if req is None:
        done.append({'error': 'requests.json must be a JSON list of requests'})
    room = budget - diag_used(run, role, rnd)
    for q in req or []:
        if not isinstance(q, dict):
            done.append({'error': f'not a request: {str(q)[:100]}'})
            continue
        src = (ws / str(q.get('dir', ''))).resolve()
        kind = q.get('kind')
        if ws.resolve() not in src.parents or kind not in ('probe', 'candidate') or not (
            src / ('probe.py' if kind == 'probe' else 'make_candidate.py')
        ).exists():
            done.append({'dir': q.get('dir'), 'error': 'needs kind "probe" (dir with probe.py) or "candidate" (dir with make_candidate.py) inside /workspace'})
            continue
        legacy = next((m for m in run.rows('measured') if m['who'] == role and m.get('phase') == phase and m.get('ok')
                       and not m.get('diag') and m.get('dir') == str(q.get('dir'))), None)
        if legacy:  # measured with the full panel before this run had a diagnostic budget: returned, not measured again
            done.append({'dir': q.get('dir'), 'reading': legacy['id'], 'reused': True, 'summary': legacy['summary'],
                         'note': 'measured with the full panel (90 starts, twin, two members) before the diagnostic budget'})
            run.ev('diag_reused', who=role, round=rnd, reading=legacy['id'], legacy=True)
            taken += 1
            continue
        plan = diag_plan(run, role, rnd, q, src, kind)
        if plan[0] == 'refuse':
            done.append({'dir': q.get('dir'), 'refused': plan[1]})
            continue
        if plan[0] == 'reuse':
            rid, job = plan[1], plan[2]
            done.append({'dir': q.get('dir'), 'reading': rid, 'reused': True, 'check': job,
                         'summary': next(m['summary'] for m in run.rows('measured') if m['id'] == rid)})
            run.ev('diag_reused', who=role, round=rnd, reading=rid, check=job)
            taken += 1
            continue
        job = plan[1]
        e = est_diag(run, job)
        if e > room:
            done.append({'dir': q.get('dir'), 'refused': (
                f"over your diagnostic budget: this {job['check']} check is estimated at {e} min, {round(max(0.0, room), 1)} "
                f"of {round(budget)} min are left this round. Cheaper checks that fit: {diag_alternatives(run, rnd, kind, room)}")})
            run.ev('diag_refused', who=role, round=rnd, check=job, est=e, left=round(room, 1))
            continue
        name = f"{role[-1]}_{phase}_{len(run.rows('measured')) + 1}"
        slot = SLOT[role]
        if job['check'] == 'skill':
            base = small_base(run, job['starts'], slot)
            r = measure(run, slot, src, name, tier='short', probe=kind == 'probe', twin=job['twin'], n_short=job['starts'], base=base)
        elif job['check'] == 'trigger':
            r = measure(run, slot, src, name, tier='roll', probe=kind == 'probe', twin=False, n_short=0, roll_steps=job['steps'])
        else:
            r = measure(run, slot, src, name, tier='year', probe=kind == 'probe', twin=False, n_short=0,
                        members=int(run.cfg['probe_year_members']), seeds=[job['seed']])
        if (run.d / 'HALT').exists() and (r.get('error') or not r.get('ok')):
            break
        row = record(run, role, kind, name, r, phase=phase, round=rnd, why=str(q.get('why', ''))[:600],
                     dir=str(q.get('dir')), meas_min=r['wall_min'], est_min=e, diag=job)
        run.add('measured', row)
        room -= float(r['wall_min'] or 0)
        taken += 1
        done.append({'dir': q.get('dir'), 'reading': row['id'], 'minutes': row['meas_min'], 'check': job,
                     'labels': row['labels'], 'summary': row['summary']})
    (ws / 'forge' / 'state' / 'last_requests.json').write_text(json.dumps(done, indent=1, default=float))
    if not (run.d / 'HALT').exists():
        (ws / 'requests.json').unlink(missing_ok=True)
    return taken, [d for d in done if 'reading' not in d]


def diag_plan(run, role, rnd, q, src, kind):
    """one request of a student -> ('run', job) | ('reuse', reading id) | ('refuse', why). A request asks ONE check:
      skill    the short forecasts on `starts` starts (default cfg diag_starts; DIAG_STARTS), against the unmodified
               model on the same starts; with "twin": true also the constant twin (candidates only; twice the cost)
      trigger  one free run from year_start for `steps` steps (default: past the reference's latest first trigger):
               gate 1 by rule, the step of leaving the range of real data
      year     ONE member of the one-year run (no short forecasts). The next member only when the previous one has
               been returned to this student and the request says in "why_more" what it would settle.
    "year": true without "check" is a year check. The same candidate or probe (same files) with the same check and
    parameters is never measured twice in a run: its reading is returned again."""
    c = run.cfg
    check = q.get('check') or ('year' if q.get('year') else 'skill')
    if check not in ('skill', 'trigger', 'year'):
        return 'refuse', f'"check" must be "skill", "trigger" or "year", not {check!r}'
    dg = dir_digest(src)
    job = {'check': check, 'digest': dg}
    if check == 'skill':
        try:
            n = int(q.get('starts') or c.get('diag_starts', 16))
        except (TypeError, ValueError):
            n = -1
        if n not in DIAG_STARTS:
            return 'refuse', f'"starts" must be one of {list(DIAG_STARTS)}'
        job.update(starts=n, twin=bool(q.get('twin')) and kind == 'candidate')
    elif check == 'trigger':
        try:
            st = int(q.get('steps') or trigger_steps_default(run, rnd))
        except (TypeError, ValueError):
            st = -1
        if not 1 <= st <= int(c['year_steps']):
            return 'refuse', f'"steps" must be between 1 and {c["year_steps"]}'
        job.update(steps=st)
    same = lambda m, j: (m.get('diag') or {}).get('digest') == j['digest'] and all(  # noqa: E731
        (m.get('diag') or {}).get(k) == j.get(k) for k in ('check', 'starts', 'twin', 'steps', 'seed'))
    rows = [m for m in run.rows('measured') if m.get('ok') and m.get('diag')]
    if check == 'year':
        mine = sorted({m['diag']['seed'] for m in rows if m['who'] == role and same(m, {**job, 'seed': m['diag'].get('seed')})})
        nxt = next(s for s in range(len(mine) + 1) if s not in mine)
        if nxt >= int(c['probe_year_members']):
            return 'refuse', f"members {mine} of this candidate have been returned to you; no more are measured for a diagnosis"
        if nxt > 0 and len(str(q.get('why_more') or '').strip()) < 20:
            prev = next(m['id'] for m in rows if m['who'] == role and same(m, {**job, 'seed': nxt - 1}))
            return 'refuse', (f'member {nxt - 1} of this candidate is in {prev}; to ask for member {nxt}, say in "why_more" '
                              'what it would settle that the first did not')
        job.update(seed=nxt)
    prior = next((m for m in rows if same(m, job)), None)
    if prior:
        return 'reuse', prior['id'], job
    return 'run', job


def diag_alternatives(run, rnd, kind, room):
    """cheaper checks that fit in `room` minutes, for a refusal"""
    opts = [{'check': 'skill', 'starts': n} for n in DIAG_STARTS[:2]]
    opts.append({'check': 'trigger', 'steps': trigger_steps_default(run, rnd)})
    opts.append({'check': 'year'})
    fit = [f"{json.dumps(o)} ~{est_diag(run, o)} min" for o in opts if est_diag(run, o) <= room]
    return '; '.join(fit) or 'none: the diagnostic budget of this round is spent'


CARD_NOTE_SUFFIXES = ('.py', '.md', '.json', '.txt', '.sh')


def keep_notes(run, rnd):
    """copy the teacher's /workspace/notes/ (text files up to 200 kB) to state/card_notes/r<rnd>/: the students get
    them read-only with the card, so they can read and rerun what the card relies on"""
    src = run.d / 'teacher' / 'workspace' / 'notes'
    dst = run.state / 'card_notes' / f'r{rnd}'
    shutil.rmtree(dst, ignore_errors=True)
    for q in sorted(src.rglob('*')) if src.exists() else []:
        if q.is_file() and not q.is_symlink() and q.suffix in CARD_NOTE_SUFFIXES and q.stat().st_size <= 200_000:
            t = dst / q.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(q, t)


def card_turns(run, rnd):
    """how many teacher turns the card of round rnd has. Round 1 has no earlier card to fall back on: extra turns."""
    c = run.cfg
    return int(c['card_turns']) + (int(c['card_rescue_turns']) if rnd == 1 else 0)


def teacher_meas_left(run, rnd):  # teacher's measurement minutes left this round (charged by minutes actually used)
    used = sum(
        float(m.get('meas_min') or 0)
        for m in run.rows('measured')
        if m['who'] == 'teacher' and m.get('phase') == f'card{rnd}'
    )
    return max(0.0, float(run.cfg['teacher_meas_min']) - used)


def teacher_budget_text(run, rnd):
    c = run.cfg
    short_min, year_min = est_min(run, False), est_min(run, True)
    return (
        f"{round(teacher_meas_left(run, rnd))} of {c['teacher_meas_min']} minutes left this round; a short reading takes "
        f"~{short_min} min, one with \"year\": true (a one-year ensemble of {c['probe_year_members']} members) ~{year_min} min. "
        "Requests written in your last turn for this card are not measured."
    )


def students_for_teacher(run):
    """what the students did so far, for the teacher's card directory (rounds > 1)"""
    ms = [m for m in run.rows('measured') if m['who'] in STUDENTS]
    lines = ['# What the students submitted or asked for, and what the controller measured', '']
    for m in ms:  # show what each student submitted, with its feedback and challenges
        said = json.dumps(m.get('record') or m.get('why') or '', default=str)[:700]
        lines.append(
            f"- {m['id']} {m['who']} round {m.get('round')} {m['kind']} `{m['name']}` labels {m['labels']} "
            f"verdict {m.get('verdict')} ({str(m.get('verdict_why', ''))[:500]}): {said} -> "
            f"{json.dumps(m['summary'], default=float)[:2000]}"
        )
    lines += ['', '# What they addressed to you', '']
    lines += [f"- {p['who']} round {p.get('round')} {p['kind']}: {p['text']}" for p in run.rows('proposals')]
    files = {'students/readings.md': '\n'.join(lines) + '\n'}
    for m in ms:
        files[f"students/readings/{m['id']}_{m['name']}.json"] = public_reading(run, m['id'])
    return files


def settle_card(run, rnd, S, old, rc, may_stand):  # may the teacher's taskcard.md stand as this round's final task?
    """accept the teacher's taskcard.md as the card of round rnd (True), or put the reason in S['issues'] (False).
    The card is free text; it is returned only when it is missing, empty, or unchanged by the turn.
    old: the file before the turn; may_stand: the card may go unchanged (after readings it may be right as it is)"""
    f = run.d / 'teacher' / 'workspace' / 'taskcard.md'
    txt = f.read_text() if f.exists() else None
    if not (txt or '').strip() or (txt == old and not may_stand):
        S['issues'] = [
            'taskcard.md was not written or not changed'
            + (' (the turn was cut off at its time limit)' if rc == 124 else '')
        ]
        run.ev('taskcard_returned', round=rnd, issues=S['issues'])
        return False
    S['issues'] = []
    publish_card(run, rnd, txt)
    run.ev('taskcard', round=rnd, chars=len(txt), after_readings=S['read'])
    return True


def publish_card(run, rnd, txt, notes_from=None):
    """write the card of round rnd: the teacher's notes first, the Markdown file LAST (phase_card takes the Markdown
    file as the sign that the card is complete, also after a restart)"""
    if notes_from is None:
        keep_notes(run, rnd)
    else:
        dst = run.state / 'card_notes' / f'r{rnd}'
        shutil.rmtree(dst, ignore_errors=True)
        if notes_from.exists():
            shutil.copytree(notes_from, dst)
    tmp = run.state / f'taskcard_r{rnd}.md.tmp'
    tmp.write_text(txt)
    os.replace(tmp, run.state / f'taskcard_r{rnd}.md')


def phase_card(run, rnd):
    """the teacher writes the card of round rnd, in at most card_turns(run, rnd) turns. A turn ends with taskcard.md
    (free text; returned only when missing or unchanged) or with requests.json (measured, then read in the
    next turn; only while a next turn is left). -> 'ok', 'halt', a guard's reason, or 'no_card'."""
    if (run.state / f'taskcard_r{rnd}.md').exists():
        return 'ok'
    tw = run.d / 'teacher' / 'workspace'
    extra = students_for_teacher(run) if rnd > 1 else {}
    state_file = f'card_state_r{rnd}.json'  # read back this round's card-setting progress
    S = run.jget(state_file) or {
        'turns_used': 0,
        'session': None,
        'issues': [],
        'measure_next': False,
        'unread': [],
        'read': [],
        'notes': [],
        'may_stand': False,
    }
    turns = card_turns(run, rnd)
    phase = f'card{rnd}'
    slots = list(run.cfg['meas_gpus'])  # the students are idle during the card: every slot measures for the teacher

    while S['turns_used'] < turns:
        stop = guard(run)
        if stop:
            return stop

        # 1. the teacher's requests of the previous turn are measured; its next turn reads them
        if S['measure_next']:
            _, S['notes'] = do_requests(run, 'teacher', phase, rnd, budget=teacher_meas_left(run, rnd), slots=slots)
            if (run.d / 'HALT').exists():
                return 'halt'
            S['unread'] = [
                m['id']
                for m in run.rows('measured')
                if m['who'] == 'teacher' and m.get('phase') == phase and m['id'] not in S['read']
            ]
            S['measure_next'] = False
            if not S['unread']:  # nothing was measured: the teacher hears why and decides
                S['issues'] = [
                    'None of your requests was measured: '
                    + json.dumps(S['notes'], default=str)[:1500]
                    + '. Your taskcard.md may go as it is (end the turn without changing it), be changed, '
                    'or wait for new requests.'
                ]
                S['may_stand'] = True
                run.ev('requests_unmeasured', round=rnd, notes=S['notes'])
            run.jput(state_file, S)

        # 2. one teacher turn
        refresh(run, {'teacher': extra}, only='teacher')
        old = (tw / 'taskcard.md').read_text() if (tw / 'taskcard.md').exists() else None
        unread = list(S['unread'])
        name = 'card_readings' if unread else 'card_bounce' if S['issues'] else 'card'
        turns_left_after = turns - S['turns_used'] - 1
        text = prompt(
            run,
            name,
            ROUND=rnd,
            ISSUES='\n'.join(f'- {i}' for i in S['issues']),
            IDS=', '.join(unread),
            REQ_NOTES=('Not measured: ' + json.dumps(S['notes'], default=str)[:1500]) if S['notes'] else '',
            MEAS_BUDGET=teacher_budget_text(run, rnd),
            TURNS_LEFT=turns_left_after,
            FWD_BUDGET=run.cfg['forwards_per_round']['teacher'],
            FWD_USED=run.fwd_round('teacher', rnd),
        )
        rc, S['session'] = agent(run, 'teacher', text, f"card:{rnd}:{S['turns_used']}:{name}", S['session'])
        if (run.d / 'HALT').exists():
            run.jput(state_file, S)
            return 'halt'
        S['turns_used'] += 1
        S['notes'] = []
        may_stand = bool(unread) or S['may_stand']
        S['may_stand'] = False
        S['read'] += unread
        S['unread'] = []

        # 3. what the turn ended with: requests (measured if a turn is left to read them), or a card
        requests = tw / 'requests.json'
        if requests.exists():
            if turns_left_after <= 0:
                why = 'this was the last turn for the card: no turn is left to read new readings'
            elif teacher_meas_left(run, rnd) < est_min(run, False):
                why = 'no measurement minutes left in this round'
            else:
                S['measure_next'] = True
                run.jput(state_file, S)
                continue
            (tw / 'forge' / 'state' / 'last_requests.json').write_text(json.dumps({'refused': why}))
            run.ev('requests_refused', role='teacher', round=rnd, why=why)
            requests.unlink()
        if settle_card(run, rnd, S, old, rc, may_stand):
            run.jput(state_file, S)
            return 'ok'
        run.jput(state_file, S)
    return carry_card(run, rnd, S['issues'])


def carry_card(run, rnd, issues):
    """no acceptable card this round: the previous round's card stands (the students work on it against the new best
    version) and the run goes on. Round 1 has nothing to fall back on -> 'no_card'."""
    prev = run.state / f'taskcard_r{rnd - 1}.md'
    if rnd <= 1 or not prev.exists():
        run.ev('no_card', round=rnd, issues=[str(i)[:300] for i in (issues or [])[:5]])
        return 'no_card'
    reasons = '; '.join(str(i)[:200] for i in (issues or [])[:3])
    note = (
        f'The controller: no card of round {rnd} could be accepted ({reasons}). The card of round {rnd - 1} stands '
        f'for round {rnd}. Read it against the CURRENT best version (DISTANCE.md).'
    )
    txt = prev.read_text() + '\n\n---\n' + note + '\n'
    publish_card(run, rnd, txt, notes_from=run.state / 'card_notes' / f'r{rnd - 1}')
    run.ev('taskcard_carried', round=rnd, from_round=rnd - 1, issues=[str(i)[:300] for i in (issues or [])[:5]])
    return 'ok'


def verdict_of(run, res, ref, targets, g2_vs_ref):
    """is the measured candidate (res, with its one-year ensemble) kept? -> (keep, why, the judge's table).
    rules.judge against the round reference; never kept with an ensemble stopped early or incomplete."""
    mem = members_of(res)
    keep, why, table = RL.judge(
        vals(run, mem, targets),
        vals(run, ref['members'], targets),
        targets,
        run.cfg['alpha'],
        run.cfg['alpha_worse'],
        gate2=g2_vs_ref,
    )
    stopped = ((res.get('panel') or {}).get('year') or {}).get('stopped_early')
    if stopped:
        keep = False
        why += f"; stopped after {stopped['after_members']} of {stopped['of']} members: {stopped['why']}"
    elif len(mem) < int(run.cfg['year_members']):
        keep = False
        why += f'; only {len(mem)} of {run.cfg["year_members"]} members completed'
    return keep, why, table


def submit(run, role, rnd, rec, name):  # gate 2, then gate 1, then gate 3, then the comparison
    """measure one submission and judge it against the REFERENCE of its round (round_ref: the best version as it was
    when the round began) -> the recorded row, or None when the run was halted during a measurement.
      1. short forecasts + constant twin (gate 2)        -> labels, G against the reference
      2. only if no label and G is not worse than the reference's: the one-year ensemble (gates 1 and 3)
      3. rules.judge against the reference (one-year criteria, plus the gate-2 reward)
    A KEEP goes to kept.jsonl; close_round picks the next best version among the round's KEEPs."""
    slot, ws = SLOT[role], run.d / role / 'workspace'
    targets = {}  # the card names no target: every candidate is judged on the overall distance
    ref = round_ref(run, rnd)
    halted = lambda r: (run.d / 'HALT').exists() and (r.get('error') or not r.get('ok'))  # noqa: E731

    # 1. the short tier
    res = measure(run, slot, ws / 'candidate', name, tier='short')  # gate 2 short measurement
    if halted(res):
        return None
    measured_ok = bool(res.get('ok')) and not res.get('error')
    lab = labels(run, res) if measured_ok else []
    g2 = (res.get('comparison') or {}).get('gate2') or {}
    g2_ok, g2_worst = gate2_entry_ok(res), g2.get('worst_upper95')  # the formal pass of gate 2, kept for passed()
    g2_vs_ref = gate2_versus(run, res, ref['id']) if measured_ok and not lab else None
    table = None

    if not measured_ok:
        verdict, why = 'REFUSED', res.get('error')
    elif lab:
        verdict, why = 'SET_ASIDE', f'labels {lab}: measured and recorded, not a candidate for the best version'
    elif g2_vs_ref.get('issue') or g2_vs_ref.get('worse'):
        verdict = 'NOT_KEPT'
        why = (
            f"gate 2: {g2_vs_ref.get('issue') or 'worse than the reference'} (G {g2_vs_ref.get('G_new')} vs "
            f"{g2_vs_ref.get('G_best')}, lower bound of the difference {g2_vs_ref.get('lower')}): the one-year "
            "ensemble is not run"
        )
    else:
        # 2. the one-year ensemble. A candidate that may be kept for its gate-2 gain alone needs every member for
        #    the guards, so its ensemble is not stopped early.
        early_stop = not g2_vs_ref.get('better')
        res2 = measure(
            run,
            slot,
            run.d / 'cands' / name,
            name,
            tier='full',
            twin=False,
            built=True,
            n_short=0,
            targets=targets if early_stop else None,
            stop_against=ref['members'] if early_stop else None,
        )  # gates 1 and 3: one-year ensemble
        if halted(res2):
            return None
        if res2.get('ok') and not res2.get('error'):
            # one reading: the year ensemble, with the short tier's twin, accounting and gate 2
            for k in ('twin', 'twin_stats', 'digest', 'accounting', 'model_forwards'):
                if k in res:
                    res2[k] = res[k]
            short_cmp = {
                k: v
                for k, v in (res.get('comparison') or {}).items()
                if k in ('rmse_ratio', 'day5_upper95', 'drift_rate', 'gate2')
            }
            res2['comparison'] = {**(res2.get('comparison') or {}), **short_cmp}
            res2.setdefault('panel', {})['short'] = (res.get('panel') or {}).get('short')
            res = res2

            # 3. the verdict
            keep, why, table = verdict_of(run, res, ref, targets, g2_vs_ref)  # better than this round's reference?
            verdict = 'KEEP' if keep else 'NOT_KEPT'
        else:
            verdict, why = 'NOT_KEPT', f"the one-year measurement failed: {res2.get('error')}"

    said = {k: str(rec.get(k))[:700] for k in RECORD_FIELDS}
    row = record(
        run,
        role,
        'candidate',
        name,
        res,
        phase='repair',
        round=rnd,
        verdict=verdict,
        verdict_why=why,
        judge_table=table,
        reference=ref['name'],
        gate2_versus=g2_vs_ref,
        record=said,
    )
    row['labels'] = lab
    run.add('measured', row)
    if verdict == 'KEEP':
        kept = {
            'name': name,
            'who': role,
            'round': rnd,
            'id': row['id'],
            'members': members_of(res),
            'gate2_ok': g2_ok,
            'gate2_worst': g2_worst,
            'gate2_G': (g2_vs_ref or {}).get('G_new'),
            'reference': ref['name'],
            'summary_year': (row['summary'].get('year') or {}),
        }
        run.add('kept', kept)
        run.ev(
            'kept',
            name=name,
            who=role,
            round=rnd,
            reference=ref['name'],
            T=[m['T'] for m in (kept['summary_year'].get('members') or [])],
        )
    return row  # record it and return to the student loop


def mark_round_incomplete(run, rnd, errors):
    """a student's thread raised in round rnd: write state/round_status_r<rnd>.json (incomplete, which roles, why)
    before anything else, so that neither this pass nor a restart picks a winner of the round (see loop). A round
    marked incomplete stays incomplete."""
    f = f'round_status_r{rnd}.json'
    st = run.jget(f) or {'round': rnd, 'status': 'incomplete', 'failed': {}, 't': now()}
    st['failed'].update(errors)
    run.jput(f, st)
    for role, err in errors.items():  # the broken track is over: a restart does not run it again
        track = run.jget(f'track_r{rnd}_{role}.json') or {'stuck': 0}
        track['stop'] = err
        run.jput(f'track_r{rnd}_{role}.json', track)
    run.ev('round_incomplete', round=rnd, failed=errors)


def close_round(run, rnd):
    """the end of a round: of the versions kept in it (each better than the round's reference), the one that beats
    most of the others by the same rule (rules.judge with gate 2) becomes the best version; ties go to the lower median
    of the round's primary criterion, then to the earlier one. Students see it from the next round on."""
    ks = [k for k in run.rows('kept') if k.get('round') == rnd]
    if not ks:
        return None
    tg = {}
    wins = {}
    for a in ks:
        wins[a['name']] = 0
        for b in ks:
            if a is b:
                continue
            res_a = json.loads((run.state / 'readings' / f"{a['id']}.json").read_text())
            keep, _, _ = RL.judge(
                vals(run, a['members'], tg),
                vals(run, b['members'], tg),
                tg,
                run.cfg['alpha'],
                run.cfg['alpha_worse'],
                gate2=gate2_versus(run, res_a, b['id']),
            )
            wins[a['name']] += int(keep)
    prim = RL.target_criterion(tg) or RL.overall_criterion(vals(run, round_ref(run, rnd)['members'], tg))
    sign = 1 if prim in RL.LOWER else -1
    med = {k['name']: sign * (median([v.get(prim, RL.INF) for v in vals(run, k['members'], tg)]) or 0.0) for k in ks}
    order = sorted(range(len(ks)), key=lambda i: (-wins[ks[i]['name']], med[ks[i]['name']], i))
    new = ks[order[0]]
    run.jput('best.json', new)
    run.ev(
        'new_best',
        name=new['name'],
        who=new['who'],
        round=rnd,
        among=[k['name'] for k in ks],
        wins=wins,
        primary=prim,
        T=[m.get('T') for m in (new.get('summary_year') or {}).get('members') or []],
    )
    return new


def n_submitted(run, role, rnd):
    """the student's submissions in round rnd (candidates it asked to have measured as requests do not count)"""
    return len(
        [
            m
            for m in run.rows('measured')
            if m['who'] == role and m.get('round') == rnd and m['kind'] == 'candidate' and m.get('phase') == 'repair'
        ]
    )  # this student's submissions in the current round


def student_stop(run, role, rnd, track):
    """why the student's track of round rnd stops now, or None"""
    if n_submitted(run, role, rnd) >= run.cfg['repair_submissions']:
        return 'max_submissions'
    if track['stuck'] >= run.cfg['stuck']:
        return 'stuck'
    if run.fwd_round(role, rnd) >= run.cfg['forwards_per_round'][role]:  # forwards this student used in the current round
        return 'forward_budget'
    if any(x['who'] == role and x['round'] == rnd for x in run.rows('segments')):
        return 'exhausted'
    return guard(run)


def repair_track(run, role, rnd, out):
    """one student's turns in round rnd, until a stop (student_stop). Its progress is in state/track_r<rnd>_<role>.json
    (turns that led nowhere in a row, the stop), so a restart goes on where it was. -> out[role] = the stop."""
    ws = run.d / role / 'workspace'  # this student's workspace
    track_file = f'track_r{rnd}_{role}.json'
    track = run.jget(track_file) or {'stuck': 0, 'stop': None}
    feedback = ws / 'forge' / 'state'

    def save():
        run.jput(track_file, track)

    while True:
        if track['stop'] and track['stop'] != 'halt':  # this track ended before a restart
            out[role] = track['stop']
            return
        stop = student_stop(run, role, rnd, track)  # has the student reached a stop condition?
        if stop:
            out[role] = stop
            if stop != 'halt':
                track['stop'] = stop
                save()
            n_sub = n_submitted(run, role, rnd)
            run.ev('track_end', role=role, round=rnd, stop=stop, submissions=n_sub, forwards=run.fwd_round(role, rnd))
            return  # if so, log the event and return

        it = (
            len(
                [
                    e
                    for e in run.rows('events')
                    if e['event'] == 'agent_turn'
                    and e['role'] == role
                    and str(e['prompt']).startswith(f'repair:{rnd}:')
                ]
            )
            + 1
        )  # current iteration number
        done_f = run.state / f'turn_done_{role}'  # marker: the student's turn finished
        pend = run.state / f'pending_submission_{role}'  # a submission the student has not completed yet (names etc.)
        n_req = len(
            [
                m
                for m in run.rows('measured')
                if m['who'] == role and m.get('round') == rnd and m.get('phase') == f'repair{rnd}'
            ]
        )  # this student's requests in the current round
        resumed = (pend.exists() or done_f.exists()) and (
            (ws / 'record.json').exists() or (ws / 'requests.json').exists()
        )
        if resumed:  # a turn that ended before a restart: act on what it left
            rc = 0
            done_f.unlink(missing_ok=True)  # clear the turn-finished marker
        else:
            refresh(run, only=role)  # refresh the student's task card
            (ws / 'record.json').unlink(missing_ok=True)
            n_sub = n_submitted(run, role, rnd)
            text = prompt(
                run,
                'repair',
                ROUND=rnd,
                ITER=it,
                SUB_LEFT=run.cfg['repair_submissions'] - n_sub,
                SUB_CAP=run.cfg['repair_submissions'],
                REQ_LEFT=diag_text(run, role, rnd) if run.cfg.get('student_diag_min') else run.cfg['student_requests'] - n_req,
                FWD_BUDGET=run.cfg['forwards_per_round'][role],
                FWD_USED=run.fwd_round(role, rnd),
            )
            rc, _ = agent(run, role, text, f'repair:{rnd}:{it}')  # start the student process
            if (run.d / 'HALT').exists():
                if rc in (0, 124) and ((ws / 'record.json').exists() or (ws / 'requests.json').exists()):
                    done_f.write_text(now())
                out[role] = 'halt'
                return

        has_record, has_requests = (ws / 'record.json').exists(), (ws / 'requests.json').exists()
        if has_record and has_requests:  # a turn ends in ONE way: the submission goes, the requests are not measured
            (ws / 'requests.json').unlink()
            (feedback / 'last_requests.json').write_text(
                json.dumps(
                    {
                        'refused': 'not measured: the turn ended with record.json AND requests.json; a turn ends in ONE way, '
                        'and the submission was taken'
                    }
                )
            )
            run.ev('requests_refused', role=role, round=rnd, why='record.json and requests.json in the same turn')
        elif has_requests and run.cfg.get('student_diag_min'):  # a diagnostic budget in minutes (do_diag_requests)
            taken, _ = do_diag_requests(run, role, rnd)
            if (run.d / 'HALT').exists():
                out[role] = 'halt'
                return
            track['stuck'] = 0 if taken else track['stuck'] + 1
            save()
            continue
        elif has_requests:  # the student made requests but no submission
            if n_req < run.cfg['student_requests']:  # fewer requests than the maximum
                taken, _ = do_requests(run, role, f'repair{rnd}', rnd, left=run.cfg['student_requests'] - n_req)
                if (run.d / 'HALT').exists():  # run halted during student measurement
                    out[role] = 'halt'
                    return
            else:  # at or above the maximum: refuse further requests
                (ws / 'requests.json').unlink()
                (feedback / 'last_requests.json').write_text(json.dumps({'refused': 'no requests left in this round'}))
                taken = 0
            track['stuck'] = 0 if taken else track['stuck'] + 1  # a turn whose requests were all refused led nowhere
            save()
            continue

        try:  # read the student's submission record
            rec = json.loads((ws / 'record.json').read_text())
            rec = rec if isinstance(rec, dict) else {}
        except Exception:
            rec = {}
        for k in ('to_teacher',):  # log any challenge, proposal or scope request to the teacher
            if rec.get(k):
                run.add(
                    'proposals',
                    {'t': now(), 'who': role, 'round': rnd, 'kind': k, 'text': json.dumps(rec[k], default=str)[:2500]},
                )
        if rec.get('exhausted'):
            run.add('segments', {'who': role, 'round': rnd, 'stop': 'exhausted', 'reason': str(rec['exhausted'])[:600]})
            continue
        missing = [k for k in RECORD_FIELDS if not rec.get(k)]
        if missing or not (ws / 'candidate' / 'make_candidate.py').exists():
            track['stuck'] += 1
            save()
            run.ev(
                'iteration',
                role=role,
                round=rnd,
                iter=it,
                verdict='RETURNED' if rec else 'NO_RECORD',
                missing=missing,
                cut=rc == 124,
            )
            (feedback / 'last_result.json').write_text(
                json.dumps({'returned_unmeasured': f'record.json lacks {missing}'})
            )
            continue

        n_sub = n_submitted(run, role, rnd)
        name = pend.read_text().strip() if pend.exists() else f"S{role[-1]}{rnd}_{n_sub + 1:02d}"
        (run.state / 'expectations').mkdir(exist_ok=True)
        (run.state / 'expectations' / f'{name}.json').write_text(json.dumps({'t': now(), **rec}, default=str))
        pend.write_text(name)
        row = submit(run, role, rnd, rec, name)  # if the material is complete, submit the candidate and record the result
        if row is None:
            out[role] = 'halt'
            return
        pend.unlink(missing_ok=True)
        (ws / 'record.json').unlink(missing_ok=True)
        (feedback / 'last_result.json').write_text(json.dumps(row, indent=1, default=float))
        track['stuck'] = 0 if row['verdict'] != 'REFUSED' else track['stuck'] + 1
        save()
        run.ev(
            'iteration',
            role=role,
            round=rnd,
            iter=it,
            verdict=row['verdict'],
            name=name,
            labels=row['labels'],
            why=str(row.get('verdict_why'))[:300],
        )


def passed(run):
    """THE GOAL: the best version passes all three gates in every member of its one-year ensemble"""
    b = best(run)
    if not b or not b.get('members'):
        return False
    crit = None
    for m in b['members']:
        crit = ((m.get('gate3') or {}).get(run.cfg['gate3_formal']) or {}).get('critical_T') or crit
    return crit is not None and RL.passes(vals(run, b['members'], {}), crit, bool(b.get('gate2_ok')))


def seed_check(expected, summ):
    """does a retest result hold every expected member exactly once? summ: summary(run, result).
    -> {'complete', 'expected', 'got', 'missing', 'duplicated', 'unexpected', 'no_seed', 'error'}. Order does not
    matter. A member without a seed field, a missing, duplicated or unexpected seed, or a measurement error makes it
    incomplete. (Complete is about the measurement only, not whether the version passes the gates.)"""
    members = ((summ or {}).get('year') or {}).get('members') or []
    got = [m.get('seed') for m in members]
    seeds = [s for s in got if s is not None]
    counts = {s: seeds.count(s) for s in set(seeds)}
    out = {
        'expected': sorted(expected),
        'got': got,
        'missing': sorted(s for s in expected if s not in counts),
        'duplicated': sorted(s for s, n in counts.items() if n > 1),
        'unexpected': sorted(s for s in counts if s not in expected),
        'no_seed': len(got) - len(seeds),
        'error': (summ or {}).get('error') if summ else 'not measured',
    }
    out['complete'] = not (out['missing'] or out['duplicated'] or out['unexpected'] or out['no_seed'] or out['error'])
    return out


def retest_status_text(status):
    """one paragraph for the report: whether every version's retest holds its expected members, and what differs"""
    if not status:
        return 'Not run.'
    if status.get('complete'):
        return 'Complete: every version has each expected member exactly once.'
    lines = ['INCOMPLETE (the measurement, not the gates):']
    for name in status.get('failed') or []:
        chk = (status.get('versions') or {}).get(name) or {}
        what = [f'{k} {chk[k]}' for k in ('missing', 'duplicated', 'unexpected') if chk.get(k)]
        if chk.get('no_seed'):
            what.append(f"{chk['no_seed']} member(s) without a seed")
        if chk.get('error'):
            what.append(f"error: {str(chk['error'])[:200]}")
        lines.append(f"- {name}: expected seeds {chk.get('expected')}, got {chk.get('got')}; " + '; '.join(what))
    return '\n'.join(lines)


def phase_final(run, stop):
    b = best(run)
    run.jput(
        'freeze.json',
        {
            't': now(),
            'stop': stop,
            'best': {k: b[k] for k in ('name', 'who', 'round', 'id')} if b else None,
            'passed_dev': passed(run),
        },
    )
    run.ev('freeze', stop=stop, best=b['name'] if b else None, passed_dev=passed(run))
    res = run.jget('retest.json', {})
    if not run.cfg['skip_retest']:
        # the unmodified model first (the other two are compared with it), then the best version and its matched random
        # control in parallel. Each result is written as soon as it is done; after a restart only the missing or failed
        # ones run again.
        jobs = [('original', None, None, False)]
        if b:
            src = run.d / 'cands' / b['name']
            jobs += [(b['name'], src, None, True), (b['name'] + '_random', src, 1, True)]
        slots = list(run.cfg['meas_gpus'])
        expected = list(range(int(run.cfg['retest_members'])))  # the kit runs members 0 .. retest_members-1

        def done(name):
            return seed_check(expected, res.get(name))['complete']

        def go(i, job):
            name, src, randomize, built = job
            if done(name):
                return
            r = measure(
                run,
                slots[i % len(slots)],
                src,
                name + '_retest',
                tier='year',
                retest=True,
                randomize=randomize,
                built=built,
            )
            if name == 'original' and r.get('ok') and not r.get('error'):
                run.jput('original_retest.json', r)
            run.reading('retest', r, who='controller', name=name)
            with LOCK:
                res[name] = summary(run, r)
                run.jput('retest.json', res)

        go(0, jobs[0])
        errors = run_threads(
            run, [(f'retest {j[0]}', lambda i=i, j=j: go(i, j)) for i, j in enumerate(jobs[1:], start=1)]
        )
        per_version = {j[0]: seed_check(expected, res.get(j[0])) for j in jobs}
        failed = [name for name, chk in per_version.items() if not chk['complete']]
        run.jput(
            'retest_status.json',
            {'complete': not failed, 'failed': failed, 'versions': per_version, 'thread_errors': errors},
        )
        if failed:
            run.ev('retest_incomplete', failed={n: per_version[n] for n in failed})
    sp, miss = run.spend()
    L = [
        f"# Report of run {run.d.name} (model {run.cfg['model']})",
        '',
        f'- stop: {stop}; finished {now()}',
        f"- THE GOAL: the free-running model passes the three gates. Reached on the development year: {passed(run)}",
        f"- spend of this run: {sp:.2f} (requests without a cost header: {miss}); forwards: controller {json.dumps(run.jget('ledger.json', {}))}, "
        'roles ' + json.dumps({r: run.fwd_total(r) for r in ROLES}),
        f"- seed material: {'yes (' + str(run.cfg.get('seed_dir')) + ')' if run.cfg.get('seed_dir') else 'none'}",
        '',
        distance_md(run),
        '',
        f"## Retest ({run.cfg['retest_year']}, controller only, from the built files)",
        '',
        retest_status_text(run.jget('retest_status.json')),
        '',
        '```',
        json.dumps(res, indent=1, default=float)[:8000],
        '```',
        '',
        '## Everything measured',
        '',
    ]
    L += [
        f"- {m['id']} {m['who']} {m['kind']} `{m['name']}` round {m.get('round', '')} labels {m['labels']} verdict {m.get('verdict', '')} "
        f"({str(m.get('verdict_why', ''))[:400]}): {json.dumps(m['summary'], default=float)[:1500]}"
        for m in run.rows('measured')
    ]
    (run.d / 'REPORT.md').write_text('\n'.join(L) + '\n')


def loop(run):
    if not run.cfg.get('dry'):
        fetch_prices(run)
    with LOCK:
        holders_start(run)  # cfg gpu_hold: hold the spare memory of this run's cards while it runs
    for role in ROLES:  # set up the roles
        make_role(run, role)
        ensure_proxy(run, role)
    C = run.ctl()  # run state (phase, round, ...) kept in one dict
    run.ev('loop_start', phase=C['phase'], round=C.get('rnd'), cfg=run.cfg)
    if C['phase'] == 'baseline':
        phase_baseline(run)
        C = run.ctl(phase='card', rnd=1)
    stop = C.get('stop')
    while C['phase'] in ('card', 'repair'):
        rnd = C['rnd']
        fr = run.jget('fwd_at_round.json', {})  # forwards used so far
        if str(rnd) not in fr:  # record the forward count at the start of this round
            fr[str(rnd)] = {r: run.fwd_total(r) for r in ROLES}
            run.jput('fwd_at_round.json', fr)
        if C['phase'] == 'card':
            r = phase_card(run, rnd)
            if r == 'halt':
                return run.ev('halted')  # phase_card asked to halt: log the event and return
            if r != 'ok':
                stop = r
                break
            C = run.ctl(phase='repair')
        round_ref(run, rnd)  # fixed now, before either student starts; read back unchanged after a restart
        outs = {}
        errors = run_threads(
            run, [(role, lambda role=role: repair_track(run, role, rnd, outs)) for role in STUDENTS]
        )  # one thread per student: repair_track(run, role, rnd, outs)
        for role, err in errors.items():  # a student whose thread raised: its track ended with that error
            outs[role] = err
            run.ev('track_end', role=role, round=rnd, stop=err)
        if errors:
            mark_round_incomplete(run, rnd, errors)
        if 'halt' in outs.values():
            return run.ev('halted')
        if not any(r['round'] == rnd for r in run.rows('rounds')):  # a restart after the round was closed: not again
            incomplete = run.jget(f'round_status_r{rnd}.json')
            if incomplete:
                # a student's track broke: the round is not a fair contest, so no winner is chosen. The best
                # version stays the round's reference; what was measured and kept stays on record.
                run.ev('round_not_closed', round=rnd, why='incomplete', failed=incomplete['failed'])
            else:
                close_round(run, rnd)  # choose the new best among this round's kept versions; students see it next round
            b = best(run)  # the current best model
            run.add(
                'rounds',
                {
                    't': now(),
                    'round': rnd,
                    'status': 'incomplete' if incomplete else 'complete',
                    'failed': (incomplete or {}).get('failed'),
                    'stops': outs,
                    'best_after': b['name'] if b else None,
                    'passed_dev': passed(run),
                },
            )  # round status: time, round, stop reason, best model, development-year pass
            run.ev(
                'round_end',
                round=rnd,
                stops=outs,
                best=b['name'] if b else None,
                passed_dev=passed(run),
                status='incomplete' if incomplete else 'complete',
            )  # round-end event: round, stop reason, best model, development-year pass
        hard = next(
            (x for x in outs.values() if x in ('deadline', 'disk', 'spend')), None
        )  # hard stop conditions: deadline, low disk, spend limit
        if passed(run) or hard or rnd >= run.cfg['max_rounds'] or run.left_min() < run.cfg['round_min_left_min']:
            stop = (
                'passed' if passed(run) else hard or ('max_rounds' if rnd >= run.cfg['max_rounds'] else 'time')
            )  # stop reason: 'passed' if the development year passed, else the hard stop, else max rounds reached or not
            break
        C = run.ctl(phase='card', rnd=rnd + 1)
    run.ctl(phase='final', stop=stop)
    phase_final(run, stop)
    for role in ROLES:
        pid = run.d / role / 'proxy.pid'
        if pid.exists():
            subprocess.run(['kill', pid.read_text().strip()], check=False)
    run.ctl(phase='done')
    run.ev('done', stop=stop)
    (run.d / 'run.done').write_text(now())


def start(a):
    mc = json.loads(Path(a.machine).read_text())
    rc = json.loads(Path(a.run_config).read_text()) if a.run_config else {}
    cfg = dict(DEFAULTS)
    cfg.update(rc)
    for kv in a.set or []:
        k, v = kv.split('=', 1)
        cfg[k] = json.loads(v)
    if not cfg.get('teacher_model') or not cfg.get('student_model'):
        sys.exit('teacher_model and student_model must be set in the run config')
    run = Path(mc['runs_root']) / a.run_id
    if run.exists():
        sys.exit(f'{run} exists; refusing to overwrite')
    exp = Path(mc['exports_root']) / cfg['model']
    man = json.loads((exp / 'manifest.json').read_text())
    import export as EX

    mine = EX.code_digest(None)
    stale = [
        t for t in ('dev', 'retest') if not (exp / t / 'anneal').exists() or EX.code_digest(exp / t) != mine
    ]
    if stale:
        sys.exit(
            f'the jail code in {exp}/{stale} differs from this controller\'s ({HERE}): refresh it first with\n'
            f'  python {HERE / "export.py"} --machine {a.machine} --model {cfg["model"]} --code-only'
        )
    (run / 'logs').mkdir(parents=True)
    # the code this run measures with and gives its roles, fixed now: a read-only copy per tree, by digest
    snaps = {}
    for t in ('dev', 'retest'):
        dg, path = CS.snapshot(exp / t, Path(mc['exports_root']) / 'code-snapshots')
        if dg != mine:
            sys.exit(f'the code of {exp / t} changed while the run started ({dg[:12]} != {mine[:12]}): start again')
        snaps[t] = str(path)
    cfg.update(
        run_id=a.run_id,
        code_snapshots=snaps,
        dry=bool(a.dry or cfg.get('dry')),
        created=now(),
        deadline=time.time() + float(cfg['hours']) * 3600,
        machine_file=str(Path(a.machine).resolve()),
        export_dir=str(exp),
        export_built=man['built'],
        code_dir=str(HERE),
        code_digest=mine,  # SHA-256 of the jail code (export.code_digest): which code produced this run's numbers
    )
    (run / 'run.json').write_text(json.dumps(cfg, indent=1))
    # a dry run (scripted roles) is driven by tests/dry_loop.py: the same loop, with the test's own verdict hook
    script = HERE / 'tests' / 'dry_loop.py' if cfg['dry'] else HERE / 'controller.py'
    p = subprocess.Popen(
        ['nohup', mc['python_host'], '-u', str(script), 'loop', '--run-dir', str(run)],
        stdout=open(run / 'run.out', 'w'),
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(a.run_id, p.pid)


def process_table():
    """{pid: (parent pid, argv)} of every process, from /proc"""
    table = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            stat = (p / 'stat').read_text()
            argv = (p / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        ppid = int(stat.rsplit(')', 1)[1].split()[1])  # the name in "(...)" may hold spaces
        table[int(p.name)] = (ppid, [x for x in argv if x])
    return table


def argv_option(argv, option):
    """the value after `option` in argv, or None"""
    return argv[argv.index(option) + 1] if option in argv[:-1] else None


def processes_of_run(run_dir, table):
    """the processes of ONE run: its controller (named in run.pid, and checked: `controller.py loop --run-dir` with
    exactly this run directory), everything started under it, and its roles' LLM proxies (each named in
    <role>/proxy.pid, checked the same way). Nothing is matched by a substring of a command line."""
    run_dir = Path(run_dir).resolve()
    same = lambda p: p is not None and Path(p).resolve() == run_dir  # noqa: E731
    found = set()
    pid_file = run_dir / 'run.pid'
    pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
    if pid in table:
        argv = table[pid][1]
        if 'loop' in argv and same(argv_option(argv, '--run-dir')):
            found.add(pid)
            children = {}
            for p, (ppid, _) in table.items():
                children.setdefault(ppid, []).append(p)
            todo = [pid]
            while todo:
                for child in children.get(todo.pop(), []):
                    found.add(child)
                    todo.append(child)
    for role in ROLES:
        f = run_dir / role / 'proxy.pid'
        p = int(f.read_text().strip()) if f.exists() else None
        if p in table:
            argv = table[p][1]
            rd = argv_option(argv, '--run-dir')
            if any(x.endswith('proxy.py') for x in argv) and rd is not None and Path(rd).resolve() == run_dir / role:
                found.add(p)
    found.discard(os.getpid())
    return sorted(found)


def halt(a):
    """stop one run: write HALT (the controller stops at its next check), then signal the run's own processes"""
    run = Path(a.run_dir).resolve()
    (run / 'HALT').write_text(now())
    hit = processes_of_run(run, process_table())
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in hit:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        time.sleep(3)
    print('halted; processes signalled:', len(hit))


def status(a):
    run = Run(a.run_dir)
    C = run.ctl()
    b = best(run)
    print(
        json.dumps(
            {
                'phase': C.get('phase'),
                'round': C.get('rnd'),
                'left_min': round(run.left_min()),
                'spend': run.spend(),
                'best': b['name'] if b else None,
                'measured': len(run.rows('measured')),
            },
            default=float,
        )
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('start')
    s.add_argument('--machine', required=True)
    s.add_argument('--run-config', default='')
    s.add_argument('--run-id', required=True)
    s.add_argument('--dry', action='store_true')
    s.add_argument('--set', nargs='*')
    for n in ('loop', 'halt', 'status'):
        q = sub.add_parser(n)
        q.add_argument('--run-dir', required=True)
        q.add_argument('--machine', default='')
    a = ap.parse_args()
    if a.cmd == 'start':
        return start(a)
    if a.cmd == 'halt':
        return halt(a)
    if a.cmd == 'status':
        return status(a)
    run = Run(a.run_dir, a.machine or None)
    (run.d / 'HALT').unlink(missing_ok=True)
    (run.d / 'run.pid').write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        loop(run)
    except BaseException as e:
        run.ev('crash', error=f'{type(e).__name__}: {e}')
        raise


if __name__ == '__main__':
    main()
