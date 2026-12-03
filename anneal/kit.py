"""THE KIT: the model, the data, the candidate format and the measurement panel. One implementation for every role
inside its jail and for the controller's measurements (also run in a jail). The model is chosen by the export
(/llma/anneal/kit_env.json, written by export.py); every model is reached through its adapter (adapters/<name>.py).

The goal of everything here: the free-running model comes closer to the three gates (the prompt states them).
  --year START                 one free run of a year from START: gate 1 by rule, the gate-3 T, the leading items
  --year-members N             N such runs: the analysis + N - 1 starts changed by one part in a million. ONE year alone
                               is one draw: versions are compared by their ensembles (rules.py).
  --twin                       the candidate's CONSTANT TWIN (see twin_field): a candidate is credited only with what it
                               does beyond a state-independent output offset.
M.orig_state(start, k) reads the unmodified model's free-run states from /cache without spending forwards
(k in CACHE_STEPS).

  python kit.py sites | names | build CAND | check CAND | cache OUT
  python kit.py panel (CAND | --original | --probe DIR) [--short N] [--rollouts S1,S2 --steps N] [--twin]
                      [--year START [--year-members N] [--stop-against FILE]] [--randomize SEED] [--built]
                      [--compare ORIG.json] [--out OUT.json]
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LLMA = Path(os.environ.get('LLMA_ROOT', '/llma'))
os.environ['LLMA_ROOT'] = str(LLMA)
ENVF = HERE / 'kit_env.json'
KENV = json.loads(ENVF.read_text()) if ENVF.exists() else {}
for k, v in {'ANNEAL_MODEL': KENV.get('model'), 'ANNEAL_IC': KENV.get('ic'), 'ANNEAL_W100': KENV.get('w100'),
             'ANNEAL_FRAMES': KENV.get('frames'), 'ANNEAL_BASE': KENV.get('base')}.items():
    if v and not os.environ.get(k):
        os.environ[k] = str(v) if k == 'ANNEAL_MODEL' or str(v).startswith('/') else str(LLMA / v)      # relative to the tree
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('EARTH2STUDIO_CACHE', '/tmp/earth2studio')
sys.path[:0] = [str(LLMA / 'waterlevel' / 'code' / 'modelside'), str(LLMA / 'waterlevel' / 'code'), str(LLMA / 'models')]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import model_base as MB  # noqa: E402
import rules as RL  # noqa: E402
from model_base import H6, tparse, tstr  # noqa: E402

SHORT_LEADS = (1, 4, 8, 12, 20)                      # steps: 6 h, days 1, 2, 3, 5 (gate 2 is judged at day 5)
# GATE 2: the ten variables of the published evaluations of Pangu-Weather (Bi et al., Nature 2023, Fig. 2), which hold
# those of FourCastNet and SFNO; every one the model has must stay within the tolerance at day 5 (rules.gate2_entry).
GATE2_VARS = ('z500', 'z850', 't500', 't850', 'q500', 'u500', 'v500', 't2m', 'u10', 'v10')
SKILL_VARS = GATE2_VARS + ('msl',)                   # read; msl is reported, not judged
CACHE_STEPS = (1, 4, 8, 20)
TWIN_STEPS = (0, 8, 20)
SNAP = (20, 40, 80, 120)
MEMBER_EPS = 1e-6
BLOWUP_MIN, BLOWUP_FACTOR = 12.0, 1.5     # a state has left the range of real data where a normalized value exceeds
STOP_AFTER_LEAVE = 40                     # max(BLOWUP_MIN, BLOWUP_FACTOR x the largest |normalized value| of ERA5 itself
                                          # in that channel over the development analyses sampled by `kit.py cache`)


def adapter():
    import adapters
    return adapters.get(os.environ.get('ANNEAL_MODEL', 'sfno'))


def Model(dev='cuda:0'):
    return MB.Model(adapter(), dev)


class Tools:
    """handed to make(M, tools) and to probes"""

    def __init__(self, M):
        self.M, self.channels = M, M.channels
        self.times, self.pairs, self.state = M.times, M.pairs, M.state

    def panel(self):
        return Panel(self.M)

    def era5(self, t):
        """ERA5 on the 1.5 deg scorecard grid at time t: [20, 121, 240], scorecard channel order"""
        return Panel(self.M).S.era5(tparse(t))


# ---------------------------------------------------------------- the measurement panel
class Panel:
    """Readings of a model against ERA5 on the 1.5 deg scorecard grid.
      short    N starts spread over the development years, to day 5: per start the MSE of the gate-2 variables (and
               msl) at steps 1, 4, 8, 12, 20 (6 h, days 1, 2, 3, 5); global-mean differences to ERA5 and their drift
               rate per step
      rollout  a free run from a start: every gate-1 rule's first trigger, the step of leaving the range of real data
      year     a free run of a year: gate 1 (formal, and over above-ground cells), gate 3 (v3 and v4), leading items"""

    def __init__(self, M):
        import score
        self.M = M
        A = M.A
        self.S = score.Score(M.channels, A.lat, A.lon, M.dev, A.name, KENV.get('thr_year_map'))
        self.CH20 = score.CH20
        self.prov = self.S.prov
        self.drift = [c for c in score.DRIFT_VARS if c in self.prov]
        self.f20 = np.zeros((0, 20, 121, 240), np.float32)

    def to15(self, x):
        return self.S.to15(x)

    def era5(self, t):
        return self.S.era5(tparse(t))

    def bounds(self):
        if not hasattr(self, '_bounds'):
            f = Path(os.environ.get('ANNEAL_CACHE', '/cache')) / 'blowup.json'
            b = json.loads(f.read_text())['bound'] if f.exists() else [BLOWUP_MIN] * len(self.M.channels)
            self._bounds = torch.tensor(b, dtype=torch.float32, device=self.M.dev)
        return self._bounds

    def leave_of(self, x, k):
        """None while every normalized value is within its channel's bound (blowup.json); else where the run left
        the range of real data"""
        z = self.M.A.normalized(x)[0]
        m = z.abs().amax((1, 2))
        over = m / self.bounds()
        if float(over.max()) <= 1.0:
            return None
        c = int(over.argmax())
        i = int(z[c].abs().argmax())
        W = z.shape[-1]
        lat = self.M.A.lat
        return {'step': int(k), 'channel': self.M.channels[c], 'max_normalized': round(float(m[c]), 1),
                'lat': round(float(lat[i // W]), 2), 'lon': round(float(self.M.A.lon[i % W]), 2), 'bound': round(float(self.bounds()[c]), 1)}

    def short_starts(self, n):
        """n starts spread evenly (in time order) over the analyses whose ERA5 verification exists to the last lead;
        never the same start twice (fewer than n when there are fewer)"""
        p = self.M.pairs() or self.M.times()
        p = [t for t in p if self.era5(t + max(SHORT_LEADS) * H6) is not None]
        if n <= 1 or len(p) <= 1:
            return p[:max(1, n)] if p else []
        return sorted({p[int(round(i * (len(p) - 1) / (n - 1)))] for i in range(n)})

    def skill_vars(self):
        """the skill variables this model has (gate 2: the ones among GATE2_VARS)"""
        have = set(self.prov) | set(self.S.extra)
        return [c for c in SKILL_VARS if c in have]

    def short(self, n_starts=12, steps=20, part=None):
        """N starts over the development years, free runs to day 7: per start and lead the area-weighted MSE of every
        skill variable (gate 2), the drift of the global means over the first 20 steps, the day-5 fields (twin).
        part=(k, K): only starts k, k+K, k+2K, ... of the N (one share of a reading split over K cards). Each start is
        run alone, so a share holds exactly the numbers the whole reading has for its starts; merge_short joins the
        K shares into the whole reading."""
        M, starts = self.M, self.short_starts(n_starts)
        if part is not None:
            starts = starts[int(part[0])::int(part[1])]
        sv = self.skill_vars()
        last = max(steps, max(SHORT_LEADS))
        mse = np.full((len(starts), len(SHORT_LEADS), len(sv)), np.nan)
        gm = np.full((len(starts), steps + 1, len(self.drift)), np.nan)
        self.f20 = np.full((len(starts), 20, 121, 240), np.nan, np.float32)
        failed = []
        for i, t0 in enumerate(starts):
            x = M.state(t0)
            for k in range(last + 1):
                if k:
                    x = M.step(x, t0 + (k - 1) * H6)
                    if not bool(torch.isfinite(x).all()):
                        failed.append({'start': tstr(t0), 'step': k})
                        break
                if k > steps and k not in SHORT_LEADS:
                    continue
                f, e = self.to15(x), self.era5(t0 + k * H6)
                if k <= steps:
                    gm[i, k] = [self.S.gmean(f, c) - self.S.gmean(e, c) for c in self.drift]
                if k == 20:
                    self.f20[i] = f
                if k in SHORT_LEADS:
                    fx, ex = self.S.extra15(x), self.S.era5_extra(t0 + k * H6)
                    row = []
                    for c in sv:
                        if c in self.CH20:
                            d = f[self.CH20.index(c)].astype(np.float64) - e[self.CH20.index(c)]
                        else:
                            d = fx[c].astype(np.float64) - ex[c] if c in ex else np.full((121, 240), np.nan)
                        row.append(self.S_area(d ** 2))
                    mse[i, SHORT_LEADS.index(k)] = row
        out = short_summary([tstr(t) for t in starts], sv, list(self.drift), mse, gm, failed, steps)
        if part is not None:
            out['part'] = [int(part[0]), int(part[1])]
            out['gm'] = gm.tolist()          # what merge_short needs to rebuild the whole reading's means exactly
        return out

    @staticmethod
    def S_area(a):
        import stats
        return stats.area_mean(a)

    def trajectory(self, start, nsteps, seed=0, full_year=False):
        """one free run from start (member `seed`): the scorecard traces, the 1.5 deg fields when full_year, the spectra"""
        M, t0 = self.M, tparse(start)
        times = [t0 + k * H6 for k in range(int(nsteps))]
        tr = self.S.new_trace(len(times), t0.year)
        X = np.full((len(times), 20, 121, 240), np.nan, np.float32) if full_year else None
        spec = {f'{h}_{p}': np.full((12, 721), np.nan) for h in ('NH', 'SH') for p in (500, 850)}
        x = M.state(t0)
        if seed:
            g_ = torch.Generator().manual_seed(int(seed))
            x = x * (1 + MEMBER_EPS * torch.randn(x.shape, generator=g_).to(x.device))
        finite, n, leave, snap = True, len(times), None, {}
        for k, t in enumerate(times):
            if k:
                x = M.step(x, t - H6)
            if not bool(torch.isfinite(x).all()):
                finite, n = False, k
                break
            if k and leave is None:
                leave = self.leave_of(x, k)
            if leave is not None and k >= leave['step'] + STOP_AFTER_LEAVE:
                n = k
                break
            f = self.to15(x)
            if X is not None:
                X[k] = f
            self.S.add_step(tr, k, f, t)
            if k in SNAP:
                e = self.era5(t)
                if e is not None:
                    snap[str(k)] = {c: self.S.gmean(f, c) - self.S.gmean(e, c) for c in self.drift}
            if full_year and t.day == 15 and t.hour == 0:
                for kk, v in self.S.spectra_of(x).items():
                    spec[kk][t.month - 1] = v
        return times, tr, X, spec, finite, n, leave, snap

    def rollout(self, start, nsteps=120):
        times, tr, _, _, finite, n, leave, snap = self.trajectory(start, nsteps + 1)
        months = np.array([t.month - 1 for t in times])
        g1 = self.S.gate1(tr, months, n, finite, times[0].year)
        return {'start': start, 'steps_run': int(n - 1), 'nonfinite_step': None if finite else n, 'leave': leave, 'snap': snap,
                'gate1_first_step_by_rule': g1['first_step_by_rule'], 'first_any_rule': g1['first_step'], 'n_rules_triggered': g1['n_rules_triggered']}

    def year(self, start, nsteps=1460, seed=0):
        """THE DISTANCE TO THE GATES of one member: its free run, then its scoring"""
        return self.score_member(start, seed, self.year_run(start, nsteps, seed))

    def year_run(self, start, nsteps=1460, seed=0):
        """the GPU part of a member: the free run of a year (the fields on the scorecard grid, the gate-1 traces)"""
        return self.trajectory(start, nsteps, seed, full_year=True)

    def score_member(self, start, seed, run):
        """the CPU part of a member: gates 1 and 3 of its free run (no GPU; year_ensemble may run it while the next
        member's free run goes on)"""
        times, tr, X, spec, finite, n, leave, _ = run
        res = self.S.year_score(X, tr, spec, times, finite, n, gate3=leave is None)
        res.update(start=start, seed=int(seed), leave=leave, leave_step=(leave or {}).get('step'))
        if leave is not None:
            res['gate3_note'] = f"gate 3 is not read: the run left the range of real data at step {leave['step']}"
        return res

    def run(self, n_short=12, roll_starts=(), nsteps=120, part=None):
        n0 = self.M.nfwd
        out = {'short': self.short(n_short, part=part) if n_short else None, 'rollouts': {s: self.rollout(s, nsteps) for s in roll_starts}}
        out['forwards'] = int(self.M.nfwd - n0)
        return out


def short_summary(starts, sv, drift, mse, gm, failed, steps=20):
    """the short reading from its per-start numbers (mse [N, leads, vars], gm [N, steps + 1, drift vars]): one
    function for a whole reading and for a merged one, so that both are computed the same way"""
    mse, gm = np.asarray(mse, float), np.asarray(gm, float)
    ks = np.arange(steps + 1)
    rate = np.array([[np.polyfit(ks, gm[i, :, j], 1)[0] if np.isfinite(gm[i, :, j]).all() else np.nan for j in range(len(drift))]
                     for i in range(len(starts))]).reshape(len(starts), len(drift))
    with np.errstate(all='ignore'):
        rm = {c: {str(k): float(np.sqrt(np.nanmean(mse[:, a, j]))) for a, k in enumerate(SHORT_LEADS)} for j, c in enumerate(sv)}
        drift_mean = dict(zip(drift, np.nanmean(rate, 0).tolist()))
        gmo = {c: {str(k): float(np.nanmean(gm[:, k, j])) for k in SHORT_LEADS if k <= steps} for j, c in enumerate(drift)}
    return {'starts': list(starts), 'leads': list(SHORT_LEADS), 'skill_vars': list(sv),
            'gate2_vars': [c for c in GATE2_VARS if c in sv], 'nonfinite': list(failed),
            'drift_vars': list(drift), 'mse': mse.tolist(), 'drift_rate_per_step': rate.tolist(),
            'drift_rate_mean': drift_mean, 'global_mean_minus_era5_mean_over_starts': gmo, 'rmse_mean': rm}


def merge_short(parts, steps=20):
    """the K shares of a short reading (Panel.short with part=(k, K), k = 0 .. K-1) -> the whole reading, start for
    start in the order of the whole one. Raises when a share is missing or the shares do not fit together."""
    parts = sorted(parts, key=lambda p: p['part'][0])
    K = parts[0]['part'][1]
    if [p['part'] for p in parts] != [[k, K] for k in range(K)]:
        raise ValueError(f"the shares {[p['part'] for p in parts]} are not 0 .. {K - 1} of {K}")
    for k in ('leads', 'skill_vars', 'drift_vars'):
        if any(p[k] != parts[0][k] for p in parts):
            raise ValueError(f'the shares differ in {k}')
    n = sum(len(p['starts']) for p in parts)
    order = sorted(range(n), key=lambda i: (i % K, i // K))       # whole-reading index of each (share, position)
    starts, mse, gm = [None] * n, [None] * n, [None] * n
    pos = 0
    for p in parts:
        for j in range(len(p['starts'])):
            i = order[pos]
            starts[i], mse[i], gm[i] = p['starts'][j], p['mse'][j], p['gm'][j]
            pos += 1
    failed = sorted((f for p in parts for f in p['nonfinite']), key=lambda f: starts.index(f['start']))
    return short_summary(starts, parts[0]['skill_vars'], parts[0]['drift_vars'], mse, gm, failed, steps)


def member_summary(y):
    g3 = y.get('gate3') or {}
    return {'seed': y['seed'], 'finite': y['finite'], 'steps_run': y['steps_run'], 'leave_step': y.get('leave_step'), 'leave': y.get('leave'),
            'gate1': y['gate1'], 'gate1_above_ground': y.get('gate1_above_ground'),
            'gate3': {v: {k: g.get(k) for k in ('T', 'critical_T', 'n_items', 'n_items_above_critical', 'max_z_by_family', 'top10', 'seasonal_cycle', 'passes')}
                      for v, g in g3.items()},
            'z': y.get('z') or {}, 'global_mean_minus_era5': y.get('global_mean_minus_era5')}


def year_ensemble(P, start, nsteps, n, stop_against=None, seeds=None, overlap=True):
    """n members (seeds 0 .. n-1, or the given seeds).

    stop_against: {'best': [member summaries of the best version], 'targets': {...}, 'gate3_formal', 'gate1_formal'};
    the members run one after the other and the rest is skipped once no outcome can make this version better
    (rules.futile). Whether to run the next member depends on the scores so far, so nothing runs ahead.

    Without stop_against every member runs. Then (overlap=True) the scoring of member k (gates 1 and 3, CPU only, about
    8 minutes for SFNO) runs in one background thread while the free run of member k+1 (GPU) goes on. The functions,
    the seeds and the order of the results are the same as one after the other; only the schedule differs.
    The result records the schedule and, per member, the minutes of its free run and of its scoring."""
    import time
    seeds = list(seeds) if seeds is not None else list(range(int(n)))
    mem, stopped, clock = [], None, []

    def report(summary, s, run_min, score_min):
        clock.append({'seed': s, 'run_min': round(run_min, 2), 'score_min': round(score_min, 2)})
        print(json.dumps({'member': s, 'T': {v: g.get('T') for v, g in summary['gate3'].items()},
                          'gate1_first': summary['gate1']['first_step'], 'leave': summary['leave_step']}), flush=True)
        return summary

    def run_and_time(s):
        t0 = time.time()
        r = P.year_run(start, nsteps, s)
        return r, (time.time() - t0) / 60

    def score_and_time(s, r):
        t0 = time.time()
        y = member_summary(P.score_member(start, s, r))
        return y, (time.time() - t0) / 60

    t_all = time.time()
    if stop_against or not overlap or len(seeds) < 2:
        schedule = 'one after the other'
        for s in seeds:
            if stop_against and mem:
                vf = lambda m: RL.member_values(m, stop_against.get('targets'), nsteps, stop_against.get('gate3_formal', 'v4'), stop_against.get('gate1_formal', 'v3'))  # noqa: E731
                if RL.futile([vf(m) for m in mem], [vf(m) for m in stop_against['best']], stop_against.get('targets'), int(n), stop_against.get('alpha', 0.05)):
                    stopped = {'after_members': len(mem), 'of': int(n), 'why': 'no outcome of the remaining members can make this version better than the best (rules.futile)'}
                    break
            r, run_min = run_and_time(s)
            y, score_min = score_and_time(s, r)
            del r
            mem.append(report(y, s, run_min, score_min))
    else:
        from concurrent.futures import ThreadPoolExecutor
        schedule = 'scoring of member k while member k+1 runs'
        with ThreadPoolExecutor(max_workers=1) as scorer:  # one worker: members are scored in seed order
            pending = None
            for s in seeds:
                r, run_min = run_and_time(s)
                if pending is not None:
                    y, score_min = pending[1].result()  # an exception in the scoring is raised here
                    mem.append(report(y, pending[0], pending[2], score_min))
                pending = (s, scorer.submit(score_and_time, s, r), run_min)
                del r
            y, score_min = pending[1].result()
            mem.append(report(y, pending[0], pending[2], score_min))
    return {'start': start, 'members': mem, 'stopped_early': stopped, 'schedule': schedule,
            'minutes': {'wall': round((time.time() - t_all) / 60, 2), 'members': clock}}


# ---------------------------------------------------------------- the constant twin
def cache_starts():
    f = Path(os.environ.get('ANNEAL_CACHE', '/cache')) / 'starts.json'
    return json.loads(f.read_text()) if f.exists() else []


def twin_field(M, cand, starts=None, steps=TWIN_STEPS):
    """THE CONSTANT TWIN of a candidate. cbar = the mean, over development states, of the candidate's change of the
    one-step output: F_cand(x) - F_orig(x), with x = ERA5 analyses and the unmodified model's own free-run states after 8
    and 20 steps (6 starts each). The twin is the unmodified model with the fixed field cbar added to its output at every
    step. A candidate is credited only with what it achieves beyond its twin.
    -> (cbar, stats). constant_fraction = ||cbar||^2 / mean ||change||^2 (normalized units)."""
    starts = starts or cache_starts()[:6]
    if not starts:
        raise RuntimeError('the constant twin needs the cache of the unmodified model (/cache/starts.json); none is mounted')
    acc, sq, tend, n = None, 0.0, 0.0, 0
    for s in starts:
        for k in steps:
            x = M.orig_state(s, k)
            t = tparse(s) + k * H6
            y0 = M.step(x, t)
            h = M.apply(cand)
            y1 = M.step(x, t)
            h.remove()
            c = (y1 - y0).double()
            acc = c if acc is None else acc + c
            sq += float(M.A.normalized(y1).double().sub(M.A.normalized(y0).double()).pow(2).mean())
            tend += float(M.A.normalized(y0).double().sub(M.A.normalized(x).double()).pow(2).mean())
            n += 1
    cbar = acc / n
    zero = M.A.normalized(torch.zeros_like(cbar[:, :, :1, :1]).float())
    cf = float((M.A.normalized(cbar.float()) - zero).double().pow(2).mean() / max(sq / n, 1e-300))
    return cbar.float(), {'constant_fraction': cf, 'change_over_tendency': float(np.sqrt(sq / max(tend, 1e-300))), 'n_states': n,
                          'states': f'{len(starts)} starts x steps {list(steps)} of the unmodified model'}


def twin_explained(c, t, o):
    """how much of a candidate's effect on the day-5 fields its constant twin reproduces (1 = all of it)"""
    ok = np.isfinite(o).all((0, 2, 3)) & np.isfinite(c).all((0, 2, 3)) & np.isfinite(t).all((0, 2, 3))
    sd = o[:, ok].std((0, 2, 3), keepdims=True) + 1e-30
    w = np.cos(np.deg2rad(np.linspace(90, -90, o.shape[2])))[None, None, :, None]
    num = float((((c[:, ok] - t[:, ok]) / sd) ** 2 * w).sum())
    den = float((((c[:, ok] - o[:, ok]) / sd) ** 2 * w).sum())
    return 1.0 - num / max(den, 1e-300)


def load_probe(d, M):
    """DIAGNOSTIC probe (never a candidate): DIR/probe.py defines make(M, tools) -> {'at': {site: fn(h) -> h},
    'post': fn(x) -> x (applied to the state after every step), 'candidate': optional}. Unrestricted."""
    scope = {}
    exec(compile((Path(d) / 'probe.py').read_text(), '<probe>', 'exec'), scope)
    pr = scope['make'](M, Tools(M)) or {}
    if set(pr) - {'at', 'post', 'candidate'}:
        raise ValueError('a probe is {"at": {...}, "post": fn, "candidate": {...}}')
    bad = [s for s in (pr.get('at') or {}) if s not in M.sites]
    if bad:
        raise ValueError(f'unknown sites {bad}')
    if pr.get('candidate'):
        M.apply(pr['candidate'])
    M.active_at, M.active_post = dict(pr.get('at') or {}), pr.get('post')
    return {'sites': sorted(M.active_at), 'post': pr.get('post') is not None, 'has_candidate': bool(pr.get('candidate'))}


def compare(c, o, gate2_tol=1.05, gate2_block=4):
    """candidate panel against the unmodified model's (same starts): skill ratios by lead, GATE 2 (rules.gate2_entry:
    the day-5 upper bound of every gate-2 variable the model has), drift"""
    out = {}
    cs, os_ = c.get('short'), o.get('short')
    if cs and os_ and cs['starts'] == os_['starts'] and cs.get('skill_vars') == os_.get('skill_vars') and cs.get('leads') == os_.get('leads'):
        a, b = np.array(cs['mse'], float), np.array(os_['mse'], float)
        with np.errstate(all='ignore'):
            out['rmse_ratio'] = {v: {str(k): float(np.sqrt(np.nanmean(a[:, i, j]) / np.nanmean(b[:, i, j]))) for i, k in enumerate(cs['leads'])}
                                 for j, v in enumerate(cs['skill_vars'])}
        out['gate2'] = RL.gate2_entry(cs, os_, cs.get('gate2_vars') or [], gate2_tol, gate2_block)
        out['day5_upper95'] = dict(out['gate2']['upper95'])
        ra, rb = cs['drift_rate_mean'], os_['drift_rate_mean']
        out['drift_rate'] = {v: {'candidate': ra[v], 'original': rb[v]} for v in ra if v in rb}
    elif cs:
        out['gate2'] = {'ok': False, 'issue': 'the reading of the unmodified model is not on the same starts, variables or leads'}
        out['day5_upper95'] = {}
    out['rollouts'] = {s: {'candidate': {'first_any_rule': r.get('first_any_rule'), 'leave_step': (r.get('leave') or {}).get('step')},
                           'original': {'first_any_rule': (o.get('rollouts', {}).get(s) or {}).get('first_any_rule'),
                                        'leave_step': ((o.get('rollouts', {}).get(s) or {}).get('leave') or {}).get('step')}}
                       for s, r in (c.get('rollouts') or {}).items()}
    return out


def code_digest_mounted():
    """the digest of the code this process runs: the code snapshot mounted at /llma writes it next to the kit
    (codesnap.py); None when the kit runs from a tree without a snapshot"""
    f = HERE / 'code_digest.txt'
    return f.read_text().strip() if f.exists() else None


TWIN_REL_TOL = 1e-4  # jobs of one split measurement must agree on the twin's statistics to this relative tolerance


def merge_results(parts, build=None, compare_path='', gate2_tol=1.05, gate2_block=4, stop_against=None, year_steps=1460,
                  year_members=None):
    """ONE reading from the results of the jobs a measurement was split into (controller.measure): shares of the
    short starts (--short-part k/K, each with its own share of the twin), the rollouts, the members of the one-year
    ensemble. Every job ran alone on the same code, so the reading is the one a single job would give, number for
    number: the per-start and per-member numbers are copied, everything derived from them is computed here by the
    same functions. build: the result of `kit.py build` when the candidate was built once before the jobs.
    stop_against: as in year_ensemble; the members ran side by side, and the ensemble is cut where year_ensemble,
    running them one after the other, would have stopped (the same members, the same stopped_early).
    -> (result, day-5 fields of the whole short reading or None)"""
    res = {}
    for r, _ in parts:      # the jobs' common fields (the first job that has each; checked for agreement below)
        for k, v in r.items():
            if k not in ('panel', 'twin', 'comparison', 'forwards_total', 'error', 'traceback', 'built_file') and k not in res:
                res[k] = v
    errs = [f"job {i}: {r.get('error') or 'no result'}" for i, (r, _) in enumerate(parts) if r.get('error') or not r.get('ok')]
    for k in ('code_digest', 'digest', 'randomized_seed', 'model'):
        vs = {json.dumps(r.get(k), sort_keys=True, default=float) for r, _ in parts if k in r}
        if len(vs) > 1:
            errs.append(f'the jobs differ in {k}')
    # the constant twin's statistics are computed again in every job (twin_field, 18 states): the same code on the same
    # states, but GPU kernels are not guaranteed to give the same last bits in every process (seen on Pangu:
    # a relative difference of 2e-7). Agreement to TWIN_REL_TOL is required; the first job's values are kept and the
    # largest relative spread is recorded.
    tws = [r['twin_stats'] for r, _ in parts if isinstance(r.get('twin_stats'), dict)]
    if len(tws) > 1:
        spread = 0.0
        for k in tws[0]:
            v0 = tws[0][k]
            for t in tws[1:]:
                v = t.get(k)
                if isinstance(v0, (int, float)) and isinstance(v, (int, float)):
                    spread = max(spread, abs(v - v0) / max(abs(v0), 1e-30))
                elif v != v0:
                    spread = float('inf')
        res['twin_stats'] = tws[0]
        res['twin_stats_max_rel_spread_over_jobs'] = spread
        if spread > TWIN_REL_TOL:
            errs.append(f'the jobs differ in twin_stats (relative spread {spread:.3g} > {TWIN_REL_TOL})')
    if build is not None:
        res.update({k: build[k] for k in ('model_forwards', 'digest', 'accounting') if k in build})
        if any(r.get('digest') not in (None, build.get('digest')) for r, _ in parts):
            errs.append('a job ran another build than the one made for the measurement')
    elif any(r.get('built_file') for r, _ in parts):
        res['built_file'] = True
    res['forwards_total'] = sum(int(r.get('forwards_total') or 0) for r, _ in parts) + int((build or {}).get('forwards_total') or 0)
    panel = {'short': None, 'rollouts': {}, 'forwards': sum(int(((r.get('panel') or {}).get('forwards')) or 0) for r, _ in parts)}
    f_c = None
    shares = [(r, f) for r, f in parts if ((r.get('panel') or {}).get('short') or {}).get('part')]
    try:
        if shares:
            panel['short'] = merge_short([r['panel']['short'] for r, _ in shares])
            if [s for s in panel['short']['starts']] != sorted(panel['short']['starts']):
                raise ValueError('the merged starts are not in time order')
            order = sorted(range(len(panel['short']['starts'])), key=lambda i: (i % len(shares), i // len(shares)))
            if all(f.get('c') is not None for _, f in shares):
                fc_parts = np.concatenate([f['c'] for _, f in sorted(shares, key=lambda p: p[0]['panel']['short']['part'][0])])
                f_c = np.empty_like(fc_parts)
                f_c[order] = fc_parts
            tws = [r['twin']['short'] for r, _ in shares if (r.get('twin') or {}).get('short')]
            if tws:
                if len(tws) != len(shares):
                    raise ValueError('the twin was read in some shares only')
                res['twin'] = {'short': merge_short(tws)}
                if f_c is not None and compare_path and Path(compare_path).with_suffix('.f20.npy').exists():
                    ft_parts = np.concatenate([f['t'] for _, f in sorted(shares, key=lambda p: p[0]['panel']['short']['part'][0])])
                    f_t = np.empty_like(ft_parts)
                    f_t[order] = ft_parts
                    f_o = np.load(Path(compare_path).with_suffix('.f20.npy')).astype(np.float32)
                    if f_o.shape == f_c.shape:
                        res['twin']['explained_day5'] = twin_explained(f_c, f_t, f_o)
        for r, _ in parts:
            panel['rollouts'].update(((r.get('panel') or {}).get('rollouts')) or {})
        years = [(r.get('panel') or {}).get('year') for r, _ in parts if (r.get('panel') or {}).get('year')]
        if years:
            mem = sorted((m for y in years for m in y['members']), key=lambda m: m['seed'])
            if len({m['seed'] for m in mem}) != len(mem):
                raise ValueError('a member was run twice')
            stopped = [y['stopped_early'] for y in years if y.get('stopped_early')]
            if stop_against and len(mem) > 1:
                sa, n_all = stop_against, int(year_members or len(mem))
                vf = lambda m: RL.member_values(m, sa.get('targets'), year_steps,  # noqa: E731
                                                sa.get('gate3_formal', 'v4'), sa.get('gate1_formal', 'v3'))
                for i in range(1, n_all):
                    if RL.futile([vf(m) for m in mem[:i]], [vf(m) for m in sa['best']], sa.get('targets'), n_all, sa.get('alpha', 0.05)):
                        stopped = [{'after_members': i, 'of': n_all, 'why': 'no outcome of the remaining members can make '
                                    'this version better than the best (rules.futile)'}]
                        mem = mem[:i]
                        break
            panel['year'] = {'start': years[0]['start'], 'members': mem, 'stopped_early': stopped[0] if stopped else None,
                             'schedule': f'split over {len(years)} jobs' if len(years) > 1 else years[0].get('schedule'),
                             'minutes': {'jobs': [y.get('minutes') for y in years]}}
    except (ValueError, KeyError, IndexError) as ex:
        errs.append(f'the jobs could not be merged: {ex}')
    res['panel'] = panel
    if compare_path and Path(compare_path).exists() and not errs:
        o = json.loads(Path(compare_path).read_text())
        res['comparison'] = compare(panel, o.get('panel') or o, gate2_tol, gate2_block)
        if res.get('twin'):
            res['twin']['comparison'] = compare(res['twin'], o.get('panel') or o, gate2_tol, gate2_block)
    res['ok'] = not errs
    if errs:
        res['error'] = '; '.join(errs)[:900]
    res['merged_from'] = len(parts) + (1 if build is not None else 0)
    return res, f_c


def merge_main(a):
    """kit.py merge --parts P0,P1,... [--build B] [--compare ORIG.json] [--stop-against S --year-steps N] [--original]
    --out OUT: the jobs' result files -> one result (merge_results); writes OUT, and OUT.f20.npy when the jobs
    measured the unmodified model's short reading. Needs no GPU and no model."""
    paths = [Path(p) for p in a.parts.split(',') if p]
    parts = []
    for p in paths:
        r = json.loads(p.read_text()) if p.exists() else {'ok': False, 'error': f'{p.name}: the job left no result'}
        f = {}
        for k, suf in (('c', '.f20c.npy'), ('t', '.f20t.npy')):
            q = p.with_suffix(suf)
            f[k] = np.load(q) if q.exists() else None
        parts.append((r, f))
    build = json.loads(Path(a.build).read_text()) if a.build else None
    sa = json.loads(Path(a.stop_against).read_text()) if a.stop_against and Path(a.stop_against).exists() else None
    res, f_c = merge_results(parts, build, a.compare, a.gate2_tol, a.gate2_block, sa, a.year_steps, a.year_members)
    if a.original and f_c is not None and res.get('ok'):
        np.save(Path(a.out).with_suffix('.f20.npy'), f_c.astype(np.float32))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res.get(k) for k in ('ok', 'error', 'merged_from', 'forwards_total')}))


# ---------------------------------------------------------------- CLI
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sites', 'names', 'build', 'check', 'panel', 'cache', 'merge'])
    ap.add_argument('cand', nargs='?')
    ap.add_argument('--original', action='store_true')
    ap.add_argument('--probe', default='')
    ap.add_argument('--built', action='store_true', help='use the built file .candidate.pt, never rebuild from source')
    ap.add_argument('--short', type=int, default=6)
    ap.add_argument('--rollouts', default='')
    ap.add_argument('--steps', type=int, default=120)
    ap.add_argument('--max-forwards', type=int, default=400)
    ap.add_argument('--twin', action='store_true')
    ap.add_argument('--year', default='')
    ap.add_argument('--year-steps', type=int, default=1460)
    ap.add_argument('--year-members', type=int, default=1)
    ap.add_argument('--year-seeds', default='', help='the members to run (default 0 .. N-1); used to split an ensemble over cards')
    ap.add_argument('--no-overlap', action='store_true', help='score each member before the next runs (no background scoring)')
    ap.add_argument('--stop-against', default='', help='JSON: the best version\'s members and the targets (controller)')
    ap.add_argument('--randomize', type=int, default=-1)
    ap.add_argument('--compare', default='')
    ap.add_argument('--gate2-tol', type=float, default=1.05)
    ap.add_argument('--gate2-block', type=int, default=4, help='bootstrap block of gate 2, in consecutive starts')
    ap.add_argument('--short-part', default='', help='k/K: only share k of the short starts (and of the twin\'s); '
                                                     'the shares are joined by "merge"')
    ap.add_argument('--parts', default='', help='merge: comma-separated result files of the jobs')
    ap.add_argument('--build', default='', help='merge: the result file of the build that the jobs used (--built)')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.cmd == 'merge':
        return merge_main(a)
    M = Model()
    if a.cmd == 'sites':
        for s in M.sites:
            print(f'site {s}: h of shape {tuple(M.info(s)["shape"])}')
        for n, p in M.params.items():
            print(('W ' if M.A.editable(n) else '-  (not editable) ') + n, tuple(p.shape))
        return
    if a.cmd == 'names':
        P = Panel(M)
        out = P.S.item_names(tparse(M.times()[0]).year if M.times() else 2017)
        out.update(sites=list(M.sites), editable=[n for n in M.params if M.A.editable(n)], provided=P.prov,
                   gate2_vars=[c for c in GATE2_VARS if c in P.skill_vars()])
        Path(a.out).write_text(json.dumps(out, indent=1)) if a.out else print(json.dumps(out))
        return
    if a.cmd == 'cache':
        out = Path(a.out or a.cand)
        out.mkdir(parents=True, exist_ok=True)
        pr = M.pairs()
        starts = [tstr(pr[int(round(i * (len(pr) - 1) / 7))]) for i in range(8)]
        (out / 'starts.json').write_text(json.dumps(starts))
        for s in starts:
            if (out / f'orig_{s}_{max(CACHE_STEPS):03d}.pt').exists():
                continue
            t0 = tparse(s)
            x = M.state(t0)
            for k in range(1, max(CACHE_STEPS) + 1):
                x = M.step(x, t0 + (k - 1) * H6)
                if k in CACHE_STEPS:
                    torch.save(x.cpu(), out / f'orig_{s}_{k:03d}.pt')
        mx = None                                   # the largest |normalized value| of ERA5 itself, per channel
        for t in M.times()[::max(1, len(M.times()) // 60)]:
            v = M.A.normalized(M.state(t))[0].abs().amax((1, 2)).cpu()
            mx = v if mx is None else torch.maximum(mx, v)
        (out / 'blowup.json').write_text(json.dumps({'era5_max_abs_normalized': mx.tolist(), 'channels': M.channels,
                                                     'bound': [max(BLOWUP_MIN, BLOWUP_FACTOR * float(v)) for v in mx],
                                                     'rule': f'max({BLOWUP_MIN}, {BLOWUP_FACTOR} x the ERA5 maximum over the sampled development analyses)'}, indent=1))
        print(json.dumps({'ok': True, 'starts': starts, 'forwards': int(M.nfwd)}))
        return
    res = {'ok': False, 'model': M.A.name}
    try:
        cand = None
        tools = Tools(M)
        if a.probe:
            n0 = M.nfwd
            res['probe'] = load_probe(a.probe, M)
            res['probe']['build_forwards'] = int(M.nfwd - n0)
        elif not a.original:
            f = Path(a.cand) / '.candidate.pt'
            if a.built or (a.cmd == 'panel' and not (Path(a.cand) / 'make_candidate.py').exists()):
                cand, rep = MB.load_built(a.cand, M)
            else:
                cand, rep = MB.build(a.cand, M, tools, a.max_forwards)
                torch.save(cand, f)
            res.update(rep)
        res['ok'] = True
        if a.cmd == 'panel':
            if cand is not None and a.randomize >= 0:
                cand = MB.randomized(cand, a.randomize)
                res['randomized_seed'] = a.randomize
            cbar = None
            if cand is not None and a.randomize < 0 and a.twin:
                cbar, res['twin_stats'] = twin_field(M, cand)
            part = tuple(int(v) for v in a.short_part.split('/')) if a.short_part else None
            h = M.apply(cand) if cand is not None else None
            P = Panel(M)
            res['panel'] = P.run(a.short, [s for s in a.rollouts.split(',') if s], a.steps, part=part)
            f_c = P.f20.copy()
            if a.year:
                sa = json.loads(Path(a.stop_against).read_text()) if a.stop_against and Path(a.stop_against).exists() else None
                seeds = [int(s) for s in a.year_seeds.split(',') if s.strip().isdigit()] if a.year_seeds else None
                if seeds is None or seeds:
                    res['panel']['year'] = year_ensemble(P, a.year, a.year_steps, max(1, a.year_members), sa, seeds, overlap=not a.no_overlap)
            if h:
                h.remove()
            if cbar is not None and a.short:
                M.active_post = lambda y: y + cbar
                tw = P.short(a.short, part=part)
                f_t = P.f20.copy()
                M.active_post = None
                res['twin'] = {'short': tw}
                if part is not None:     # the day-5 fields of this share; "merge" computes explained_day5 from all
                    np.save(Path(a.out).with_suffix('.f20c.npy'), f_c.astype(np.float32))
                    np.save(Path(a.out).with_suffix('.f20t.npy'), f_t.astype(np.float32))
                elif a.compare and Path(a.compare).with_suffix('.f20.npy').exists():
                    f_o = np.load(Path(a.compare).with_suffix('.f20.npy')).astype(np.float32)
                    if f_o.shape == f_c.shape:
                        res['twin']['explained_day5'] = twin_explained(f_c, f_t, f_o)
            if a.original and a.out and a.short:
                np.save(Path(a.out).with_suffix('.f20.npy' if part is None else '.f20c.npy'), f_c.astype(np.float32))
            if a.compare and Path(a.compare).exists() and part is None:
                o = json.loads(Path(a.compare).read_text())
                res['comparison'] = compare(res['panel'], o.get('panel') or o, a.gate2_tol, a.gate2_block)
                if res.get('twin'):
                    res['twin']['comparison'] = compare(res['twin'], o.get('panel') or o, a.gate2_tol, a.gate2_block)
    except Exception as ex:
        import traceback
        res['error'] = f'{type(ex).__name__}: {str(ex)[:700]}'
        res['traceback'] = traceback.format_exc()[-1500:]
    res['forwards_total'] = int(M.nfwd)
    res['code_digest'] = code_digest_mounted()
    txt = json.dumps(res, indent=1, default=float)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt if a.cmd != 'panel' or not a.out else json.dumps({k: res.get(k) for k in ('ok', 'error', 'digest', 'forwards_total')}))


if __name__ == '__main__':
    main()
