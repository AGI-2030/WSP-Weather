"""A measurement split over several cards gives the reading of one job, number for number (controller.split_plan,
job_cmd; kit.merge_short, merge_results). Offline: a fake model whose numbers depend on the start or the seed only,
so that a whole reading and its merged shares can be compared exactly. Needs numpy and torch (kit imports them):

  python anneal/tests/test_split_measure.py
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
os.environ.setdefault('LLMA_ROOT', str(HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parent / 'scorecard' / 'modelside'), str(HERE.parent / 'scorecard'), str(HERE.parent / 'models')]
import controller as C  # noqa: E402
import kit as K  # noqa: E402

ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


# ---------------------------------------------------------------- 1. merge_short = the whole short reading
SV, DRIFT = list(K.GATE2_VARS) + ['msl'], ['t2m', 'z500', 'msl']


def fake_short(starts, part=None):
    """Panel.short's numbers from a fake model: start i's numbers depend on its date only"""
    if part is not None:
        starts = starts[part[0]::part[1]]
    rng = lambda s: np.random.default_rng(int(s))  # noqa: E731
    mse = np.array([rng(s).uniform(1, 2, (len(K.SHORT_LEADS), len(SV))) for s in starts])
    gm = np.array([rng(s).normal(0, 1, (21, len(DRIFT))) for s in starts])
    failed = [{'start': s, 'step': 7} for s in starts if s.endswith('1806')]
    out = K.short_summary(starts, SV, DRIFT, mse, gm, failed)
    if part is not None:
        out['part'], out['gm'] = list(part), gm.tolist()
    return out


starts = [f'2017{m:02d}{d:02d}{h:02d}' for m in range(1, 13) for d in (1, 18) for h in (0, 6)][:90] + ['2018011806']
whole = fake_short(starts)
for Kn in (2, 3, 4, 7):
    parts = [fake_short(starts, (k, Kn)) for k in range(Kn)]
    merged = K.merge_short(list(reversed(parts)))
    check(f'1. {Kn} shares merge into the whole short reading, every field equal',
          json.dumps(merged, sort_keys=True) == json.dumps(whole, sort_keys=True))
try:
    K.merge_short([fake_short(starts, (0, 3)), fake_short(starts, (2, 3))])
    check('1. a missing share is refused', False)
except ValueError as ex:
    check('1. a missing share is refused', 'not 0 .. 2' in str(ex), str(ex))

# ---------------------------------------------------------------- 2. merge_results: members, rollouts, twin, gate 2
orig = {'panel': {'short': whole}}
mem = lambda s, T: {'seed': s, 'finite': True, 'steps_run': 1459, 'leave_step': None, 'leave': None,  # noqa: E731
                    'gate1': {'first_step': 90 + s, 'n_rules_triggered': 20}, 'gate3': {'v4': {'T': T}}, 'z': {}}
d = Path(tempfile.mkdtemp())
(d / 'orig.json').write_text(json.dumps(orig))
f20 = lambda st: np.stack([np.full((20, 121, 240), int(s) % 997, np.float32) for s in st])  # noqa: E731
np.save(d / 'orig.f20.npy', f20(starts) * 1.01)
cand_whole = fake_short(starts)
for v in ('mse',):
    pass
year_all = {'start': '2017010100', 'members': [mem(s, 50.0 + s) for s in range(4)], 'stopped_early': None}
single = {'ok': True, 'model': 'fake', 'digest': 'abc', 'code_digest': 'X',
          'panel': {'short': cand_whole, 'rollouts': {'2017010100': {'first_any_rule': 80}}, 'year': year_all},
          'twin': {'short': fake_short(starts), 'explained_day5': K.twin_explained(f20(starts), f20(starts) * 0.99, f20(starts) * 1.01)}}
single['comparison'] = K.compare(single['panel'], orig['panel'])
single['twin']['comparison'] = K.compare(single['twin'], orig['panel'])
sh = 3
jobs = []
for k in range(sh):
    sub = starts[k::sh]
    r = {'ok': True, 'model': 'fake', 'digest': 'abc', 'code_digest': 'X',
         'panel': {'short': fake_short(starts, (k, sh)), 'rollouts': {'2017010100': {'first_any_rule': 80}} if k == 0 else {}},
         'twin': {'short': fake_short(starts, (k, sh))}}
    jobs.append((r, {'c': f20(sub), 't': f20(sub) * 0.99}))
for s in range(4):
    jobs.append(({'ok': True, 'model': 'fake', 'digest': 'abc', 'code_digest': 'X',
                  'panel': {'short': None, 'rollouts': {}, 'year': {'start': '2017010100', 'members': [mem(s, 50.0 + s)], 'stopped_early': None}}},
                 {'c': None, 't': None}))
merged, fc = K.merge_results(jobs, compare_path=str(d / 'orig.json'))
check('2. merged short = single job short', json.dumps(merged['panel']['short'], sort_keys=True) == json.dumps(cand_whole, sort_keys=True))
check('2. merged members = single job members', merged['panel']['year']['members'] == year_all['members'])
check('2. merged rollouts = single job rollouts', merged['panel']['rollouts'] == single['panel']['rollouts'])
check('2. merged gate-2 comparison = single job comparison',
      json.dumps(merged['comparison'], sort_keys=True, default=float) == json.dumps(single['comparison'], sort_keys=True, default=float))
check('2. merged twin explained_day5 = single job value', merged['twin']['explained_day5'] == single['twin']['explained_day5'],
      f"{merged['twin'].get('explained_day5')} vs {single['twin']['explained_day5']}")
check('2. the day-5 fields come back in the order of the starts', fc is not None and np.array_equal(fc, f20(starts)))
check('2. ok, no error', merged['ok'] and not merged.get('error'), str(merged.get('error')))

bad = list(jobs)
bad[4] = ({'ok': False, 'error': 'CUDA crash'}, {'c': None, 't': None})
mb, _ = K.merge_results(bad, compare_path=str(d / 'orig.json'))
check('2. a failed job makes the reading a failure that says so', not mb['ok'] and 'CUDA crash' in mb['error'], mb.get('error'))
ts = {'constant_fraction': 0.3534687188082462, 'change_over_tendency': 0.002746509035168808, 'n_states': 18, 'states': 's'}
tj = [({**r, 'twin_stats': dict(ts)}, f) for r, f in jobs]
tj[1] = ({**tj[1][0], 'twin_stats': {**ts, 'constant_fraction': 0.3534687924882819}}, tj[1][1])
mt, _ = K.merge_results(tj, compare_path=str(d / 'orig.json'))
check('2. twin_stats differing in the last bits (2e-7, seen on Pangu) are accepted, the spread recorded',
      mt['ok'] and mt['twin_stats']['constant_fraction'] == ts['constant_fraction'] and 0 < mt['twin_stats_max_rel_spread_over_jobs'] < 1e-6,
      str(mt.get('error')) + ' ' + str(mt.get('twin_stats_max_rel_spread_over_jobs')))
tj[1] = ({**tj[1][0], 'twin_stats': {**ts, 'constant_fraction': 0.36}}, tj[1][1])
mt, _ = K.merge_results(tj, compare_path=str(d / 'orig.json'))
check('2. twin_stats differing beyond the tolerance are refused', not mt['ok'] and 'twin_stats' in mt['error'], mt.get('error'))
bad = list(jobs)
bad[1] = ({**jobs[1][0], 'code_digest': 'Y'}, jobs[1][1])
mb, _ = K.merge_results(bad, compare_path=str(d / 'orig.json'))
check('2. jobs on different code are refused', not mb['ok'] and 'code_digest' in mb['error'], mb.get('error'))

# early stop: the members ran side by side; the merge stops where one-after-the-other would have stopped
best = [mem(s, 10.0) for s in range(4)]
sa = {'best': best, 'targets': {}, 'gate3_formal': 'v4', 'gate1_formal': 'v3', 'alpha': 0.05}


class FP:
    def year_run(self, start, nsteps, seed):
        return seed

    def score_member(self, start, seed, r):
        return {**mem(seed, 50.0 + seed), 'global_mean_minus_era5': {}}


seq = K.year_ensemble(FP(), '2017010100', 1460, 4, stop_against=sa)
mj = [({'ok': True, 'panel': {'year': {'start': '2017010100', 'members': [{**mem(s, 50.0 + s), 'global_mean_minus_era5': {}}], 'stopped_early': None}}}, {}) for s in range(4)]
mm, _ = K.merge_results(mj, stop_against=sa, year_members=4)
check('2. early stop: the same members and stopped_early as one after the other',
      [m['seed'] for m in mm['panel']['year']['members']] == [m['seed'] for m in seq['members']]
      and mm['panel']['year']['stopped_early'] == seq['stopped_early'], f"{mm['panel']['year']['stopped_early']} vs {seq['stopped_early']}")

# ---------------------------------------------------------------- 3. the plan and the job commands
run_d = Path(tempfile.mkdtemp())
(run_d / 'm.json').write_text('{}')
cfg = dict(C.DEFAULTS, deadline=time.time() + 3600, export_dir=str(run_d), machine_file=str(run_d / 'm.json'), allowed_gpus=[2, 5])
(run_d / 'run.json').write_text(json.dumps(cfg))
run = C.Run(run_d)
p = C.split_plan(run, 'short', 90, 4, None)
check('3. short, 2 cards: two shares of the starts', [j['short'] for j in p] == [(0, 2), (1, 2)], str(p))
p = C.split_plan(run, 'full', 0, 4, None)
check('3. full without short: rollouts + one job per member', len(p) == 5 and p[0]['rollouts'] and [j['seeds'] for j in p[1:]] == [[0], [1], [2], [3]], str(p))
p = C.split_plan(run, 'year', 6, 3, None)
check('3. retest-like (6 starts, 3 members): the starts in one job, each member alone', len(p) == 4 and p[0]['short'] == (0, 1), str(p))
p = C.split_plan(run, 'year', 0, 2, [1])
check('3. one member alone: not split', p == [], str(p))
p = C.split_plan(run, 'short', 6, 4, None)
check('3. a short reading of 6 starts: not split', p == [], str(p))
p = C.split_plan(run, 'short', 16, 4, None)
check('3. a short reading of 16 starts (one share of SPLIT_MIN_STARTS): not split', p == [], str(p))
(run_d / 'gpus.json').write_text(json.dumps({'allowed_gpus': [2]}))
p = C.split_plan(run, 'full', 90, 4, None)
check('3. one card: nothing is split', p == [], str(p))
(run_d / 'gpus.json').unlink()
run.__dict__.pop('_gpu_override', None)

cmd = ('python /llma/anneal/kit.py panel /workspace/cand --built --short 90 --out /workspace/out.json --max-forwards 400 '
       '--rollouts 2017010100,2017060100 --steps 120 --year 2017010100 --year-steps 1460 --year-members 4 '
       '--stop-against /workspace/stop.json --twin --compare /workspace/orig.json --gate2-tol 1.05 --gate2-block 4')
j0 = C.job_cmd(cmd, {'short': (0, 3), 'rollouts': True, 'seeds': []}, '/workspace/jobs/out_0.json')
check('3. share job: its share, the rollouts, the twin, no year', '--short-part 0/3' in j0 and '--rollouts' in j0 and '--twin' in j0
      and '--year' not in j0 and '--out /workspace/jobs/out_0.json' in j0 and '--stop-against' not in j0, j0)
j1 = C.job_cmd(cmd, {'short': (1, 3), 'rollouts': False, 'seeds': []}, '/workspace/jobs/out_1.json')
check('3. second share: no rollouts', '--rollouts' not in j1 and '--steps' not in j1 and '--short-part 1/3' in j1, j1)
jm = C.job_cmd(cmd, {'short': None, 'rollouts': False, 'seeds': [2]}, '/workspace/jobs/out_5.json')
check('3. member job: one member, no short, no twin, no rollouts', '--short 0' in jm and '--year-seeds 2' in jm and '--twin' not in jm
      and '--rollouts' not in jm and '--year-members 4' in jm and '--no-overlap' in jm, jm)

print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
