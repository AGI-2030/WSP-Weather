"""Offline check of kit.year_ensemble's overlap (scoring of member k while member k+1 runs). No GPU, no model: a fake
panel whose free run and scoring sleep a known time and return values made from the seed. Needs torch and numpy
(kit imports them), so it runs on a GPU host:

  python anneal/tests/test_year_overlap.py      (needs numpy and torch)
"""

import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
os.environ.setdefault('LLMA_ROOT', str(HERE.parent))
sys.path[:0] = [str(HERE), str(HERE.parent / 'scorecard' / 'modelside'), str(HERE.parent / 'scorecard'), str(HERE.parent / 'models')]
import kit as K  # noqa: E402

ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


class FakePanel:
    """run: RUN seconds on the "GPU" (one at a time); score: SCORE seconds; both record when they ran"""

    def __init__(self, run_s, score_s, fail_seed=None):
        self.run_s, self.score_s, self.fail_seed = run_s, score_s, fail_seed
        self.log, self.gpu_busy, self.lock = [], 0, threading.Lock()

    def year_run(self, start, nsteps, seed):
        with self.lock:
            self.gpu_busy += 1
            assert self.gpu_busy == 1, 'two free runs at once'
        self.log.append(('run', seed, time.time()))
        time.sleep(self.run_s)
        with self.lock:
            self.gpu_busy -= 1
        return {'seed': seed}

    def score_member(self, start, seed, run):
        self.log.append(('score', seed, time.time()))
        time.sleep(self.score_s)
        if seed == self.fail_seed:
            raise RuntimeError(f'scoring of member {seed} failed')
        return {'seed': seed, 'finite': True, 'steps_run': 1459, 'leave_step': None, 'leave': None,
                'gate1': {'first_step': 100 + seed, 'n_rules_triggered': seed},
                'gate3': {'v4': {'T': 10.0 + seed}}, 'z': {}, 'global_mean_minus_era5': {}}


seq = K.year_ensemble(FakePanel(0.4, 0.3), '2017010100', 1460, 4, overlap=False)
fp = FakePanel(0.4, 0.3)
ovl = K.year_ensemble(fp, '2017010100', 1460, 4, overlap=True)
check('overlap gives the same members, in seed order, as one after the other', seq['members'] == ovl['members'],
      str([m['seed'] for m in ovl['members']]))
check('the schedule is recorded', ovl['schedule'].startswith('scoring of member k') and seq['schedule'] == 'one after the other')
check('overlap is faster: 4 x (0.4 + 0.3) s one after the other, about 4 x 0.4 + 0.3 s overlapped',
      ovl['minutes']['wall'] * 60 < seq['minutes']['wall'] * 60 - 0.6,
      f"{seq['minutes']['wall'] * 60:.2f} s -> {ovl['minutes']['wall'] * 60:.2f} s")
check('never two free runs at the same time (one GPU)', fp.gpu_busy == 0)
scores = [e for e in fp.log if e[0] == 'score']
runs = {e[1]: e[2] for e in fp.log if e[0] == 'run'}
check('member k is scored while member k+1 runs', all(runs[k + 1] < sc[2] + 0.3 for k, sc in enumerate(scores[:-1])))

# an error in the background scoring is raised, not lost
try:
    K.year_ensemble(FakePanel(0.05, 0.05, fail_seed=1), '2017010100', 1460, 3, overlap=True)
    check('a scoring error is raised from the ensemble', False)
except RuntimeError as ex:
    check('a scoring error is raised from the ensemble', 'member 1' in str(ex))

# with stop_against nothing runs ahead: the decision to run member k+1 needs member k's score
fp = FakePanel(0.05, 0.05)
best = [{'seed': i, 'finite': True, 'steps_run': 1459, 'leave_step': None, 'gate1': {'first_step': 100, 'n_rules_triggered': 0},
         'gate3': {'v4': {'T': 1.0}}} for i in range(4)]
res = K.year_ensemble(fp, '2017010100', 1460, 4, stop_against={'best': best, 'targets': {}, 'alpha': 0.05}, overlap=True)
check('with stop_against: one after the other, and stopped early as before', res['schedule'] == 'one after the other'
      and res['stopped_early'] is not None, f"{len(res['members'])} of 4 members, {res['stopped_early'] and res['stopped_early']['after_members']}")
order = [(e[0], e[1]) for e in fp.log]
check('with stop_against: each member is scored before the next one runs',
      order == [x for s in range(len(res['members'])) for x in (('run', s), ('score', s))], str(order))

print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
