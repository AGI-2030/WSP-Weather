"""Offline checks of gate 2 (ten variables, raw upper bounds, improvement rewarded) and of the round reference (students
independent within a round, shared between rounds). No GPU, no model, no LLM.

  python anneal/tests/test_gate2_rounds.py      (the scorecard's bootstrap, from scorecard/ of this repository, is the reference)
"""

import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(REPO / 'scorecard' / 'modelside'), str(REPO / 'scorecard')]
import numpy as np  # noqa: E402
import scorecard as SC  # noqa: E402
import rules as RL  # noqa: E402
import controller as C  # noqa: E402

ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


V = list(C.GATE2_VARS)
LEADS = [1, 4, 8, 12, 20]
rng = np.random.default_rng(7)
n = 90


def short(mse20):
    """a kit short reading with day-5 MSE mse20 [n, len(V)] (the other leads are copies)"""
    m = np.repeat(np.asarray(mse20)[:, None, :], len(LEADS), 1)
    return {
        'starts': [f's{i}' for i in range(n)],
        'leads': LEADS,
        'skill_vars': V + ['msl'],
        'gate2_vars': V,
        'mse': np.concatenate([m, np.ones((n, len(LEADS), 1))], 2).tolist(),
    }


o = rng.random((n, len(V))) + 1.0
# gate 2, entry
c1 = o * (1 + 0.01 * rng.standard_normal(o.shape))
e = RL.gate2_entry(short(c1), short(o), V, 1.05, 4)
same = all(
    abs(e['upper95'][v] - SC.block_bootstrap_ratio_upper(c1[:, k], o[:, k], block=4)[1]) < 1e-12
    for k, v in enumerate(V)
)
check('entry: upper bounds = the scorecard bootstrap (block 4), variable by variable', same)
check('entry: ok when every variable is within 1.05', e['ok'], f"worst {e['worst']} {e['worst_upper95']:.4f}")
c2 = c1.copy()
c2[:, 4] = o[:, 4] * 1.05004**2
e2 = RL.gate2_entry(short(c2), short(o), V, 1.05, 4)
check(
    'entry: one variable over (q500, ratio 1.05004) fails, no rounding',
    not e2['ok'] and e2['worst'] == 'q500',
    f"{e2['worst_upper95']:.6f}",
)
c3 = c1.copy()
c3[5, 2] = np.nan
e3 = RL.gate2_entry(short(c3), short(o), V, 1.05, 4)
check('entry: a non-finite candidate start fails with a reason', not e3['ok'] and e3['issue'], e3['issue'])
e4 = RL.gate2_entry(short(c1), short(o), V, 1.05, 200)
check('entry: fewer starts than one block fails with a reason', not e4['ok'] and e4['issue'], e4['issue'])
s5 = short(c1)
s5['starts'] = list(reversed(s5['starts']))
check('entry: readings on different starts fail', not RL.gate2_entry(s5, short(o), V)['ok'])
# gate 2, improvement
best = o * (1 + 0.005 * rng.standard_normal(o.shape))
gain = best * 0.97**2
v6 = RL.gate2_versus(short(gain), short(best), short(o), V, 4, 0.05)
check(
    'versus: a 3 % gain on every variable is better',
    v6['better'],
    f"G {v6['G_new']} vs {v6['G_best']}, upper {v6['upper']}",
)
v7 = RL.gate2_versus(short(best * (1 + 0.003 * rng.standard_normal(o.shape))), short(best), short(o), V, 4, 0.05)
check('versus: noise alone is not better', not v7['better'], f"upper {v7['upper']}")
# the keep rule with the reward
mv = lambda T, g1, nr, lv: {'T': T, 'g1_first': g1, 'n_rules': nr, 'leave': lv}  # noqa: E731
same4 = [mv(30 + i, 100, 10, 1461) for i in range(4)]
k1, t1, _ = RL.judge(same4, same4, {}, gate2=v6)
check('judge: KEEP on a gate-2 gain alone', k1, t1)
k2, t2, _ = RL.judge([mv(60 + i, 100, 10, 1461) for i in range(4)], same4, {}, gate2=v6)
check('judge: not kept when T gets worse, whatever the gate-2 gain', not k2, t2)
check('judge: not kept with neither', not RL.judge(same4, same4, {}, gate2=v7)[0])
check('judge: KEEP on T as before', RL.judge([mv(10 + i, 100, 10, 1461) for i in range(4)], same4, {})[0])
# gate 2 worse: G of the candidate clearly above the reference's
loss = best * 1.03**2
v8 = RL.gate2_versus(short(loss), short(best), short(o), V, 4, 0.05)
check('versus: a 3 % loss on every variable is worse', v8['worse'] and not v8['better'], f"lower {v8['lower']}")
check('versus: noise alone is not worse', not v7['worse'], f"lower {v7['lower']}")
k9, t9, _ = RL.judge([mv(10 + i, 100, 10, 1461) for i in range(4)], same4, {}, gate2=v8)
check('judge: not kept when gate 2 is worse, whatever the gain in T', not k9, t9)

# the controller, on a fake run
d = Path(tempfile.mkdtemp())
(d / 'm.json').write_text('{}')
(d / 'run.json').write_text(
    json.dumps(dict(C.DEFAULTS, deadline=time.time() + 3600, export_dir=str(d), machine_file=str(d / 'm.json')))
)
run = C.Run(d)
check('gate2_entry_ok: no comparison never passes', C.gate2_entry_ok({'ok': True}) is False)
check('gate2_entry_ok: the raw entry passes', C.gate2_entry_ok({'comparison': {'gate2': e}}) is True)
check('gate2_entry_ok: an entry with a reason does not pass', C.gate2_entry_ok({'comparison': {'gate2': e3}}) is False)
run.jput('original_dev.json', {'panel': {'short': short(o)}})
for rid, m in (('R1', best), ('R2', gain), ('R3', best)):
    (run.state / 'readings' / f'{rid}.json').write_text(json.dumps({'panel': {'short': short(m)}}))
mem = lambda Ts: [
    {
        'gate3': {'v4': {'T': t}},
        'gate1': {'first_step': 100, 'n_rules_triggered': 10},
        'leave_step': None,
        'finite': True,
    }
    for t in Ts
]  # noqa: E731
run.jput('best.json', {'name': 'B0', 'id': 'R1', 'members': mem([30, 31, 32, 33]), 'round': 1, 'who': 'student_a'})
run.ctl(phase='repair', rnd=2)
g = C.gate2_versus(run, {'panel': {'short': short(gain)}}, 'R1')
check('controller.gate2_versus against the round reference', g['better'], f"upper {g['upper']}")
run.add(
    'kept',
    {
        'name': 'Sa2_01',
        'who': 'student_a',
        'round': 2,
        'id': 'R2',
        'members': mem([30, 31, 32, 33]),
        'summary_year': {},
    },
)
run.add(
    'kept',
    {
        'name': 'Sb2_01',
        'who': 'student_b',
        'round': 2,
        'id': 'R3',
        'members': mem([10, 11, 12, 13]),
        'summary_year': {},
    },
)
dm = C.distance_md(run)
check('DISTANCE.md hides the versions kept in the round under way', 'Sa2_01' not in dm and 'Sb2_01' not in dm)
check('best.json does not change during the round', run.jget('best.json')['name'] == 'B0')
new = C.close_round(run, 2)
wins = [e for e in run.rows('events') if e['event'] == 'new_best'][-1]['wins']
check(
    'close_round: the version that beats the other wins (T 10-13 over a gate-2 gain at T 30-33)',
    new and new['name'] == 'Sb2_01',
    json.dumps(wins),
)
check('best.json changes at the end of the round', run.jget('best.json')['name'] == 'Sb2_01')
run.ctl(phase='card', rnd=3)
check(
    'DISTANCE.md shows them from the next round on', 'Sa2_01' in C.distance_md(run) and 'Sb2_01' in C.distance_md(run)
)

# what a role reads carries no drift of the global means
(run.state / 'readings' / 'R9.json').write_text(json.dumps({
    'panel': {'short': {'drift_rate_mean': {'t2m': 1}, 'drift_rate_per_step': [[1]], 'mse': []}},
    'comparison': {'drift_rate': {'t2m': {}}, 'gate2': {}}, 'twin': {'short': {'drift_rate_mean': {}}, 'comparison': {'drift_rate': {}}}}))
check('a reading as a role gets it has no drift', 'drift' not in C.public_reading(run, 'R9'))
check('the run keeps its own copy with the drift', 'drift' in (run.state / 'readings' / 'R9.json').read_text())
check('a role\'s summary has no drift', 'drift' not in json.dumps(C.summary(run, json.loads((run.state / 'readings' / 'R9.json').read_text()))))
print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
