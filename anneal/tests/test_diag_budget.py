"""Students' diagnostic requests in a run with a diagnostic budget (cfg student_diag_min). A fake measurement backend
stands in for kit.py (it records every job it is given and returns at once); no GPU.

  1. a year question measures ONE member, returned on its own; the second needs the first back and a "why_more"
  2. the same files with the same check are not measured again: the earlier reading is returned, free
  3. the budget is the student's total of the round: splitting one large request into many small ones does not get
     around it; a request that would not fit is refused BEFORE it starts, with cheaper checks that fit
  4. a skill check on few starts compares with the unmodified model on the same starts (measured once, by the
     controller, not charged to the student)
  5. submissions (record.json), the baseline and the retest are not touched: submit() still runs 90 starts + twin,
     then the full ensemble
  6. a run without student_diag_min keeps the old request rules (count of requests, the fixed panel)

  python tests/test_diag_budget.py
"""
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import controller as C  # noqa: E402

ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


JOBS = []
MIN = {'per_start': 0.6, 'per_member': 30.0}  # minutes the fake backend reports (example Pangu timing)


def fake_measure(run, slot, src=None, name='x', tier='short', retest=False, randomize=None, probe=False, twin=True,
                 built=False, stop_against=None, targets=None, members=None, seeds=None, n_short=None, base=None,
                 roll_steps=None):
    c = run.cfg
    n_short = c['n_short'] if n_short is None else n_short
    m = 1.0 + (n_short * MIN['per_start'] * (2 if (twin and src is not None and not probe) else 1))
    if tier in ('year', 'full'):
        ss = seeds if seeds is not None else list(range(members or c['year_members']))
        m += MIN['per_member'] * len(ss)
        mem = [{'seed': s, 'gate3': {'v4': {'T': 20.0}}, 'gate1': {'first_step': 60}} for s in ss]
    else:
        mem = []
    if tier == 'roll':
        m += roll_steps * MIN['per_member'] / c['year_steps']
    JOBS.append({'name': name, 'tier': tier, 'n_short': n_short, 'twin': twin, 'seeds': seeds, 'roll_steps': roll_steps,
                 'base': str(base) if base else None, 'src': str(src) if src else None})
    res = {'ok': True, 'error': None, 'tier': tier, 'wall_min': round(m, 2), 'wait_min': 0.0,
           'panel': {'year': {'members': mem}} if mem else {}}
    run.add('timing', {'t': C.now(), 'name': name, 'tier': tier, 'short': n_short, 'members': len(mem), 'retest': retest,
                       'twin': twin and src is not None and not probe, 'rollouts': tier in ('roll', 'full'),
                       'min': res['wall_min'], 'wait_min': 0.0, 'ok': True})
    return res


def new_run(**cfg):
    d = Path(tempfile.mkdtemp())
    (d / 'm.json').write_text('{}')
    full = dict(C.DEFAULTS, deadline=time.time() + 3600, export_dir=str(d), machine_file=str(d / 'm.json'),
                student_diag_min=120, est_short_min=54, est_year_member_min=30, year_steps=1460)
    full.update(cfg)
    (d / 'run.json').write_text(json.dumps(full))
    run = C.Run(d)
    ws = run.d / 'student_b' / 'workspace'
    (ws / 'forge' / 'state').mkdir(parents=True)
    (ws / 'cands' / 'v4').mkdir(parents=True)
    (ws / 'cands' / 'v4' / 'make_candidate.py').write_text('def make(M, tools):\n    return {}\n')
    run.jput('original_members.json', [{'seed': s, 'gate3': {'v4': {'T': 80.0}}, 'gate1': {'first_step': 56}} for s in range(4)])
    run.jput('ref_r1.json', {'name': 'unmodified model', 'id': None, 'members': run.jget('original_members.json')})
    return run, ws


def ask(run, ws, reqs):
    (ws / 'requests.json').write_text(json.dumps(reqs))
    n, notes = C.do_diag_requests(run, 'student_b', 1)
    return n, notes, json.loads((ws / 'forge' / 'state' / 'last_requests.json').read_text())


C.measure = fake_measure

# 1. a year question: one member at a time
run, ws = new_run()
JOBS.clear()
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'year': True, 'why': 'gate 3 in a year'}])
yr = [j for j in JOBS if j['tier'] == 'year']
check('1. "year": true measures ONE member (seed 0), no short forecasts, no twin',
      len(yr) == 1 and yr[0]['seeds'] == [0] and yr[0]['n_short'] == 0 and not yr[0]['twin'], json.dumps(JOBS))
check('1. and its reading is returned at once', n == 1 and back[0].get('reading') and back[0]['check']['seed'] == 0)
first_min = back[0]['minutes']
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'year': True}])
check('1. the second member needs a "why_more"', n == 0 and 'why_more' in back[0].get('refused', ''), back[0].get('refused', '')[:120])
JOBS.clear()
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'year': True,
                                'why_more': 'member 0 gave T 20; is that the candidate or the draw?'}])
check('1. with it, member 1 is measured, alone', n == 1 and [j['seeds'] for j in JOBS] == [[1]])
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'year': True, 'why_more': 'x' * 30}])
check('1. no third member for a diagnosis (probe_year_members = 2)', n == 0 and 'no more' in back[0].get('refused', ''))

# 2. the same request again: the reading is returned, nothing runs, nothing is charged
run, ws = new_run()
ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'check': 'skill', 'starts': 16}])
used = C.diag_used(run, 'student_b', 1)
JOBS.clear()
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'check': 'skill', 'starts': 16}])
check('2. the same check of the same files: nothing is measured again', JOBS == [] and back[0].get('reused') is True, json.dumps(back[0])[:120])
check('2. and nothing is charged', C.diag_used(run, 'student_b', 1) == used)
(ws / 'cands' / 'v4b').mkdir()
(ws / 'cands' / 'v4b' / 'make_candidate.py').write_text((ws / 'cands' / 'v4' / 'make_candidate.py').read_text())
JOBS.clear()
ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4b', 'check': 'skill', 'starts': 16}])
check('2. the same files in another directory are recognised too', JOBS == [])
(ws / 'cands' / 'v4b' / 'make_candidate.py').write_text('def make(M, tools):\n    return {"weights": {}}\n')
JOBS.clear()
ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4b', 'check': 'skill', 'starts': 16}])
check('2. a changed file is measured', len(JOBS) == 1)

# 3. the budget: splitting does not get around it; refused before it starts, with cheaper checks
run, ws = new_run(student_diag_min=90)
for i in range(6):
    (ws / 'cands' / f'p{i}').mkdir()
    (ws / 'cands' / f'p{i}' / 'make_candidate.py').write_text(f'# {i}\ndef make(M, tools):\n    return {{}}\n')
JOBS.clear()
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': f'cands/p{i}', 'year': True} for i in range(6)])
used = C.diag_used(run, 'student_b', 1)
check('3. six one-member requests in one file: only those that fit are measured', n == 2 and len(JOBS) == 2, f'{n} measured, {used:.0f} min')
check('3. the rest are refused before they start', all('over your diagnostic budget' in b.get('refused', '') for b in back[2:]))
JOBS.clear()
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/p5', 'year': True}])
check('3. a new request in a later turn is charged against the same total', n == 0 and JOBS == [] and 'over your diagnostic budget' in back[0]['refused'])
check('3. the refusal names cheaper checks that fit', '"check": "skill"' in back[0]['refused'], back[0]['refused'][-160:])
check('3. the events record the refusal with its estimate', any(e['event'] == 'diag_refused' for e in run.rows('events')))

# 4. a skill check on 16 starts compares with the unmodified model on 16 starts (measured once, not charged)
run, ws = new_run()
JOBS.clear()
ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'check': 'skill', 'starts': 16}])
orig = [j for j in JOBS if j['src'] is None]
cand = [j for j in JOBS if j['src'] is not None]
check('4. the unmodified model on 16 starts is measured once', len(orig) == 1 and orig[0]['n_short'] == 16)
check('4. the candidate on 16 starts, compared with it, no twin by default',
      len(cand) == 1 and cand[0]['n_short'] == 16 and cand[0]['base'].endswith('original_dev_s16.json') and not cand[0]['twin'])
check('4. only the candidate is charged to the student', abs(C.diag_used(run, 'student_b', 1) - (1.0 + 16 * 0.6)) < 1e-6,
      f"{C.diag_used(run, 'student_b', 1):.2f}")
JOBS.clear()
(ws / 'cands' / 'v5').mkdir()
(ws / 'cands' / 'v5' / 'make_candidate.py').write_text('# v5\ndef make(M, tools):\n    return {}\n')
ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v5', 'check': 'skill', 'starts': 16}])
check('4. the next 16-start check reuses that baseline', [j['src'] is None for j in JOBS] == [False])
JOBS.clear()
ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v5', 'check': 'trigger'}])
check('4. a trigger check runs one free run just past the reference\'s latest first trigger',
      len(JOBS) == 1 and JOBS[0]['tier'] == 'roll' and JOBS[0]['roll_steps'] == int(56 * 1.25) + 20, json.dumps(JOBS))

# 5. submissions are not touched
run, ws = new_run()
(ws / 'candidate').mkdir()
(ws / 'candidate' / 'make_candidate.py').write_text('def make(M, tools):\n    return {}\n')
run.jput('original_dev.json', {'panel': {'short': {}}})
JOBS.clear()
C.gate2_versus = lambda run, res, ref_id: {'better': False, 'worse': False, 'G_new': 1.0}
C.labels = lambda run, res: []
C.submit(run, 'student_b', 1, {'change': 'x', 'expectation': 'y'}, 'Sb1_01')
check('5. a submission: short forecasts on all 90 starts with the twin, then the full ensemble',
      [(j['tier'], j['n_short'], j['twin']) for j in JOBS][:1] == [('short', 90, True)] and JOBS[1]['tier'] == 'full'
      and JOBS[1]['seeds'] is None, json.dumps([(j['tier'], j['n_short'], j['twin'], j['seeds']) for j in JOBS]))
check('5. nothing of it is charged to the diagnostic budget', C.diag_used(run, 'student_b', 1) == 0.0)

# 7. a request left over from before the budget (the full panel already measured it) is returned, not measured again
run, ws = new_run()
run.add('measured', {'id': 'R7', 'who': 'student_b', 'kind': 'candidate', 'name': 'b_repair1_7', 'phase': 'repair1',
                     'round': 1, 'ok': True, 'dir': 'cands/v4', 'summary': {'year': {'members': [{'seed': 0}, {'seed': 1}]}},
                     'meas_min': 250.0})
JOBS.clear()
n, notes, back = ask(run, ws, [{'kind': 'candidate', 'dir': 'cands/v4', 'year': True}])
check('7. a leftover request of a reading made with the old panel: returned, nothing runs', JOBS == [] and back[0].get('reading') == 'R7' and back[0].get('reused'))

# 8. only requests made since the budget came into force count (cfg diag_since)
run, ws = new_run(diag_since='2026-11-26T15:00:00Z')
run.add('measured', {'id': 'R9', 'who': 'student_b', 'kind': 'candidate', 'name': 'old', 'phase': 'repair1', 'round': 1,
                     'ok': True, 'dir': 'cands/old', 'summary': {}, 'meas_min': 250.0, 't': '2026-11-26T14:00:00Z'})
check('8. a request measured before diag_since is not charged', C.diag_used(run, 'student_b', 1) == 0.0)

# 6. without student_diag_min: the old rules
run, ws = new_run(student_diag_min=None)
txt = C.fill(run, (C.HERE / 'templates' / 'WORKSPACE.md').read_text())
check('6. without a diagnostic budget the README keeps the fixed panel', 'fixed panel' in txt and 'diagnostic minutes' not in txt)
check('6. with one, the README explains the checks', 'diagnostic minutes' in C.fill(new_run()[0], (C.HERE / 'templates' / 'WORKSPACE.md').read_text()))
print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
