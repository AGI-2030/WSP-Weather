"""Offline checks of controller fixes (GPU claims, retest seeds, card settling, spend accounting and related items).
No GPU, no model, no LLM: the controller's functions run on a temporary run directory; measurements and agent turns
are replaced by small stand-ins where a test needs them.

  python tests/test_release_fixes.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import controller as C  # noqa: E402

ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


def new_run(**cfg):
    d = Path(tempfile.mkdtemp())
    (d / 'm.json').write_text('{}')
    full = dict(C.DEFAULTS, deadline=time.time() + 3600, export_dir=str(d), machine_file=str(d / 'm.json'))
    full.update(cfg)
    (d / 'run.json').write_text(json.dumps(full))
    run = C.Run(d)
    for role in C.ROLES:
        (run.d / role / 'workspace' / 'forge' / 'state').mkdir(parents=True, exist_ok=True)
    return run


def member(T):
    return {'seed': 0, 'gate3': {'v4': {'T': T}}, 'gate1': {'first_step': 100, 'n_rules_triggered': 10}, 'leave_step': None, 'finite': True}


# ---------------------------------------------------------------- 4. jl() and a line being written
run = new_run()
f = run.state / 'x.jsonl'
f.write_text('{"a": 1}\n{"a": 2}\n{"a": 3, "b": ')
check('4. jl skips a last line still being written', C.jl(f) == [{'a': 1}, {'a': 2}])
f.write_text('{"a": 1}\nnot json\n{"a": 3}\n')
check('4. jl skips a broken line in the middle and goes on', C.jl(f) == [{'a': 1}, {'a': 3}])
check('4. jl of a missing file is empty', C.jl(run.state / 'none.jsonl') == [])

# ---------------------------------------------------------------- 1. the round's reference is on disk
run = new_run()
run.jput('original_members.json', [member(50)])
r1 = C.round_ref(run, 1)
check('1. round 1 reference = the unmodified model', r1['id'] is None and r1['name'] == 'unmodified model')
run.jput('best.json', {'name': 'Sa1_01', 'id': 'R6', 'members': [member(30)], 'round': 1, 'who': 'student_a'})
check('1. the reference does not follow best.json once written', C.round_ref(run, 1)['name'] == 'unmodified model')
check('1. ref_r1.json is on disk', (run.state / 'ref_r1.json').exists())
r2 = C.round_ref(run, 2)
check('1. round 2 reference = the best version when round 2 began', r2['name'] == 'Sa1_01' and r2['id'] == 'R6')
run.jput('best.json', {'name': 'Sb2_01', 'id': 'R9', 'members': [member(20)], 'round': 2, 'who': 'student_b'})
check('1. after close_round of round 2, round 2 is still judged against Sa1_01', C.round_ref(run, 2)['name'] == 'Sa1_01')

# the student's track survives a restart: stuck count and stop
run = new_run()
run.jput('original_members.json', [member(50)])
run.jput('track_r1_student_a.json', {'stuck': 3, 'stop': None})
check('1. student_stop reads the stuck count from disk', C.student_stop(run, 'student_a', 1, run.jget('track_r1_student_a.json')) == 'stuck')
run.jput('track_r1_student_b.json', {'stuck': 0, 'stop': 'max_submissions'})
out = {}
calls = []
C_agent = C.agent
C.agent = lambda *a, **k: calls.append(a) or (0, None)
C.repair_track(run, 'student_b', 1, out)
C.agent = C_agent
check('1. a track that ended before a restart does not start again', out == {'student_b': 'max_submissions'} and not calls)

# ---------------------------------------------------------------- 2. a student thread that raises is reported
run = new_run()
errors = C.run_threads(run, [('student_a', lambda: 1 / 0), ('student_b', lambda: None)])
ev = [e for e in run.rows('events') if e['event'] == 'thread_error']
check('2. run_threads returns the error of the thread that raised', list(errors) == ['student_a'] and 'ZeroDivisionError' in errors['student_a'])
check('2. and writes it to the events with its traceback', ev and ev[0]['job'] == 'student_a' and 'ZeroDivisionError' in ev[0]['traceback'])

# the round loop puts it in outs and a track_end event (as loop does)
outs = {}
for role, err in errors.items():
    outs[role] = err
check('2. the student appears in the round stops with the error', outs.get('student_a', '').startswith('error:'))

# ---------------------------------------------------------------- 3. the card is free text
run = new_run()
tw = run.d / 'teacher' / 'workspace'
(tw / 'notes' / 'diag').mkdir(parents=True)
(tw / 'notes' / 'diag' / 'drift.py').write_text('print(1)\n')
(tw / 'notes' / 'big.npy').write_bytes(b'0' * 10)
S = {'issues': [], 'read': []}
for what, body in {'no file': None, 'an empty file': '  \n'}.items():
    (tw / 'taskcard.md').unlink(missing_ok=True)
    if body is not None:
        (tw / 'taskcard.md').write_text(body)
    check(f'3. {what} is returned to the teacher', not C.settle_card(run, 1, S, None, 0, False) and S['issues'])
(tw / 'taskcard.md').write_text('any text at all, no block, no schema')
check('3. unchanged after a turn is returned', not C.settle_card(run, 1, S, 'any text at all, no block, no schema', 0, False))
check('3. free text is accepted', C.settle_card(run, 1, S, None, 0, False) and not S['issues'])
check('3. the card is published', (run.state / 'taskcard_r1.md').read_text().startswith('any text'))
check('3. the teacher\'s notes go with it (text files only)',
      (run.state / 'card_notes' / 'r1' / 'diag' / 'drift.py').exists() and not (run.state / 'card_notes' / 'r1' / 'big.npy').exists())
check('3. no card-schema code is left', not any(hasattr(C, n) for n in ('check_card', 'outside_card', 'targets_of', 'evidence_ids')))

# ---------------------------------------------------------------- 5. gate-2 variables
run = new_run()
run.jput('names.json', {'gate2_vars': []})
try:
    C.check_gate2_vars(run)
    check('5. no gate-2 variable: the run stops', False)
except SystemExit as ex:
    check('5. no gate-2 variable: the run stops', 'none of the gate-2 variables' in str(ex))
run = new_run()
nine = [v for v in C.GATE2_VARS if v != 'q500']
run.jput('names.json', {'gate2_vars': nine})
C.check_gate2_vars(run)
cfg = json.loads((run.d / 'run.json').read_text())
check('5. nine variables (no q500): run.json records the variables used and the missing one',
      cfg.get('gate2_vars') == nine and cfg.get('gate2_vars_missing') == ['q500'])
check('5. and an event says so', any(e['event'] == 'gate2_variables_missing' for e in run.rows('events')))

# ---------------------------------------------------------------- 6. the test hook is not in controller.py
src = (HERE / 'controller.py').read_text()
check('6. controller.py has no test_force_first_keep', 'test_force_first_keep' not in src and 'HARNESS TEST' not in src)
check('6. the dry loop lives in tests/dry_loop.py', (HERE / 'tests' / 'dry_loop.py').exists())

# ---------------------------------------------------------------- 7. halt finds only the run's own processes
if Path('/proc').exists():
    base = Path(tempfile.mkdtemp())
    x1, x10 = base / 'x1', base / 'x10'
    for d in (x1, x10):
        (d / 'teacher').mkdir(parents=True)
    sleeper = lambda *argv: subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', *argv])  # noqa: E731
    p1 = sleeper('loop', '--run-dir', str(x1))
    p10 = sleeper('loop', '--run-dir', str(x10))
    ptail = sleeper('tail', str(x1 / 'state' / 'events.jsonl'))
    (x1 / 'run.pid').write_text(str(p1.pid))
    (x10 / 'run.pid').write_text(str(p10.pid))
    time.sleep(0.5)
    found = C.processes_of_run(x1, C.process_table())
    check('7. halt of x1 finds the x1 controller', p1.pid in found)
    check('7. and not the x10 controller nor a tail of x1\'s log', p10.pid not in found and ptail.pid not in found, str(found))
    for p in (p1, p10, ptail):
        p.kill()
else:
    print('SKIP 7. halt (no /proc on this machine; the check runs on Linux)')

# ---------------------------------------------------------------- 8. the teacher's turn limit holds
run = new_run(card_turns=2, card_rescue_turns=0, teacher_meas_min=1000, est_short_min=1, est_year_member_min=1)
run.jput('names.json', {'gate1_rules': [], 'gate3_items': [], 'editable': [], 'sites': [], 'gate2_vars': list(C.GATE2_VARS)})
tw = run.d / 'teacher' / 'workspace'
turns, measured = [], []


def fake_agent(run_, role, text, kind, sid=None):  # every turn asks for one more measurement, never writes a card
    turns.append(kind)
    (tw / 'probes' / f'p{len(turns)}').mkdir(parents=True, exist_ok=True)
    (tw / 'probes' / f'p{len(turns)}' / 'probe.py').write_text('def make(M, tools):\n    return {}\n')
    (tw / 'requests.json').write_text(json.dumps([{'kind': 'probe', 'dir': f'probes/p{len(turns)}'}]))
    return 0, 'sid'


def fake_requests(run_, role, phase, rnd=None, left=None, budget=None, slots=None):
    measured.append(1)
    row = {'id': f'R{len(measured)}', 'who': role, 'kind': 'probe', 'name': 'p', 'phase': phase, 'round': rnd, 'ok': True,
           'labels': [], 'summary': {}, 'meas_min': 1}
    run_.add('measured', row)
    (tw / 'requests.json').unlink(missing_ok=True)
    return 1, []


saved = (C.agent, C.do_requests, C.refresh)
C.agent, C.do_requests, C.refresh = fake_agent, fake_requests, lambda *a, **k: None
r = C.phase_card(run, 1)
C.agent, C.do_requests, C.refresh = saved
check('8. a teacher that only asks for measurements gets exactly card_turns turns', len(turns) == 2, str(turns))
check('8. the requests of the last turn are not measured', len(measured) == 1, f'{len(measured)} measured')
check('8. and the round ends without a card', r == 'no_card')
check('8. the refusal is told to the teacher', 'last turn' in (tw / 'forge' / 'state' / 'last_requests.json').read_text())

# ---------------------------------------------------------------- minor: retest resumes, claim_gpu timeout
run = new_run(gpu_wait_min=0, allowed_gpus=[7])
C.GPU_CLAIMS.clear()
C.GPU_CLAIMS[7] = 19.0  # another job of this controller holds card 7
saved_free = C.free_gib
C.free_gib = lambda: {7: 0.0}
try:  # a timeout hands out no card: GpuTimeout, and nothing is claimed
    C.claim_gpu(run, 7, 'test')
    timed_out = False
except C.GpuTimeout:
    timed_out = True
C.free_gib = saved_free
check('minor: a wait timeout raises GpuTimeout (no card is handed out)', timed_out)
check('minor: after a wait timeout the other claim is left alone', C.GPU_CLAIMS.get(7) == 19.0, str(C.GPU_CLAIMS))

run = new_run()
run.jput('best.json', {'name': 'B', 'id': 'R1', 'members': [member(30)], 'round': 1, 'who': 'student_a', 'gate2_ok': True})
good = {'error': None, 'year': {'members': [{'seed': i, 'T': 1} for i in range(C.DEFAULTS['retest_members'])]}}
run.jput('retest.json', {'original': good, 'B': good, 'B_random': {'error': 'blosc', 'year': None}})
ran = []
saved_measure = C.measure
C.measure = lambda run_, slot, src, name, **k: ran.append(name) or {
    'ok': True, 'error': None, 'panel': {'year': {'members': [dict(member(1), seed=i) for i in range(3)]}}}
C.phase_final(run, 'test')
C.measure = saved_measure
check('minor: a resumed retest runs only the failed job again', ran == ['B_random_retest'], str(ran))
check('minor: retest_status says complete afterwards', (run.jget('retest_status.json') or {}).get('complete') is True)

# ---------------------------------------------------------------- merge_parts: a missing member is a failure
a = {'ok': True, 'wall_min': 1, 'panel': {'short': {}, 'year': {'members': [{'seed': 0}]}}}
b = {'ok': False, 'error': 'timeout', 'wall_min': 2}
m = C.merge_parts([(0, a), (1, b)])
check('merge_parts: one failed member makes the reading a failure', m['ok'] is False and 'member 1' in m['error'])

# ================================================================ further fixes
# ---------------------------------------------------------------- A. retest: every expected seed exactly once
year = lambda seeds: {'error': None, 'year': {'members': [{'seed': s} for s in seeds]}}  # noqa: E731
expected = [0, 1, 2]
for seeds, want in (([0], False), ([0, 0, 2], False), ([0, 1, 3], False), ([2, 0, 1], True)):
    chk = C.seed_check(expected, year(seeds))
    info = {k: chk[k] for k in ('missing', 'duplicated', 'unexpected') if chk[k]}
    check(f'A. retest of 3 members returning {seeds}: {"complete" if want else "incomplete"}', chk['complete'] is want, str(info))
chk = C.seed_check(expected, {'error': None, 'year': {'members': [{'seed': 0}, {'seed': 1}, {'T': 5}]}})
check('A. a member without a seed field is incomplete', not chk['complete'] and chk['no_seed'] == 1)
chk = C.seed_check(expected, {'error': 'blosc', 'year': {'members': [{'seed': s} for s in expected]}})
check('A. all seeds but a measurement error: incomplete', not chk['complete'])
check('A. not measured at all: incomplete', not C.seed_check(expected, None)['complete'])

# resume from disk: two versions complete, the random control has one seed of three
run = new_run(retest_members=3)
run.jput('best.json', {'name': 'B', 'id': 'R1', 'members': [member(30)], 'round': 1, 'who': 'student_a', 'gate2_ok': True})
run.jput('retest.json', {'original': year([0, 1, 2]), 'B': year([2, 1, 0]), 'B_random': year([0])})
calls = []
replies = iter([{'ok': True, 'error': None, 'panel': {'year': {'members': [dict(member(1), seed=s) for s in (1, 0, 2)]}}}])
saved_measure = C.measure
C.measure = lambda run_, slot, src, name, **k: calls.append(name) or next(replies)
C.phase_final(run, 'test')
C.measure = saved_measure
st = run.jget('retest_status.json')
check('A. resume: only the incomplete version is measured again', calls == ['B_random_retest'], str(calls))
check('A. resume: the complete ones are kept as they were', run.jget('retest.json')['original'] == year([0, 1, 2]))
check('A. resume: complete once all three hold seeds 0, 1, 2', st['complete'] is True, str(st.get('failed')))

# the report names the version and the seeds when a retest stays incomplete
run = new_run(retest_members=3)
run.jput('retest.json', {'original': year([0, 0, 2])})
C.measure = lambda run_, slot, src, name, **k: {'ok': True, 'error': None, 'panel': {'year': {'members': [{'seed': 0}]}}}
C.phase_final(run, 'test')
C.measure = saved_measure
st = run.jget('retest_status.json')
report = (run.d / 'REPORT.md').read_text()
check('A. an incomplete retest: retest_status names the version and the seed difference',
      st['complete'] is False and st['versions']['original']['missing'] == [1, 2], json.dumps(st['versions']['original']))
check('A. and the report says INCOMPLETE with the seeds', 'INCOMPLETE' in report and 'missing [1, 2]' in report)


# ---------------------------------------------------------------- B. a student thread raises: no winner this round
def loop_run():
    """a run at the repair phase of round 1, with a card, a baseline, and a reference = the unmodified model"""
    run = new_run(max_rounds=1, skip_retest=True, round_min_left_min=0)
    run.jput('names.json', {'gate1_rules': ['R-c t2m'], 'gate3_items': [], 'editable': [], 'sites': [],
                            'gate2_vars': list(C.GATE2_VARS), 'kinds': {}})
    run.jput('original_members.json', [member(50)] * 4)
    run.jput('original_dev.json', {'panel': {'short': {}}})
    (run.state / 'taskcard_r1.md').write_text('card')
    run.ctl(phase='repair', rnd=1)
    return run


def fake_track(behaviour):
    """repair_track stand-in: 'crash' raises after nothing; 'keep' records a KEEP of a clearly better candidate;
    'exhausted' ends the track by the protocol"""
    def track(run, role, rnd, out):
        what = behaviour[role]
        if what == 'crash':
            raise RuntimeError(f'{role}: simulated crash in the student track')
        if what == 'keep':
            row = C.record(run, role, 'candidate', f'S{role[-1]}1_01', {'ok': True, 'error': None,
                           'panel': {'year': {'members': [member(5)] * 4}}}, phase='repair', round=rnd,
                           verdict='KEEP', reference='unmodified model')
            run.add('measured', row)
            run.add('kept', {'name': f'S{role[-1]}1_01', 'who': role, 'round': rnd, 'id': row['id'],
                             'members': [member(5)] * 4, 'gate2_ok': True, 'reference': 'unmodified model',
                             'summary_year': {}})
            out[role] = 'max_submissions'
        else:
            run.add('segments', {'who': role, 'round': rnd, 'stop': 'exhausted', 'reason': 'test'})
            out[role] = 'exhausted'
    return track


def run_loop(run, behaviour):
    saved = (C.repair_track, C.make_role, C.ensure_proxy, C.gate2_versus)
    C.repair_track = fake_track(behaviour)
    C.make_role = C.ensure_proxy = lambda *a, **k: None
    C.gate2_versus = lambda *a, **k: {'better': False}
    try:
        C.loop(run)
    finally:
        C.repair_track, C.make_role, C.ensure_proxy, C.gate2_versus = saved


run = loop_run()
run_loop(run, {'student_a': 'crash', 'student_b': 'keep'})
rows = run.rows('rounds')
evs = [e['event'] for e in run.rows('events')]
check('B. A crashes, B kept a winner: the round is marked incomplete on disk',
      (run.jget('round_status_r1.json') or {}).get('status') == 'incomplete'
      and 'student_a' in run.jget('round_status_r1.json')['failed'], json.dumps(run.jget('round_status_r1.json'))[:160])
check('B. rounds.jsonl says incomplete, with the failed role and its reason',
      rows and rows[-1]['status'] == 'incomplete' and 'simulated crash' in str(rows[-1]['failed']))
check("B. B's KEEP is still on record", any(k['name'] == 'Sb1_01' for k in run.rows('kept'))
      and any(m['name'] == 'Sb1_01' for m in run.rows('measured')))
check('B. no new_best for the round, best.json unchanged (still the unmodified model)',
      'new_best' not in evs and run.jget('best.json') is None)
check("B. the crash is in A's stop and in the events", str(rows[-1]['stops'].get('student_a', '')).startswith('error:')
      and 'thread_error' in evs and 'round_incomplete' in evs)

# restart: the same round again (as after a crash right before rounds.jsonl was written)
lines = (run.state / 'rounds.jsonl').read_text().splitlines()
(run.state / 'rounds.jsonl').write_text('\n'.join(lines[:-1]) + ('\n' if lines[:-1] else ''))
run.ctl(phase='repair', rnd=1)
run_loop(run, {'student_a': 'keep', 'student_b': 'keep'})  # even if A now "succeeds", the round stays incomplete
evs2 = [e['event'] for e in run.rows('events')]
check('B. after a restart the round is still incomplete and no winner is chosen',
      run.jget('best.json') is None and 'new_best' not in evs2 and run.rows('rounds')[-1]['status'] == 'incomplete')
# the real repair_track of the crashed student, after a restart: it reads its track file and does not start again
out, turns = {}, []
saved_agent = C.agent
C.agent = lambda *a, **k: turns.append(a) or (0, None)
C.repair_track(run, 'student_a', 1, out)
C.agent = saved_agent
check('B. after a restart the crashed track (real repair_track) is not run again',
      not turns and str(out.get('student_a', '')).startswith('error:'), str(out))

# both threads normal, one student exhausted by the protocol: a normal round, the winner is chosen
run = loop_run()
run_loop(run, {'student_a': 'exhausted', 'student_b': 'keep'})
check('B. both threads normal, A exhausted, B kept: the round is complete and B becomes the best version',
      run.rows('rounds')[-1]['status'] == 'complete' and (run.jget('best.json') or {}).get('name') == 'Sb1_01'
      and not (run.state / 'round_status_r1.json').exists())

# ---------------------------------------------------------------- C. a snapshot of every agent turn
run = new_run()
r = run.d / 'teacher'
(r / 'card_ro').mkdir(parents=True, exist_ok=True)
(r / 'card_ro' / 'taskcard.md').write_text('card')
(r / 'workspace' / 'notes').mkdir(parents=True, exist_ok=True)
(r / 'workspace' / 'notes' / 'a.py').write_text('x = 1')
(r / 'workspace' / 'big.npy').write_bytes(b'0' * (C.SNAPSHOT_MAX_BYTES + 1))
(r / 'workspace' / '.home').mkdir(exist_ok=True)
(r / 'workspace' / '.home' / 'secret').write_text('not copied')
(r / 'workspace' / '.prompt.md').write_text('the prompt')
(r / 'transcript.jsonl').write_text('{"old": 1}\n{"new": 2}\n')
C.snapshot_turn(run, 'teacher', 'card:1:0:card', len('{"old": 1}\n'))
snap = run.d / 'turns' / '001_teacher_card-1-0-card'
check('C. snapshot: prompt, card, workspace and this turn\'s transcript are kept',
      (snap / 'prompt.md').read_text() == 'the prompt' and (snap / 'card' / 'taskcard.md').exists()
      and (snap / 'workspace' / 'notes' / 'a.py').exists() and (snap / 'transcript.jsonl').read_text() == '{"new": 2}\n')
check('C. snapshot: large files are listed, not copied; .home is left out',
      not (snap / 'workspace' / 'big.npy').exists() and 'big.npy' in (snap / 'not_copied.txt').read_text()
      and not (snap / 'workspace' / '.home').exists())
C.snapshot_turn(run, 'teacher', 'card:1:1:card_readings', 0)
check('C. snapshots are numbered in order', (run.d / 'turns' / '002_teacher_card-1-1-card_readings').exists())

# ---------------------------------------------------------------- the cards of a running run can be changed
run = new_run(allowed_gpus=[0, 2], mem_gib=17.0)
free = {0: 30.0, 2: 30.0, 3: 30.0, 5: 39.0}
C_free = C.free_gib
C.free_gib = lambda: dict(free)
g = C.claim_gpu(run, 0, 'student_a'); C.release_gpu(g, run)
check('G. without gpus.json the run uses its configured cards', g == 0)
(run.d / 'gpus.json').write_text(json.dumps({'allowed_gpus': [3, 5], 'prefer': [5]}))
g = C.claim_gpu(run, 0, 'student_a'); C.release_gpu(g, run)
check('G. gpus.json replaces the cards at the next claim, preferred card first', g == 5)
free[5] = 5.0
g = C.claim_gpu(run, 0, 'student_a'); C.release_gpu(g, run)
check('G. a preferred card without room gives way to another allowed card', g == 3)
check('G. the change is written to the events once', len([e for e in run.rows('events') if e['event'] == 'gpus_changed']) == 1)
C.free_gib = C_free
# ---------------------------------------------------------------- spend from token usage (streamed answers carry no cost)
run = new_run()
run.jput('prices.json', {'model-priced-example': {'input_cost_per_token': 4e-06, 'output_cost_per_token': 2e-05,
                                                  'cache_read_input_token_cost': 2e-07, 'cache_creation_input_token_cost': 5e-06}})
rows = [
    {'model': 'model-priced-example', 'usage': {'input_tokens': 2, 'output_tokens': 899, 'cache_read_input_tokens': 74845,
                                                'cache_creation_input_tokens': 972}, 'cost': None},
    {'model': 'model-unpriced-example', 'usage': {'output_tokens': 10}, 'cost': None},          # no price known
    {'model': 'model-unpriced-example', 'usage': {'output_tokens': 10}, 'cost': 1.5},           # the gateway's own cost
]
(run.d / 'student_a').mkdir(exist_ok=True)
(run.d / 'student_a' / 'llm_usage.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
sp, miss = run.spend()
want = 2 * 4e-06 + 899 * 2e-05 + 74845 * 2e-07 + 972 * 5e-06 + 1.5
check('S. spend: the gateway cost when given, else tokens at the gateway prices', abs(sp - want) < 1e-9, f'{sp:.6f} vs {want:.6f}')
check('S. a request priced neither way is counted as missing', miss == 1)
print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
