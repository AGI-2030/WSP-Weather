"""Every task runs on, and records, the code it was started with (codesnap.py), also when the export tree is refreshed
between or during tasks. No GPU, no model: the "kit" in the trees only reports which code it is.

  1. codesnap: a snapshot holds the tree's code at the time; a later refresh of the tree makes a NEW snapshot; the
     mounts put the snapshot's code over the tree.
  2. a measurement queue worker (a shell script named by WSP_MEASURE_QUEUE; not part of this release), one worker,
     two tasks: the tree is refreshed from code A to code B between them, and also DURING the first task. Task 1 ran
     and recorded A, task 2 B. Skipped when WSP_MEASURE_QUEUE is unset, empty or not an existing file.
  3. the controller: a run started on A keeps measuring with A after the tree is refreshed to B, and records A.

  python tests/test_code_snapshot.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANNEAL = HERE.parent
sys.path.insert(0, str(ANNEAL))
import codesnap as CS  # noqa: E402

_queue = os.environ.get('WSP_MEASURE_QUEUE', '').strip()
QUEUE = Path(_queue) if _queue else None   # Path('') would be '.', which exists, so keep None when unset
FAKE_JAIL = HERE / 'fake_jail.sh'
ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


# a fake kit: reports its own version, and sleeps if asked (so that the tree can be refreshed during the task)
KIT = '''import json, sys, time
from pathlib import Path
VERSION = "{v}"
HERE = Path(__file__).resolve().parent
out = sys.argv[sys.argv.index("--out") + 1]
f = HERE.parent / "waterlevel" / "code" / "score.py"
if Path(out).parent.joinpath("slow").exists():
    time.sleep(4)
d = (HERE / "code_digest.txt").read_text().strip() if (HERE / "code_digest.txt").exists() else None
Path(out).write_text(json.dumps({{"ok": True, "kit_version": VERSION, "score_version": f.read_text().strip(),
                                 "code_digest": d}}))
'''


def write_code(tree, v):
    """the code of version v in an export tree (a refresh rewrites these files in place)"""
    (tree / 'anneal').mkdir(parents=True, exist_ok=True)
    (tree / 'anneal' / 'kit.py').write_text(KIT.format(v=v))
    (tree / 'anneal' / 'kit_env.json').write_text('{"model": "fake"}')
    (tree / 'waterlevel' / 'code').mkdir(parents=True, exist_ok=True)
    (tree / 'waterlevel' / 'code' / 'score.py').write_text(f'score {v}\n')
    (tree / 'anneal' / 'code_digest.txt').write_text(CS.digest(tree) + '\n')
    (tree / 'weather').mkdir(exist_ok=True)
    (tree / 'weather' / 'data.bin').write_text('data')
    return CS.digest(tree)


# ---------------------------------------------------------------- 1. codesnap
base = Path(tempfile.mkdtemp())
tree = base / 'exp' / 'fake' / 'dev'
dA = write_code(tree, 'A')
gA, pA = CS.snapshot(tree, base / 'snaps')
check('1. the snapshot is named by the digest of the tree', gA == dA and pA.name.startswith(dA))
check('1. the snapshot records its digest', (pA / 'anneal' / 'code_digest.txt').read_text().strip() == dA)
dB = write_code(tree, 'B')
check('1. after the refresh the snapshot of A is unchanged', 'VERSION = "A"' in (pA / 'anneal' / 'kit.py').read_text())
gB, pB = CS.snapshot(tree, base / 'snaps')
check('1. a refresh gives a new digest and a new snapshot', gB == dB != dA and pB != pA)
check('1. the same code again: the same snapshot', CS.snapshot(tree, base / 'snaps')[1] == pB)
m = CS.mounts(tree, pA)
check('1. mounts: the tree first, then its code from the snapshot over it',
      m[:3] == ['--ro', str(tree), '/llma'] and ['--ro', str(pA / 'anneal'), '/llma/anneal'] == m[3:6]
      and ['--ro', str(pA / 'waterlevel/code'), '/llma/waterlevel/code'] == m[6:9])

# ---------------------------------------------------------------- 2. the queue worker, A -> B between and during tasks
if QUEUE is None or not QUEUE.is_file():
    print('SKIP 2. queue worker test: WSP_MEASURE_QUEUE unset or not a file', str(QUEUE or ''))
else:
    root = Path(tempfile.mkdtemp())
    exports, out = root / 'exports', root / 'out'
    tree = exports / 'fake' / 'dev'
    dA = write_code(tree, 'A')
    (out / 'fake' / 't1' / 'year' / 'workspace').mkdir(parents=True)
    (out / 'fake' / 't1' / 'year' / 'workspace' / 'slow').write_text('')   # task 1 runs for 4 s
    (root / 'ops' / 'gd-baseline').mkdir(parents=True)   # the worker also mounts this directory at /ops
    tasks = root / 'tasks.txt'
    tasks.write_text('t1 - year\nt2 - year\n')
    for name in ('t1', 't2'):
        (root / f'{name}.pt').write_text('cand')
    tasks.write_text(f't1 {root}/t1.pt year\nt2 {root}/t2.pt year\n')
    env = dict(os.environ, GDB_TEST='1', GDB_ROOT=str(root), GDB_EXPORTS=str(exports), GDB_OUT=str(out),
               CODESNAP=str(ANNEAL / 'codesnap.py'), SNAPS=str(root / 'snaps'), LAUNCH=str(FAKE_JAIL))
    # the worker: python /llma/anneal/kit.py runs the fake kit (python3 on this machine)
    shim = root / 'bin'
    shim.mkdir()
    (shim / 'python').write_text('#!/bin/bash\nexec python3 "$@"\n')
    (shim / 'python').chmod(0o755)
    env['PATH'] = f'{shim}:{env["PATH"]}'
    p = subprocess.Popen(['bash', str(QUEUE), '0', 'fake', str(tasks)], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    # refresh A -> B while task 1 is running (after its snapshot is taken)
    t0 = time.time()
    while not (out / 'fake' / 'queue.log').exists() or 'start t1' not in (out / 'fake' / 'queue.log').read_text():
        time.sleep(0.2)
        if time.time() - t0 > 30:
            break
    time.sleep(1.5)
    dB = write_code(tree, 'B')
    log = p.communicate(timeout=120)[0]
    r1 = json.loads((out / 'fake' / 't1' / 'year' / 'workspace' / 'out.json').read_text())
    r2 = json.loads((out / 'fake' / 't2' / 'year' / 'workspace' / 'out.json').read_text())
    rec1 = (out / 'fake' / 't1' / 'year' / 'code_digest.txt').read_text().strip()
    rec2 = (out / 'fake' / 't2' / 'year' / 'code_digest.txt').read_text().strip()
    check('2. task 1 ran code A although the tree became B during it',
          r1.get('kit_version') == 'A' and r1.get('score_version') == 'score A', json.dumps(r1)[:160])
    check('2. task 1 recorded A (out.json and code_digest.txt)',
          r1.get('code_digest_mounted') == dA == rec1 and r1.get('code_digest') == dA)
    check('2. task 2 ran code B', r2.get('kit_version') == 'B' and r2.get('score_version') == 'score B', json.dumps(r2)[:160])
    check('2. task 2 recorded B (out.json and code_digest.txt)',
          r2.get('code_digest_mounted') == dB == rec2 and r2.get('code_digest') == dB)
    check('2. A and B differ', dA != dB)
    if not ok_all:
        print(log[-2000:])

# ---------------------------------------------------------------- 3. the controller: the run keeps the code it started with
import controller as C  # noqa: E402

root = Path(tempfile.mkdtemp())
if shutil.which('timeout') is None:   # the controller calls GNU timeout (absent on macOS): a pass-through stand-in
    (root / 'bin').mkdir()
    (root / 'bin' / 'timeout').write_text('#!/bin/bash\n[ "$1" = -k ] && shift 2\nshift\nexec "$@"\n')
    (root / 'bin' / 'timeout').chmod(0o755)
    os.environ['PATH'] = f'{root / "bin"}:{os.environ["PATH"]}'
exp = root / 'exports' / 'fake'
dA = write_code(exp / 'dev', 'A')
write_code(exp / 'retest', 'A')
snaps = {t: str(CS.snapshot(exp / t, root / 'exports' / 'code-snapshots')[1]) for t in ('dev', 'retest')}
d = root / 'run'
(d / 'logs').mkdir(parents=True)
(d / 'm.json').write_text(json.dumps({'python_env': '/', 'bwrap': '/', 'node_dir': '/', 'claude_dir': '/',
                                      'python_host': sys.executable, 'gateway_url': 'http://x'}))
cfg = dict(C.DEFAULTS, deadline=time.time() + 3600, export_dir=str(exp), machine_file=str(d / 'm.json'),
           code_snapshots=snaps, allowed_gpus=[0])
(d / 'run.json').write_text(json.dumps(cfg))
run = C.Run(d)
C.LAUNCH = str(FAKE_JAIL)
C.claim_gpu = lambda run, g, who: 0
C.release_gpu = lambda g, run: None
C.KIT = 'python3 /llma/anneal/kit.py'
write_code(exp / 'dev', 'B')  # the tree is refreshed after the run started
res = C.measure(run, 'c', None, 'original', tier='short', n_short=1)
check('3. a measurement after the refresh still runs the run\'s code (A)', res.get('kit_version') == 'A', json.dumps(res)[:200])
check('3. and records A', res.get('code_digest') == dA and res.get('code_digest_mounted') == dA)
check('3. a role\'s turn mounts the same snapshot', C.tree_mounts(run, 'dev')[3:6] == ['--ro', str(Path(snaps['dev']) / 'anneal'), '/llma/anneal'])

shutil.rmtree(base, ignore_errors=True)
print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
