"""Unattended driver of the SFNO Adapter-GD ablation (generic residual modules + explicit physical loss + AdamW).

4 stages in WSP order (season -> ageo -> summer -> winter), 6-point grid per stage
(LR in {0.3, 1.0, 3.0} x SIDE in {0.3, 3.0}, 200 updates each), checkpoint chosen by select_ckpt.py on dev,
then evaluate.py (dev 36 + 2020 48 starts) and year_member.sh (2017 x4 + 2020 x3).
Jobs go to the GPUs listed in GD_GPUS (default '0'), one per GPU, only when the GPU has >= 18 GB free.
Python: GD_PYTHON or the interpreter running this script. Output: GD_RUNS or ./runs_adapter_gd beside this file.
  nohup python run_adapter_gd_grid.py > driver.log 2>&1 &
"""
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = os.environ.get('GD_PYTHON') or sys.executable
R = Path(os.environ.get('GD_RUNS') or HERE / 'runs_adapter_gd')
CARDS = [int(c) for c in os.environ.get('GD_GPUS', '0').split(',')]
STAGES = ['season', 'ageo', 'summer', 'winter']
LR = [0.3, 1.0, 3.0]
SIDE = [0.3, 3.0]
UPDATES = 200
STOP = R / 'STOP'


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def free_mb(c):
    r = subprocess.run(['nvidia-smi', '-i', str(c), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return 0


def run_jobs(jobs):
    todo = [j for j in jobs if not Path(j[1]).exists()]
    running = {}
    while todo or running:
        if STOP.exists():
            log('STOP file: waiting for running jobs, starting none')
            todo = []
        for c, (p, j) in list(running.items()):
            if p.poll() is not None:
                ok = Path(j[1]).exists()
                log('end', j[0], 'card', c, 'rc', p.returncode, 'ok' if ok else 'NO OUTPUT')
                del running[c]
        for c in CARDS:
            if not todo:
                break
            if c in running or free_mb(c) < 18000:
                continue
            j = todo.pop(0)
            Path(j[1]).parent.mkdir(parents=True, exist_ok=True)
            lf = open(str(j[1]) + '.log', 'a')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(c))
            running[c] = (subprocess.Popen(j[2], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), j)
            log('start', j[0], 'card', c)
            time.sleep(20)
        time.sleep(30)


def main():
    R.mkdir(parents=True, exist_ok=True)
    base = ''
    finals = {}
    for st in STAGES:
        jobs = []
        for lr, sd in itertools.product(LR, SIDE):
            d = R / st / f'lr{lr}_side{sd}'
            argv = [PY, 'sfno_adapter_gd_train.py', '--stage', st, '--out', str(d), '--lr-mult', str(lr), '--side', str(sd), '--updates', str(UPDATES)]
            if base:
                argv += ['--base', base]
            jobs.append((f'adapter-{st} lr{lr} side{sd}', d / 'cands' / f'u{UPDATES:04d}' / '.candidate.pt', argv))
        run_jobs(jobs)
        if STOP.exists():
            return
        sel = R / st / 'selected.json'
        subprocess.run([PY, 'select_ckpt.py', st, str(R / st / 'lr*'), str(sel)], cwd=str(HERE), check=True)
        s = json.loads(sel.read_text())['selected']
        log('selected adapter-gd', st, json.dumps(s))
        base = s['cand']
        finals[st] = base
    (R / 'adapter_gd_final.json').write_text(json.dumps(finals, indent=1))
    jobs = []
    for s, K in (('dev', 4), ('test', 4)):
        for k in range(K):
            out = R / 'eval' / 'adapter_gd_final' / f'{s}_{k}of{K}.json'
            jobs.append((f'eval adapter_gd_final {s} {k}/{K}', out, [PY, 'evaluate.py', '--cand', base, '--set', s, '--part', f'{k}/{K}', '--out', str(out)]))
    for yr, seeds in (('2017010100', (0, 1, 2, 3)), ('2020010100', (0, 1, 2))):
        for sd in seeds:
            out = R / 'year' / 'adapter_gd_final' / f'{yr}_s{sd}.json'
            jobs.append((f'year adapter_gd_final {yr} s{sd}', out, ['bash', 'year_member.sh', base, yr, str(sd), str(out)]))
    run_jobs(jobs)
    log('ADAPTER-GD ALL DONE')


if __name__ == '__main__':
    main()
