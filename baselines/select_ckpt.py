"""Pick the GD checkpoint of one stage on DEVELOPMENT data only (the in-training evaluation on the stage's fixed
development starts; written before any run finished). Among all runs (learning rate x side weight) and checkpoints:
  score = task ratio + 20 * max(0, G ratio - 1)
  task ratio (to the stage's starting model, update 0 of the same run):
    season  mean |a1 error| over days 5-10 of the fixed starts
    ageo    mean |log(model / ERA5)| of NH 30-70 deg mean |ageostrophic wind|, 500 and 850 hPa, day 5
    summer / winter  mean |log(KE 40-89 / ERA5 climatology)| of NH 30-60N 500 hPa, day 1 and day 5
  G ratio = mean over the 10 gate-2 variables of the day-5 RMSE ratio to update 0 (overall forecast error)
  python select_ckpt.py STAGE RUNS_GLOB OUT.json
"""
import datetime as dt
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402

KEC = C.ke_clim()['NH']


def ke_era(t):
    d = (t - dt.datetime(t.year, t.month, 15)).total_seconds() / 86400
    m0 = t.month - 1
    m1 = (m0 + (1 if d >= 0 else -1)) % 12
    w = abs(d) / 30.4
    return (1 - w) * KEC[m0] + w * KEC[m1]


def task_value(stage, ev):
    v = []
    for r in ev['per_start']:
        t0 = C.tparse(r['start'])
        if stage == 'season':
            v.append(np.mean(np.abs(r['a1_err'][4:10])))
        elif stage == 'ageo':
            m, e = np.array(r['ageo_NH_model'][-1]), np.array(r['ageo_NH_era'][-1])
            v.append(np.mean(np.abs(np.log(m / e))))
        else:
            x = [abs(np.log(r['ke'][k][2] / ke_era(t0 + int(k) * C.H6)[2])) for k in ('4', '20')]
            v.append(np.mean(x))
    return float(np.mean(v))


def G_value(ev):
    return {c: np.mean([r['rmse20'][c] for r in ev['per_start']]) for c in C.GATE2}


def main():
    stage, pat, out = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = []
    for d in sorted(glob.glob(pat)):
        evs = [json.loads(l) for l in open(f'{d}/train.jsonl') if l.startswith('{"eval_u"')]
        if not evs or evs[0]['eval_u'] != 0:
            continue
        t0, g0 = task_value(stage, evs[0]), G_value(evs[0])
        for ev in evs[1:]:
            tr = task_value(stage, ev) / t0
            g = G_value(ev)
            gr = float(np.mean([g[c] / g0[c] for c in C.GATE2]))
            rows.append({'run': d, 'u': ev['eval_u'], 'score': tr + 20 * max(0.0, gr - 1.0), 'task_ratio': tr, 'G_ratio': gr,
                         'task0': t0, 'cand': f'{d}/cands/u{ev["eval_u"]:04d}/.candidate.pt'})
    rows.sort(key=lambda r: r['score'])
    res = {'stage': stage, 'selected': rows[0] if rows else None, 'all': rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res['selected']))


if __name__ == '__main__':
    main()
