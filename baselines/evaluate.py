"""The common physical readings of one SFNO version (original, WSP stage, GD stage) on a set of starts, free runs.
Every version is read with the same code, the same starts and the same lengths; only real-forecast information enters
the model (modules read activations only).

Per start (rows of the output, kept so averages can be checked against single cases):
  seasonal  a1 error (K) and hmsl error (Pa) at day 5, 10, 20, 30 (steps 20, 40, 80, 120); starts in Apr-Sep only
  ageo      NH and SH 30-70 deg mean |ageostrophic wind| at 500 and 850 hPa, model and ERA5, steps 4 and 20; also the
            same for the 10 m wind speed (near-surface) — ratio model / ERA5
  KE        NH 30-60N 500 hPa KE per band (1-9, 10-39, 40-89, 90+) at day 1 and day 5 (steps 4, 20), ratio to ERA5's
            monthly climatology (1990-2015, spectra_ref; ERA5 = 1)
  skill     day-5 RMSE of the 10 gate-2 variables and msl (1.5 deg, area-weighted)
  python evaluate.py --cand C.pt|original --set dev|test --out OUT.json [--steps 120]
dev  = 2018 + 2017 development starts (fixed list below); test = the 48 starts of 2020 (ic13_2020 + ic13_2020x).
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

H6 = C.H6
LEADS_SEAS = (20, 40, 80, 120)
LEADS = (4, 20)


def dev_starts(states):
    """2018: the analysis nearest to 00Z on the 1st of each month (12); 2017: nearest to 00Z on the 1st and 15th (24)"""
    al18 = states.times((2018,))
    t16 = sorted({min(al18, key=lambda t: abs((t - dt.datetime(2018, m, 1)).total_seconds())) for m in range(1, 13)})
    al = states.times((2017,))
    t17 = sorted({min(al, key=lambda t: abs((t - dt.datetime(2017, m, d)).total_seconds())) for m in range(1, 13) for d in (1, 15)})
    return t16 + t17


def test_starts(states):
    return states.times((2020,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand', required=True)
    ap.add_argument('--set', choices=('dev', 'test'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=120)
    ap.add_argument('--part', default='', help='k/K: only every K-th start from k')
    a = ap.parse_args()
    dev = torch.device('cuda:0')
    A = C.load_model(dev)
    states = C.States(A)
    era = C.Era15(dev)
    ph = C.Phys(A, dev)
    cand = C.load_candidate(None if a.cand == 'original' else a.cand)
    assert not cand.get('weights')
    bad = C.validate(A, cand, dev) if cand.get('modules') else []
    assert not bad, bad
    mods = C.Modules(A, cand.get('modules') or [], dev)
    kec = {h: v for h, v in C.ke_clim().items()}
    starts = dev_starts(states) if a.set == 'dev' else test_starts(states)
    if a.part:
        k, K = map(int, a.part.split('/'))
        starts = starts[k::K]
    gch = C.READ
    need = sorted(set(gch) | {'t2m', 'msl', 'u500', 'v500', 'z500', 'u850', 'v850', 'z850', 'u10', 'v10'})

    def ke_era(t, h):
        d = (t - dt.datetime(t.year, t.month, 15)).total_seconds() / 86400
        m0 = t.month - 1
        m1 = (m0 + (1 if d >= 0 else -1)) % 12
        w = abs(d) / 30.4
        return (1 - w) * kec[h][m0] + w * kec[h][m1]

    rows = []
    with torch.no_grad():
        for t0 in starts:
            x = states(t0).to(dev)
            r = {'start': C.tstr(t0), 'month': t0.month, 'seas': {}, 'ageo': {}, 'ke': {}, 'rmse20': None, 'finite': True}
            for k in range(1, a.steps + 1):
                t = t0 + (k - 1) * H6
                x = A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
                if not bool(torch.isfinite(x).all()):
                    r['finite'] = False
                    break
                tv = t + H6
                if tv.year in C.FORBIDDEN_YEARS:
                    break
                if k not in LEADS_SEAS and k not in LEADS:
                    continue
                f = dict(zip(need, ph.to15(x, need)))
                e = dict(zip(need, era.get(tv, need)))
                if k in LEADS_SEAS:
                    r['seas'][str(k)] = {'a1_model': float(ph.proj(f['t2m'])), 'a1_era': float(ph.proj(e['t2m'])),
                                         'hmsl_model': float(ph.proj(f['msl'])), 'hmsl_era': float(ph.proj(e['msl']))}
                if k in LEADS:
                    ag = {}
                    for lev in (500, 850):
                        um, vm = ph.ageo(f[f'u{lev}'], f[f'v{lev}'], f[f'z{lev}'])
                        ue, ve = ph.ageo(e[f'u{lev}'], e[f'v{lev}'], e[f'z{lev}'])
                        for h in ('NH', 'SH'):
                            ag[f'{h}{lev}'] = [float(ph.hmean(torch.sqrt(um ** 2 + vm ** 2), h)), float(ph.hmean(torch.sqrt(ue ** 2 + ve ** 2), h))]
                    for h in ('NH', 'SH'):
                        ag[f'{h}w10'] = [float(ph.hmean(torch.sqrt(f['u10'] ** 2 + f['v10'] ** 2), h)), float(ph.hmean(torch.sqrt(e['u10'] ** 2 + e['v10'] ** 2), h))]
                    r['ageo'][str(k)] = ag
                    r['ke'][str(k)] = {h: (ph.ke_bands(x, h).cpu().numpy() / ke_era(tv, h)).tolist() for h in ('NH', 'SH')}
                if k == 20:
                    r['rmse20'] = {c: float(torch.sqrt(ph.gmean((f[c] - e[c]) ** 2))) for c in gch}
            rows.append(r)
            print(json.dumps({'start': r['start'], 'finite': r['finite']}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({'cand': a.cand, 'set': a.set, 'steps': a.steps, 'rows': rows}, indent=1))


if __name__ == '__main__':
    main()
