"""GD baseline of one WSP correction on SFNO: the SAME module (site, code, shared read-out) as the WSP version, the
backbone frozen, the quantities WSP set by perturbation experiments and coefficient search learned by AdamW on an
explicit physical loss. Stages in WSP's order; each starts from the previous stage's selected GD model.

  stage   site  module code      shared (closed form, = WSP's)     learned by AdamW (init: model unchanged)
  season  B1    seasonal feedb.  r (a1 read-out, 384)               u (384), init 0; kappa fixed 1   -> kappa*u of WSP
  ageo    B6    ageostr. gain    R (read-out [1152, 4])             D (4 x 384), init 0; eps fixed 1 -> eps*D of WSP
  summer  B6    NH-band sharpen  r (declination read-out), lat0 50,  eps init 0; d0 init 0, ds init 0.4 (gate opens
                                 profile 25 deg, cutoff m > 30        linearly with sin(declination) from the equinox)
  winter  B6    same, sgn -1     same, cutoff m > 40                 same
Cutoffs, profile and site are structure (identical to WSP). WSP's own directions and gains are NOT used.

Loss (each output step of a sample; every term divided by its mean over the first --norm-updates updates, measured
with the stage's starting model, as in the GD baseline protocol (gd_train_any.py); total = task + side * (sum of side terms)):
  common side term  G: mean over the 10 gate-2 variables of the area-weighted MSE against ERA5 on the 1.5 deg grid,
                    each divided by its ERA5 variance (overall forecast error)
  season  task      (a1 - a1_ERA5)^2, a1 = 3<t2m sin lat>, valid month April-September only
          side      + (hmsl - hmsl_ERA5)^2, hmsl = 3<msl sin lat> (the north-south pressure difference)
  ageo    task      area MSE of (u_a, v_a) against ERA5's at 500 and 850 hPa over 30-70 deg N and S (components) +
                    (log mean|a| - log mean|a|_ERA5)^2 per level and hemisphere (the strength the diagnosis found weak)
  summer  task      (log KE_40-89 - log KE_40-89,ERA5)^2 of 500 hPa wind, 30-60 N, 0.25 deg; valid month June-August
  winter  task      same, December-February
          side      + relu(log KE_b / KE_b,ERA5)^2 for b = 10-39 and 90+ (no over-enhancement of the other bands)
  KE ERA5 = the 1990-2015 monthly mean of spectra_ref (15th 00Z), interpolated linearly in time.
Samples: a pushforward pool (Brandstetter et al. 2022 as in the GD protocol): a slot starts at a development analysis
(2017, 2018; never within 5 days of an evaluation start), is rolled without gradient to a random depth <= --depth,
then trained for --life uses of --kgrad steps each with gradient, then reset. Batch --batch slots per update.
Evaluation every --eval-every updates on fixed development starts (fp32): the stage's physical reading + day-5 RMSE.

  python sfno_struct_gd_train.py --stage season --out DIR --lr-mult 1 --side 1 [--base CAND.pt]
"""
import argparse
import datetime as dt
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.utils.checkpoint as CK  # noqa: E402

H6 = C.H6
BASE_LR = {'u': 1e-4, 'D': 1e-4, 'eps': 1e-2, 'd0': 1e-2, 'ds': 1e-2}
TASK_MONTHS = {'season': (4, 5, 6, 7, 8, 9), 'summer': (6, 7, 8), 'winter': (12, 1, 2), 'ageo': tuple(range(1, 13))}
START_MONTHS = {'season': (3, 4, 5, 6, 7, 8), 'summer': (5, 6, 7, 8), 'winter': (11, 12, 1, 2), 'ageo': tuple(range(1, 13))}
DEPTH = {'season': 120, 'ageo': 20, 'summer': 20, 'winter': 20}
EVAL_STEPS = {'season': 40, 'ageo': 20, 'summer': 20, 'winter': 20}
EVAL_STARTS = {   # fixed development starts of the in-training evaluation (excluded +/- 5 days from training)
    'season': ['2018050100', '2018070100', '2018090100', '2017042300', '2017061500', '2017081500'],
    'ageo': ['2018060100', '2018080100', '2018120100', '2017030500', '2017061500', '2017100100'],
    'summer': ['2018060100', '2018070100', '2018080100', '2017060600', '2017071500', '2017081500'],
    'winter': ['2018010100', '2018020100', '2018120100', '2017010900', '2017020500', '2017121400'],
}


def parse():
    a = argparse.ArgumentParser()
    a.add_argument('--stage', choices=('season', 'ageo', 'summer', 'winter'), required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--base', default='', help='candidate of the previous stage (its modules are kept fixed)')
    a.add_argument('--lr-mult', type=float, default=1.0)
    a.add_argument('--side', type=float, default=1.0)
    a.add_argument('--updates', type=int, default=200)
    a.add_argument('--batch', type=int, default=4)
    a.add_argument('--kgrad', type=int, default=2)
    a.add_argument('--life', type=int, default=10)
    a.add_argument('--depth', type=int, default=0)
    a.add_argument('--norm-updates', type=int, default=8)
    a.add_argument('--eval-every', type=int, default=50)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--smoke', action='store_true')
    return a.parse_args()


def wsp_shared():
    """the closed-form read-outs of the WSP final version (Sb2_03): module 0 r, module 1 R, module 2 r (declination)"""
    w = torch.load(C.P['wsp_final'], map_location='cpu', weights_only=True)['modules']
    return {'season_r': w[0]['params']['r'], 'ageo_R': w[1]['params']['R'], 'decl_r': w[2]['params']['r'],
            'src': [m['source'] for m in w]}


def new_module(stage, sh, dev):
    P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=torch.float32, device=dev) if not torch.is_tensor(v) else v.to(dev).float().clone())
    F = lambda v: (torch.tensor(v, dtype=torch.float32) if not torch.is_tensor(v) else v.float()).to(dev)
    if stage == 'season':
        return {'site': 'B1', 'source': sh['src'][0],
                'params': {'r': F(sh['season_r']), 'u': P(torch.zeros(384)), 'kappa': F([1.0])}}, ['u']
    if stage == 'ageo':
        return {'site': 'B6', 'source': sh['src'][1],
                'params': {'R': F(sh['ageo_R']), 'D': P(torch.zeros(4, 384)), 'eps': F([1.0])}}, ['D']
    sgn, m = (1.0, 30) if stage == 'summer' else (-1.0, 40)
    return {'site': 'B6', 'source': sh['src'][2],
            'params': {'r': F(sh['decl_r']), 'eps': P([0.0]), 'd0': P([0.0]), 'ds': P([0.4]), 'mcut': F(torch.zeros(m)),
                       'sgn': F([sgn]), 'lat0': F([50.0])}}, ['eps', 'd0', 'ds']


def main():
    a = parse()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    (out / 'cands').mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda:0')
    A = C.load_model(dev)
    states = C.States(A)
    era = C.Era15(dev)
    ph = C.Phys(A, dev)
    sh = wsp_shared()
    base = C.load_candidate(a.base)
    assert not base.get('weights'), 'GD stages carry modules only'
    newm, learn = new_module(a.stage, sh, dev)
    mods = C.Modules(A, list(base.get('modules') or []) + [newm], dev)
    theta = {k: newm['params'][k] for k in learn}
    groups = [{'params': [theta[k]], 'lr': BASE_LR[k] * a.lr_mult, 'weight_decay': 0.0, 'name': k} for k in learn]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    for blk in A.net.blocks:
        f = blk.forward
        blk.forward = (lambda *x, f=f: CK.checkpoint(f, *x, use_reentrant=False))

    def step(x, t):
        return A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)

    depth = a.depth or DEPTH[a.stage]
    allt = states.times(C.DEV_YEARS)
    ev_t = [min(allt, key=lambda t: abs((t - C.tparse(s)).total_seconds())) for s in EVAL_STARTS[a.stage]]   # nearest analysis on disk
    last = dt.datetime(2018, 12, 31, 18)
    pool_t = [t for t in allt if all(abs((t - e).total_seconds()) > 5 * 86400 for e in ev_t)
              and t + (depth + a.kgrad * a.life + 1) * H6 <= last]
    pool_in = [t for t in pool_t if t.month in START_MONTHS[a.stage]]
    gch = C.GATE2
    var = {c: float(np.asarray(np.load(C.PROJ / 'waterlevel' / 'era5_1p5' / 'era5_1p5_2017.npy', mmap_mode='r')[::20, C.CH.index(c)], np.float64).var()) for c in gch}
    gvar = torch.tensor([var[c] for c in gch], dtype=torch.float64, device=dev)
    kec = C.ke_clim()['NH']                                         # [12, 4]

    def ke_era(t):
        d = (t - dt.datetime(t.year, t.month, 15)).total_seconds() / 86400
        m0 = t.month - 1
        m1 = (m0 + (1 if d >= 0 else -1)) % 12
        span = 30.4
        wgt = abs(d) / span
        return torch.tensor((1 - wgt) * kec[m0] + wgt * kec[m1], dtype=torch.float64, device=dev)

    need = sorted(set(gch) | {'t2m', 'msl', 'u500', 'v500', 'z500', 'u850', 'v850', 'z850'})

    def terms(y, t):
        """loss terms of one output state y valid at t"""
        f = dict(zip(need, ph.to15(y, need)))
        e = dict(zip(need, era.get(t, need)))
        g = torch.stack([ph.gmean((f[c] - e[c]) ** 2) for c in gch]) / gvar
        T = {'G': g.mean()}
        on = t.month in TASK_MONTHS[a.stage]
        if a.stage == 'season':
            T['task'] = (ph.proj(f['t2m']) - ph.proj(e['t2m'])) ** 2 if on else None
            T['hmsl'] = (ph.proj(f['msl']) - ph.proj(e['msl'])) ** 2
        elif a.stage == 'ageo':
            tot, amp = 0.0, 0.0
            for lev in (500, 850):
                um, vm = ph.ageo(f[f'u{lev}'], f[f'v{lev}'], f[f'z{lev}'])
                ue, ve = ph.ageo(e[f'u{lev}'], e[f'v{lev}'], e[f'z{lev}'])
                for h in ('NH', 'SH'):
                    tot = tot + ph.hmean((um - ue) ** 2 + (vm - ve) ** 2, h)
                    amp = amp + (torch.log(ph.hmean(torch.sqrt(um ** 2 + vm ** 2 + 1e-6), h)) -
                                 torch.log(ph.hmean(torch.sqrt(ue ** 2 + ve ** 2 + 1e-6), h))) ** 2
            T['task'] = tot / 4
            T['amp'] = amp / 4
        else:
            kb = ph.ke_bands(y, 'NH')
            ke = ke_era(t)
            lr_ = torch.log(kb) - torch.log(ke)
            T['task'] = lr_[2] ** 2 if on else None
            T['over'] = torch.relu(lr_[1]) ** 2 + torch.relu(lr_[3]) ** 2
        return T

    task_keys = ['task'] + (['amp'] if a.stage == 'ageo' else [])
    side_keys = ['G'] + {'season': ['hmsl'], 'ageo': [], 'summer': ['over'], 'winter': ['over']}[a.stage]

    # ---------------------------------------------------------------- the in-training evaluation (fp32, no gradient)
    def evaluate(u):
        rec = {'eval_u': u, 'per_start': []}
        with torch.no_grad():
            for t0 in ev_t:
                x = states(t0).to(dev)
                r = {'start': C.tstr(t0)}
                ke0 = ph.ke_bands(x, 'NH').cpu().numpy() if a.stage in ('summer', 'winter') else None
                a1e, hme, agm, age, kes = [], [], [], [], {}
                for k in range(1, EVAL_STEPS[a.stage] + 1):
                    t = t0 + (k - 1) * H6
                    x = step(x, t).float()
                    tv = t + H6
                    if a.stage == 'season':
                        f = dict(zip(['t2m', 'msl'], ph.to15(x, ['t2m', 'msl'])))
                        e = dict(zip(['t2m', 'msl'], era.get(tv, ['t2m', 'msl'])))
                        a1e.append(float(ph.proj(f['t2m']) - ph.proj(e['t2m'])))
                        hme.append(float(ph.proj(f['msl']) - ph.proj(e['msl'])))
                    if a.stage == 'ageo' and k in (1, 4, 8, 12, 20):
                        cs = ['u500', 'v500', 'z500', 'u850', 'v850', 'z850']
                        f = dict(zip(cs, ph.to15(x, cs)))
                        e = dict(zip(cs, era.get(tv, cs)))
                        row_m, row_e = [], []
                        for lev in (500, 850):
                            um, vm = ph.ageo(f[f'u{lev}'], f[f'v{lev}'], f[f'z{lev}'])
                            ue, ve = ph.ageo(e[f'u{lev}'], e[f'v{lev}'], e[f'z{lev}'])
                            row_m.append(float(ph.hmean(torch.sqrt(um ** 2 + vm ** 2), 'NH')))
                            row_e.append(float(ph.hmean(torch.sqrt(ue ** 2 + ve ** 2), 'NH')))
                        agm.append(row_m)
                        age.append(row_e)
                    if a.stage in ('summer', 'winter') and k in (4, 20):
                        kes[str(k)] = ph.ke_bands(x, 'NH').cpu().numpy().tolist()
                    if k == 20:
                        f = ph.to15(x, gch)
                        e = era.get(tv, gch)
                        r['rmse20'] = dict(zip(gch, [float(torch.sqrt(ph.gmean((f[i] - e[i]) ** 2))) for i in range(len(gch))]))
                if a.stage == 'season':
                    r['a1_err'] = a1e[3::4]
                    r['hmsl_err'] = hme[3::4]
                if a.stage == 'ageo':
                    r['ageo_NH_model'], r['ageo_NH_era'] = agm, age
                if ke0 is not None:
                    r['ke_start'] = ke0.tolist()
                    r['ke'] = kes
                rec['per_start'].append(r)
        return rec

    log = open(out / 'train.jsonl', 'a')
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1))

    def save(u):
        cand = mods.candidate()
        bad = C.validate(A, cand, dev)
        nm = f'u{u:04d}'
        (out / 'cands' / nm).mkdir(exist_ok=True)
        torch.save(cand, out / 'cands' / nm / '.candidate.pt')
        log.write(json.dumps({'saved_u': u, 'validate': bad, 'theta': {k: [round(float(v), 6) for v in theta[k].detach().flatten()[:8]] + [float(theta[k].norm())] for k in learn}}) + '\n')
        log.flush()

    if not a.smoke:
        r = evaluate(0)
        log.write(json.dumps(r) + '\n'); log.flush()
    save(0)

    pool = [None] * a.batch

    def reset(i):
        t0 = random.choice(pool_in if random.random() < 0.75 and pool_in else pool_t)
        x = states(t0).to(dev)
        d = random.randint(0, depth)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for k in range(d):
                x = step(x, t0 + k * H6).float()
        pool[i] = {'x': x.cpu(), 't0': t0, 'k': d, 'uses': 0}

    for i in range(a.batch):
        reset(i)
    nacc = {}
    n_up = 3 if a.smoke else a.updates + a.norm_updates
    t_start = time.time()
    for it in range(1, n_up + 1):
        measuring = it <= a.norm_updates and not a.smoke
        opt.zero_grad(set_to_none=True)
        vals = {k: [] for k in task_keys + side_keys}
        loss_sum = 0.0
        torch.cuda.reset_peak_memory_stats()
        for i in range(a.batch):
            s = pool[i]
            x = s['x'].to(dev)
            T = []
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for j in range(a.kgrad):
                    t = s['t0'] + (s['k'] + j) * H6
                    y = CK.checkpoint(step, x, t, use_reentrant=False).float()
                    T.append(terms(y, t + H6))
                    x = y
            agg = {}
            for k in task_keys + side_keys:
                v = [d[k] for d in T if d.get(k) is not None]
                if v:
                    agg[k] = torch.stack(v).mean()
                    vals[k].append(float(agg[k].detach()))
                    if measuring:
                        nacc.setdefault(k, []).append(float(agg[k].detach()))
            if not measuring:
                nrm = {k: max(float(np.mean(nacc[k])), 1e-12) if nacc.get(k) else 1.0 for k in agg}
                if 'over' in nrm:            # zero at the start (no band over-enhanced): measured in the task's own units
                    nrm['over'] = max(float(np.mean(nacc['task'])), 1e-12) if nacc.get('task') else 1.0
                loss = sum(agg[k] / nrm[k] for k in agg if k in task_keys) + a.side * sum(agg[k] / nrm[k] for k in agg if k in side_keys)
                if torch.is_tensor(loss) and bool(torch.isfinite(loss)) and loss.requires_grad:
                    (loss / a.batch).backward()
                    loss_sum += float(loss) / a.batch
            ok = bool(torch.isfinite(x).all())
            s['uses'] += 1
            if not ok or s['uses'] >= a.life:
                reset(i)
            else:
                s['x'], s['k'] = x.detach().cpu(), s['k'] + a.kgrad
        gn = {k: (float(theta[k].grad.norm()) if theta[k].grad is not None else None) for k in learn}
        if not measuring:
            torch.nn.utils.clip_grad_norm_(list(theta.values()), a.clip)
            opt.step()
            if 'ds' in theta:
                with torch.no_grad():
                    theta['ds'].clamp_(min=0.02)
        u = it - (0 if a.smoke else a.norm_updates)
        rec = {'u': u, 'measuring': measuring, 'loss': None if measuring else loss_sum, 'grad_norm': gn,
               'sec': round(time.time() - t_start, 1), 'peak_GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
               **{k: (float(np.mean(v)) if v else None) for k, v in vals.items()},
               'theta_norm': {k: float(theta[k].norm()) for k in learn}}
        log.write(json.dumps(rec) + '\n'); log.flush()
        if a.smoke or u % 10 == 0:
            print(json.dumps(rec), flush=True)
        if not a.smoke and u > 0 and u % a.eval_every == 0:
            save(u)
            r = evaluate(u)
            log.write(json.dumps(r) + '\n'); log.flush()
    if a.smoke:
        save(n_up)
    print('DONE', round(time.time() - t_start), 's', flush=True)


if __name__ == '__main__':
    main()
