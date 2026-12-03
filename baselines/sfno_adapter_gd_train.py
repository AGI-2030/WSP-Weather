"""Adapter-GD ablation on SFNO: Generic Residual Modules (NO physics readout/structure) + Explicit Physical Loss + AdamW.

Identical to sfno_struct_gd_train.py (Struct-GD) in EVERY respect EXCEPT the module structure:
  - Same frozen SFNO backbone, same insertion sites (B1 for season, B6 for ageo/summer/winter),
    same 2017+2018 dev data, same pushforward pool, same explicit physical losses,
    same AdamW optimizer (betas=(0.9, 0.95), kgrad=2, batch=4, 200 updates/stage),
    same checkpoint selection rule (select_ckpt.py).
  - Instead of LLM-designed physics readouts (sin(lat) projection, closed-form r/R, relu(a1),
    spectral cutoff mcut, Gaussian latitude mask), Adapter-GD uses generic bias-free residual blocks
    with >= WSP parameter count and g(0) = 0:
      * B1 (season): local low-rank channel MLP + global spatial-mean MLP (r=4 -> 6,144 params vs WSP 769).
      * B6 (ageo, summer, winter): depthwise 3x3 circular-lon conv + low-rank channel MLP
        (r=4 -> 6,528 params/stage vs WSP 6,145 / 419 / 429).

  python sfno_adapter_gd_train.py --stage season --out DIR --lr-mult 1 --side 0.3 [--base CAND.pt]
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
TASK_MONTHS = {'season': (4, 5, 6, 7, 8, 9), 'summer': (6, 7, 8), 'winter': (12, 1, 2), 'ageo': tuple(range(1, 13))}
START_MONTHS = {'season': (3, 4, 5, 6, 7, 8), 'summer': (5, 6, 7, 8), 'winter': (11, 12, 1, 2), 'ageo': tuple(range(1, 13))}
DEPTH = {'season': 120, 'ageo': 20, 'summer': 20, 'winter': 20}
EVAL_STEPS = {'season': 40, 'ageo': 20, 'summer': 20, 'winter': 20}
EVAL_STARTS = {
    'season': ['2018050100', '2018070100', '2018090100', '2017042300', '2017061500', '2017081500'],
    'ageo': ['2018060100', '2018080100', '2018120100', '2017030500', '2017061500', '2017100100'],
    'summer': ['2018060100', '2018070100', '2018080100', '2017060600', '2017071500', '2017081500'],
    'winter': ['2018010100', '2018020100', '2018120100', '2017010900', '2017020500', '2017121400'],
}

SRC_B1_GENERIC = '''
import torch


def g(h, p, info):
    z = torch.einsum('oc,bchw->bohw', p['w1'], h)
    z = torch.nn.functional.silu(z)
    out = torch.einsum('co,bohw->bchw', p['w2'], z)
    hm = h.mean(dim=(-2, -1))
    zg = torch.nn.functional.silu(torch.matmul(hm, p['wg1'].transpose(0, 1)))
    og = torch.matmul(zg, p['wg2'].transpose(0, 1))
    return out + og[:, :, None, None]
'''

SRC_B6_GENERIC = '''
import torch


def g(h, p, info):
    hp = torch.nn.functional.pad(h, (1, 1, 0, 0), mode='circular')
    hp = torch.nn.functional.pad(hp, (0, 0, 1, 1), mode='replicate')
    hd = torch.nn.functional.conv2d(hp, p['dw'], groups=h.shape[1])
    z = torch.einsum('oc,bchw->bohw', p['w1'], hd)
    z = torch.nn.functional.silu(z)
    return torch.einsum('co,bohw->bchw', p['w2'], z)
'''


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


def new_generic_module(stage, dev, seed=0):
    gen = torch.Generator(device='cpu').manual_seed(1000 + seed + ['season', 'ageo', 'summer', 'winter'].index(stage))
    C_dim = 384
    r = 4
    if stage == 'season':
        w1 = torch.randn((r, C_dim), generator=gen) * (1.0 / math.sqrt(C_dim))
        w2 = torch.zeros((C_dim, r))
        wg1 = torch.randn((r, C_dim), generator=gen) * (1.0 / math.sqrt(C_dim))
        wg2 = torch.zeros((C_dim, r))
        params = {
            'w1': torch.nn.Parameter(w1.to(dev)),
            'w2': torch.nn.Parameter(w2.to(dev)),
            'wg1': torch.nn.Parameter(wg1.to(dev)),
            'wg2': torch.nn.Parameter(wg2.to(dev)),
        }
        return {'site': 'B1', 'source': SRC_B1_GENERIC, 'params': params}, ['w1', 'w2', 'wg1', 'wg2']
    else:
        dw = torch.zeros((C_dim, 1, 3, 3))
        dw[:, 0, 1, 1] = 1.0  # identity init for depthwise conv so initial gradients flow cleanly
        w1 = torch.randn((r, C_dim), generator=gen) * (1.0 / math.sqrt(C_dim))
        w2 = torch.zeros((C_dim, r))
        params = {
            'dw': torch.nn.Parameter(dw.to(dev)),
            'w1': torch.nn.Parameter(w1.to(dev)),
            'w2': torch.nn.Parameter(w2.to(dev)),
        }
        return {'site': 'B6', 'source': SRC_B6_GENERIC, 'params': params}, ['dw', 'w1', 'w2']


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
    base = C.load_candidate(a.base)
    assert not base.get('weights'), 'Adapter-GD stages carry modules only'
    newm, learn = new_generic_module(a.stage, dev, seed=a.seed)
    mods = C.Modules(A, list(base.get('modules') or []) + [newm], dev)
    theta = {k: newm['params'][k] for k in learn}
    base_lr = 1e-3
    groups = [{'params': [theta[k]], 'lr': base_lr * a.lr_mult, 'weight_decay': 0.0, 'name': k} for k in learn]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    for blk in A.net.blocks:
        f = blk.forward
        blk.forward = (lambda *x, f=f: CK.checkpoint(f, *x, use_reentrant=False))

    def step(x, t):
        return A.wrapper(x, [t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)

    depth = a.depth or DEPTH[a.stage]
    allt = states.times(C.DEV_YEARS)
    ev_t = [min(allt, key=lambda t: abs((t - C.tparse(s)).total_seconds())) for s in EVAL_STARTS[a.stage]]
    last = dt.datetime(2018, 12, 31, 18)
    pool_t = [t for t in allt if all(abs((t - e).total_seconds()) > 5 * 86400 for e in ev_t)
              and t + (depth + a.kgrad * a.life + 1) * H6 <= last]
    pool_in = [t for t in pool_t if t.month in START_MONTHS[a.stage]]
    gch = C.GATE2
    var = {c: float(np.asarray(np.load(C.PROJ / 'waterlevel' / 'era5_1p5' / 'era5_1p5_2017.npy', mmap_mode='r')[::20, C.CH.index(c)], np.float64).var()) for c in gch}
    gvar = torch.tensor([var[c] for c in gch], dtype=torch.float64, device=dev)
    kec = C.ke_clim()['NH']

    def ke_era(t):
        d = (t - dt.datetime(t.year, t.month, 15)).total_seconds() / 86400
        m0 = t.month - 1
        m1 = (m0 + (1 if d >= 0 else -1)) % 12
        wgt = abs(d) / 30.4
        return torch.tensor((1 - wgt) * kec[m0] + wgt * kec[m1], dtype=torch.float64, device=dev)

    need = sorted(set(gch) | {'t2m', 'msl', 'u500', 'v500', 'z500', 'u850', 'v850', 'z850'})

    def terms(y, t):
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
        assert not bad, f'Adapter-GD candidate failed validation: {bad}'
        nm = f'u{u:04d}'
        (out / 'cands' / nm).mkdir(exist_ok=True)
        torch.save(cand, out / 'cands' / nm / '.candidate.pt')
        log.write(json.dumps({'saved_u': u, 'validate': bad, 'theta_norm': {k: float(theta[k].norm()) for k in learn}}) + '\n')
        log.flush()

    if not a.smoke:
        r = evaluate(0)
        log.write(json.dumps(r) + '\n'); log.flush()
    save(0)

    pool = [None] * a.batch

    def reset(i):
        t0 = random.choice(pool_in if random.random() < 0.75 and pool_in else pool_t)
        d = random.randint(0, depth)
        x = states(t0).to(dev)
        with torch.no_grad():
            for k in range(d):
                x = step(x, t0 + k * H6).float()
        pool[i] = [x.detach(), t0 + d * H6, a.life]

    norm_acc = {k: [] for k in task_keys + side_keys}
    norm = None
    t_start = time.time()

    for u in range(1, a.updates + 1):
        opt.zero_grad(set_to_none=True)
        sums = {k: 0.0 for k in task_keys + side_keys}
        cnts = {k: 0 for k in task_keys + side_keys}
        tot_loss_val = 0.0
        for i in range(a.batch):
            if pool[i] is None or pool[i][2] <= 0 or pool[i][1] + (a.kgrad + 1) * H6 > last:
                reset(i)
            x, t, life = pool[i]
            sample_loss = 0.0
            n_t = 0
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for _ in range(a.kgrad):
                    x = step(x, t)
                    t = t + H6
                    tr = terms(x, t)
                    if norm is None:
                        for k, v in tr.items():
                            if v is not None:
                                norm_acc[k].append(float(v.detach()))
                    else:
                        lt = 0.0
                        for k in task_keys:
                            if tr.get(k) is not None:
                                lt = lt + tr[k] / norm[k]
                        for k in side_keys:
                            if tr.get(k) is not None:
                                lt = lt + a.side * (tr[k] / norm[k])
                        sample_loss = sample_loss + lt
                        n_t += 1
                    for k, v in tr.items():
                        if v is not None:
                            sums[k] += float(v.detach())
                            cnts[k] += 1
            if norm is not None and n_t > 0:
                (sample_loss / (a.batch * n_t)).backward()
                tot_loss_val += float(sample_loss.detach()) / (a.batch * n_t)
            pool[i] = [x.detach().float(), t, life - 1]
        if norm is None:
            if u >= a.norm_updates:
                norm = {k: max(float(np.mean(v)) if v else 1.0, 1e-12) for k, v in norm_acc.items()}
                log.write(json.dumps({'u': u, 'norm': norm}) + '\n'); log.flush()
            continue
        gn = float(torch.nn.utils.clip_grad_norm_(list(theta.values()), a.clip))
        opt.step()
        if u % 10 == 0 or u == a.updates:
            rec = {'u': u, 'loss': round(tot_loss_val, 5), 'gn': round(gn, 5), 'sec': round(time.time() - t_start, 1),
                   'terms': {k: (sums[k] / cnts[k] if cnts[k] else None) for k in sums}}
            log.write(json.dumps(rec) + '\n'); log.flush()
        if u % a.eval_every == 0 or u == a.updates:
            if not a.smoke:
                r = evaluate(u)
                log.write(json.dumps(r) + '\n'); log.flush()
            save(u)
    log.close()


if __name__ == '__main__':
    main()
