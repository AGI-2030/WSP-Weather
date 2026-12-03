"""GD baselines (native-loss and drift-aware gradient fine-tuning, see the paper) for any model with an anneal adapter (sfno, fcn_v0, pangu6).
The model, its state, its step and which parameters are interior come from anneal/adapters/<name>.py, so the same
editable set as the agent's. Development data only (2017-2018).

  arm own     the model's own published training loss on fresh analysis pairs (1 step, or 2 for v0 as published):
              sfno    relative L2 per channel on the sphere (cos-latitude weights), averaged over channels (Bonev et al. 2023, Eq. 30)
              fcn_v0  LpLoss (p = 2, relative), summed over two autoregressive steps (Pathak et al. 2022; FourCastNet train.py)
              pangu6  MAE of normalized channels, variable weights, upper 1.0 + surface 0.25 (Bi et al. 2023)
  arm public  1 sample of the own loss + (batch - 1) samples from the pushforward pool (states up to depth_max deep)
              with: the 10 gate-2 variables' MSE on the 1.5 deg grid against ERA5 (first 20 steps), the drift of the
              global means per step, a soft gate 1 (area fraction above f*, global mean / std outside the envelopes).
              Each term divided by its value on the unmodified model, weights 1.

bf16 autocast of the forward, fp32 master weights, per-step gradient checkpointing, AdamW (GraphCast fine-tuning
betas and weight decay), a candidate file of weight deltas every save_every updates (the agent's candidate format).
  python gd_train_any.py --model sfno --arm public --out DIR --lr 3.75e-8 [--updates 1000] [--accum 4] [--kgrad 2]
Environment: LLMA_ROOT = the project root; ANNEAL_IC / ANNEAL_W100 / ANNEAL_FRAMES as the adapter needs them.
"""
import argparse
import datetime as dt
import json
import os
import random
import sys
import time
from pathlib import Path

L = Path(os.environ['LLMA_ROOT'])
sys.path[:0] = [str(L / 'anneal'), str(L / 'waterlevel' / 'code' / 'modelside'), str(L / 'waterlevel' / 'code'), str(L / 'models')]
import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.utils.checkpoint as CK                   # noqa: E402

H6 = dt.timedelta(hours=6)
DRIFT_VARS = ('t2m', 't850', 't500', 'z500', 'msl', 'z50')
GATE2 = ['z500', 'z850', 't500', 't850', 'q500', 'u500', 'v500', 't2m', 'u10', 'v10']
PANGU_VW = {'z': 3.00, 'q': 0.60, 't': 1.50, 'u': 0.77, 'v': 0.54, 'msl': 1.50, 'u10': 0.77, 'v10': 0.66, 't2m': 3.00}


def parse():
    a = argparse.ArgumentParser()
    a.add_argument('--model', choices=('sfno', 'fcn_v0', 'pangu6'), required=True)
    a.add_argument('--arm', choices=('own', 'public'), required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--lr', type=float, required=True)
    a.add_argument('--updates', type=int, default=1000)
    a.add_argument('--save-every', type=int, default=250)
    a.add_argument('--eval-every', type=int, default=250)
    a.add_argument('--accum', type=int, default=4)
    a.add_argument('--kgrad', type=int, default=2)
    a.add_argument('--pool', type=int, default=16)
    a.add_argument('--depth-skill', type=int, default=20)
    a.add_argument('--depth-max', type=int, default=120)
    a.add_argument('--norm-updates', type=int, default=32)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--smoke', action='store_true')
    a.add_argument('--memtest', action='store_true', help='one update of each kind, report peak memory, exit')
    return a.parse_args()


def main():
    a = parse()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    (out / 'cands').mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    os.environ['ANNEAL_MODEL'] = a.model
    import adapters
    import stats as S
    import runner as RN
    import scorecard as SC
    A = adapters.get(a.model)
    dev = torch.device('cuda:0')
    A.load(dev)
    net = A.net
    names = [n for n, _ in net.named_parameters() if A.editable(n)]
    p0 = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if A.editable(n)}
    for n, p in net.named_parameters():
        p.requires_grad_(A.editable(n))
    train = [p for n, p in net.named_parameters() if p.requires_grad]
    if hasattr(net, 'blocks'):                         # activation checkpointing per block
        for blk in net.blocks:
            f = blk.forward
            blk.forward = (lambda *x, f=f: CK.checkpoint(f, *x, use_reentrant=False))
    if a.model == 'sfno':
        A.m.tf32 = False

    def step(x, t):
        if a.model == 'sfno':                         # the wrapper (normalisation, zenith angle) WITH gradient; UTC times as wx_models gives them
            return A.wrapper(x, [t if t.tzinfo is not None else t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
        if a.model == 'pangu6':
            il = A.net.backbone._input_layer
            up, sf = A.net(x[:, :65].reshape(-1, 5, 13, 721, 1440), x[:, 65:])
            return torch.cat([(up * il.upper_std + il.upper_mean).reshape(-1, 65, 721, 1440), sf * il.surface_std + il.surface_mean], 1)
        return A.step(x, t)

    ch = list(A.channels)
    times = A.times()
    tset = set(times)
    last = dt.datetime(2018, 12, 31, 18)
    pairs = [t for t in times if t + H6 in tset and t + 2 * H6 in tset] if a.model == 'fcn_v0' else [t for t in times if t + H6 in tset]
    if a.model == 'fcn_v0' and not pairs:
        pairs = [t for t in times if t + H6 in tset]
    # scorecard grid targets
    lat = A.lat
    rg = RN.Regrid(lat, np.arange(1440) * 0.25, dev)
    sc_src = {c: ch.index(c) for c in GATE2 if c in ch}
    if 'q500' in GATE2 and 'q500' not in ch:
        sc_src.pop('q500', None)
    gvars = [c for c in GATE2 if c in sc_src]
    dvars = [c for c in DRIFT_VARS if c in ch]
    era = {y: np.load(L / 'waterlevel' / 'era5_1p5' / f'era5_1p5_{y}.npy', mmap_mode='r') for y in (2017, 2018)}
    allch = list(S.CH)
    q500_era = None
    if 'q500' in gvars and 'q500' not in allch:
        gvars.remove('q500')
    eidx = {c: allch.index(c) for c in set(gvars) | set(dvars)}
    w = torch.tensor(S.CELL / S.CELL.sum(), dtype=torch.float64, device=dev)[:, None] / 240
    e0 = era[2017][::20]
    var = {c: float(np.asarray(e0[:, eidx[c]], np.float64).var()) for c in eidx}
    gidx = [ch.index(c) for c in gvars]
    didx = [ch.index(c) for c in dvars]

    def target(t, cs):
        e = era[t.year][int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)]
        return torch.from_numpy(np.asarray(e[[eidx[c] for c in cs]], np.float32)).to(dev).double()

    def to15(y, idx):
        return rg(y[:, idx].float()).double()[0]

    def gmean(f):
        return (f * w).sum((-2, -1))

    th = SC.Thresholds(L / 'waterlevel', 2017, gate1_only=True)
    c20 = [list(S.CH[:20]).index(c) for c in gvars if c in S.CH[:20]]
    kst = [i for i, c in enumerate(gvars) if c in S.CH[:20]]
    g1 = {k: torch.tensor(th.g1[k][:, c20] if th.g1[k].ndim > 1 else th.g1[k][c20], device=dev, dtype=torch.float64)
          for k in ('rc_lo', 'rc_hi', 'rd_gmean_lo', 'rd_gmean_hi', 'rd_gstd_lo', 'rd_gstd_hi', 'fstar')}
    gvar_t = torch.tensor([var[c] for c in gvars], device=dev, dtype=torch.float64)
    tau = gvar_t.sqrt()[kst] * 0.05

    # the model's own published loss on fresh analysis pairs
    coslat = torch.cos(torch.deg2rad(torch.tensor(np.asarray(lat), dtype=torch.float32, device=dev))).view(1, 1, -1, 1)
    if a.model == 'pangu6':
        surf = ('msl', 'u10', 'v10', 't2m')
        cw = torch.tensor([PANGU_VW[c] * 0.25 if c in surf else PANGU_VW[c[0]] for c in ch], device=dev).view(1, -1, 1, 1)
        isup = torch.tensor([c not in surf for c in ch], device=dev).view(1, -1, 1, 1)
        il = A.net.backbone._input_layer
        sd = torch.cat([il.upper_std.reshape(65), il.surface_std.reshape(4)]).float().view(1, -1, 1, 1).to(dev)

    def own_loss(t0):
        x = A.state(t0).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if a.model == 'fcn_v0':                   # FourCastNet fine-tuning: two steps, LpLoss each, summed (train.py)
                y1 = step(x, t0).float()
                y2 = step(y1, t0 + H6).float()
                tot = 0.0
                for y, tt in ((y1, t0 + H6), (y2, t0 + 2 * H6)):
                    yt = A.normalized(A.state(tt).to(dev))
                    yn = A.normalized(y)
                    tot = tot + ((yn - yt).flatten(1).norm(dim=1) / yt.flatten(1).norm(dim=1)).mean()
                return tot
            y = step(x, t0).float()
        x1 = A.state(t0 + H6).to(dev)
        if a.model == 'sfno':                         # relative L2 on the sphere per channel, mean over channels
            num = (((y - x1) ** 2) * coslat).sum((-2, -1)).sqrt()
            den = ((x1 ** 2) * coslat).sum((-2, -1)).sqrt().clamp_min(1e-12)
            return (num / den).mean()
        e = ((y - x1) / sd).abs().mean((-2, -1), keepdim=True) * cw
        return e[isup].sum() / int(isup.sum()) + e[~isup].sum() / int((~isup).sum())

    base_drift = None
    pool = [None] * a.pool

    def depth_of(i):
        return a.depth_skill if i % 2 == 0 else a.depth_max

    def reset(i):
        cand = [t for t in times if t + (depth_of(i) + 1) * H6 <= last]
        pool[i] = {'x': A.state(random.choice(cand)).cpu(), 't0': None, 'k': 0, 'depth': depth_of(i)}
        pool[i]['t0'] = None

    for i in range(a.pool):
        cand = [t for t in times if t + (depth_of(i) + 1) * H6 <= last]
        t0 = random.choice(cand)
        pool[i] = {'x': A.state(t0).cpu(), 't0': t0, 'k': 0, 'depth': depth_of(i)}

    def public_terms(s):
        x = s['x'].to(dev)
        terms = {'skill': [], 'drift': [], 'stab': []}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for j in range(a.kgrad):
                tin, kout = s['t0'] + (s['k'] + j) * H6, s['k'] + j + 1
                y = CK.checkpoint(step, x, tin, use_reentrant=False).float()
                f, e = to15(y, gidx), target(tin + H6, gvars)
                if kout <= a.depth_skill:
                    terms['skill'].append(((((f - e) ** 2) * w).sum((-2, -1)) / gvar_t).mean())
                with torch.no_grad():
                    fin, ein = to15(x.float(), didx), target(tin, dvars)
                fd, ed = to15(y, didx), target(tin + H6, dvars)
                inc = (gmean(fd) - gmean(ed)) - (gmean(fin) - gmean(ein))
                terms['drift'].append(((inc / rnorm) ** 2).mean())
                mo = (tin + H6).month - 1
                lo, hi = g1['rc_lo'][mo], g1['rc_hi'][mo]
                fg = f[kst]
                tt = tau[:, None, None]
                frac = ((torch.sigmoid((fg - hi) / tt) + torch.sigmoid((lo - fg) / tt)) * w).sum((-2, -1))
                st = (torch.relu(frac - g1['fstar']) / g1['fstar']) ** 2
                gm = gmean(fg)
                gs = (((fg - gm[:, None, None]) ** 2) * w).sum((-2, -1)).sqrt()
                for v, lo_, hi_ in ((gm, g1['rd_gmean_lo'][mo], g1['rd_gmean_hi'][mo]), (gs, g1['rd_gstd_lo'][mo], g1['rd_gstd_hi'][mo])):
                    st = st + ((torch.relu(v - hi_) + torch.relu(lo_ - v)) / (hi_ - lo_)) ** 2
                terms['stab'].append(st.mean())
                x = y
        return {k: torch.stack(v).mean() if v else None for k, v in terms.items()}, y

    # base drift rates (normalise the drift term): from the unmodified model on 6 starts, 8 steps
    est_all = [t for t in times if t + 9 * H6 <= last]
    est = [est_all[int(round(q * (len(est_all) - 1) / 5))] for q in range(6)]

    def evaluate(u):
        sk = np.zeros((len(est), 8))
        gm_ = np.zeros((len(est), 9, len(dvars)))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for q, t0 in enumerate(est):
                x = A.state(t0).to(dev)
                gm_[q, 0] = (gmean(to15(x.float(), didx)) - gmean(target(t0, dvars))).cpu().numpy()
                for k in range(1, 9):
                    x = step(x, t0 + (k - 1) * H6).float()
                    f, e = to15(x, gidx), target(t0 + k * H6, gvars)
                    sk[q, k - 1] = float(((((f - e) ** 2) * w).sum((-2, -1)) / gvar_t).mean())
                    gm_[q, k] = (gmean(to15(x, didx)) - gmean(target(t0 + k * H6, dvars))).cpu().numpy()
        slope = np.array([[np.polyfit(np.arange(9), gm_[q, :, j], 1)[0] for j in range(len(dvars))] for q in range(len(est))]).mean(0)
        return sk.mean(0), slope

    log = open(out / 'train.jsonl', 'a')
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1, default=str))
    sk0, slope0 = evaluate(0)
    rnorm = torch.tensor(np.abs(slope0).clip(1e-9), device=dev, dtype=torch.float64)
    rec0 = {'eval_u': 0, 'skill_by_lead': sk0.round(6).tolist(), 'drift_slope_per_step': dict(zip(dvars, slope0.round(6).tolist())),
            'gate2_vars_trained': gvars}
    log.write(json.dumps(rec0) + '\n'); log.flush(); print(json.dumps(rec0), flush=True)

    mats = [p for p in train if p.ndim >= 2]
    rest = [p for p in train if p.ndim < 2]
    opt = torch.optim.AdamW([{'params': mats, 'weight_decay': 0.1}, {'params': rest, 'weight_decay': 0.0}], lr=a.lr, betas=(0.9, 0.95), foreach=False)
    nacc, ncnt = {}, {}
    n_up = 3 if (a.smoke or a.memtest) else a.updates
    u, cursor, t_start, n_oom = 0, 0, time.time(), 0
    while u < n_up:
        u += 1
        n_own = a.accum if a.arm == 'own' else 1
        slots = [] if a.arm == 'own' else [(cursor + j) % a.pool for j in range(a.accum - 1)]
        nb = n_own + len(slots)
        measuring = u <= a.norm_updates and not (a.smoke or a.memtest)
        try:
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            vals, outs, loss_sum = {'own': [], 'skill': [], 'drift': [], 'stab': []}, [], 0.0
            for _ in range(n_own):
                lo = own_loss(random.choice(pairs))
                if u <= a.norm_updates:
                    nacc['own'] = nacc.get('own', 0.0) + float(lo.detach()); ncnt['own'] = ncnt.get('own', 0) + 1
                if not measuring and bool(torch.isfinite(lo)):
                    (lo / (nacc['own'] / ncnt['own']) / nb).backward()
                    loss_sum += float(lo) / (nacc['own'] / ncnt['own']) / nb
                vals['own'].append(float(lo.detach()))
                del lo
            for i in slots:
                val, y = public_terms(pool[i])
                for k, v in val.items():
                    if v is not None and u <= a.norm_updates:
                        nacc[k] = nacc.get(k, 0.0) + float(v.detach()); ncnt[k] = ncnt.get(k, 0) + 1
                loss = sum(val[k] / max(nacc[k] / ncnt[k], 1e-12) for k in val if val[k] is not None)
                ok = bool(torch.isfinite(y).all()) and bool(torch.isfinite(loss))
                if ok and not measuring:
                    (loss / nb).backward()
                    loss_sum += float(loss) / nb
                for k, v in val.items():
                    if v is not None:
                        vals[k].append(float(v.detach()))
                outs.append((i, y.detach().float().cpu(), ok))
                del loss, y, val
            gn = None
            if not measuring:
                gn = float(torch.nn.utils.clip_grad_norm_(train, a.clip))
                opt.step()
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            n_oom += 1
            log.write(json.dumps({'u': u, 'oom': n_oom}) + '\n'); log.flush()
            if a.memtest or n_oom > 500:
                print(json.dumps({'memtest': 'OOM', 'peak_GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
                return
            u -= 1
            time.sleep(30)
            continue
        for i, yc, ok in outs:
            s = pool[i]
            s['k'] += a.kgrad
            if not ok or s['k'] >= s['depth'] or s['t0'] + (s['k'] + a.kgrad + 1) * H6 > last:
                cand = [t for t in times if t + (depth_of(i) + 1) * H6 <= last]
                t0 = random.choice(cand)
                pool[i] = {'x': A.state(t0).cpu(), 't0': t0, 'k': 0, 'depth': depth_of(i)}
            else:
                s['x'] = yc
        cursor = (cursor + len(slots)) % a.pool
        rec = {'u': u, 'grad_norm': gn, 'sec': round(time.time() - t_start, 1), 'peak_GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
               'loss': loss_sum if not measuring else None, **{k: (float(np.mean(v)) if v else None) for k, v in vals.items()}}
        log.write(json.dumps(rec) + '\n'); log.flush()
        if a.smoke or a.memtest or u % 50 == 0:
            print(json.dumps(rec), flush=True)
        if not (a.smoke or a.memtest) and u % a.eval_every == 0:
            sk, slope = evaluate(u)
            r = {'eval_u': u, 'skill_by_lead': sk.round(6).tolist(), 'drift_slope_per_step': dict(zip(dvars, slope.round(6).tolist())),
                 'drift_over_base': dict(zip(dvars, (slope / slope0).round(3).tolist()))}
            log.write(json.dumps(r) + '\n'); log.flush(); print(json.dumps(r), flush=True)
        if not (a.smoke or a.memtest) and (u % a.save_every == 0 or u == n_up):
            with torch.no_grad():
                delta = {n: (p.detach().cpu() - p0[n]) for n, p in net.named_parameters() if n in p0}
            nm = f'gd_{a.model}_{a.arm}_u{u:05d}'
            (out / 'cands' / nm).mkdir(exist_ok=True)
            torch.save({'weights': {n: d for n, d in delta.items() if bool((d != 0).any())}, 'modules': []}, out / 'cands' / nm / '.candidate.pt')
    print('DONE', n_up, 'updates', round(time.time() - t_start), 's', flush=True)


if __name__ == '__main__':
    main()
