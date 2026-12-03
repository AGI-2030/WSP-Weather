"""r5t5/k2 (student_b, round 5 turn 5): c2 (Sa4_03 + r850 dry stretch + polar tcwv ceiling + polar zonal-eddy ceiling at B10) with the stretch threshold TAU 67 -> 68 (less active in 5-day forecasts: gate-2 cost of the stretch)."""
"""cands10/t5only30 (student_a, r4t4): Sa4_02 (s10u30) + linear one-patch damping of the B10 t500/t850 coordinates (0.3, 0.0)."""
"""r4 (student_a): Sa3_03 (s15u30) + in-network z50 floor north of 70N at B10 (+ optional token-level polar filter)."""
"""cands6/s15u30 (student_a, round 3 turn 5): R58 (cands3/dzr) with the wind damping split by level: surface 0.15, upper 0.3."""
"""r3t2 (student_a): as r3 below with LINSP 0 (dead-zone-only sp k>=46 damping) plus an in-network global-mean sp restoring at B10 (add_sp_restoring).
r3 (student_a): Sa2_01 with its linear sp k>=46 damping at B10 (0.1) replaced by LINSP 0.03 linear + AKSP 0.1 on the part beyond a dead zone +-5.0 (silent on the static orographic high-k sp of analyses, holds the growing checkerboard); z50 k>=46 damping AK5 0.02 at B5.
c1 (student_a, round 2): Sb1_03 + wind damping 0.2 (was 0.1) at B5/B10 + sp zonal k>=46 damping 0.1 and an in-network wind-eddy-deficit push folded into the B10 module + block-0 sp bias (0.6 of the one-step global-mean sp error)."""
"""x1: h1 with wind damping A5=0.1 (B5) A_WZ=0.1 (B10), z50 damping 0.06 (both; z50 is last of the WZ group, so its QR direction is the part of z50 orthogonal to the winds), A_HUM=0.03. Stronger wind damping for skill, z50 as in h1 so the run keeps h1's step of leaving (~113) and its few gate-1 rules.
h1: (1) at B5: remove 0.06 of the one-patch bump (token minus mean of its 8 neighbours) of the stream component in
the span of the head's patch-mean readouts of winds + z50 (9 dims). (2) at B10, one module on an ordered QR basis of
[winds+z50 (9) | humidity r500 r850 tcwv (3) | sp t500 t850 t2m (4)]: remove 0.06 / 0.03 of the bump in the first two
groups, and in the last group remove 0.5 of the part of the bump coordinate that exceeds TAU = 1.2 x its largest |value|
on 16 analyses (dead zone: real fine structure such as orography is untouched; only a runaway one-patch bump of the
slow fields - the sp/t500 bump over Greenland that ends c5's run - is held back). (3) upper limits on MLP hidden units
of blocks 1-10 at 1.25 x max over 16 analyses. Humidity is damped less than in c5: its damping pulled the global means of
z1000 / z850 down (gate-1 drift rules at 69-71); without it they come at 120+."""
import torch

WZ = 'u10 v10 u1000 v1000 u850 v850 u500 v500 z50'.split()
HUM = 'r500 r850 tcwv'.split()
STC = 'sp t500 t850 t2m'.split()
import os as _os
A5, A_WZ, A_HUM, A_DZ, TAUF = float('0.2'), float('0.2'), 0.03, 0.5, 1.2
A_Z50 = 0.06
A_SURF, A_UP = float('0.1'), float('0.3')   # wind damping split: QR coords 0-3 (u10 v10 u1000 v1000) / 4-7 (u850 v850 u500 v500 orthogonal to the surface winds)
MARGIN = 1.25
LINT = [0.0] * 13 + [0.3, 0.0, 0.0]   # linear one-patch damping of the Q10 coords t500 (13), t850 (14) at B10 (r4t4)

DAMP = '''
import torch
def g(h, p, info):
    a = torch.einsum('bijc,ck->bijk', h, p['Q'])
    up = torch.cat([a[:, :1], a[:, :-1]], 1)
    dn = torch.cat([a[:, 1:], a[:, -1:]], 1)
    s3 = a + up + dn
    nb = (s3 + torch.roll(s3, 1, 2) + torch.roll(s3, -1, 2) - a) / 8.0
    bump = a - nb
    return -torch.einsum('bijk,ck->bijc', p['alpha'] * bump, p['Q'])
'''

DAMPZ = '''
import torch
def g(h, p, info):
    a = torch.einsum('bijc,ck->bijk', h, p['Q'])
    up = torch.cat([a[:, :1], a[:, :-1]], 1)
    dn = torch.cat([a[:, 1:], a[:, -1:]], 1)
    s3 = a + up + dn
    nb = (s3 + torch.roll(s3, 1, 2) + torch.roll(s3, -1, 2) - a) / 8.0
    bump = a - nb
    ex = bump - torch.maximum(torch.minimum(bump, p['tau']), -p['tau'])
    return -torch.einsum('bijk,ck->bijc', p['alpha'] * ex, p['Q'])
'''

LIM = '''
import torch
def g(h, p, info):
    return torch.minimum(h, p['L']) - h
'''


def head_readout(M):
    x = M.state(M.pairs()[0])
    t = M.pairs()[0]

    def fn(h):
        z = torch.zeros_like(h).reshape(-1, 768)
        z[torch.arange(768) * 20, torch.arange(768)] = 1.0
        return z.reshape(h.shape)
    y = M.step(x, t, at={'B11': fn})
    z = M.A.normalized(y)[0]
    zp = z.reshape(20, 90, 8, 180, 8).permute(1, 3, 0, 2, 4).reshape(16200, 20, 64)
    return zp[torch.arange(768) * 20].permute(1, 2, 0).contiguous()   # [20, 64, 768]


def bumps(h, Q):
    a = torch.einsum('bijc,ck->bijk', h, Q)
    up = torch.cat([a[:, :1], a[:, :-1]], 1)
    dn = torch.cat([a[:, 1:], a[:, -1:]], 1)
    s3 = a + up + dn
    nb = (s3 + torch.roll(s3, 1, 2) + torch.roll(s3, -1, 2) - a) / 8.0
    return a - nb


def make_best(M, tools):
    W = head_readout(M).double()
    R = W.mean(1)
    Q5, _ = torch.linalg.qr(R[[M.ci[c] for c in WZ]].T)
    Q10, _ = torch.linalg.qr(R[[M.ci[c] for c in WZ + HUM + STC]].T)     # ordered: group spans nested
    nw, nh, ns = len(WZ), len(HUM), len(STC)
    ts = M.pairs()
    ts = ts[:: max(1, len(ts) // 16)][:16]
    mx = {b: None for b in range(11)}
    bmax = torch.zeros(ns, dtype=torch.float64)
    Qs = Q10[:, nw + nh:].float().to(M.dev)

    def rec(b):
        def f(h):
            m = h.reshape(-1, h.shape[-1]).amax(0)
            mx[b] = m if mx[b] is None else torch.maximum(mx[b], m)
            return h
        return f

    def rec10(h):
        nonlocal bmax
        bm = bumps(h.float(), Qs).abs().reshape(-1, ns).amax(0).double().cpu()
        bmax = torch.maximum(bmax, bm)
        return h
    for t in ts:
        at = {f'B{b}.mlp': rec(b) for b in range(11)}
        at['B10'] = rec10
        M.step(M.state(t), t, at=at)
    alpha = torch.tensor([A_SURF] * 4 + [A_UP] * 4 + [A_Z50] + [A_HUM] * nh + [0.0] * ns)
    adz = torch.tensor([0.0] * (nw + nh) + [A_DZ] * ns)
    tau = torch.cat([torch.zeros(nw + nh), TAUF * bmax.float()])
    # one module at B10: linear damping on groups 1-2, dead zone on group 3 (DAMPZ with tau=0 = linear damping)
    tau_all = tau.clone()
    a_all = alpha + adz
    mods = [{'site': 'B5', 'source': DAMP, 'params': {'Q': Q5.float().cpu(), 'alpha': torch.tensor([A_SURF] * 4 + [A_UP] * 4 + [A_Z50])}},
            {'site': 'B10', 'source': DAMPZ, 'params': {'Q': Q10.float().cpu(), 'alpha': a_all.float(), 'tau': tau_all.float()}}]
    print('B10 dead-zone tau (sp t500 t850 t2m dirs):', tau[nw + nh:].tolist())
    for b in range(1, 11):
        L = (MARGIN * mx[b].clamp_min(0.05)).float().cpu()
        mods.append({'site': f'B{b}.mlp', 'source': LIM, 'params': {'L': L}})
    return {'weights': {}, 'modules': mods}

def directions(M, states, EPS=0.1):
    """mean change of the B0 stream per unit patch-uniform bump of each channel (normalized units)"""
    H = {}
    hk = M.net.blocks[0].register_forward_hook(lambda m, i, o: H.__setitem__(0, o))
    mask = torch.zeros(90, 180, device=M.dev); mask[2::6, 1::7] = 1; m = mask.bool()
    up = F.interpolate(mask[None, None], scale_factor=8, mode='nearest')[0, 0]
    U = torch.zeros(20, 768, device=M.dev)
    for t, x in states:
        zn = M.A.normalized(x)
        for c in range(20):
            hs = []
            for sg in (1, -1):
                d = torch.zeros_like(zn); d[0, c] = sg * EPS * up
                with torch.no_grad():
                    M.step((zn + d) * M.A._sd + M.A._mu, t)
                hs.append(H[0][0].clone())
            U[c] += ((hs[0] - hs[1]) / (2 * EPS))[m].mean(0) / len(states)
    hk.remove()
    return U




# ======================= round 2 additions (student_a) =======================
import os, json, datetime, math
import torch.nn.functional as F
H6 = datetime.timedelta(hours=6)
AK5 = float('0.02')        # z50 zonal k>=46 damping at B5
SPOFF = float('0.6')     # share of the one-step global-mean sp error removed by a block-0 bias
PUSHW = float('1.0')     # weight of the eddy-deficit push
PUSH_SKIP = ['sp']
AKSP = float('0.1'); TAUSP = float('5.0'); LINSP = float('0.0')
GPSP = float('0.23')   # share of the deviation of the global-mean sp readout removed per step at B10 (0.25 x 8899/9653)
KSP = int('46')
EDGES = [1, 11, 91]

DAMPK = """
import torch
def g(h, p, info):
    a = torch.einsum('bijc,ck->bijk', h, p['Q'])
    up = torch.cat([a[:, :1], a[:, :-1]], 1)
    dn = torch.cat([a[:, 1:], a[:, -1:]], 1)
    s3 = a + up + dn
    nb = (s3 + torch.roll(s3, 1, 2) + torch.roll(s3, -1, 2) - a) / 8.0
    bump = a - nb
    R = torch.fft.rfft(a[..., 8:9], dim=2)
    k = torch.arange(R.shape[2], device=h.device)
    R = R * (k >= 46).to(R.dtype)[None, None, :, None]
    hk = torch.fft.irfft(R, n=a.shape[2], dim=2)
    return -torch.einsum('bijk,ck->bijc', p['alpha'] * bump, p['Q']) - AK5_ * hk * p['Q'][:, 8]
"""
DAMPZP = """
import torch
import math
def g(h, p, info):
    a = torch.einsum('bijc,ck->bijk', h, p['Q'])
    up = torch.cat([a[:, :1], a[:, :-1]], 1)
    dn = torch.cat([a[:, 1:], a[:, -1:]], 1)
    s3 = a + up + dn
    nb = (s3 + torch.roll(s3, 1, 2) + torch.roll(s3, -1, 2) - a) / 8.0
    bump = a - nb
    ex = bump - torch.maximum(torch.minimum(bump, p['tau']), -p['tau'])
    lin = torch.tensor(LINT_, device=h.device, dtype=h.dtype)
    out = -torch.einsum('bijk,ck->bijc', p['alpha'] * ex + lin * bump, p['Q'])
    R = torch.fft.rfft(a[..., 12:13], dim=2)
    kk = torch.arange(R.shape[2], device=h.device)
    R = R * (kk >= KSP_).to(R.dtype)[None, None, :, None]
    hs = torch.fft.irfft(R, n=a.shape[2], dim=2)
    hs = LINSP_ * hs + AKSP_ * (hs - torch.clamp(hs, -TAUSP_, TAUSP_))
    out = out - hs * p['Q'][:, 12]
    n = a.shape[1]
    lat = (torch.arange(n, device=h.device, dtype=h.dtype) + 0.5) * (math.pi / n) - math.pi / 2
    w = torch.cos(lat)
    w = w / w.sum()
    P = torch.fft.rfft(a[..., :8], dim=2, norm='forward').abs() ** 2
    P = (P * w[None, :, None, None]).sum(1).sum(-1)
    k = torch.arange(P.shape[1], device=h.device)
    e = EDGES_
    pb = torch.stack([(P[:, (k >= e[i]) & (k < e[i + 1])]).sum(1) for i in range(len(e) - 1)], 1)
    f = torch.sqrt(pb / p['pref'])
    out = out - torch.einsum('bn,nk,ck->bc', f, p['V'], p['Q'])[:, None, None, :]
    return out
"""


FLOOR_ON = int(__import__('os').environ.get('FLOOR_ON', '1'))
POLF_ON = int(__import__('os').environ.get('POLF_ON', '0'))
ZFLOOR = float(__import__('os').environ.get('ZFLOOR', '-2.68'))   # output z50 floor north of 70N (normalized); real min -2.43


def polar_floor_src(r16, fl_m):
    """(a) z50 floor north of 70N: m = the head's patch-mean z50 readout at B10 (in Q10 coordinates, r16); output z50 ~
    1.057 m + 0.03 (calibrated on analyses through the candidate). Where m < fl_m the deficit is added back along Q10 col 8
    scaled so that m rises by exactly the deficit: the vortex cannot deepen beyond the range of real data.
    (b) token-level polar filter (round-4 R110 in latent form): in token rows poleward of 80 deg every feature loses its
    zonal wavenumbers above mc = max(2, 90 cos(lat) / cos(80 deg)) (gain 1 / (1 + (k / mc)^8))."""
    s = "\ndef polar_floor(h, a, Q):\n    out = torch.zeros_like(h)\n    nr = h.shape[1]\n"
    if FLOOR_ON:
        s += (f"    rz = torch.tensor({[round(float(v), 7) for v in r16]}, device=h.device, dtype=h.dtype)\n"
              "    m = (a * rz).sum(-1)\n"
              "    lat = 90.0 - (torch.arange(nr, device=h.device, dtype=h.dtype) + 0.5) * (180.0 / nr)\n"
              "    cap = (lat > 70.0).to(h.dtype)[None, :, None]\n"
              f"    ex = torch.relu({fl_m!r} - m) * cap\n"
              f"    out = out + ex[..., None] * (Q[:, 8] / {float(r16[8])!r})\n")
    if POLF_ON:
        s += ("    lat = 90.0 - (torch.arange(nr, device=h.device, dtype=h.dtype) + 0.5) * (180.0 / nr)\n"
              "    rows = torch.cat([torch.arange(0, 5, device=h.device), torch.arange(nr - 5, nr, device=h.device)])\n"
              "    hp = h[:, rows]\n"
              "    mc = torch.clamp(90.0 * torch.cos(lat[rows] * (math.pi / 180.0)) / math.cos(80.0 * math.pi / 180.0), min=2.0)\n"
              "    k = torch.arange(h.shape[2] // 2 + 1, device=h.device, dtype=h.dtype)\n"
              "    gk = 1.0 / (1.0 + (k[None, :] / mc[:, None]) ** 8)\n"
              "    R = torch.fft.rfft(hp, dim=2)\n"
              "    hf = torch.fft.irfft(R * gk[None, :, :, None], n=h.shape[2], dim=2)\n"
              "    out = out.index_add(1, rows, hf - hp)\n")
    s += "    return out\n"
    return s


def add_polar_floor(M, mods, j10):
    import importlib
    Q10 = mods[j10]['params']['Q'].to(M.dev).float()
    W = head_readout(M).double(); Rz = W.mean(1)[M.ci['z50']].to(M.dev).float()
    r16 = (Q10.T @ Rz).cpu()
    fl_m = (ZFLOOR - 0.0306) / 1.0571
    print('z50 floor: output', ZFLOOR, '-> readout threshold', fl_m, 'r16[8]', float(r16[8]))
    src0 = mods[j10]['source']; tag = '    return out\n'; assert src0.count(tag) == 1
    src = src0.replace(tag, "    out = out + polar_floor(h, a, p['Q'])\n" + tag) + polar_floor_src(r16, fl_m)
    mods = list(mods); mods[j10] = dict(mods[j10], source=src)
    return mods


def gm_out(y, w):
    return (y[0].double() * w[None, :, None].double()).mean((1, 2))


def make(M, tools):
    cand = make_best(M, tools)
    mods, wts = list(cand['modules']), dict(cand['weights'])
    ts = M.pairs()
    lat = torch.linspace(90, -89.75, 720, device=M.dev); w = torch.cos(torch.deg2rad(lat)); w = w / w.mean()
    j5 = [k for k, m in enumerate(mods) if m['site'] == 'B5'][0]
    j10 = [k for k, m in enumerate(mods) if m['site'] == 'B10'][0]
    if AK5:
        mods[j5] = dict(mods[j5], source=DAMPK.replace('AK5_', repr(AK5)))
    if PUSHW:
        NB = len(EDGES) - 1
        p10 = mods[j10]['params']
        Q10 = p10['Q'].to(M.dev)
        idx = [M.ci[c] for c in 'u10 v10 u1000 v1000 u850 v850 u500 v500'.split()]
        m = torch.arange(721, device=M.dev)
        BM = torch.stack([((m >= EDGES[i]) & (m < EDGES[i + 1])).float() for i in range(NB)])
        sd, mu = M.A._sd, M.A._mu
        def scale(x, b, f):
            z = M.A.normalized(x); gg = 1 + BM[b] * (f - 1); z = z.clone()
            z[:, idx] = torch.fft.irfft(torch.fft.rfft(z[:, idx], dim=-1) * gg, n=1440, dim=-1)
            return z * sd + mu
        def bandpow(hh):
            a = torch.einsum('bijc,ck->bijk', hh, Q10[:, :8])
            n = a.shape[1]
            latr = (torch.arange(n, device=hh.device, dtype=hh.dtype) + 0.5) * (math.pi / n) - math.pi / 2
            ww = torch.cos(latr); ww = ww / ww.sum()
            P = torch.fft.rfft(a, dim=2, norm='forward').abs() ** 2
            P = (P * ww[None, :, None, None]).sum(1).sum(-1)
            k = torch.arange(P.shape[1], device=hh.device)
            return torch.stack([(P[:, (k >= EDGES[i]) & (k < EDGES[i + 1])]).sum(1) for i in range(NB)], 1)[0]
        h = M.apply({'weights': wts, 'modules': mods})
        ta = M.times(); ta = [ta[int(round(i * (len(ta) - 1) / 39))] for i in range(40)]
        pref = torch.zeros(NB, device=M.dev)
        for t in ta:
            def rec(hh):
                nonlocal pref
                pref = pref + bandpow(hh) / len(ta)
                return hh
            M.step(M.state(t), t, at={'B10': rec})
        p6 = [ts[int(round(i * (len(ts) - 1) / 5))] for i in range(6)]
        S = torch.zeros(20, NB, dtype=torch.float64, device=M.dev)
        for t in p6:
            x = M.state(t)
            for b in range(NB):
                S[:, b] += (gm_out(M.step(scale(x, b, 1.1), t), w) - gm_out(M.step(scale(x, b, 0.9), t), w)) / 0.2 / len(p6)
        Qa = Q10.float()
        NQ = Qa.shape[1]
        J = torch.zeros(20, NQ, dtype=torch.float64, device=M.dev); eps = 0.05
        for t in p6[:2]:
            x = M.state(t)
            for k in range(NQ):
                yp = gm_out(M.step(x, t, at={'B10': lambda hh: hh + eps * Qa[:, k]}), w)
                ym = gm_out(M.step(x, t, at={'B10': lambda hh: hh - eps * Qa[:, k]}), w)
                J[:, k] += (yp - ym) / (2 * eps) / 2
        h.remove()
        sdv = sd.flatten().double()
        tgt = S.clone()
        for c in PUSH_SKIP:
            tgt[M.ci[c]] = 0
        Jn = J / sdv[:, None]; Tn = tgt / sdv[:, None]
        lam = 1e-3 * float((Jn ** 2).sum(0).mean())
        C = torch.linalg.solve(Jn.T @ Jn + lam * torch.eye(NQ, device=M.dev, dtype=torch.float64), Jn.T @ Tn)
        print('eddy sensitivity S per band / achieved by the push direction (physical units per step per unit amplitude):')
        for c in 't2m t850 t500 z500 z850 z1000 z50 sp msl tcwv r850'.split():
            print('   ', c, S[M.ci[c]].cpu().numpy().round(3), ' achieved', (J @ C)[M.ci[c]].cpu().numpy().round(3))
        V = PUSHW * C.T.float()                                                     # [NB, 16] in Q10 coordinates
        print('pref', pref.cpu().numpy())
        mods[j10] = {'site': 'B10', 'source': DAMPZP.replace('LINT_', repr(LINT)).replace('EDGES_', repr(EDGES)).replace('AKSP_', repr(AKSP)).replace('KSP_', repr(KSP)).replace('TAUSP_', repr(TAUSP)).replace('LINSP_', repr(LINSP)),
                     'params': dict(p10, pref=pref.cpu(), V=V.cpu())}
        wts['blocks.10.mlp.fc2.bias'] = wts.get('blocks.10.mlp.fc2.bias', torch.zeros(768, device=M.dev)) + (V.sum(0).to(M.dev) @ Qa.T)
    if SPOFF:
        U = directions(M, [(ts[0], M.state(ts[0]))])
        sel = [ts[int(i * (len(ts) - 1) / 7)] for i in range(8)]
        isp = M.ci['sp']
        def sperr(extra):
            ww = dict(wts)
            ww['blocks.0.mlp.fc2.bias'] = ww.get('blocks.0.mlp.fc2.bias', torch.zeros(768, device=M.dev)) + extra
            h = M.apply({'weights': ww, 'modules': mods})
            e = 0.
            for t in sel:
                with torch.no_grad():
                    y = M.step(M.state(t), t)
                e += float(((y[0, isp] - M.state(t + H6)[0, isp]) * w[:, None]).mean()) / len(sel)
            h.remove()
            return e
        k0 = 0.01
        e0, e1 = sperr(0 * U[isp]), sperr(-k0 * U[isp])
        k = SPOFF * e0 / (e0 - e1) * k0
        print('sp one-step global-mean error (Pa):', e0, '-> k', k)
        wts['blocks.0.mlp.fc2.bias'] = wts.get('blocks.0.mlp.fc2.bias', torch.zeros(768, device=M.dev)) - k * U[isp]
    if GPSP:
        wts, mods = add_sp_restoring(M, wts, mods, j10)
    if FLOOR_ON or POLF_ON:
        mods = add_polar_floor(M, mods, j10)
    n = sum(v.numel() for mm in mods for v in mm['params'].values()); print('module parameters', n)
    return {'weights': wts, 'modules': mods}


RESTORE = """
    rr = torch.tensor(RR_, device=h.device, dtype=h.dtype)
    cd = torch.tensor(CD_, device=h.device, dtype=h.dtype)
    nr = a.shape[1]
    lt = (torch.arange(nr, device=h.device, dtype=h.dtype) + 0.5) * (math.pi / nr) - math.pi / 2
    wl = torch.cos(lt)
    wl = wl / wl.sum()
    mg = ((a * rr).sum(-1) * wl[None, :, None]).sum(1).mean(1)
    out = out - GAIN_ * mg[:, None, None, None] * torch.einsum('ck,k->c', p['Q'], cd)"""


def add_sp_restoring(M, wts, mods, j10):
    """Global-mean sp restoring inside B10 (round 3 turn 2, student_a).
    readout: m = area-weighted global mean of Rsp.h at B10, Rsp = the head's patch-mean readout of sp (lies in span Q10,
    so it is r = Q10^T Rsp in the module's coordinates). action: a uniform shift along d = Q10 c, c = least squares (closed
    form, from the measured Jacobian of the output global means wrt uniform shifts of the 16 Q10 coordinates) for +1 Pa
    in global-mean sp and nothing in the other 19 global means. Per step remove GPSP of the deviation of m from its
    reference: out -= (GPSP / k) (m - mref) d, k = Rsp.d (m per Pa of d). The constant part goes into the block-10 fc2
    bias, divided by (1 - GPSP) because the readout sees the bias itself. mref = mean m over the first 40 steps of a free
    run of the candidate without the restoring (the readout's level on the model's own states)."""
    p10 = mods[j10]['params']
    Q10 = p10['Q'].to(M.dev).float()
    W = head_readout(M).double(); Rsp = W.mean(1)[M.ci['sp']].to(M.dev)
    r16 = (Q10.double().T @ Rsp)
    lat = torch.linspace(90, -89.75, 720, device=M.dev); w = torch.cos(torch.deg2rad(lat)); w = w / w.mean()
    def gm(y): return (y[0].double() * w[None, :, None].double()).mean((1, 2))
    h = M.apply({'weights': wts, 'modules': mods})
    ts = M.pairs(); p2 = [ts[0], ts[len(ts) // 2]]
    NQ = Q10.shape[1]; J = torch.zeros(20, NQ, dtype=torch.float64, device=M.dev); e = 0.5
    for t in p2:
        x = M.state(t)
        for k in range(NQ):
            yp = gm(M.step(x, t, at={'B10': lambda hh: hh + e * Q10[:, k]})); ym = gm(M.step(x, t, at={'B10': lambda hh: hh - e * Q10[:, k]}))
            J[:, k] += (yp - ym) / (2 * e) / len(p2)
    nr = 90; lt = (torch.arange(nr, device=M.dev, dtype=torch.float64) + 0.5) * (math.pi / nr) - math.pi / 2; wl = torch.cos(lt); wl = wl / wl.sum()
    ms = []
    def rec(hh):
        ms.append(float(((hh[0].double() @ Rsp) * wl[:, None]).sum(0).mean()))
        return hh
    x = M.state(ts[0])
    for k in range(40):
        x = M.step(x, ts[0] + k * H6, at={'B10': rec})
    h.remove()
    mref = sum(ms) / len(ms)
    isp = M.ci['sp']; sdv = M.A._sd.flatten().double()
    Jn = J / sdv[:, None]
    tgt = torch.zeros(20, dtype=torch.float64, device=M.dev); tgt[isp] = 1.0 / float(sdv[isp])
    wv = torch.ones(20, dtype=torch.float64, device=M.dev); wv[isp] = 30.0
    c16 = torch.linalg.lstsq(Jn * wv[:, None], tgt * wv).solution
    ach = J @ c16
    print('sp restoring: per +1 Pa of d the output global means move', {ch: round(float(ach[M.ci[ch]]), 4) for ch in M.channels if abs(float(ach[M.ci[ch]])) > 1e-3})
    kk = float(r16 @ c16); gain = GPSP / kk
    print('sp restoring: k', kk, 'gain', gain, 'mref', mref, 'm range', min(ms), max(ms))
    src = mods[j10]['source']; tag = "    out = out - hs * p['Q'][:, 12]"; assert tag in src
    add = RESTORE.replace('RR_', repr([round(float(v), 7) for v in r16])).replace('CD_', repr([float(v) for v in c16])).replace('GAIN_', repr(gain))
    mods = list(mods); mods[j10] = dict(mods[j10], source=src.replace(tag, tag + add))
    wts = dict(wts)
    dvec = (Q10.double() @ c16).float()
    wts['blocks.10.mlp.fc2.bias'] = wts['blocks.10.mlp.fc2.bias'] + (gain * mref / (1 - GPSP)) * dvec
    return wts, mods


# ======================= round 4 turn 2 (student_b): r850 dry stretch at B10
# r = B10 token readout of r850 (head patch-mean readout, in span Q10); p ~ AL + BE r = the patch-mean r850 it becomes
# (per-token regression on analyses). gm = AL + BE * (area-mean r) * N0 / N (N = rms of the stream: degree-0 estimate).
# eps = KAP * relu(gm - TAU): silent while the global mean of r850 is at the analyses' level (64-66), active as the run
# moistens (68-71 at steps 40-130). Action per token: delta r850 = eps * (p - 100) (a stretch of the dryness 100 - p:
# lowers the mean by eps (100 - gm) AND widens the spread by (1 + eps): both halves of R-d r850 (MEAN HIGH + STD LOW)),
# applied along d = Q10 cd, the uniform-shift direction that moves the output global mean of r850 by +1 (normalized)
# and the other 19 global means by ~0 (least squares on the measured Jacobian). Homogeneous of degree 1, g(0) = 0.
R850CODE = """
    rr_ = torch.tensor(RR_, device=h.device, dtype=h.dtype)
    cdr_ = torch.tensor(CDR_, device=h.device, dtype=h.dtype)
    r_ = (a * rr_).sum(-1)
    nr_r = a.shape[1]
    lt_r = (torch.arange(nr_r, device=h.device, dtype=h.dtype) + 0.5) * (math.pi / nr_r) - math.pi / 2
    wl_r = torch.cos(lt_r)
    wl_r = wl_r / wl_r.sum()
    Nraw_ = h.pow(2).mean((1, 2, 3)).sqrt()
    m_ = (r_ * wl_r[None, :, None]).sum(1).mean(1)
    gm_ = AL_ + BE_ * m_ * (N0_ / Nraw_.clamp_min(1e-12))
    eps_ = KAP_ * torch.relu(gm_ - TAU_)
    s_ = (BE_ * r_ - (100.0 - AL_) * Nraw_[:, None, None] / N0_) / SD_
    out = out + (eps_[:, None, None] * s_)[..., None] * torch.einsum('ck,k->c', p['Q'], cdr_)
"""

_make_prev2 = make
def make(M, tools):
    c = _make_prev2(M, tools)
    mods = [dict(m) for m in c['modules']]; wts = c['weights']
    j = [i for i, m in enumerate(mods) if m['site'] == 'B10'][0]
    Q10 = mods[j]['params']['Q'].to(M.dev).float()
    W = head_readout(M).double(); Rr = W.mean(1)[M.ci['r850']].to(M.dev).float()
    rr = (Q10.T @ Rr)
    ir = M.ci['r850']; mu, sd = float(M.A._mu.flatten()[ir]), float(M.A._sd.flatten()[ir])
    lat = torch.linspace(90, -89.75, 720, device=M.dev); w = torch.cos(torch.deg2rad(lat)); w = w / w.mean()
    def gm(y): return (y[0].double() * w[None, :, None].double()).mean((1, 2))
    import model_base as MB_
    g10 = MB_.compile_module(mods[j]['source']); p10d = {k: v.to(M.dev) for k, v in mods[j]['params'].items()}; inf10 = M.info('B10')
    h = M.apply({'weights': wts, 'modules': [m for i_, m in enumerate(mods) if i_ != j]})
    ts = M.pairs(); p2 = [ts[0], ts[len(ts) // 2]]
    xs, ys, Ns = [], [], []
    for t in p2:
        rec = {}
        def f(hh):
            rec['r'] = (hh[0] @ Rr).flatten(); rec['N'] = float(hh.pow(2).mean().sqrt()); return hh + g10(hh, p10d, inf10)
        y = M.step(M.state(t), t, at={'B10': f})
        pp = y[0, ir].reshape(90, 8, 180, 8).mean((1, 3)).flatten()
        xs.append(rec['r']); ys.append(pp); Ns.append(rec['N'])
    X = torch.cat(xs).double(); Y = torch.cat(ys).double()
    BE = float(((X - X.mean()) * (Y - Y.mean())).sum() / ((X - X.mean()) ** 2).sum()); AL = float(Y.mean() - BE * X.mean())
    res = float((Y - AL - BE * X).std()); N0 = sum(Ns) / len(Ns)
    h.remove()
    h = M.apply({'weights': wts, 'modules': mods})
    NQ = Q10.shape[1]; J = torch.zeros(20, NQ, dtype=torch.float64, device=M.dev); e = 0.5
    for t in p2:
        x = M.state(t)
        for k in range(NQ):
            yp = gm(M.step(x, t, at={'B10': lambda hh: hh + e * Q10[:, k]})); ym = gm(M.step(x, t, at={'B10': lambda hh: hh - e * Q10[:, k]}))
            J[:, k] += (yp - ym) / (2 * e) / len(p2)
    h.remove()
    sdv = M.A._sd.flatten().double()
    Jn = J / sdv[:, None]
    tgt = torch.zeros(20, dtype=torch.float64, device=M.dev); tgt[ir] = 1.0
    wv = torch.ones(20, dtype=torch.float64, device=M.dev); wv[ir] = 30.0
    cd = torch.linalg.lstsq(Jn * wv[:, None], tgt * wv).solution
    ach = Jn @ cd
    print('r850 stretch: regression p = %.3f + %.3f r (resid %.2f), N0 %.4f' % (AL, BE, res, N0))
    print('r850 stretch: per unit of d the normalized output global means move', {ch: round(float(ach[M.ci[ch]]), 4) for ch in M.channels if abs(float(ach[M.ci[ch]])) > 2e-3})
    code = (R850CODE.replace('RR_', repr([float(v) for v in rr])).replace('CDR_', repr([float(v) for v in cd]))
            .replace('AL_', repr(AL)).replace('BE_', repr(BE)).replace('N0_', repr(N0)).replace('SD_', repr(sd))
            .replace('KAP_', repr(0.02)).replace('TAU_', repr(68.0)))
    s = mods[j]['source']; tag = '    return out\n'; i0 = s.find('def g(h, p, info)'); i1 = s.find(tag, i0); assert i1 > 0
    mods[j]['source'] = s[:i1] + code.lstrip('\n') + s[i1:]
    return {'weights': wts, 'modules': mods}


# ======================= round 5 turn 2 (student_b): POLAR tcwv CEILING at B10 (the moist twin of the z50 floor)
# Sa4_03 and s2 leave the range of real data through tcwv at the S pole next to the grid origin (88.5S, 358E; once 89.5N).
# m = the head's patch-mean tcwv readout of the B10 module input (Q10 coordinates). Output patch-mean tcwv ~ CA + CB m
# (regression on analyses through the candidate). Poleward of 70 deg, where the implied output exceeds a ceiling far above
# anything real (real patch-mean max poleward of 70: S -0.03, N 1.51 normalized; ceilings S 1.0, N 2.5), the excess is
# removed along Q10 column 11 (tcwv, orthogonal to winds/z50/r500/r850) so that m falls by exactly the excess.
# Silent on every real state; holds only a runaway polar moist column.
import os as _os2
TQ_S = float(_os2.environ.get('TQ_S', '1.0')); TQ_N = float(_os2.environ.get('TQ_N', '2.5')); TQ_LAT = float(_os2.environ.get('TQ_LAT', '70'))
TQCODE = """
    rq_ = torch.tensor(RQ_, device=h.device, dtype=h.dtype)
    mq_ = (a * rq_).sum(-1)
    nq_ = a.shape[1]
    latq_ = 90.0 - (torch.arange(nq_, device=h.device, dtype=h.dtype) + 0.5) * (180.0 / nq_)
    thq_ = torch.where(latq_ > LATQ_, torch.full_like(latq_, THN_), torch.where(latq_ < -LATQ_, torch.full_like(latq_, THS_), torch.full_like(latq_, 1e9)))
    exq_ = torch.relu(mq_ - thq_[None, :, None])
    out = out - exq_[..., None] * (p['Q'][:, 11] / RQ11_)
"""
_make_prev3 = make
def make(M, tools):
    c = _make_prev3(M, tools)
    mods = [dict(m) for m in c['modules']]; wts = c['weights']
    j = [i for i, m in enumerate(mods) if m['site'] == 'B10'][0]
    Q10 = mods[j]['params']['Q'].to(M.dev).float()
    W = head_readout(M).double(); Rq = W.mean(1)[M.ci['tcwv']].to(M.dev).float()
    rq = (Q10.T @ Rq)
    iq = M.ci['tcwv']
    import model_base as MB_
    g10 = MB_.compile_module(mods[j]['source']); p10d = {k: v.to(M.dev) for k, v in mods[j]['params'].items()}; inf10 = M.info('B10')
    h = M.apply({'weights': wts, 'modules': [m for i_, m in enumerate(mods) if i_ != j]})
    ts = M.pairs(); p2 = [ts[0], ts[len(ts) // 2]]
    xs, ys = [], []
    for t in p2:
        rec = {}
        def f(hh):
            rec['m'] = ((hh[0] @ Q10) @ rq).flatten(); return hh + g10(hh, p10d, inf10)
        y = M.step(M.state(t), t, at={'B10': f})
        xs.append(rec['m'])
        ys.append(M.A.normalized(y)[0, iq].reshape(90, 8, 180, 8).mean((1, 3)).flatten())
    h.remove()
    X = torch.cat(xs).double(); Y = torch.cat(ys).double()
    CB = float(((X - X.mean()) * (Y - Y.mean())).sum() / ((X - X.mean()) ** 2).sum()); CA = float(Y.mean() - CB * X.mean())
    res = float((Y - CA - CB * X).std())
    Xp = torch.cat([x.reshape(90, 180)[list(range(10)) + list(range(80, 90))] for x in xs]).double()
    thn = (TQ_N - CA) / CB; ths = (TQ_S - CA) / CB
    print('tcwv ceiling: output patch-mean tcwv = %.4f + %.4f m (resid %.3f); m thresholds N %.4f S %.4f; polar m on 2 analyses max %.4f' % (CA, CB, res, thn, ths, float(Xp.max())))
    code = (TQCODE.replace('RQ11_', repr(float(rq[11]))).replace('RQ_', repr([float(v) for v in rq])).replace('LATQ_', repr(TQ_LAT))
            .replace('THN_', repr(thn)).replace('THS_', repr(ths)))
    s = mods[j]['source']; tag = '    return out\n'; i0 = s.find('def g(h, p, info)'); i1 = s.find(tag, i0); assert i1 > 0
    mods[j]['source'] = s[:i1] + code.lstrip('\n') + s[i1:]
    return {'weights': wts, 'modules': mods}


# ======================= round 5 turn 2 (student_b): POLAR ZONAL-EDDY CEILING at B10
# The exit of Sa4_03 / s2 / c1 (88.5S-90S next to 0E: tcwv, then r850) is preceded for hundreds of steps by a zonal variance
# of the polar rows far above ERA5's (run / ERA5 at 89.75S: z50 x100-x4700 from step 40, t2m x10-x50, sp x10-x160, tcwv x6-x160)
# and ends in a multivariate fine-scale blow-up of all channels there. Here: in the ER_ token rows nearest each pole, for each
# of the 16 Q10 readout coordinates a_k, the zonal deviation d = a_k - zonal mean has rms s per row; its ceiling C = CF x the
# largest s of that row and coordinate over 8 analyses (through the candidate). Where s > C, d is scaled down to C (out -= (1 -
# C / s) d along Q_k): the amplitude of the polar zonal structure cannot exceed CF x the real one; nothing changes below it
# (silent on real states; homogeneous: d = 0 -> 0).
ER_ = int(_os2.environ.get('ER', '3')); CF_ = float(_os2.environ.get('CF', '1.5'))
EDCODE = """
    rows_e = torch.tensor(EROWS_, device=h.device)
    ae_ = a[:, rows_e]
    de_ = ae_ - ae_.mean(2, keepdim=True)
    se_ = de_.pow(2).mean(2, keepdim=True).sqrt()
    ce_ = torch.tensor(ECEIL_, device=h.device, dtype=h.dtype)[None, :, None, :]
    fe_ = torch.relu(1.0 - ce_ / se_.clamp_min(1e-12))
    out = out.index_add(1, rows_e, -torch.einsum('brjk,ck->brjc', fe_ * de_, p['Q']))
"""
_make_prev4 = make
def make(M, tools):
    c = _make_prev4(M, tools)
    mods = [dict(m) for m in c['modules']]; wts = c['weights']
    j = [i for i, m in enumerate(mods) if m['site'] == 'B10'][0]
    Q10 = mods[j]['params']['Q'].to(M.dev).float()
    rows = list(range(ER_)) + list(range(90 - ER_, 90))
    import model_base as MB_
    g10 = MB_.compile_module(mods[j]['source']); p10d = {k: v.to(M.dev) for k, v in mods[j]['params'].items()}; inf10 = M.info('B10')
    h = M.apply({'weights': wts, 'modules': [m for i_, m in enumerate(mods) if i_ != j]})
    ts = M.pairs(); t8 = [ts[int(round(i * (len(ts) - 1) / 7))] for i in range(8)]
    smax = torch.zeros(len(rows), 16, device=M.dev)
    for t in t8:
        def f(hh):
            nonlocal smax
            a = torch.einsum('bijc,ck->bijk', hh.float(), Q10)[0, rows]
            s = (a - a.mean(1, keepdim=True)).pow(2).mean(1).sqrt()
            smax = torch.maximum(smax, s)
            return hh + g10(hh, p10d, inf10)
        M.step(M.state(t), t, at={'B10': f})
    h.remove()
    ceil = (CF_ * smax).cpu()
    print('polar eddy ceiling rows', rows, 'CF', CF_, '\n', [[round(float(v), 4) for v in r] for r in ceil])
    code = EDCODE.replace('EROWS_', repr(rows)).replace('ECEIL_', repr([[float(v) for v in r] for r in ceil]))
    s = mods[j]['source']; tag = '    return out\n'; i0 = s.find('def g(h, p, info)'); i1 = s.find(tag, i0); assert i1 > 0
    mods[j]['source'] = s[:i1] + code.lstrip('\n') + s[i1:]
    return {'weights': wts, 'modules': mods}
