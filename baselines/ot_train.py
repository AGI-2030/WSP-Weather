"""Optimal Transport (Jiang et al., NeurIPS 2023) full-backbone attractor fine-tuning for
SFNO, Pangu-Weather 6h, and FourCastNet v0.

Matches the conventions of gd_train_any.py and common.py in this directory:
  - Full-backbone fine-tuning directly on original pretrained weights (no inserted modules;
    exact A.editable(n) parameter set).
  - Strict zero-leakage development split: DEV_YEARS = (2016, 2017);
    FORBIDDEN_YEARS = {2018, 2019, 2020, 2021, 2022}. Asserted on EVERY state and ERA5 load.
  - Unified 14-dim differentiable attractor summary Phi(f) on the 1.5 deg scorecard grid
    (identical operator for model to15(y) and ERA5 era5_1p5 -> zero grid-mismatch bias).
  - Per update (accum=4, kgrad=2):
      1 sample: model's own published training loss on fresh analysis pair
      3 samples: pushforward replay pool with Gate-2 skill MSE (<= depth_skill) +
                 seasonal debiased Sinkhorn divergence on standardized Phi(y) with FIFO queue.
  - Loss terms normalized by their mean over the first --norm-updates (16) updates on the
    unmodified model, then combined as own_norm + skill_norm + lambda_ot * ot_norm.
  - GraphCast AdamW (betas=(0.9, 0.95), wd=0.1 on ndim>=2 else 0.0, foreach=False),
    bf16 autocast, fp32 master weights, block + step gradient checkpointing, grad clip 1.0.

Usage:
  python ot_train.py --model sfno --out DIR --lr 3.75e-8 [--updates 1000] [--lambda-ot 1.0] [--smoke]
"""
import argparse
import datetime as dt
import json
import math
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

H6 = dt.timedelta(hours=6)
DEV_YEARS = (2016, 2017)
FORBIDDEN_YEARS = {2018, 2019, 2020, 2021, 2022}
LAST_DEV_TIME = dt.datetime(2017, 12, 31, 18)

GATE2 = ['z500', 'z850', 't500', 't850', 'q500', 'u500', 'v500', 't2m', 'u10', 'v10']
PHI_VARS = ('t2m', 'msl', 'u500', 'v500', 'z500', 'u850', 'v850', 'z850')
PANGU_VW = {'z': 3.00, 'q': 0.60, 't': 1.50, 'u': 0.77, 'v': 0.54, 'msl': 1.50, 'u10': 0.77, 'v10': 0.66, 't2m': 3.00}
KE_BANDS_15 = ((1, 9), (10, 39), (40, 89), (90, 119))
HEMI = {'NH': (70, 30), 'SH': (-30, -70)}
SEASONS = ('DJF', 'MAM', 'JJA', 'SON')


def season_of(month: int) -> str:
    if month in (12, 1, 2):
        return 'DJF'
    if month in (3, 4, 5):
        return 'MAM'
    if month in (6, 7, 8):
        return 'JJA'
    return 'SON'


def assert_dev_time(t: dt.datetime) -> None:
    assert t.year in DEV_YEARS and t.year not in FORBIDDEN_YEARS, f'Forbidden year in dev pipeline: {t}'


def tstr(t: dt.datetime) -> str:
    return f'{t:%Y%m%d%H}'


def tparse(s) -> dt.datetime:
    return s if isinstance(s, dt.datetime) else dt.datetime.strptime(str(s), '%Y%m%d%H')


def parse():
    a = argparse.ArgumentParser(description='3-model OT attractor fine-tuning (Jiang et al., NeurIPS 2023)')
    a.add_argument('--model', choices=('sfno', 'pangu6', 'fcn_v0'), required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--lr', type=float, required=True)
    a.add_argument('--project-root', default='./data_root')
    a.add_argument('--updates', type=int, default=1000)
    a.add_argument('--save-every', type=int, default=250)
    a.add_argument('--eval-every', type=int, default=250)
    a.add_argument('--accum', type=int, default=4)
    a.add_argument('--kgrad', type=int, default=2)
    a.add_argument('--pool', type=int, default=16)
    a.add_argument('--depth-skill', type=int, default=20)
    a.add_argument('--depth-max', type=int, default=None, help='Default: 40 for fcn_v0, 120 for sfno/pangu6')
    a.add_argument('--eval-steps', type=int, default=None, help='Default: 20 for fcn_v0, 40 for sfno/pangu6')
    a.add_argument('--norm-updates', type=int, default=16)
    a.add_argument('--lambda-ot', type=float, default=1.0)
    a.add_argument('--ot-queue', type=int, default=64)
    a.add_argument('--ot-batch', type=int, default=64)
    a.add_argument('--ot-blur', type=float, default=0.5)
    a.add_argument('--ot-iters', type=int, default=50)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--smoke', action='store_true')
    return a.parse_args()


class DevStates:
    """Strict 2016+2017 initial state loader across ic13 / frames directories for all 3 models."""

    def __init__(self, model: str, A, proj: Path):
        self.model = model
        self.A = A
        self.where = {}
        self.bad = set()

        if model == 'sfno':
            specs = [
                ('ic13_2016', 'ic13_2016/arco'),
                ('ic13_dev1718', 'sfno_w100_dev/arco'),
            ]
            for ic_rel, w100_rel in specs:
                dd = proj / 'weather' / ic_rel
                if not (dd / 'MANIFEST.json').exists():
                    continue
                manifest = json.loads((dd / 'MANIFEST.json').read_text())
                for f in manifest['files']:
                    if f.get('sub') != 'wb2':
                        continue
                    ts = f['time']
                    t = tparse(ts)
                    if t.year in DEV_YEARS and t.year not in FORBIDDEN_YEARS:
                        self.where.setdefault(ts, (str(dd), str(proj / 'weather' / w100_rel)))
        elif model == 'pangu6':
            for ic_rel in ('ic13_2016', 'ic13_dev1718'):
                dd = proj / 'weather' / ic_rel
                if not (dd / 'MANIFEST.json').exists():
                    continue
                manifest = json.loads((dd / 'MANIFEST.json').read_text())
                for f in manifest['files']:
                    if f.get('sub') != 'wb2':
                        continue
                    ts = f['time']
                    t = tparse(ts)
                    if t.year in DEV_YEARS and t.year not in FORBIDDEN_YEARS:
                        self.where.setdefault(ts, (str(dd), None))
        elif model == 'fcn_v0':
            for fr_rel in ('frames_score2016', 'frames_dev1718'):
                dd = proj / 'weather' / fr_rel
                if not dd.exists():
                    continue
                for p in dd.glob('[12][0-9][0-9][0-9]??????.npy'):
                    ts = p.stem
                    t = tparse(ts)
                    if t.year in DEV_YEARS and t.year not in FORBIDDEN_YEARS:
                        self.where.setdefault(ts, (str(dd), None))
        else:
            raise ValueError(f'Unknown model: {model}')

        # Double-check zero forbidden years in index
        for ts in list(self.where):
            t = tparse(ts)
            if t.year not in DEV_YEARS or t.year in FORBIDDEN_YEARS:
                del self.where[ts]
        assert self.where, f'No 2016-2017 initial states found for {model} under {proj / "weather"}'

    def times(self):
        return sorted(tparse(ts) for ts in self.where if ts not in self.bad)

    def mark_bad(self, t: dt.datetime):
        self.bad.add(tstr(t))

    def load(self, t: dt.datetime):
        t = tparse(t)
        assert_dev_time(t)
        loc0, loc1 = self.where[tstr(t)]
        if self.model == 'sfno':
            os.environ['ANNEAL_IC'] = loc0
            os.environ['ANNEAL_W100'] = loc1
        elif self.model == 'pangu6':
            os.environ['ANNEAL_IC'] = loc0
        elif self.model == 'fcn_v0':
            os.environ['ANNEAL_FRAMES'] = loc0
        return self.A.state(t)


def pick_eval_starts(times, eval_steps: int):
    """Deterministically pick 6 dev starts from 2016-2017 covering all 4 seasons (DJF/MAM/JJA/SON)."""
    valid = [t for t in times if t + eval_steps * H6 <= LAST_DEV_TIME and (t + eval_steps * H6).year in DEV_YEARS]
    assert valid, f'No valid 2016-2017 eval starts for eval_steps={eval_steps}'
    targets = [
        dt.datetime(2016, 1, 15, 0),   # DJF
        dt.datetime(2016, 4, 15, 0),   # MAM
        dt.datetime(2016, 7, 15, 0),   # JJA
        dt.datetime(2016, 10, 15, 0),  # SON
        dt.datetime(2017, 1, 15, 0),   # DJF
        dt.datetime(2017, 7, 15, 0),   # JJA
    ]
    chosen = []
    used = set()
    for tgt in targets:
        best = min((t for t in valid if t not in used), key=lambda t: abs((t - tgt).total_seconds()), default=None)
        if best is not None:
            chosen.append(best)
            used.add(best)
    if len(chosen) < 6:
        for q in range(6):
            cand = valid[int(round(q * (len(valid) - 1) / max(1, 5)))]
            if cand not in used:
                chosen.append(cand)
                used.add(cand)
            if len(chosen) == 6:
                break
    return sorted(chosen)


def main():
    a = parse()
    if a.depth_max is None:
        a.depth_max = 40 if a.model == 'fcn_v0' else 120
    if a.eval_steps is None:
        a.eval_steps = 20 if a.model == 'fcn_v0' else 40

    proj = Path(a.project_root)
    L = Path(os.environ.get('LLMA_ROOT', str(proj)))
    os.environ['LLMA_ROOT'] = str(L)
    os.environ['ANNEAL_MODEL'] = a.model
    os.environ.pop('ANNEAL_BASE', None)  # always start from original pretrained weights
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    sys.path[:0] = [
        str(L / 'anneal'),
        str(L / 'waterlevel' / 'code' / 'modelside'),
        str(L / 'waterlevel' / 'code'),
        str(L / 'models'),
    ]

    import numpy as np
    import torch
    import torch.utils.checkpoint as CK
    import adapters
    import runner as RN
    import stats as S
    from sinkhorn import SeasonalFeatureQueue, sinkhorn_divergence

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    out = Path(a.out)
    (out / 'cands').mkdir(parents=True, exist_ok=True)
    log = open(out / 'train.jsonl', 'a')
    (out / 'args.json').write_text(json.dumps(vars(a), indent=1, default=str))

    dev = torch.device('cuda:0')
    A = adapters.get(a.model)
    A.load(dev)
    net = A.net
    p0 = {n: p.detach().cpu().clone() for n, p in net.named_parameters() if A.editable(n)}
    for n, p in net.named_parameters():
        p.requires_grad_(A.editable(n))
    train = [p for _, p in net.named_parameters() if p.requires_grad]
    assert train, f'No trainable parameters for {a.model}'

    # Per-block activation checkpointing (matches gd_train_any.py + gd_train.py for pangu6)
    if hasattr(net, 'blocks'):
        for blk in net.blocks:
            f = blk.forward
            blk.forward = (lambda *x, f=f: CK.checkpoint(f, *x, use_reentrant=False))
    elif hasattr(net, 'backbone') and hasattr(net.backbone, 'layers'):
        for layer in net.backbone.layers:
            def _fwd(x, layer=layer):
                for b in layer.blocks:
                    x = CK.checkpoint(b, x, use_reentrant=False)
                return x
            layer.forward = _fwd
    if a.model == 'sfno':
        A.m.tf32 = False

    def step(x, t):
        if a.model == 'sfno':
            return A.wrapper(x, [t if t.tzinfo is not None else t.replace(tzinfo=dt.timezone.utc)], normalized_data=False)
        if a.model == 'pangu6':
            il = A.net.backbone._input_layer
            up, sf = A.net(x[:, :65].reshape(-1, 5, 13, 721, 1440), x[:, 65:])
            return torch.cat([
                (up * il.upper_std + il.upper_mean).reshape(-1, 65, 721, 1440),
                sf * il.surface_std + il.surface_mean,
            ], 1)
        return A.step(x, t)

    # Strict 2016 + 2017 initial states
    states = DevStates(a.model, A, proj)
    times = states.times()
    tset = set(times)
    if a.model == 'fcn_v0':
        pairs = [t for t in times if (t + H6) in tset and (t + 2 * H6) in tset and (t + 2 * H6).year in DEV_YEARS]
        if not pairs:
            pairs = [t for t in times if (t + H6) in tset and (t + H6).year in DEV_YEARS]
    else:
        pairs = [t for t in times if (t + H6) in tset and (t + H6).year in DEV_YEARS]
    assert pairs, f'No valid analysis pairs in 2016-2017 for {a.model}'

    # Strict 2016 + 2017 ERA5 1.5 deg targets
    era = {y: np.load(proj / 'waterlevel' / 'era5_1p5' / f'era5_1p5_{y}.npy', mmap_mode='r') for y in DEV_YEARS}
    ch = list(A.channels)
    allch = list(S.CH)
    gvars = [c for c in GATE2 if c in ch and c in allch]
    for c in PHI_VARS:
        assert c in ch and c in allch, f'Required Phi channel {c} missing in {a.model} or ERA5'

    gidx = [ch.index(c) for c in gvars]
    phi_m_idx = [ch.index(c) for c in PHI_VARS]
    eidx_g = [allch.index(c) for c in gvars]
    eidx_phi = [allch.index(c) for c in PHI_VARS]

    lat = np.asarray(A.lat, dtype=np.float64)
    rg = RN.Regrid(lat, np.arange(1440) * 0.25, dev)

    # 1.5 deg scorecard grid geometry & differentiable 14-dim Phi(f) operator
    lat15 = np.asarray(S.LAT, dtype=np.float64)
    w15 = torch.tensor(S.CELL / S.CELL.sum() / 240.0, dtype=torch.float64, device=dev)[:, None]  # [121, 1]
    sin15 = torch.tensor(np.sin(np.deg2rad(lat15)), dtype=torch.float64, device=dev)[:, None]    # [121, 1]
    hw15 = {h: torch.tensor(S.band_weights(*b), dtype=torch.float64, device=dev)[:, None] for h, b in HEMI.items()}

    f_cor = 2.0 * S.OMEGA * np.sin(np.deg2rad(lat15))
    f_cor[np.abs(lat15) < 1.0] = 1e30  # avoid NaN gradients near equator
    f_cor_t = torch.tensor(f_cor, dtype=torch.float64, device=dev)[:, None]

    dl15 = np.deg2rad(1.5) * S.A_EARTH * np.cos(np.deg2rad(lat15))
    dl15[np.abs(lat15) >= 89.9] = 1e30  # avoid inf/nan before pole zeroing in backward pass
    dl15_t = torch.tensor(dl15, dtype=torch.float64, device=dev)[:, None]
    dy15 = float(np.deg2rad(1.5) * S.A_EARTH)

    ke_rows = {
        'NH': torch.tensor(np.where((lat15 >= 30.0) & (lat15 <= 60.0))[0], device=dev),
        'SH': torch.tensor(np.where((lat15 >= -60.0) & (lat15 <= -30.0))[0], device=dev),
    }
    ke_w = {
        h: torch.tensor(np.cos(np.deg2rad(lat15[r.cpu().numpy()])), dtype=torch.float64, device=dev)
        for h, r in ke_rows.items()
    }
    ke_c = torch.full((121,), 2.0, dtype=torch.float64, device=dev)  # rfft of 240 longitudes -> 121 modes (0..120)
    ke_c[0] = 1.0
    ke_c[-1] = 1.0

    def ddx15(f):
        out_f = (torch.roll(f, -1, -1) - torch.roll(f, 1, -1)) / (2.0 * dl15_t)
        out_f = out_f.clone()
        out_f[..., [0, -1], :] = 0.0
        return out_f

    def ddy15(f):
        out_f = torch.empty_like(f)
        out_f[..., 1:-1, :] = (f[..., :-2, :] - f[..., 2:, :]) / (2.0 * dy15)
        out_f[..., 0, :] = (f[..., 0, :] - f[..., 1, :]) / dy15
        out_f[..., -1, :] = (f[..., -2, :] - f[..., -1, :]) / dy15
        return out_f

    def phi_from_15(f15: torch.Tensor) -> torch.Tensor:
        """Differentiable 14-dim attractor summary on 1.5 deg grid.
        Input:  [..., 8, 121, 240] float64 in PHI_VARS order:
                (t2m, msl, u500, v500, z500, u850, v850, z850)
        Output: [..., 14] float64
        """
        t2m = f15[..., 0, :, :]
        msl = f15[..., 1, :, :]
        u500, v500, z500 = f15[..., 2, :, :], f15[..., 3, :, :], f15[..., 4, :, :]
        u850, v850, z850 = f15[..., 5, :, :], f15[..., 6, :, :], f15[..., 7, :, :]

        feats = []
        # 2 dims: seasonal hemispheric projections
        a1 = 3.0 * (t2m * w15 * sin15).sum((-2, -1))
        hmsl = 3.0 * (msl * w15 * sin15).sum((-2, -1))
        feats.extend([a1, hmsl])

        # 4 dims: log(mean(|u_a, v_a|) + 1e-6) over NH/SH 30-70 deg at 500 & 850 hPa
        for u, v, z in ((u500, v500, z500), (u850, v850, z850)):
            ug = -ddy15(z) / f_cor_t
            vg = ddx15(z) / f_cor_t
            ua, va = u - ug, v - vg
            mag = torch.sqrt(ua * ua + va * va + 1e-12)
            for h in ('NH', 'SH'):
                hw = hw15[h]
                hmean = (mag * hw).sum((-2, -1)) / (hw.sum() * mag.shape[-1])
                feats.append(torch.log(hmean + 1e-6))

        # 8 dims: log(KE_band + 1e-12) of u500, v500 on 1.5 deg grid over NH/SH 30-60 deg
        for h in ('NH', 'SH'):
            r = ke_rows[h]
            uh = torch.fft.rfft(u500.index_select(-2, r), dim=-1) / 240.0
            vh = torch.fft.rfft(v500.index_select(-2, r), dim=-1) / 240.0
            E = 0.5 * ke_c * (uh.real ** 2 + uh.imag ** 2 + vh.real ** 2 + vh.imag ** 2)
            kw = ke_w[h][:, None]
            E_h = (E * kw).sum(-2) / ke_w[h].sum()
            for lo, hi in KE_BANDS_15:
                feats.append(torch.log(E_h[..., lo:hi + 1].sum(-1) + 1e-12))

        return torch.stack(feats, dim=-1)

    def era_row(t: dt.datetime):
        assert_dev_time(t)
        idx = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        return era[t.year][idx]

    def target_g(t: dt.datetime) -> torch.Tensor:
        e = era_row(t)
        return torch.from_numpy(np.asarray(e[eidx_g], np.float32)).to(dev).double()

    def target_phi_raw(t: dt.datetime) -> torch.Tensor:
        e = era_row(t)
        f15 = torch.from_numpy(np.asarray(e[eidx_phi], np.float32)).to(dev).double()
        return phi_from_15(f15)

    def to15(y: torch.Tensor, idx) -> torch.Tensor:
        return rg(y[:, idx].float()).double()[0]

    # Gate-2 variance normalization on 2017 ERA5 (matches gd_train_any.py)
    e0 = era[2017][::20]
    gvar_t = torch.tensor([float(np.asarray(e0[:, allch.index(c)], np.float64).var()) for c in gvars],
                          device=dev, dtype=torch.float64)

    # Precompute full 2016+2017 ERA5 Phi(e_t) bank and 2017 standardization statistics
    era_phi_raw_by_year = {}
    era_months_by_year = {}
    with torch.no_grad():
        for y in DEV_YEARS:
            arr = era[y]
            n_steps = arr.shape[0]
            t0_y = dt.datetime(y, 1, 1, 0)
            chunks = []
            months = []
            for start in range(0, n_steps, 64):
                end = min(start + 64, n_steps)
                batch = np.asarray(arr[start:end][:, eidx_phi], dtype=np.float32)
                ft = torch.from_numpy(batch).to(dev).double()
                chunks.append(phi_from_15(ft).cpu())
                for k in range(start, end):
                    tk = t0_y + k * H6
                    assert_dev_time(tk)
                    months.append(tk.month)
            era_phi_raw_by_year[y] = torch.cat(chunks, dim=0)
            era_months_by_year[y] = months

    phi_2017 = era_phi_raw_by_year[2017]
    phi_mean = phi_2017.mean(dim=0).to(dev)
    phi_std = phi_2017.std(dim=0).clamp_min(1e-6).to(dev)

    def std_phi(phi_raw: torch.Tensor) -> torch.Tensor:
        return ((phi_raw - phi_mean) / phi_std).float()

    era_bank_lists = {s: [] for s in SEASONS}
    for y in DEV_YEARS:
        phi_y_std = std_phi(era_phi_raw_by_year[y].to(dev))
        for i, mo in enumerate(era_months_by_year[y]):
            era_bank_lists[season_of(mo)].append(phi_y_std[i])
    era_bank = {s: torch.stack(v, dim=0).to(dev) for s, v in era_bank_lists.items()}
    # Deterministic 256-point reference subsample per season for eval Sinkhorn
    eval_rng = torch.Generator(device='cpu').manual_seed(20162017)
    eval_era_ref = {}
    for s, bank in era_bank.items():
        n_ref = min(256, bank.shape[0])
        perm = torch.randperm(bank.shape[0], generator=eval_rng)[:n_ref]
        eval_era_ref[s] = bank[perm.to(dev)]

    # Model's own published loss on fresh analysis pairs (exact same formulas as gd_train_any.py)
    coslat = torch.cos(torch.deg2rad(torch.tensor(lat, dtype=torch.float32, device=dev))).view(1, 1, -1, 1)
    if a.model == 'pangu6':
        surf = ('msl', 'u10', 'v10', 't2m')
        cw = torch.tensor([PANGU_VW[c] * 0.25 if c in surf else PANGU_VW[c[0]] for c in ch],
                          device=dev).view(1, -1, 1, 1)
        isup = torch.tensor([c not in surf for c in ch], device=dev).view(1, -1, 1, 1)
        il = A.net.backbone._input_layer
        sd = torch.cat([il.upper_std.reshape(65), il.surface_std.reshape(4)]).float().view(1, -1, 1, 1).to(dev)

    def own_loss(t0: dt.datetime) -> torch.Tensor:
        assert_dev_time(t0)
        assert_dev_time(t0 + H6)
        x = states.load(t0).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if a.model == 'fcn_v0':
                y1 = step(x, t0).float()
                has_t2 = (t0 + 2 * H6) in tset and (t0 + 2 * H6).year in DEV_YEARS
                steps_list = [(y1, t0 + H6)]
                if has_t2:
                    y2 = step(y1, t0 + H6).float()
                    steps_list.append((y2, t0 + 2 * H6))
                tot = 0.0
                for y, tt in steps_list:
                    assert_dev_time(tt)
                    yt = A.normalized(states.load(tt).to(dev))
                    yn = A.normalized(y)
                    tot = tot + ((yn - yt).flatten(1).norm(dim=1) / yt.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
                return tot
            y = step(x, t0).float()
        x1 = states.load(t0 + H6).to(dev)
        if a.model == 'sfno':
            num = (((y - x1) ** 2) * coslat).sum((-2, -1)).sqrt()
            den = ((x1 ** 2) * coslat).sum((-2, -1)).sqrt().clamp_min(1e-12)
            return (num / den).mean()
        e = ((y - x1) / sd).abs().mean((-2, -1), keepdim=True) * cw
        return e[isup].sum() / int(isup.sum()) + e[~isup].sum() / int((~isup).sum())

    # Pushforward replay pool
    def depth_of(i: int) -> int:
        return a.depth_skill if i % 2 == 0 else a.depth_max

    def valid_pool_starts(depth: int):
        return [
            t for t in states.times()
            if t + (depth + 1) * H6 <= LAST_DEV_TIME and (t + (depth + 1) * H6).year in DEV_YEARS
        ]

    def sample_pool_slot(i: int):
        d = depth_of(i)
        cand = valid_pool_starts(d)
        while True:
            t0 = random.choice(cand)
            try:
                x0 = states.load(t0).cpu()
                return {'x': x0, 't0': t0, 'k': 0, 'depth': d}
            except torch.OutOfMemoryError:
                raise
            except Exception as ex:
                states.mark_bad(t0)
                log.write(json.dumps({'unreadable_time': tstr(t0), 'err': str(ex)}) + '\n')
                log.flush()
                cand = valid_pool_starts(d)

    pool = [sample_pool_slot(i) for i in range(a.pool)]
    queue = SeasonalFeatureQueue(max_len=a.ot_queue, dim=14)

    def ot_terms(s):
        x = s['x'].to(dev)
        skill_vals = []
        live_phis = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for j in range(a.kgrad):
                tin = s['t0'] + (s['k'] + j) * H6
                tout = tin + H6
                kout = s['k'] + j + 1
                assert_dev_time(tin)
                assert_dev_time(tout)
                y = CK.checkpoint(step, x, tin, use_reentrant=False).float()
                if kout <= a.depth_skill:
                    f_g = to15(y, gidx)
                    e_g = target_g(tout)
                    skill_vals.append(((((f_g - e_g) ** 2) * w15).sum((-2, -1)) / gvar_t).mean())
                f_phi = to15(y, phi_m_idx)
                live_phis.append(std_phi(phi_from_15(f_phi)))
                x = y

        live_feats = torch.stack(live_phis, dim=0)  # [kgrad, 14] float32
        mo = (s['t0'] + (s['k'] + a.kgrad) * H6).month
        if not bool(torch.isfinite(live_feats).all()):
            ot_val = torch.full((), float('nan'), device=dev, dtype=torch.float32)
        else:
            model_dist = queue.with_live(mo, live_feats)
            bank = era_bank[season_of(mo)]
            idx = torch.randint(0, bank.shape[0], (a.ot_batch,), device=dev)
            era5_dist = bank[idx]
            ot_val = sinkhorn_divergence(model_dist, era5_dist, blur=a.ot_blur, n_iters=a.ot_iters)

        val = {
            'skill': torch.stack(skill_vals).mean() if skill_vals else None,
            'ot': ot_val,
        }
        return val, y, live_feats.detach(), mo

    # Fixed 6 dev evaluation starts from 2016-2017 across all 4 seasons
    eval_starts = pick_eval_starts(times, a.eval_steps)
    eval_skill_steps = min(a.eval_steps, a.depth_skill)

    def evaluate(u: int):
        sk_vals = np.zeros((len(eval_starts), eval_skill_steps), dtype=np.float64)
        phi_mae_vals = np.zeros((len(eval_starts), a.eval_steps), dtype=np.float64)
        season_phis = {s: [] for s in SEASONS}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for q, t0 in enumerate(eval_starts):
                assert_dev_time(t0)
                x = states.load(t0).to(dev)
                for k in range(1, a.eval_steps + 1):
                    tin = t0 + (k - 1) * H6
                    tout = t0 + k * H6
                    assert_dev_time(tout)
                    x = step(x, tin).float()
                    if k <= eval_skill_steps:
                        f_g = to15(x, gidx)
                        e_g = target_g(tout)
                        sk_vals[q, k - 1] = float(((((f_g - e_g) ** 2) * w15).sum((-2, -1)) / gvar_t).mean())
                    p_mod = std_phi(phi_from_15(to15(x, phi_m_idx)))
                    p_era = std_phi(target_phi_raw(tout))
                    phi_mae_vals[q, k - 1] = float((p_mod - p_era).abs().mean())
                    season_phis[season_of(tout.month)].append(p_mod)

        sk_by_lead = sk_vals.mean(0)
        skill_g = float(sk_by_lead.mean())
        ot_phi_mae = float(phi_mae_vals.mean())
        sk_per_season = {}
        for s in SEASONS:
            if season_phis[s]:
                mod_s = torch.stack(season_phis[s], dim=0)
                sd_val = float(sinkhorn_divergence(mod_s, eval_era_ref[s], blur=a.ot_blur, n_iters=a.ot_iters))
                sk_per_season[s] = round(sd_val, 6)
        ot_sinkhorn = float(np.mean(list(sk_per_season.values()))) if sk_per_season else float('nan')
        return {
            'eval_u': u,
            'skill_g': round(skill_g, 6),
            'ot_err': round(ot_sinkhorn, 6),
            'ot_dist': {'phi_mae': round(ot_phi_mae, 6), 'sinkhorn': round(ot_sinkhorn, 6)},
            'ot_sinkhorn': round(ot_sinkhorn, 6),
            'ot_phi_mae': round(ot_phi_mae, 6),
            'ot_sinkhorn_by_season': sk_per_season,
            'skill_by_lead': [round(float(v), 6) for v in sk_by_lead],
        }

    # Initial evaluation on unmodified model (skipped in --smoke for fast verification)
    if not a.smoke:
        rec0 = evaluate(0)
        rec0['eval_starts'] = [tstr(t) for t in eval_starts]
        rec0['eval_steps'] = a.eval_steps
        rec0['gate2_vars_trained'] = gvars
        rec0['n_dev_times'] = len(times)
        rec0['era_bank_sizes'] = {s: int(b.shape[0]) for s, b in era_bank.items()}
        log.write(json.dumps(rec0) + '\n')
        log.flush()
        print(json.dumps(rec0), flush=True)

    # GraphCast AdamW
    mats = [p for p in train if p.ndim >= 2]
    rest = [p for p in train if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{'params': mats, 'weight_decay': 0.1}, {'params': rest, 'weight_decay': 0.0}],
        lr=a.lr, betas=(0.9, 0.95), foreach=False,
    )

    nacc, ncnt = {}, {}
    n_norm = 2 if a.smoke else a.norm_updates
    n_up = 4 if a.smoke else a.updates
    u, cursor, t_start, n_oom = 0, 0, time.time(), 0
    smoke_gns = []

    while u < n_up:
        u += 1
        slots = [(cursor + j) % a.pool for j in range(a.accum - 1)]
        nb = 1 + len(slots)
        measuring = u <= n_norm

        try:
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True)
            vals = {'own': [], 'skill': [], 'ot': []}
            outs = []
            loss_sum = 0.0

            # 1 fresh analysis pair (own_loss)
            lo = None
            for _ in range(10):
                t_pair = random.choice(pairs)
                if tstr(t_pair) in states.bad or tstr(t_pair + H6) in states.bad:
                    continue
                try:
                    lo = own_loss(t_pair)
                    break
                except torch.OutOfMemoryError:
                    raise
                except Exception as ex:
                    states.mark_bad(t_pair)
                    log.write(json.dumps({'unreadable_time': tstr(t_pair), 'err': str(ex)}) + '\n')
                    log.flush()
            assert lo is not None, 'Failed to sample readable own_loss pair'

            if u <= n_norm and bool(torch.isfinite(lo)):
                nacc['own'] = nacc.get('own', 0.0) + float(lo.detach())
                ncnt['own'] = ncnt.get('own', 0) + 1
            if not measuring and bool(torch.isfinite(lo)):
                own_scale = max(nacc.get('own', 1.0) / max(ncnt.get('own', 1), 1), 1e-12)
                (lo / own_scale / nb).backward()
                loss_sum += float(lo.detach()) / own_scale / nb
            vals['own'].append(float(lo.detach()))
            del lo

            # (accum - 1) pushforward replay pool samples
            for i in slots:
                val, y, live_det, mo = ot_terms(pool[i])
                for k, v in val.items():
                    if v is not None and u <= n_norm and bool(torch.isfinite(v)):
                        nacc[k] = nacc.get(k, 0.0) + float(v.detach())
                        ncnt[k] = ncnt.get(k, 0) + 1

                loss = None
                if val['skill'] is not None:
                    sk_scale = max(nacc.get('skill', 1.0) / max(ncnt.get('skill', 1), 1), 1e-12)
                    loss = val['skill'] / sk_scale
                ot_scale = max(nacc.get('ot', 1.0) / max(ncnt.get('ot', 1), 1), 1e-12)
                ot_term = a.lambda_ot * (val['ot'] / ot_scale)
                loss = ot_term if loss is None else (loss + ot_term)

                ok = (
                    bool(torch.isfinite(y).all())
                    and bool(torch.isfinite(loss))
                    and bool(torch.isfinite(live_det).all())
                )
                if ok and not measuring:
                    (loss / nb).backward()
                    loss_sum += float(loss.detach()) / nb
                if ok:
                    queue.push(mo, live_det)

                for k, v in val.items():
                    if v is not None:
                        vals[k].append(float(v.detach()))
                outs.append((i, y.detach().float().cpu(), ok))
                del loss, y, val, live_det

            gn = None
            if not measuring:
                gn = float(torch.nn.utils.clip_grad_norm_(train, a.clip))
                if math.isfinite(gn):
                    opt.step()
                if a.smoke:
                    smoke_gns.append(gn)
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            n_oom += 1
            log.write(json.dumps({'u': u, 'oom': n_oom}) + '\n')
            log.flush()
            if a.smoke or n_oom > 500:
                print(json.dumps({'status': 'OOM', 'peak_GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}),
                      flush=True)
                return
            u -= 1
            time.sleep(30)
            continue

        # Advance or reset replay pool slots
        for i, yc, ok in outs:
            s = pool[i]
            s['k'] += a.kgrad
            next_end = s['t0'] + (s['k'] + a.kgrad + 1) * H6
            if not ok or s['k'] >= s['depth'] or next_end > LAST_DEV_TIME or next_end.year not in DEV_YEARS:
                pool[i] = sample_pool_slot(i)
            else:
                s['x'] = yc
        cursor = (cursor + len(slots)) % a.pool

        rec = {
            'u': u,
            'measuring': measuring,
            'grad_norm': round(gn, 6) if gn is not None else None,
            'sec': round(time.time() - t_start, 1),
            'peak_GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            'loss': round(loss_sum, 6) if not measuring else None,
            **{k: (round(float(np.mean(v)), 6) if v else None) for k, v in vals.items()},
        }
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if a.smoke or u % 50 == 0:
            print(json.dumps(rec), flush=True)

        if not a.smoke and u % a.eval_every == 0:
            r = evaluate(u)
            log.write(json.dumps(r) + '\n')
            log.flush()
            print(json.dumps(r), flush=True)

        if not a.smoke and (u % a.save_every == 0 or u == n_up):
            with torch.no_grad():
                delta = {n: (p.detach().cpu() - p0[n]) for n, p in net.named_parameters() if n in p0}
            nm = f'ot_{a.model}_u{u:05d}'
            (out / 'cands' / nm).mkdir(exist_ok=True)
            torch.save(
                {'weights': {n: d for n, d in delta.items() if bool((d != 0).any())}, 'modules': []},
                out / 'cands' / nm / '.candidate.pt',
            )

    if a.smoke:
        with torch.no_grad():
            delta = {n: (p.detach().cpu() - p0[n]) for n, p in net.named_parameters() if n in p0}
            changed = {n: d for n, d in delta.items() if bool((d != 0).any())}
        nm = f'ot_{a.model}_smoke'
        (out / 'cands' / nm).mkdir(exist_ok=True)
        torch.save({'weights': changed, 'modules': []}, out / 'cands' / nm / '.candidate.pt')
        assert smoke_gns and all(math.isfinite(g) and g > 0.0 for g in smoke_gns), f'Invalid smoke grad norms: {smoke_gns}'
        assert len(changed) > 0, 'Smoke test produced zero weight deltas!'
        summary = {
            'smoke': 'PASS',
            'model': a.model,
            'grad_norms': [round(g, 6) for g in smoke_gns],
            'n_changed_tensors': len(changed),
            'max_abs_delta': round(max(float(d.abs().max()) for d in changed.values()), 10),
            'cand': str(out / 'cands' / nm / '.candidate.pt'),
            'sec': round(time.time() - t_start, 1),
        }
        log.write(json.dumps(summary) + '\n')
        log.flush()
        print(json.dumps(summary), flush=True)
        return

    print('DONE', n_up, 'updates', round(time.time() - t_start), 's', flush=True)


if __name__ == '__main__':
    main()
