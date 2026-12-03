"""Model-side pipeline: roll any model, compute the scorecard on the fly, no full fields saved.

A model is an Adapter:
  provided            scorecard channels it outputs (subset of stats.CH[:20]) + 'spec500' if it outputs u500/v500 on a
                      0.25 deg grid; this alone fixes the applicability list (scorecard.applicability)
  init(t)             initial state for valid time t (from the scoring-year 0.25 deg frames)
  step(state, t)      x_{t+6h} = F(x_t, t); t = valid time of the input state
  scorecard(state)    torch [B, 20, H, W] physical units, scorecard channel order, NaN for channels not provided
  lat, lon            model grid (descending latitude, degrees)
  uv500(state)        (u, v) [B, H, 1440] at 0.25 deg, or None
Per trajectory (one year from 00Z on the 1st of a month of the target year, 1460 steps):
  every step   -> 1.5 deg conservative regrid on the GPU (WB2 weights, regrid.py), R-c area fraction, global mean/std,
                  finiteness; the 1.5 deg field is kept in host RAM for this trajectory only (3.4 GB float32) and
                  discarded after its statistics are computed
  15th 00Z     -> 0.25 deg zonal KE spectra at 500 and 850 hPa (same days as the ERA5 reference)
  end          -> stats.year_stats + quantiles (dist) -> 190-item vector against the target's frozen references
Gate 2: one 10-day forecast from every 2nd day 00Z of the target year (183 inits), MSE and ACC at days 1, 3, 5, 10 on
the 1.5 deg grid against ERA5 at the valid time; the RMSE ratio is taken against v0 run the same way.

  python runner.py year  --model v0|agent|era5 --target 2016 --months 1-12|1,2,5,6,11|avail --out DIR [--gpu G]
  python runner.py skill --model v0|agent|era5 --target 2016 --out DIR [--gpu G]
  python runner.py score --model NAME --target 2016 --out DIR [--ref-skill DIR_V0]

Final evaluation: pass --final to year and skill to save the four primary outcomes. Then run:
  python runner.py score --final --model NAME --target 2022 --out DIR --reference DIR_ORIGINAL --ref-model ORIGINAL
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WL = HERE.parent
LLMA = Path(os.environ.get('LLMA_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WL))
import scorecard as SC  # noqa: E402
import stats as S  # noqa: E402
import regrid as RG  # noqa: E402
import spectra as SP  # noqa: E402
import dist_year as DY  # noqa: E402

H6 = dt.timedelta(hours=6)
STEPS_YEAR = 1460
FRAMES = {2016: LLMA / 'weather' / 'frames_score2016', 2019: LLMA / 'weather' / 'frames_score2019',
          2022: LLMA / 'weather' / 'frames_score2022', 2017: LLMA / 'weather' / 'frames_dev1718',
          2018: LLMA / 'weather' / 'frames_dev1718'}


def parse_months(spec):
    """'1-12', '1,2,5,6,11' or 'avail' (resolved later against the frames on disk)"""
    if spec == 'avail':
        return 'avail'
    out = []
    for part in spec.split(','):
        if '-' in part:
            a, b = (int(v) for v in part.split('-'))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def available_months(frames, Y):
    return [m for m in range(1, 13) if (frames / f'{Y}{m:02d}0100.npy').exists()]
# year status per model: training / validation periods
YEAR_STATUS = {'v0': {'train': '1979-2015', 'validation': '2016-2017'},
               'agent': {'train': '1979-2015 (v0) + agent development on 2017(-2018) visible frames',
                         'validation': '2016-2017 (v0)'},
               'era5': {'train': '-', 'validation': '-'}}


def year_status(model, Y):
    s = YEAR_STATUS.get(model, {})
    tag = 'clean'
    for k in ('train', 'validation'):
        v = s.get(k, '')
        for part in v.replace('(', ' ').replace(')', ' ').split():
            if '-' in part and part[:4].isdigit():
                a, b = int(part[:4]), int(part[-4:])
                if a <= Y <= b:
                    tag = f'in {k} period'
    return {'periods': s, 'target_year_status': tag}


# ---------------------------------------------------------------- GPU regrid to 1.5 deg
class Regrid:
    """first-order conservative regrid (regrid.py / WB2 weights) from a model grid to the 121 x 240 scorecard grid"""

    def __init__(self, lat, lon, dev):
        import torch
        lat = np.asarray(lat, float)
        self.pad = abs(lat[-1] + 90.) > 1e-6 and len(lat) == 720          # v0: 90 .. -89.75 -> add the -90 row
        if self.pad:
            lat = np.concatenate([lat, [-90.]])
        lw = RG.lat_weights(lat[::-1], RG.LAT15[::-1])[::-1, ::-1]
        ow = RG.lon_weights(np.asarray(lon, float), RG.LON15)
        self.LW = torch.tensor(np.ascontiguousarray(lw), dtype=torch.float64, device=dev)
        self.OW = torch.tensor(np.ascontiguousarray(ow), dtype=torch.float64, device=dev)

    def __call__(self, f):
        import torch
        f = f.double()
        if self.pad:
            f = torch.cat([f, f[..., -1:, :]], -2)
        return torch.einsum('ab,...bd,cd->...ac', self.LW, f, self.OW).float()


# ---------------------------------------------------------------- adapters
class V0Adapter:
    """FourCastNet v0 (baselines/lib, the frozen copy of the harness model) and any arm of baselines/lib/arms.py
    (identity = original v0; REF_agent = the last Forge deliverable read from its own files)"""
    provided = list(S.CH[:20]) + ['spec500']

    def __init__(self, arm='M0', dev='cuda'):
        # The FourCastNet v0 inference-time correction arms of an earlier experiment line (not WSP) are not part of
        # this release. WSP measures FourCastNet v0 through anneal/adapters/fcn_v0.py and models/wx_models.py.
        raise NotImplementedError('V0Adapter (FourCastNet v0 correction arms) is not part of this release; '
                                  'use anneal/kit.py with the fcn_v0 adapter instead')
        import torch
        sys.path.insert(0, str(LLMA / 'baselines' / 'lib'))
        import common as C
        import arms as A
        self.torch = torch
        self.C = C
        self.ctx = C.Ctx(dev)
        self.arm = A.Arm(self.ctx, A.spec_of(arm))
        self.arm_name = arm
        assert C.CHANNELS == list(S.CH[:20])
        self.lat = np.linspace(90, -89.75, 720)
        self.lon = np.arange(1440) * 0.25
        self.frames = None

    def init(self, t):
        x = np.load(self.frames / f'{t:%Y%m%d%H}.npy')[:, :720]
        return self.ctx.to_norm(x)

    @property
    def is_identity(self):
        return self.arm.spec.get('kind') == 'identity'

    def step(self, x, t):
        with self.torch.no_grad():
            return self.arm.step(x, t)

    def scorecard(self, x):
        return x * self.ctx.sd + self.ctx.mu

    def uv500(self, x):
        p = self.scorecard(x)
        return p[:, S.CI['u500']], p[:, S.CI['v500']]

    def uv850(self, x):
        p = self.scorecard(x)
        return p[:, S.CI['u850']], p[:, S.CI['v850']]

    def correction(self, x, t):
        """per-step correction size (decision D): area-weighted RMS over the 1.5 deg grid of F(x, t) - N(x), per
        scorecard channel, physical units; N = the original network on the same state at the same time"""
        with self.torch.no_grad():
            d = (self.arm.step(x, t) - self.ctx.net(x)) * self.ctx.sd
        if not hasattr(self, '_rg'):
            self._rg = Regrid(self.lat, self.lon, self.ctx.dev)
        d15 = self._rg(d)[0].double().cpu().numpy()
        return np.sqrt(S.area_mean(d15 ** 2))

    def onto(self, x):
        """a state for this adapter from a physical [1, 20, 720, 1440] tensor (for paired runs from a shared state)"""
        return (x - self.ctx.mu) / self.ctx.sd


class ERA5Adapter:
    """pipeline check without any model: the 'forecast' is ERA5 itself at the valid time (1.5 deg year files), so
    every statistic must reproduce the stored ERA5 statistics of that year. No spectra (no 0.25 deg u/v every step)."""
    provided = list(S.CH[:20])

    def __init__(self, dev='cuda'):
        import torch
        self.torch, self.dev = torch, dev
        self.lat, self.lon = RG.LAT15, RG.LON15
        self.cache = {}

    def _x(self, t):
        if t.year not in self.cache:
            self.cache[t.year] = np.load(LLMA / 'waterlevel' / 'era5_1p5' / f'era5_1p5_{t.year}.npy', mmap_mode='r')
        i = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        return self.torch.tensor(np.asarray(self.cache[t.year][i, :20]), device=self.dev)[None]

    def init(self, t):
        return (t, self._x(t))

    def step(self, s, t):
        return (t + H6, self._x(t + H6))

    def scorecard(self, s):
        return s[1]

    def uv500(self, s):
        return None

    uv850 = uv500


def make_adapter(name, dev):
    if name == 'v0':
        return V0Adapter('M0', dev)
    if name == 'agent':
        return V0Adapter('REF_agent', dev)
    if name == 'era5':
        return ERA5Adapter(dev)
    raise KeyError(name)


# ---------------------------------------------------------------- one-year trajectories
def run_year(ad, thr, Y, month, dev, log, *, final=False):
    import torch
    t0 = dt.datetime(Y, month, 1)
    rg = Regrid(ad.lat, ad.lon, dev)
    times = [t0 + H6 * k for k in range(STEPS_YEAR)]
    X = np.full((STEPS_YEAR, 20, 121, 240), np.nan, np.float32)
    frac = np.full((STEPS_YEAR, 20), np.nan)
    gm = np.full((STEPS_YEAR, 20), np.nan)
    gs = np.full((STEPS_YEAR, 20), np.nan)
    spec = {f'{h}_{p}': np.full((12, 721), np.nan) for h in ('NH', 'SH') for p in (500, 850)}
    provided = set(ad.provided)
    miss = [c for c, ch in enumerate(S.CH[:20]) if ch not in provided]
    state = ad.init(t0)
    finite, first_bad = True, None
    tt = time.time()
    lat25 = np.asarray(ad.lat)
    for k, t in enumerate(times):
        if k > 0:
            state = ad.step(state, times[k - 1])
        p = ad.scorecard(state)
        ok = bool(torch.isfinite(p[:, [c for c in range(20) if c not in miss]]).all())
        if not ok:
            finite, first_bad = False, k
            break
        x15 = rg(p)[0].cpu().numpy()
        if miss:
            x15[miss] = np.nan
        X[k] = x15
        f, a, b = SC.step_trace(x15[None], t.month - 1, thr)
        frac[k], gm[k], gs[k] = f[0], a[0], b[0]
        if t.day == 15 and t.hour == 0 and 'spec500' in provided:
            levels = [(500, ad.uv500)]
            if not final:
                levels.append((850, ad.uv850))
            for lev, fn in levels:
                uv = fn(state)
                if uv is not None:
                    u, v = (q[0].double().cpu().numpy() for q in uv)
                    e = SP.zonal_ke_spectrum(u, v, lat=lat25)
                    for h in ('NH', 'SH'):
                        spec[f'{h}_{lev}'][t.month - 1] = e[h]
        if k % 240 == 0:
            log({'month': month, 'step': k, 's': round(time.time() - tt, 1)})
    res = {'start': f'{t0:%Y-%m-%d}', 'finite': finite, 'first_nonfinite_step': first_bad,
           'seconds_rollout': round(time.time() - tt, 1)}
    months = np.array([t.month - 1 for t in times])
    n = STEPS_YEAR if finite else first_bad
    res['gate1_hits'] = SC.gate1_eval(frac[:n], gm[:n], gs[:n], months[:n], finite, thr, provided)
    res['steps_run'] = int(n - 1) if n else 0
    res['gate1_summary'] = ({'triggered': False, 'steps_run': res['steps_run']} if not res['gate1_hits'] else
                            {'triggered': True, 'steps_run': res['steps_run'],
                             'first_step': min(v for v in res['gate1_hits'].values() if isinstance(v, int))
                             if any(isinstance(v, int) for v in res['gate1_hits'].values()) else 0,
                             'first_rules': sorted(k for k, v in res['gate1_hits'].items()
                                                   if v == min((x for x in res['gate1_hits'].values()
                                                                if isinstance(x, int)), default=v))})
    nf = getattr(getattr(ad, 'ctx', None), 'nfwd', None)
    res['forwards_network_hook_cumulative'] = nf
    if not final:
        res['max_frac'] = {ch: float(np.nanmax(frac[:n, c])) if n else None for c, ch in enumerate(S.CH[:20])}
    vec = None
    if finite:
        tv = time.time()
        if final:
            from final_report import annual_climate

            monthly_t2m = np.full((12, len(S.BANDS)), np.nan)
            if 't2m' in provided:
                for m in range(12):
                    monthly_map = X[months == m, S.CI['t2m']].mean(axis=0, dtype=np.float64)
                    monthly_t2m[m] = S.zonal_bands(monthly_map)
            storm = np.full((len(S.SEASONS), *X.shape[-2:]), np.nan, np.float32)
            if 'z500' in provided:
                z_height = X[:, S.CI['z500']].astype(np.float64) / S.G
                filtered, valid = S.bandpass_series(z_height)
                for i, season_months in enumerate(S.SEASONS.values()):
                    in_season = np.isin(months[valid] + 1, season_months)
                    storm[i] = (filtered[in_season] ** 2).mean(axis=0)
            res['climate'] = annual_climate(monthly_t2m, storm, spec)
        else:
            comp, _ = SC.year_components(X, times, spec)
            qa, qs = SC.dist_of(X, times, np.array(json.loads((thr.root / 'v2check' / 'scale.json').read_text())['scale'],
                                                       np.float32), DY.directions(), DY.region_cells())
            vec = SC.year_vector(comp, qa, qs, thr)
        res['seconds_stats'] = round(time.time() - tv, 1)
    del X
    return res, vec, {'frac': frac, 'gm': gm, 'gs': gs}


# ---------------------------------------------------------------- gate 2
def run_skill(ad, Y, dev, log, clim, *, final=False):
    import torch
    rg = Regrid(ad.lat, ad.lon, dev)
    inits = [dt.datetime(Y, 1, 1) + dt.timedelta(days=2 * k) for k in range(183)]
    era = {}
    leads = {5: SC.SKILL_LEADS[5]} if final else SC.SKILL_LEADS
    variables = [v for v, _ in SC.GATE2_ENDPOINTS] if final else SC.SKILL_VARS

    def truth(t, var):
        if t.year not in era:
            root = LLMA / 'waterlevel'
            path = root / 'era5_1p5' / f'era5_1p5_{t.year}.npy'
            if t.year == 2023 and not path.exists():
                path = root / 'era5_1p5_extra' / 'era5_1p5_2023_0101-0110.npy'
            era[t.year] = np.load(path, mmap_mode='r')
        i = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        if i >= len(era[t.year]):
            raise ValueError(f'ERA5 reference does not cover {t:%Y-%m-%d %H} UTC')
        return np.asarray(era[t.year][i, S.CI[var]], np.float64)
    out = {'mse': {v: {str(d): [] for d in leads} for v in variables}, 'inits': []}
    if not final:
        out['acc'] = {v: {str(d): [] for d in leads} for v in variables}
    tt = time.time()
    last = max(leads.values())
    w = S.W[:, None]
    for n, t0 in enumerate(inits):
        state = ad.init(t0)
        for k in range(1, last + 1):
            state = ad.step(state, t0 + H6 * (k - 1))
            if k in leads.values():
                d = next(dd for dd, kk in leads.items() if kk == k)
                tv = t0 + H6 * k
                x15 = rg(ad.scorecard(state))[0].cpu().numpy().astype(np.float64)
                doy = tv.timetuple().tm_yday - 1
                hi = [0, 6, 12, 18].index(tv.hour)
                for v in variables:
                    if v not in ad.provided:
                        continue
                    f, o = x15[S.CI[v]], truth(tv, v)
                    mse = float(((f - o) ** 2 * w).mean())
                    out['mse'][v][str(d)].append(mse if not final or np.isfinite(mse) else None)
                    if not final:
                        c = clim[v][hi, doy].astype(np.float64)
                        fa, oa = f - c, o - c
                        out['acc'][v][str(d)].append(float((w * fa * oa).sum() / np.sqrt((w * fa ** 2).sum() * (w * oa ** 2).sum())))
        out['inits'].append(f'{t0:%Y%m%d%H}')
        if n % 20 == 0:
            log({'init': n, 's': round(time.time() - tt, 1)})
    out['seconds'] = round(time.time() - tt, 1)
    return out


# ---------------------------------------------------------------- CLI
def set_name(name):
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


def write_final_report(args, out, root):
    from final_report import assemble

    def results(directory, model):
        years = [json.loads(p.read_text()) for p in sorted(directory.glob(f'final_year_{args.target}_*.json'))]
        skill = directory / f'final_skill_{args.target}.json'
        short = json.loads(skill.read_text()) if skill.is_file() else None
        if any(year.get('model') != model for year in years) or (short is not None and short.get('model') != model):
            raise ValueError(f'final result files in {directory} do not all belong to {model}')
        return years, short

    years, skill = results(out, args.model)
    ref_years, ref_skill = results(Path(args.reference), args.ref_model)
    hashes = {y['thresholds_sha256'] for y in years + ref_years}
    if len(hashes) > 1:
        raise ValueError('annual runs use different frozen stability criteria')
    report = assemble(root, args.model, args.ref_model, args.target,
                      {'model': year_status(args.model, args.target),
                       'reference': year_status(args.ref_model, args.target)},
                      years, ref_years, skill, ref_skill)
    report['stability_thresholds_sha256'] = next(iter(hashes))
    dst = out / f'final_report_{args.target}.json'
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'final_report': str(dst)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['year', 'skill', 'score'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--target', type=int, default=2016)
    ap.add_argument('--months', default='1-12')
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--ref-skill', default=None)
    ap.add_argument('--final', action='store_true', help='use the four primary outcomes for final evaluation')
    ap.add_argument('--reference', help='original model result directory, required by score --final')
    ap.add_argument('--ref-model', help='original model name, required by score --final')
    a = ap.parse_args()
    set_name(f'wl-score-{a.model}'[:15])
    out = Path(a.out)
    root = LLMA / 'waterlevel'
    if a.final and a.cmd == 'score':
        if not a.reference or not a.ref_model:
            ap.error('score --final requires --reference and --ref-model')
        try:
            write_final_report(a, out, root)
        except ValueError as exc:
            ap.error(str(exc))
        return
    out.mkdir(parents=True, exist_ok=True)
    thr = None if a.final and a.cmd == 'skill' else SC.Thresholds(root, a.target, gate1_only=a.final)

    def log(d):
        print(json.dumps(d), flush=True)
    if a.cmd in ('year', 'skill'):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', a.gpu)
        dev = 'cuda'
        ad = make_adapter(a.model, dev)
        if hasattr(ad, 'frames'):
            ad.frames = FRAMES[a.target]
        if a.cmd == 'year':
            months = parse_months(a.months)
            if months == 'avail':
                months = available_months(FRAMES[a.target], a.target)
            missing = [m for m in months if hasattr(ad, 'frames') and
                       not (FRAMES[a.target] / f'{a.target}{m:02d}0100.npy').exists()]
            if missing:
                raise SystemExit(f'no 00Z 1st-of-month frame for months {missing} of {a.target}')
            log({'months': months})
            prefix = 'final_year' if a.final else 'year'
            for m in months:
                dst = out / f'{prefix}_{a.target}_{m:02d}.json'
                if dst.exists():
                    if a.final:
                        saved = json.loads(dst.read_text())
                        if saved.get('model') != a.model or saved.get('thresholds_sha256') != thr.thr_sha:
                            ap.error(f'existing result does not match this model or stability criteria: {dst}')
                    continue
                res, vec, tr = run_year(ad, thr, a.target, m, dev, log, final=a.final)
                if a.final:
                    res['model'] = a.model
                    res['thresholds_sha256'] = thr.thr_sha
                else:
                    np.savez(out / f'trace_{a.target}_{m:02d}.npz', vector=vec if vec is not None else np.array([]), **tr)
                dst.write_text(json.dumps(res, indent=1, allow_nan=not a.final))
                log({'month_done': m, **{k: res[k] for k in ('finite', 'seconds_rollout')}})
        else:
            clim = None
            if not a.final:
                with np.load(root / 'clim_wb2' / 'clim_wb2_1990-2017_6h_1p5.npz') as c:
                    clim = {v: c[v] for v in SC.SKILL_VARS}
            prefix = 'final_skill' if a.final else 'skill'
            data = run_skill(ad, a.target, dev, log, clim, final=a.final)
            if a.final:
                data['model'] = a.model
            (out / f'{prefix}_{a.target}.json').write_text(json.dumps(data, allow_nan=not a.final))
        return
    # score: assemble the report from the per-month files (no model is run here)
    appl = json.loads((out / 'applicability.json').read_text())
    months = sorted(int(p.stem.split('_')[-1]) for p in out.glob(f'year_{a.target}_*.json'))
    years = [json.loads((out / f'year_{a.target}_{m:02d}.json').read_text()) for m in months]
    g1 = {'trajectories': years, 'unstable': [y['start'] for y in years if y['gate1_hits']]}
    g1['pass'] = not g1['unstable']
    # gate 3: formal = the trajectory started 1 January 00Z (y0 = Y); others reported per trajectory
    vecs = {m: np.load(out / f'trace_{a.target}_{m:02d}.npz')['vector'] for m in months}
    g3 = {'rule': 'formal reading = the one-year trajectory from 1 January 00Z of the target year (y0 = Y), against the '
                  'single-year null; the other trajectories are reported per trajectory and do not change the decision'}
    if 1 not in vecs:
        g3['formal'] = {'status': 'not evaluated: no trajectory started on 1 January'}
    elif vecs[1].size == 0:
        g3['formal'] = {'status': 'not evaluable: the 1 January trajectory became non-finite (gate 1 already fails)'}
    else:
        g3['formal'] = SC.gate3_eval(vecs[1], thr, appl, SC.gate3_y0(a.target, 1))
    g3['per_trajectory'] = {}
    for m in months:
        if m == 1:
            continue
        if vecs[m].size == 0:
            g3['per_trajectory'][f'{a.target}-{m:02d}-01'] = 'non-finite'
            continue
        e = SC.gate3_eval(vecs[m], thr, appl, SC.gate3_y0(a.target, m))
        g3['per_trajectory'][f'{a.target}-{m:02d}-01'] = {k: e[k] for k in ('T', 'y0', 'deviates', 'max_z_by_family',
                                                                             'seasonal_cycle')} | {'top3': e['top10'][:3]}
    if g3['per_trajectory']:
        Ts = [v['T'] for v in g3['per_trajectory'].values() if isinstance(v, dict)]
        g3['per_trajectory_summary'] = {'n': len(Ts), 'n_above_critical': int(sum(t > thr.crit_full for t in Ts)),
                                        'T_min': min(Ts) if Ts else None, 'T_max': max(Ts) if Ts else None}
    g3['reading_reference'] = ('T of a single real ERA5 year (29 held-out years): min 1.87, median 3.12, 2nd largest 4.27, '
                               'max 4.95; a value near 3 is normal')
    g2 = None
    if a.ref_skill:
        g2 = SC.gate2_eval(json.loads((out / f'skill_{a.target}.json').read_text()),
                           json.loads((Path(a.ref_skill) / f'skill_{a.target}.json').read_text()))
    rep = {'model': a.model, 'target_year': a.target, 'year_status': year_status(a.model, a.target),
           'start_months': months,
           'note': None if len(months) == 12 else 'fewer than 12 start months: gate 1 is a non-formal diagnostic '
                                                   '(formal gate 1 uses 12 month starts)',
           'thresholds_sha256': thr.thr_sha, 'gate3_target_file': str(thr.g3file), 'gate1_params_from': thr.g1_target_used,
           'applicability': {k: appl[k] for k in ('gate3_m', 'written_at')},
           'gate1': {'pass': g1['pass'], 'unstable_trajectories': g1['unstable'],
                     'hits': {y['start']: y['gate1_hits'] for y in years if y['gate1_hits']}},
           'gate2': g2,
           'gate3': {**{k: v for k, v in g3.items() if k != 'formal'},
                     'formal': {k: v for k, v in g3['formal'].items() if k not in ('z', 'stats')}}}
    (out / f'report_{a.target}.json').write_text(json.dumps(rep, indent=1, default=float))
    if 'z' in g3['formal']:
        (out / f'gate3_detail_{a.target}.json').write_text(json.dumps(g3['formal'], indent=1, default=float))
    log({'report': str(out / f'report_{a.target}.json'), 'gate1_pass': g1['pass'],
         'gate3': g3['formal'].get('deviates', g3['formal'].get('status'))})


if __name__ == '__main__':
    main()
