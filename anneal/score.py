"""Scoring of one model trajectory on the 1.5 deg scorecard grid: the same functions as the formal pipeline
(waterlevel/code: scorecard.step_trace / gate1_eval / year_components / dist_of / year_vector / gate3_eval and
scorecard_v4.gate3), for any model, from its state channels.

Scorecard channels: copied from the state where the model has them; r500 / r850 from the regridded t and q when the
model has q (as the ERA5 side was built); NaN otherwise (items needing them are outside the applicability list,
which follows from the channel names alone).
Gate 1, formal: v3. Also read, never used for a verdict unless the run's config says so: the same rules over the
above-ground cells only (gate1_mask_impact parameters of the target year, where they exist).
Gate 3: v3 and v4 (above-ground mask on the pressure-level items) on the same trajectory; which one is formal is the
run's choice (cfg gate3_formal).
"""
import datetime as dt
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

LLMA = Path(os.environ.get('LLMA_ROOT', '/llma'))
sys.path[:0] = [str(LLMA / 'waterlevel' / 'code' / 'modelside'), str(LLMA / 'waterlevel' / 'code')]
import scorecard as SC  # noqa: E402
import stats as S  # noqa: E402

CH20 = list(S.CH[:20])
DRIFT_VARS = ('t2m', 't850', 't500', 'z500', 'msl', 'z50', 'sp', 'r850', 'tcwv')
LEVELS = (1000, 850, 500, 50)


def _level(ch):
    s = ch[1:]
    return int(s) if ch[0] in 'uvztr' and s.isdigit() and int(s) in LEVELS else None


class Score:
    def __init__(self, channels, lat, lon, dev, model_name, thr_year_map=None):
        import runner as RN
        self.channels, self.model_name = list(channels), model_name
        ci = {c: i for i, c in enumerate(channels)}
        self.copy = [c for c in CH20 if c in ci]
        self.rh = [c for c in CH20 if c not in ci and c[0] == 'r' and c[1:].isdigit() and f'q{c[1:]}' in ci and f't{c[1:]}' in ci]
        self.src = [ci[c] for c in self.copy] + [ci[f'q{c[1:]}'] for c in self.rh]
        self.prov = [c for c in CH20 if c in self.copy or c in self.rh]
        self.extra = [c for c in S.CH[20:] if c in ci]             # channels the 1.5 deg ERA5 file holds beyond the 20
        self.src_extra = [ci[c] for c in self.extra]
        self.miss = [i for i, c in enumerate(CH20) if c not in self.prov]
        self.uv = {lev: (ci.get(f'u{lev}'), ci.get(f'v{lev}')) for lev in (500, 850)}
        self.lat = np.asarray(lat, float)
        self.rg = RN.Regrid(self.lat, np.asarray(lon, float), dev)
        self.root = LLMA / 'waterlevel'
        self.thr_year_map = {int(k): int(v) for k, v in (thr_year_map or {}).items()}
        self._era, self._thr, self._g1m = {}, {}, {}
        self.scale = np.array(json.loads((self.root / 'v2check' / 'scale.json').read_text())['scale'], np.float32)

    # ---- fields
    def to15(self, x):
        """state [1, C, H, W] (torch) -> scorecard fields [20, 121, 240] (NaN where not provided)"""
        import channels as CHN
        y = self.rg(x[:, self.src])[0].cpu().numpy()
        out = np.full((20, 121, 240), np.nan, np.float32)
        for i, c in enumerate(self.copy):
            out[CH20.index(c)] = y[i]
        for j, c in enumerate(self.rh):
            T = out[CH20.index(f't{c[1:]}')].astype(np.float64)
            out[CH20.index(c)] = CHN.rh_ifs(T, y[len(self.copy) + j].astype(np.float64), int(c[1:]) * 100.).astype(np.float32)
        return out

    def extra15(self, x):
        """state [1, C, H, W] -> {name: [121, 240]} for the channels beyond the 20 (q500, q850) the model has"""
        if not self.extra:
            return {}
        y = self.rg(x[:, self.src_extra])[0].cpu().numpy()
        return {c: y[i] for i, c in enumerate(self.extra)}

    def _era_row(self, t):
        if t.year not in self._era:
            f = self.root / 'era5_1p5' / f'era5_1p5_{t.year}.npy'
            self._era[t.year] = np.load(f, mmap_mode='r') if f.exists() else None
        e = self._era[t.year]
        i = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        return None if e is None or i >= len(e) else e[i]

    def era5(self, t):
        r = self._era_row(t)
        return None if r is None else np.asarray(r[:20], np.float32)

    def era5_extra(self, t):
        """{name: [121, 240]} ERA5 for the channels beyond the 20 that the model has"""
        r = self._era_row(t)
        return {} if r is None else {c: np.asarray(r[S.CH.index(c)], np.float32) for c in self.extra if S.CH.index(c) < r.shape[0]}

    def thr(self, year):
        y = self.thr_year_map.get(int(year), int(year))
        if y not in self._thr:
            self._thr[y] = SC.Thresholds(self.root, y)
        return self._thr[y]

    def gmean(self, f15, c):
        return float(S.area_mean(f15[CH20.index(c)].astype(np.float64)))

    def spectra_of(self, x):
        import spectra as SP
        out = {}
        for lev, (iu, iv) in self.uv.items():
            if iu is None or iv is None:
                continue
            e = SP.zonal_ke_spectrum(x[0, iu].double().cpu().numpy(), x[0, iv].double().cpu().numpy(), lat=self.lat)
            for h in ('NH', 'SH'):
                out[f'{h}_{lev}'] = e[h]
        return out

    # ---- gate 1 above ground
    def g1_masked_params(self, year):
        y = self.thr_year_map.get(int(year), int(year))
        if y not in self._g1m:
            f = self.root / 'a2v4' / 'gate1_mask_impact.npz'
            p = None
            if f.exists():
                z = np.load(f)
                if f'fstar_masked_{y}' in z.files:
                    p = {'fstar': z[f'fstar_masked_{y}'], 'area': z['area_above_ground'], 'masks': z['masks'],
                         **{k: z[f'{k}_masked_{y}'] for k in ('rd_gmean_lo', 'rd_gmean_hi', 'rd_gstd_lo', 'rd_gstd_hi')}}
            self._g1m[y] = p
        return self._g1m[y]

    # ---- one trajectory
    def new_trace(self, T, year):
        th = self.thr(year)
        mp = self.g1_masked_params(year)
        tr = {'frac': np.full((T, 20), np.nan), 'gm': np.full((T, 20), np.nan), 'gs': np.full((T, 20), np.nan)}
        if mp is not None:
            M = np.ones((20, 121, 240), bool)
            for i, c in enumerate(CH20):
                lev = _level(c)
                if lev:
                    M[i] = th.mask_in >= (lev + 10.) * 100.
            w = S.CELL / S.CELL.sum()
            W = w[:, None] * M / 240.
            tr.update(frac_ag=np.full((T, 20), np.nan), gm_m=np.full((T, 20), np.nan), gs_m=np.full((T, 20), np.nan))
            tr['_M'], tr['_w'], tr['_W'], tr['_A'] = M, w, W, W.sum((1, 2))
        return tr

    def add_step(self, tr, k, f, t):
        th = self.thr(t.year)
        m = t.month - 1
        a, b, c = SC.step_trace(f[None], m, th)
        tr['frac'][k], tr['gm'][k], tr['gs'][k] = a[0], b[0], c[0]
        if '_M' in tr:
            lo, hi = th.g1['rc_lo'][m], th.g1['rc_hi'][m]
            out = (f < lo) | (f > hi)
            tr['frac_ag'][k] = ((out & tr['_M']).mean(-1) * tr['_w']).sum(-1)
            x = f.astype(np.float64)
            with np.errstate(invalid='ignore', divide='ignore'):
                g = (x * tr['_W']).sum((1, 2)) / tr['_A']
                tr['gm_m'][k] = g
                tr['gs_m'][k] = np.sqrt((((x - g[:, None, None]) ** 2) * tr['_W']).sum((1, 2)) / tr['_A'])

    def gate1(self, tr, months, n, finite, year, masked=False):
        th = self.thr(year)
        g = th.g1
        if not masked:
            hits = SC.gate1_eval(tr['frac'][:n], tr['gm'][:n], tr['gs'][:n], months[:n], finite, th, set(self.prov))
            ints = {k: v for k, v in hits.items() if isinstance(v, int)}
        else:
            mp = self.g1_masked_params(year)
            if mp is None or 'frac_ag' not in tr:
                return None
            ints = {}
            for c, ch in enumerate(CH20):
                if ch not in self.prov:
                    continue
                if g['rc_formal'][c] and np.isfinite(mp['fstar'][c]):
                    K = int(g['K_rc'][c])
                    r = SC.rolling_min(tr['frac_ag'][:n, c] / mp['area'][c], K)
                    w = np.where(r > mp['fstar'][c])[0]
                    if len(w):
                        ints[f'R-c {ch}'] = int(w[0] + K - 1)
                if g['rd_formal'][c]:
                    K = int(g['K_rd'][c])
                    gm, gs, mo = tr['gm_m'][:n, c], tr['gs_m'][:n, c], months[:n]
                    bad = ((gm < mp['rd_gmean_lo'][mo, c]) | (gm > mp['rd_gmean_hi'][mo, c]) | (gs < mp['rd_gstd_lo'][mo, c]) |
                           (gs > mp['rd_gstd_hi'][mo, c])).astype(float)
                    r = SC.rolling_min(bad, K)
                    w = np.where(r > 0)[0]
                    if len(w):
                        ints[f'R-d {ch}'] = int(w[0] + K - 1)
            hits = dict(ints, **({'R-a': 'non-finite'} if not finite else {}))
        return {'triggered': bool(hits), 'n_rules_triggered': len(ints), 'first_step': min(ints.values()) if ints else None,
                'first_step_by_rule': dict(sorted(ints.items(), key=lambda kv: kv[1])), 'nonfinite': not finite}

    def gate3(self, X, times, spec, version):
        t0 = times[0]
        th = self.thr(t0.year)
        provided = set(self.prov) | ({'spec500'} if self.uv.get(500, (None, None))[0] is not None else set())
        y0 = SC.gate3_y0(t0.year, t0.month)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if version == 'v4':
                import scorecard_v4 as SC4
                g = SC4.gate3(X, times, spec, th, self.root / 'a2v4', self.model_name, provided, self.scale, y0, self.miss)
                zk = g.pop('z')
            else:
                import dist_year as DY
                appl = SC.applicability(self.model_name, provided, th.names, th.kinds, th.ztab)

                def go(Xs):
                    comp, _ = SC.year_components(Xs, times, spec)
                    qa, qs = SC.dist_of(Xs, times, self.scale, DY.directions(), DY.region_cells())
                    return SC.year_vector(comp, qa, qs, th)
                try:
                    vec = go(X)
                except Exception:
                    Xp = X.copy()
                    Xp[:, self.miss] = 0.0
                    vec = go(Xp)
                keep = np.array([nm in set(appl['gate3_items']) for nm in th.names])
                g = SC.gate3_eval(np.where(keep, vec, np.nan), th, appl, y0)
                zd = g.pop('z')
                g.pop('stats', None)
                kinds = dict(zip(th.names, th.kinds))
                zk = {nm: float(zd[nm]) for nm, kp in zip(th.names, keep) if kp and np.isfinite(zd[nm])}
                g['n_items_above_critical'] = int(sum((v if kinds[nm] == 'log1' else abs(v)) > g['critical_T'] for nm, v in zk.items()))
        kinds = dict(zip(th.names, th.kinds))
        out = {k: g.get(k) for k in ('T', 'critical_T', 'n_items', 'n_items_above_critical', 'max_z_by_family', 'top10', 'seasonal_cycle')}
        out['passes'] = bool(out['T'] is not None and out['T'] <= out['critical_T'])
        out['version'] = version
        return out, zk, kinds

    def item_names(self, year=2017):
        """the gate-3 items this model is scored on and the gate-1 rules that apply to it"""
        th = self.thr(year)
        provided = set(self.prov) | ({'spec500'} if self.uv.get(500, (None, None))[0] is not None else set())
        appl = SC.applicability(self.model_name, provided, th.names, th.kinds)
        g = th.g1
        rules = [f'R-c {c}' for i, c in enumerate(CH20) if c in self.prov and g['rc_formal'][i]] + \
                [f'R-d {c}' for i, c in enumerate(CH20) if c in self.prov and g['rd_formal'][i]]
        kinds = dict(zip(th.names, th.kinds))
        return {'gate3_items': list(appl['gate3_items']), 'gate1_rules': rules, 'kinds': {i: kinds[i] for i in appl['gate3_items']}}

    def year_score(self, X, tr, spec, times, finite, n, versions=('v3', 'v4'), gate3=True):
        months = np.array([t.month - 1 for t in times])
        year = times[0].year
        res = {'steps': len(times), 'finite': finite, 'steps_run': int(n - 1),
               'gate1': self.gate1(tr, months, n, finite, year), 'gate1_above_ground': self.gate1(tr, months, n, finite, year, masked=True),
               'global_mean_minus_era5': {}}
        for k in (40, 120, 360, 720, 1080, 1459):
            e = self.era5(times[k]) if k < n and k < len(times) else None
            if e is not None:
                res['global_mean_minus_era5'][str(k)] = {c: self.gmean(X[k], c) - self.gmean(e, c) for c in DRIFT_VARS if c in self.prov}
        res['gate3'], res['z'] = {}, {}
        if gate3 and finite and n == len(times) == 1460:
            for v in versions:
                g, zk, _ = self.gate3(X, times, spec, v)
                res['gate3'][v], res['z'][v] = g, zk
        else:
            res['gate3_note'] = 'needs a finite run of 1460 steps'
        return res
