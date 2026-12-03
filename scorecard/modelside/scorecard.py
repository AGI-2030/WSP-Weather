"""Model-side scorecard: model-agnostic statistics, gates and report. numpy only.

Everything a model is judged on is computed here from 1.5 deg fields in the 20 scorecard channels (stats.CH[:20],
physical units) and 0.25 deg zonal KE spectra, with the SAME functions that produced the ERA5 water level:
  stats.year_stats (F1t, R1/R2/F3r inputs, F6, F8r, F9, F10), dist_year's quantile code (WD, SW), spectra (F5m),
  gate3_v2.vector / fixed_part (the 190-item vector), null_model.zscore (z), gate1_v3 rules (gate 1), skill.py (gate 2).
A scorecard channel a model does not provide is NaN; every item that needs it is outside the model's applicability
list, which is written from the channel list alone, before any output of that model is read.

Thresholds: a2v3/thresholds_v3.json (+ addendum a2v3/addendum_v3_targets.json for target years other than 2016, 2019).
"""
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WL = HERE.parent
sys.path.insert(0, str(WL))
import dist_year as DY  # noqa: E402
import gate3_v2 as G2  # noqa: E402
import null_model as N  # noqa: E402
import stats as S  # noqa: E402
from spectra import BANDS_SPEC  # noqa: E402

CH20 = S.CH[:20]
CORE = DY.CORE
ROOT_DEFAULT = Path(os.environ.get('LLMA_ROOT', Path(__file__).resolve().parents[2])) / 'waterlevel'
SKILL_VARS = ['z500', 't850', 't2m', 'u10']
SKILL_LEADS = {1: 4, 3: 12, 5: 20, 10: 40}          # day -> 6-hourly steps
GATE2_ENDPOINTS = [('z500', 5), ('t850', 5)]
GATE2_MARGIN = 1.05
GATE2_BLOCK = 15
GATE2_RESAMPLES = 10000
GATE2_SEED = 20261119


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- applicability (from channel names only)
def item_requires(name):
    """scorecard channels (and the 0.25 deg u/v spectra flag 'spec500') an item of the 190-item list needs"""
    p = name.split()
    fam = p[0]
    if fam in ('F1',):
        return {'t2m'}
    if fam in ('R1', 'R2', 'F3r', 'WD'):
        return {p[1]}
    if fam == 'SW':
        return set(CORE)
    if fam == 'F5m':
        return {'spec500'}
    if fam == 'F6':
        lev = p[2]
        return {f'u{lev}', f'v{lev}', f'z{lev}'}
    if fam == 'F8r':
        return {'z500', 'z850', 't500', 't850', 'r500', 'r850'}
    if fam == 'F9':
        return {'sp', 'tcwv'}
    if fam == 'F10':
        return {'z500'}
    raise KeyError(name)


def applicability(model_name, provided, names, kinds, ztab=None):
    """provided: scorecard channels the model outputs (+ 'spec500' if it outputs 0.25 deg u500, v500).
    Returns the list written BEFORE any output of the model is read."""
    provided = set(provided)
    keep = [n for n in names if item_requires(n) <= provided]
    out = {'model': model_name, 'written_at': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
           'provided_channels': sorted(provided), 'gate1_channels': [c for c in CH20 if c in provided],
           'gate3_items': keep, 'gate3_m': len(keep),
           'gate3_dropped': [n for n in names if n not in keep],
           'gate2_endpoints_available': all(v in provided for v, _ in GATE2_ENDPOINTS)}
    if ztab is not None:
        idx = [names.index(n) for n in keep]
        t = np.where(np.asarray(kinds)[idx] == 'log1', ztab['Z_out'][:, idx], np.abs(ztab['Z_out'][:, idx]))
        Tn = np.nanmax(np.where(np.asarray(kinds)[idx] == 'log1', ztab['Z_nest'][..., idx],
                                np.abs(ztab['Z_nest'][..., idx])), axis=(1, 2))
        To = t.max(1)
        out['gate3_critical_T'] = float(To.max())
        out['gate3_argmax_year'] = int(ztab['years'][int(To.argmax())])
        out['gate3_nested_false_alarms'] = [int(y) for y, a, b in zip(ztab['years'], To, Tn) if a > b]
    return out


# ---------------------------------------------------------------- thresholds and targets
class Thresholds:
    def __init__(self, root=ROOT_DEFAULT, target=2016, *, gate1_only=False):
        self.root = Path(root)
        a3 = self.root / 'a2v3'
        self.thr = json.loads((a3 / 'thresholds_v3.json').read_text())
        self.thr_sha = sha(a3 / 'thresholds_v3.json')
        self.target = int(target)
        tg = str(self.target)
        g1file, g1t = a3 / 'gate1_v3_model.npz', tg
        with np.load(g1file) as g1:
            have_target = f'rc_lo_{tg}' in g1.files
        if not have_target:
            add = json.loads((a3 / 'addendum_v3_targets.json').read_text())
            info = add['targets'][tg]['gate1']
            g1file, g1t = self.root / info['file'], info['suffix']
        with np.load(g1file) as g1:
            self.g1 = {k: g1[f'{k}_{g1t}'] for k in ('rc_lo', 'rc_hi', 'fstar', 'K_rc', 'rd_gmean_lo', 'rd_gmean_hi',
                                                    'rd_gstd_lo', 'rd_gstd_hi')}
            g1_fit_years = [int(v) for v in g1[f'fit_years_{g1t}']]
            for k in ('K_rd', 'rc_formal', 'rd_formal'):
                self.g1[k] = g1[k]
        self.g1_file = str(g1file)
        self.g1_target_used = g1t
        if gate1_only:
            return
        g3f = a3 / 'gate3_v3_model.npz'
        z = np.load(g3f)
        if f'a_{self.target}' not in z.files:
            add = json.loads((a3 / 'addendum_v3_targets.json').read_text())
            info = add['targets'][str(self.target)]
            g3f = self.root / info['gate3_file']
            z = np.load(g3f)
            self.addendum_sha = sha(a3 / 'addendum_v3_targets.json')
        self.g3file = g3f
        self.names = [str(v) for v in z['names']]
        self.kinds = [str(v) for v in z['kinds']]
        self.P = {k: z[f'{k}_{tg}'] for k in ('a', 'b', 'sig', 'neff', 'n', 'ybar', 'sxx', 'res')}
        self.P['mode'] = 'trend'
        self.Pc = {'a': z[f'a_const_{tg}'], 'b': np.zeros_like(z[f'a_{tg}']), 'sig': z[f'sig_const_{tg}'],
                   'neff': z[f'neff_const_{tg}'], 'mode': 'const'}
        self.y0 = float(z[f'y0_{tg}'])
        self.fit_years = [int(v) for v in z[f'fit_years_{tg}']]
        self.ref = z[f'ref_monthly_maps_core_{tg}']
        self.bar_qa, self.bar_qs = z[f'bar_qa_{tg}'], z[f'bar_qs_{tg}']
        self.mask_in = z['formal_mask_input']
        self.crit_full = float(z['critical'])
        self.ztab = np.load(a3 / 'gate3_v3_ztables.npz')
        assert self.fit_years == g1_fit_years, 'gate-1 and gate-3 fit years differ'

    def zscore(self, s, y0=None):
        """y0: trend coordinate; None -> the stored target coordinate (Y + 0.96, v3/addendum). Formal gate 3 passes
        gate3_y0(Y, 1) = Y"""
        y0 = self.y0 if y0 is None else float(y0)
        k = np.asarray(self.kinds)
        z = N.zscore(s, y0, self.P, self.kinds)
        flat = k == 'flat'
        if flat.any():
            pc = {kk: (v[flat] if isinstance(v, np.ndarray) else v) for kk, v in self.Pc.items()}
            z[flat] = N.zscore(s[flat], y0, pc, k[flat])
        return z


# ---------------------------------------------------------------- one model "year" (one trajectory)
def month_slices_of(times):
    mon = np.array([t.month - 1 for t in times])
    return [np.where(mon == m)[0] for m in range(12)]


def dist_of(x, times, scale, D, cells):
    """dist_year.one_year on an in-memory trajectory (calendar months of the valid times); same code path"""
    qa = np.full((12, len(CORE), len(DY.REGIONS), DY.Q), np.nan, np.float32)
    qs = np.full((12, len(DY.REGIONS), DY.L, DY.Q), np.nan, np.float32)
    ci = [S.CI[c] for c in CORE]
    for m, idx in enumerate(month_slices_of(times)):
        if len(idx) == 0:
            continue
        assert np.all(np.diff(idx) == 1), 'month must be contiguous in the trajectory'
        xm = np.asarray(x[idx[0]:idx[-1] + 1][:, ci], dtype=np.float32)
        a = xm - xm.mean(0, dtype=np.float64).astype(np.float32)
        del xm
        for ri, (r, (rows, wcell)) in enumerate(cells.items()):
            ar = a[:, :, rows, :]
            w = np.tile(wcell, ar.shape[0])
            for c in range(len(CORE)):
                v = ar[:, c].reshape(-1)
                if np.isfinite(v).all():
                    qa[m, c, ri] = DY.wquant(v, w)
            z = (ar.transpose(0, 2, 3, 1).reshape(-1, len(CORE)) / scale).astype(np.float32)
            if np.isfinite(z).all():
                qs[m, ri] = DY.wquant_cols(z @ D.T.astype(np.float32), w)
            del ar, z
    return qa, qs


def year_components(x, times, spec_monthly):
    """x [T, 20, 121, 240] physical 1.5 deg (NaN for channels not provided); times: valid datetimes (one 365-day year
    of 6-hourly steps); spec_monthly: {'NH_500','SH_500','NH_850','SH_850': [12, 721]} indexed by calendar month
    (NaN where not provided). Returns (components dict as null_model.load_components, qa, qs)."""
    st = S.year_stats(np.asarray(x), list(times))
    comp = {'mm': np.ascontiguousarray(st['monthly_map'][:, :20], dtype=np.float32),
            'monthly_zonal': st['monthly_zonal'], 'harm': st['harm'], 'dry_slope': float(st['dry_slope']),
            'geo_g_map': st['geo_g_map'], 'geo_a_map': st['geo_a_map'], 'lapse_map': st['lapse_map'],
            'hyps2_map': st['hyps2_map'], 'sp_p01': st['sp_p01'], 'storm_var_map': st['storm_var_map'],
            'spec': spec_monthly}
    return comp, st


def year_vector(comp, qa, qs, thr):
    """the 190-item vector of one trajectory against the target's frozen references (NaN where not computable)"""
    ci = [S.CI[c] for c in CORE]
    with np.errstate(all='ignore'):
        _, fv, _ = G2.fixed_part(comp, thr.mask_in)
        return G2.vector(comp['mm'][:, ci], qa, qs, fv, thr.ref, thr.bar_qa, thr.bar_qs)


# ---------------------------------------------------------------- gate 1 on per-step traces
def rolling_min(a, K):
    if len(a) < K:
        return np.zeros((0,) + a.shape[1:])
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(a, K, axis=0).min(-1)


def gate1_eval(frac, gm, gs, months, finite, thr, provided):
    """frac/gm/gs [T, 20] per-step traces of one trajectory, months [T] (0-11), finite: False if a non-finite value
    appeared (R-a). Returns dict of triggered rules with first trigger step."""
    g = thr.g1
    hits = {}
    if not finite:
        hits['R-a'] = 'non-finite'
    for c, ch in enumerate(CH20):
        if ch not in provided:
            continue
        if g['rc_formal'][c]:
            K = int(g['K_rc'][c])
            r = rolling_min(frac[:, c], K)
            w = np.where(r > g['fstar'][c])[0]
            if len(w):
                hits[f'R-c {ch}'] = int(w[0] + K - 1)
        if g['rd_formal'][c]:
            K = int(g['K_rd'][c])
            bad = ((gm[:, c] < g['rd_gmean_lo'][months, c]) | (gm[:, c] > g['rd_gmean_hi'][months, c]) |
                   (gs[:, c] < g['rd_gstd_lo'][months, c]) | (gs[:, c] > g['rd_gstd_hi'][months, c])).astype(float)
            r = rolling_min(bad, K)
            w = np.where(r > 0)[0]
            if len(w):
                hits[f'R-d {ch}'] = int(w[0] + K - 1)
    return hits


def step_trace(x1p5, month, thr):
    """one step: x1p5 [B, 20, 121, 240] -> frac outside R-c bounds [B, 20], global mean [B, 20], global std [B, 20]"""
    lo, hi = thr.g1['rc_lo'][month], thr.g1['rc_hi'][month]
    area = S.CELL / S.CELL.sum()
    out = (x1p5 < lo[None]) | (x1p5 > hi[None])
    frac = (out.mean(-1) * area).sum(-1)
    gm = S.area_mean(x1p5.astype(np.float64))
    gs = np.sqrt(S.area_mean((x1p5.astype(np.float64) - gm[..., None, None]) ** 2))
    return frac, gm, gs


# ---------------------------------------------------------------- gate 2
def block_bootstrap_ratio_upper(mse_m, mse_0, block=GATE2_BLOCK, B=GATE2_RESAMPLES, seed=GATE2_SEED, q=0.95):
    """paired RMSE ratio sqrt(mean mse_m)/sqrt(mean mse_0) and its one-sided upper bound from a moving-block bootstrap
    over consecutive initialisations (blocks of `block` inits, start uniform over all n - block + 1 positions,
    concatenated and truncated to n)"""
    mse_m, mse_0 = np.asarray(mse_m, float), np.asarray(mse_0, float)
    n = len(mse_m)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(B, -1)[:, :n]
    rb = np.sqrt(mse_m[idx].mean(1) / mse_0[idx].mean(1))
    return float(np.sqrt(mse_m.mean() / mse_0.mean())), float(np.quantile(rb, q))


def gate2_eval(skill_m, skill_0):
    """skill_*: {'mse': {var: {day: [n_init]}}}; returns ratios, upper bounds, pass flag (co-primary endpoints)"""
    out = {'endpoints': {}, 'all': {}}
    ok = True
    for v in SKILL_VARS:
        for d in SKILL_LEADS:
            a, b = skill_m['mse'].get(v, {}).get(str(d)), skill_0['mse'].get(v, {}).get(str(d))
            if a is None or b is None:
                continue
            r, u = block_bootstrap_ratio_upper(a, b)
            out['all'][f'{v} d{d}'] = {'ratio': r, 'upper95': u}
    for v, d in GATE2_ENDPOINTS:
        e = out['all'].get(f'{v} d{d}')
        if e is None:
            out['endpoints'][f'{v} d{d}'] = 'not available'
            ok = False
            continue
        e = dict(e, pass_=e['upper95'] <= GATE2_MARGIN)
        out['endpoints'][f'{v} d{d}'] = e
        ok &= e['pass_']
    out['pass'] = bool(ok)
    return out


# ---------------------------------------------------------------- gate 3 from 12 trajectory vectors
def gate3_y0(Y, start_month):
    """trend coordinate of a one-year trajectory: the formal trajectory starts 1 January 00Z of the
    scoring year and covers calendar year Y exactly, so its coordinate is Y, the same as an ERA5 year in the fit; a
    trajectory started on the 1st of month m (reported only) gets Y + (m - 1)/12"""
    return float(Y) + (int(start_month) - 1) / 12.


def gate3_eval(vector, thr, appl, y0):
    """one trajectory's 190-item vector -> T over the applicability list against the single-year null"""
    names, kinds = thr.names, np.asarray(thr.kinds)
    s = np.asarray(vector, float)
    z = thr.zscore(s, y0)
    keep = np.array([n in set(appl['gate3_items']) for n in names])
    t = np.where(kinds == 'log1', z, np.abs(z))
    crit = thr.crit_full if keep.all() else appl['gate3_critical_T']
    fam = np.array([n.split()[0] for n in names])
    Tm = float(np.nanmax(np.where(keep, t, -np.inf)))
    order = np.argsort(-np.where(keep, np.nan_to_num(t, nan=np.inf), -np.inf))
    per_fam = {f: float(np.nanmax(np.where(keep & (fam == f), t, -np.inf))) for f in sorted(set(fam[keep]))}
    # BH listing (listing only): parametric p from t(n_eff - 2), two-sided except log1 (one-sided)
    from scipy import stats as SS
    dfree = np.maximum(thr.P['neff'] - 2, 1)
    p = np.where(kinds == 'log1', SS.t.sf(z, dfree), 2 * SS.t.sf(np.abs(z), dfree))
    pk = np.where(keep, p, np.nan)
    m = int(keep.sum())
    o = np.argsort(np.nan_to_num(pk, nan=2.))[:m]
    bh = np.where(pk[o] <= 0.10 * (np.arange(1, m + 1) / m))[0]
    listed = [names[i] for i in o[:bh.max() + 1]] if len(bh) else []
    return {'T': Tm, 'critical_T': crit, 'deviates': bool(Tm > crit), 'n_items': m, 'y0': y0,
            'max_z_by_family': per_fam, 'top10': [(names[i], float(z[i])) for i in order[:10] if keep[i]],
            'bh_listed_q010': listed, 'nan_items_in_list': [names[i] for i in np.where(keep & ~np.isfinite(z))[0]],
            'seasonal_cycle': seasonal_reading(s, z, thr, y0),
            'z': dict(zip(names, z.tolist())), 'stats': dict(zip(names, s.tolist()))}


def seasonal_reading(s, z, thr, y0):
    """reading only (note 1.3 item 3): R2 family max |z|, and the t2m first-harmonic amplitude of each region relative
    to the ERA5 trend prediction for the same coordinate"""
    names = thr.names
    idx = {n: i for i, n in enumerate(names)}
    pred = thr.P['a'] + thr.P['b'] * y0
    out = {'R2_max_abs_z': float(np.nanmax([abs(z[i]) for n, i in idx.items() if n.startswith('R2 ')]))}
    for r in ('NH', 'TR', 'SH'):
        ic, isn = idx[f'R2 t2m {r} Ac'], idx[f'R2 t2m {r} As']
        amp_m = float(np.hypot(s[ic], s[isn]))
        amp_e = float(np.hypot(pred[ic], pred[isn]))
        out[f't2m_amplitude_{r}'] = {'model_K': amp_m, 'era5_prediction_K': amp_e,
                                     'ratio': amp_m / amp_e if amp_e > 0 else None}
    return out
