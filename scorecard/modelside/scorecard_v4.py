"""Model side of gate 3 v4 (waterlevel/gate3_v4.py): one trajectory's 190-item vector with the above-ground mask on the
pressure-level items, against the v4 references and the v4 null. Gate 1 and gate 2 are untouched (v3).

  thr4 = Thresholds4(thr3, v4dir)          thr3 = scorecard.Thresholds(root, target); v4dir holds gate3_v4_model.npz
                                           and gate3_v4_ztables.npz (ROOT/a2v4, or a copy inside a sandbox)
  gate3(X, times, spec, thr3, v4dir, model_name, provided, scale, y0, miss=())  -> dict as scorecard.gate3_eval (+ 'version')
Same functions as v3 everywhere except the three masked ones (gate3_v4.r12, f3r, dist_months).
"""
from pathlib import Path

import numpy as np

import dist_year as DY
import gate3_v2 as G2
import gate3_v4 as G4
import scorecard as SC
import stats as S


class Thresholds4:
    """a v3 Thresholds object with its gate-3 parameters replaced by v4's (same target year, same fit years)"""

    def __init__(self, thr3, v4dir):
        self.__dict__.update(thr3.__dict__)
        v4dir = Path(v4dir)
        z = np.load(v4dir / 'gate3_v4_model.npz')
        tg = str(thr3.target)
        assert f'a_{tg}' in z.files, f'no v4 parameters for target {tg}'
        self.names, self.kinds = [str(v) for v in z['names']], [str(v) for v in z['kinds']]
        assert self.names == thr3.names and self.kinds == thr3.kinds, 'v4 item list differs from v3'
        self.P = {k: z[f'{k}_{tg}'] for k in ('a', 'b', 'sig', 'neff', 'n', 'ybar', 'sxx', 'res')}
        self.P['mode'] = 'trend'
        self.Pc = {'a': z[f'a_const_{tg}'], 'b': np.zeros_like(z[f'a_{tg}']), 'sig': z[f'sig_const_{tg}'],
                   'neff': z[f'neff_const_{tg}'], 'mode': 'const'}
        self.y0 = float(z[f'y0_{tg}'])
        self.fit_years = [int(v) for v in z[f'fit_years_{tg}']]
        assert self.fit_years == thr3.fit_years, 'v4 fit years differ from v3'
        self.ref, self.bar_qa, self.bar_qs = z[f'ref_monthly_maps_core_{tg}'], z[f'bar_qa_{tg}'], z[f'bar_qs_{tg}']
        assert np.array_equal(z['formal_mask_input'], thr3.mask_in), 'formal mask input differs from v3'
        self.masks = z['masks']
        self.crit_full = float(z['critical'])
        self.ztab = np.load(v4dir / 'gate3_v4_ztables.npz')
        self.version = 'v4'

    zscore = SC.Thresholds.zscore


def year_vector(X, times, comp, thr4, scale):
    qa, qs = G4.dist_months(X, SC.month_slices_of(times), scale, DY.directions(), DY.region_cells(), thr4.masks)
    ci = [S.CI[c] for c in DY.CORE]
    with np.errstate(all='ignore'):
        _, fv, _ = G2.fixed_part(comp, thr4.mask_in)
        return G4.vector(comp['mm'][:, ci], qa, qs, fv, thr4.ref, thr4.bar_qa, thr4.bar_qs, thr4.masks)


def gate3(X, times, spec, thr3, v4dir, model_name, provided, scale, y0, miss=()):
    """X [T, 20, 121, 240] (NaN in channels the model does not provide; `miss` = their indices, zero-filled if the
    statistics cannot take NaN, as the kits do under v3: such items are not in the applicability list anyway)"""
    import warnings
    thr4 = Thresholds4(thr3, v4dir)
    appl = SC.applicability(model_name, set(provided), thr4.names, thr4.kinds, thr4.ztab)
    appl.setdefault('gate3_critical_T', thr4.crit_full)

    def go(Xs):
        comp, _ = SC.year_components(Xs, times, spec)
        return year_vector(Xs, times, comp, thr4, scale)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            vec = go(X)
        except Exception:
            Xp = X.copy()
            Xp[:, list(miss)] = 0.0
            vec = go(Xp)
        keep = np.array([nm in set(appl['gate3_items']) for nm in thr4.names])
        g = SC.gate3_eval(np.where(keep, vec, np.nan), thr4, appl, y0)
    kinds = dict(zip(thr4.names, thr4.kinds))
    zk = {nm: float(g['z'][nm]) for nm, kp in zip(thr4.names, keep) if kp and np.isfinite(g['z'][nm])}
    g['n_items_above_critical'] = int(sum((v if kinds[nm] == 'log1' else abs(v)) > g['critical_T'] for nm, v in zk.items()))
    g['z'], g['version'], g['n_items_applicable'] = zk, 'v4', int(keep.sum())
    g.pop('stats', None)
    return g
