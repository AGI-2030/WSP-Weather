"""Gate 1 and the below-ground cells: shared pieces of the IMPACT MEASUREMENT (nothing here is a threshold).

mask rule  = the formal one of F6/F8r and gate 3 v4: a pressure level is above ground where the minimum over the fit
             years of the yearly 1st percentile of surface pressure is >= level + 10 hPa (stats.above_ground).
Traces     per step and channel of one trajectory on the 1.5 deg grid:
             frac, gm, gs      exactly what scorecard.step_trace gives (gate 1 v3)
             frac_ag           area fraction outside the R-c bounds counting ABOVE-GROUND cells only (same denominator:
                               the globe), so frac - frac_ag is the part of the exceedance that sits underground
             gm_m, gs_m        global mean / std over the above-ground cells of the channel's level
"""
import numpy as np

LEVELS = (1000, 850, 500, 50)


def level_of(ch):
    s = ch[1:]
    return int(s) if ch[0] in 'uvztr' and s.isdigit() and int(s) in LEVELS else None


def masks(mask_in, ch20):
    M = np.ones((len(ch20), 121, 240), bool)
    for i, c in enumerate(ch20):
        lev = level_of(c)
        if lev:
            M[i] = mask_in >= (lev + 10.) * 100.
    return M


class Traces:
    def __init__(self, T, M, cell):
        self.M, self.w = M, cell / cell.sum()
        self.W = self.w[:, None] * M / 240.
        self.area = self.W.sum((1, 2))
        self.a = {k: np.full((T, M.shape[0]), np.nan) for k in ('frac', 'gm', 'gs', 'frac_ag', 'gm_m', 'gs_m')}
        self.months = np.full(T, -1)

    def add(self, k, f, month, lo, hi, st):
        """f [20, 121, 240]; lo, hi = the month's R-c bounds; st = scorecard.step_trace(f[None], month, thr)"""
        self.a['frac'][k], self.a['gm'][k], self.a['gs'][k] = st[0][0], st[1][0], st[2][0]
        out = (f < lo) | (f > hi)
        self.a['frac_ag'][k] = ((out & self.M).mean(-1) * self.w).sum(-1)
        x = f.astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            g = (x * self.W).sum((1, 2)) / self.area
            self.a['gm_m'][k] = g
            self.a['gs_m'][k] = np.sqrt((((x - g[:, None, None]) ** 2) * self.W).sum((1, 2)) / self.area)
        self.months[k] = month

    def save(self, path, **meta):
        np.savez(path, months=self.months, area=self.area, meta=np.array(repr(meta)), **self.a)
