"""Gate 3 v4: the 190 items of v2/v3, with the formal ABOVE-GROUND MASK applied to every item of a
pressure-level core channel, recalibrated on ERA5 1990-2018 (the 29 years of v3). Nothing else changes.

Why. Where a pressure level lies below the ground, a reanalysis holds an extrapolated value, not a state of the
atmosphere. v1-v3 masked such cells for F6 and F8r (stats.above_ground on the formal mask input: the minimum over the
fit years of the yearly 1st percentile of surface pressure must be >= level + 10 hPa) but not for the regional
families. Found on a model reading (SFNO, unmodified): 92 % of the squared error of its leading item
'F3r r850 SH' came from cells where 850 hPa is underground (8 % of the region's area, the Antarctic plateau).

What changes (only this): for the core channels at a pressure level
    850 hPa: t850 u850 v850 r850      500 hPa: z500 u500      50 hPa: z50 (never underground)
  R1, R2  regional means are taken over the above-ground cells of the channel's level
  F3r     the space-time RMSE is taken over the same cells
  WD      the anomaly quantile functions are built from the same cells
  SW      the 10-channel anomaly vector is used only where ALL its components are above ground
Surface and column channels (t2m, msl, tcwv) and the families F1t, F5m, F6, F8r, F9, F10 are untouched.
The mask is the SAME array as v3's formal mask input (a2v3/gate3_v3_model.npz: formal_mask_input) and the same rule;
no new parameter. Item names, order, kinds, the z model, the null, the decision rule and alpha3 = 1/30 are v3's.

DECLARATION. v1-v3 were frozen before any model output was read. v4 is NOT: the need for it was seen on a model
reading. The rule it applies was pre-registered for other families, uses ERA5 1990-2018 only, and has no parameter
chosen from model output. ERA5 2019, 2020 and 2022 are not read. v3 stays in place unchanged (a2v3/); v4 is a2v4/.

  python gate3_v4.py dist  --root ROOT [--procs 6]   -> ROOT/a2v4/dist/dist_<y>.npz   (masked quantile functions)
  python gate3_v4.py check --root ROOT [--procs 8]   known answers: masks off must reproduce v3's frozen null
  python gate3_v4.py calib --root ROOT [--procs 8]   -> ROOT/a2v4/null_T_v4.json, gate3_v4_model.npz, gate3_v4_ztables.npz
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy import stats as SS

import null_model as N
import gate3_v2 as G2
import gate3_v3 as G3
import stats as S
import dist_year as DY

CORE, NC, RN, RW, PH = DY.CORE, len(DY.CORE), G2.RN, G2.RW, G2.PH
LEVEL = {'t850': 850, 'u850': 850, 'v850': 850, 'r850': 850, 'z500': 500, 'u500': 500, 'z50': 50}
YEARS = G3.YEARS
TARGETS = (2016, 2017, 2018, 2019, 2022)
M_EXPECTED = 190


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def masks(mask_in):
    """[10, 121, 240] bool, per core channel: True where the item may be evaluated (its level is above ground)"""
    M = np.ones((NC, 121, 240), bool)
    for i, c in enumerate(CORE):
        if c in LEVEL:
            M[i] = S.above_ground(mask_in, LEVEL[c])
    return M


# ---------------------------------------------------------------- statistics (masked versions of gate3_v2's)
def r12(mm_core, M):
    x = mm_core.astype(np.float64)
    rz = np.empty((12, NC, 3))
    for c in range(NC):
        for r, rw in enumerate(RW):
            rz[:, c, r] = S.area_mean(x[:, c], roww=rw, mask=M[c])
    return np.concatenate([rz.mean(0).ravel(), (2 * (rz * np.cos(PH)[:, None, None]).mean(0)).ravel(),
                           (2 * (rz * np.sin(PH)[:, None, None]).mean(0)).ravel()])


def f3r(mm_core, ref_core, M):
    d2 = (mm_core.astype(np.float64) - ref_core) ** 2
    out = np.empty((NC, 3))
    for c in range(NC):
        for r, rw in enumerate(RW):
            out[c, r] = S.area_mean(d2[:, c], roww=rw, mask=M[c]).mean(0)
    return np.log(np.sqrt(out)).ravel()


def vector(mm_core, qa, qs, fixed_vals, ref_core, bar_a, bar_s, M):
    return np.concatenate([G2.f1t2m(mm_core), r12(mm_core, M), f3r(mm_core, ref_core, M), G2.wd(qa, bar_a),
                           G2.sw(qs, bar_s), fixed_vals])


def dist_months(x, slices, scale, D, cells, M):
    """dist_year.one_year / scorecard.dist_of with the masks: x [T, C, 121, 240] in stats.CH order (array or memmap),
    slices = 12 index arrays (contiguous). qa [12, 10, 3, Q], qs [12, 3, L, Q]; NaN where a channel is not finite."""
    qa = np.full((12, NC, len(cells), DY.Q), np.nan, np.float32)
    qs = np.full((12, len(cells), DY.L, DY.Q), np.nan, np.float32)
    MJ = M.all(0)
    Dt = D.T.astype(np.float32)
    for m, idx in enumerate(slices):
        if len(idx) == 0:
            continue
        assert np.all(np.diff(idx) == 1), 'month must be contiguous'
        xm = np.asarray(x[idx[0]:idx[-1] + 1][:, G2.CORE_I], dtype=np.float32)
        a = xm - xm.mean(0, dtype=np.float64).astype(np.float32)
        del xm
        nt = a.shape[0]
        for ri, (r, (rows, wcell)) in enumerate(cells.items()):
            ar = a[:, :, rows, :]
            for c in range(NC):
                ok = M[c][rows].reshape(-1)
                v = ar[:, c].reshape(nt, -1)[:, ok].reshape(-1)
                if np.isfinite(v).all():
                    qa[m, c, ri] = DY.wquant(v, np.tile(wcell[ok], nt))
            okj = MJ[rows].reshape(-1)
            z = (ar.transpose(0, 2, 3, 1).reshape(nt, -1, NC)[:, okj].reshape(-1, NC) / scale).astype(np.float32)
            if np.isfinite(z).all():
                qs[m, ri] = DY.wquant_cols(z @ Dt, np.tile(wcell[okj], nt))
            del ar, z
    return qa, qs


# ---------------------------------------------------------------- ERA5 side: masked quantile functions per fit year
_G = {}


class SeqYear:
    """a year file read month by month with plain sequential reads (page-faulting a memory map of a 3.7 GB file from a
    busy disk gave 2-3 MB/s per worker). x[i0:i1] -> ndarray [i1 - i0, 22, 121, 240]"""

    def __init__(self, path):
        mm = np.load(path, mmap_mode='r')
        self.path, self.shape, self.dtype, self.offset = path, mm.shape, mm.dtype, mm.offset
        self.rec = int(np.prod(mm.shape[1:]))
        del mm

    def __getitem__(self, sl):
        i0, i1 = sl.start or 0, self.shape[0] if sl.stop is None else sl.stop
        with open(self.path, 'rb', buffering=0) as f:
            f.seek(self.offset + i0 * self.rec * self.dtype.itemsize)
            a = np.fromfile(f, self.dtype, count=(i1 - i0) * self.rec)
        return a.reshape((i1 - i0,) + tuple(self.shape[1:]))


def _dist_year(y):
    assert y in YEARS, f'{y} is not a fit year: not read'
    t0 = time.time()
    root, M, scale = _G['root'], _G['M'], _G['scale']
    x = SeqYear(root / 'era5_1p5' / f'era5_1p5_{y}.npy')
    qa, qs = dist_months(x, DY.month_slices(y, x.shape[0]), scale, DY.directions(), DY.region_cells(), M)
    out = root / 'a2v4' / 'dist'
    tmp = out / f'dist_{y}.tmp.npz'
    np.savez(tmp, qa=qa, qs=qs, year=np.array(y), code_sha256=np.array(sha(__file__)), scale=scale)
    tmp.rename(out / f'dist_{y}.npz')
    return y, round(time.time() - t0, 1)


def run_dist(root, procs):
    (root / 'a2v4' / 'dist').mkdir(parents=True, exist_ok=True)
    mask_in = np.load(root / 'a2v3' / 'gate3_v3_model.npz')['formal_mask_input']
    _G.update(root=root, M=masks(mask_in), scale=np.array(json.loads((root / 'v2check' / 'scale.json').read_text())['scale'], np.float32))
    todo = [y for y in YEARS if not (root / 'a2v4' / 'dist' / f'dist_{y}.npz').exists()]
    with mp.Pool(procs) as pool:
        for y, s in pool.imap_unordered(_dist_year, todo):
            print(json.dumps({'year': y, 'seconds': s}), flush=True)
    # unmasked channels must equal v3's files exactly (same code path on the same cells)
    M = _G['M']
    full = [c for c in range(NC) if M[c].all()]
    worst = 0.0
    for y in YEARS:
        a4, a3 = np.load(root / 'a2v4' / 'dist' / f'dist_{y}.npz')['qa'], np.load(root / 'v2check' / 'dist' / f'dist_{y}.npz')['qa']
        worst = max(worst, float(np.abs(a4[:, full].astype(np.float64) - a3[:, full]).max()))
    print(json.dumps({'DIST_DONE': True, 'unmasked_channels': [CORE[c] for c in full],
                      'max_abs_diff_of_their_quantile_functions_vs_v3': worst}), flush=True)


# ---------------------------------------------------------------- calibration
class Builder:
    def __init__(self, comps, mask_in, dist, M):
        self.years = sorted(comps)
        self.mm = {y: comps[y]['mm'][:, G2.CORE_I] for y in self.years}
        self.fixed = {y: G2.fixed_part(comps[y], mask_in) for y in self.years}
        self.qa = {y: dist[y]['qa'].astype(np.float64) for y in self.years}
        self.qs = {y: dist[y]['qs'].astype(np.float64) for y in self.years}
        fn, _, fk = self.fixed[self.years[0]]
        self.names = G2.F1T_NAMES + G2.R12_NAMES + G2.F3R_NAMES + G2.WD_NAMES + G2.SW_NAMES + fn
        self.kinds = ['lin'] * 96 + ['log1'] * 63 + fk
        self.M = M
        self.cache = {}

    def ref(self, fit):
        k = tuple(fit)
        if k not in self.cache:
            if len(self.cache) > 40:
                self.cache.clear()
            self.cache[k] = np.median(np.stack([self.mm[y] for y in fit]), 0)
        return self.cache[k]

    def bars(self, years):
        return np.mean([self.qa[v] for v in years], 0), np.mean([self.qs[v] for v in years], 0)

    def vec(self, y, fit):
        ba, bs = self.bars([v for v in fit if v != y])
        return vector(self.mm[y], self.qa[y], self.qs[y], self.fixed[y][1], self.ref(fit), ba, bs, self.M)

    def matrix(self, fit):
        return np.stack([self.vec(y, fit) for y in fit])


def _outer(i):
    B, y = _G['B'], YEARS[i]
    fit = [v for v in YEARS if v not in N.excl(y, YEARS)]
    return i, N.zscores(B.vec(y, fit), y, B.matrix(fit), fit, B.kinds, 'trend')


def _nest(i):
    B, y = _G['B'], YEARS[i]
    row = np.full((len(YEARS), len(B.names)), np.nan)
    for j, zy in enumerate(YEARS):
        if zy == y:
            continue
        fit = [v for v in YEARS if v not in ({y} | N.excl(zy, YEARS))]
        row[j] = N.zscores(B.vec(zy, fit), zy, B.matrix(fit), fit, B.kinds, 'trend')
    return i, row


def tvals(Z, kinds):
    return np.where(np.asarray(kinds) == 'log1', Z, np.abs(Z))


def load(root, masked):
    comps = N.load_components(root, YEARS)
    mask_in = N.formal_mask_input(comps)
    assert np.array_equal(mask_in, np.load(root / 'a2v3' / 'gate3_v3_model.npz')['formal_mask_input']), 'formal mask input differs from v3'
    d = root / ('a2v4' if masked else 'v2check') / 'dist'
    dist = {y: np.load(d / f'dist_{y}.npz') for y in YEARS}
    M = masks(mask_in) if masked else np.ones((NC, 121, 240), bool)
    return comps, mask_in, Builder(comps, mask_in, dist, M)


def run_check(root, procs):
    """known answer: with the masks switched off and v3's quantile files, the outer null must be v3's frozen one"""
    t0 = time.time()
    _, _, B = load(root, masked=False)
    _G['B'] = B
    frozen = json.loads((root / 'a2v3' / 'null_T_v3.json').read_text())
    assert B.names == frozen['names'] and B.kinds == frozen['kinds']
    Z = np.zeros((len(YEARS), len(B.names)))
    with mp.Pool(procs) as pool:
        for i, z in pool.imap_unordered(_outer, range(len(YEARS))):
            Z[i] = z
    T = tvals(Z, B.kinds).max(1)
    d = max(abs(T[i] - frozen['T_out'][str(y)]) for i, y in enumerate(YEARS))
    zt = np.load(root / 'a2v3' / 'gate3_v3_ztables.npz')['Z_out']
    print(json.dumps({'CHECK_DONE': True, 'masks_off_reproduces_v3_T_out_max_abs_diff': d, 'max_abs_diff_of_all_z': float(np.abs(Z - zt).max()),
                      'critical_v3': frozen['critical_for_model'], 'critical_here': float(T.max()), 's': round(time.time() - t0)}), flush=True)


def target_params(B, Y):
    fit = [v for v in YEARS if v not in (Y, Y + 1)]
    y0 = round(Y + 0.96, 2)
    Vm = B.matrix(fit)
    Pm, Pc = N.fit_params(Vm, fit, 'trend'), N.fit_params(Vm, fit, 'const')
    ba, bs = B.bars(fit)
    return {'fit_years': np.array(fit), 'y0': np.array(y0), 'a': Pm['a'], 'b': Pm['b'], 'sig': Pm['sig'], 'neff': Pm['neff'],
            'n': np.array(Pm['n']), 'ybar': np.array(Pm['ybar']), 'sxx': np.array(Pm['sxx']), 'res': Pm['res'],
            'a_const': Pc['a'], 'sig_const': Pc['sig'], 'neff_const': Pc['neff'],
            'ref_monthly_maps_core': B.ref(fit).astype(np.float32), 'bar_qa': ba, 'bar_qs': bs}


def run_calib(root, procs):
    t0 = time.time()
    comps, mask_in, B = load(root, masked=True)
    _G['B'] = B
    names, kinds, M = B.names, B.kinds, B.M
    a4 = root / 'a2v4'
    v3 = json.loads((root / 'a2v3' / 'null_T_v3.json').read_text())
    assert names == v3['names'] and kinds == v3['kinds'] and len(names) == M_EXPECTED
    allv = np.stack([B.vec(y, YEARS) for y in YEARS])
    assert np.all(np.isfinite(allv)), 'non-finite statistic on ERA5'
    ny = len(YEARS)
    Z_out, Z_nest = np.zeros((ny, len(names))), np.full((ny, ny, len(names)), np.nan)
    with mp.Pool(procs) as pool:
        for i, z in pool.imap_unordered(_outer, range(ny)):
            Z_out[i] = z
        print(json.dumps({'outer_done_s': round(time.time() - t0), 'crit': float(tvals(Z_out, kinds).max())}), flush=True)
        for i, row in pool.imap_unordered(_nest, range(ny)):
            Z_nest[i] = row
            print(json.dumps({'nested_year': YEARS[i], 'crit': float(np.nanmax(tvals(row, kinds))), 's': round(time.time() - t0)}), flush=True)
    T_out = tvals(Z_out, kinds).max(1)
    crit = np.array([np.nanmax(tvals(Z_nest[i], kinds)) for i in range(ny)])
    flagged = [y for i, y in enumerate(YEARS) if T_out[i] > crit[i]]
    pvals = np.array([SS.shapiro(Z_out[:, i]).pvalue for i in range(Z_out.shape[1])])
    np.savez(a4 / 'gate3_v4_ztables.npz', names=np.array(names), kinds=np.array(kinds), years=np.array(YEARS), Z_out=Z_out, Z_nest=Z_nest)
    save = {}
    for Y in TARGETS:
        save.update({f'{k}_{Y}': v for k, v in target_params(B, Y).items()})
    np.savez(a4 / 'gate3_v4_model.npz', names=np.array(names), kinds=np.array(kinds), flat=np.asarray(kinds) == 'flat',
             formal_mask_input=mask_in, masks=M, critical=np.array(float(T_out.max())), **save)
    z3 = np.load(root / 'a2v3' / 'gate3_v3_ztables.npz')['Z_out']
    changed = [n for i, n in enumerate(names) if np.abs(Z_out[:, i] - z3[:, i]).max() > 1e-9]
    area = {}
    for lev in (850, 500):
        m = ~S.above_ground(mask_in, lev)
        area[str(lev)] = {'cells_underground': int(m.sum()), **{r: float(S.area_mean(m.astype(float), roww=rw)) for r, rw in zip(RN, RW)}}
    out = {'version': 'gate 3 v4 (below-ground mask for pressure-level items of R1, R2, F3r, WD, SW)',
           'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
           'declaration': 'ERA5 1990-2018 only. ERA5 2019, 2020, 2022 not read. UNLIKE v1-v3, this revision was made AFTER model '
                          'output had been read (SFNO, FourCastNet v0, Pangu readings under v3); the mask rule is the one '
                          'pre-registered for F6/F8r and has no parameter chosen from model output.',
           'base': {'file': 'a2v3/thresholds_v3.json', 'sha256': sha(root / 'a2v3' / 'thresholds_v3.json')},
           'unchanged': 'item names, order and kinds; z model (trend, Santer n_eff); T = max; fit years 1990-2018; alpha3 = 1/30; '
                        'families F1t, F5m, F6, F8r, F9, F10; items of t2m, msl, tcwv; gate 1 and gate 2',
           'mask_rule': 'stats.above_ground(formal_mask_input, level): min over the 29 fit years of the yearly sp 1st percentile >= level + 10 hPa',
           'levels': LEVEL, 'area_fraction_underground': area,
           'years': YEARS, 'm': len(names), 'names': names, 'kinds': kinds,
           'T_out': {str(y): float(T_out[i]) for i, y in enumerate(YEARS)},
           'critical_for_model': float(T_out.max()), 'argmax_year': int(YEARS[int(T_out.argmax())]), 'alpha3': 1 / (ny + 1),
           'nested_crit': {str(y): float(crit[i]) for i, y in enumerate(YEARS)},
           'end_to_end_flagged_gate3': flagged, 'n_flagged_gate3': len(flagged),
           'normality': {'n_non_normal_p01': int((pvals < 0.01).sum())},
           'v3': {'critical_for_model': v3['critical_for_model'], 'argmax_year': v3['argmax_year'], 'flagged': v3['end_to_end_flagged_gate3'],
                  'T_out': v3['T_out']},
           'n_items_whose_era5_z_changed': len(changed), 'items_changed': changed,
           'items_unchanged_max_abs_dz': float(max([np.abs(Z_out[:, i] - z3[:, i]).max() for i, n in enumerate(names) if n not in changed] or [0.0])),
           'targets': {str(Y): {'fit_years': [v for v in YEARS if v not in (Y, Y + 1)], 'y0': round(Y + 0.96, 2)} for Y in TARGETS},
           'code_sha256': {f: sha(Path(__file__).parent / f) for f in ('gate3_v4.py', 'gate3_v3.py', 'gate3_v2.py', 'null_model.py', 'stats.py', 'dist_year.py')},
           'dist_files_sha256': {str(y): sha(a4 / 'dist' / f'dist_{y}.npz') for y in YEARS},
           'model_file_sha256': sha(a4 / 'gate3_v4_model.npz'), 'ztables_sha256': sha(a4 / 'gate3_v4_ztables.npz'),
           'seconds': round(time.time() - t0)}
    txt = json.dumps(out, indent=1, default=float)
    (a4 / 'null_T_v4.json').write_text(txt)
    (a4 / 'null_T_v4.json.sha256').write_text(hashlib.sha256(txt.encode()).hexdigest() + '\n')
    print(json.dumps({'CALIB_DONE': True, 'critical_v4': out['critical_for_model'], 'argmax_year': out['argmax_year'], 'critical_v3': v3['critical_for_model'],
                      'flagged': flagged, 'n_items_changed': len(changed), 'area_underground': area, 'seconds': out['seconds']}, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['dist', 'check', 'calib'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    {'dist': run_dist, 'check': run_check, 'calib': run_calib}[a.cmd](Path(a.root), a.procs)


if __name__ == '__main__':
    main()
