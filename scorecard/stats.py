"""Water-level statistics shared by ERA5 and every model. Specification: the metric definitions of the paper (scorecard v1).

Input: one "year" of 6-hourly fields on the 1.5 deg grid, float32 [T, 22, 121, 240] (channel order in fetch_year.py;
models give [T, 20, ...] and q is derived from RH), latitude 90 -> -90, longitude 0 -> 358.5, plus the datetime of every
step. ERA5 year = calendar year. Model year = the 1460-step free rollout of the closed-loop map, regrouped by the
calendar month of each valid time. Both go through exactly the same functions.

Per-year outputs (npz), all UNMASKED where a mask is involved (the underground mask is applied later, once all 28
ERA5 years exist; see masked_physics()):
  monthly_map   [12, 22, 121, 240]  monthly mean maps (equal weight per 6-hourly sample within a month)
  monthly_zonal [12, 22, 6]         monthly means in 6 latitude bands, exact cell-area weights (band_weights())
  harm          [22, 6, 2]          first annual harmonic (A_c, A_s) of monthly_zonal
  monthly_min, monthly_max, monthly_p01, monthly_p99  [12, 22, 121, 240]  per-gridpoint extremes / percentiles
  gmean, gstd   [T, 22]             area-weighted global mean / std per step (R-d)
  dry_series    [T]                 global-mean sp - g * tcwv (Pa);  dry_slope []: OLS slope in Pa/day
  geo_g_map, geo_a_map [2, 3, 121, 240]  season (DJF, JJA) x level (1000, 850, 500) time-mean geostrophic and
                                         ageostrophic wind speed (m/s); equator-adjacent rows are NaN
  lapse_map     [2, 121, 240]       season time-mean 850-500 hPa layer lapse rate (K/km)
  hyps2_map     [2, 121, 240]       season time-mean squared hypsometric residual (m2 s-2)^2
  sp_p01        [121, 240]          this year's 1st percentile of sp (Pa) -> merged mask = min over the 28 years
  storm_var_map [2, 121, 240]       season variance of 2.5-6 day Lanczos-bandpassed z500 height (m^2)
  n_steps       []                  T
Spectra (0.25 deg) are computed by spectra.py.
"""
import numpy as np

CH = 'u10 v10 t2m sp msl t850 u1000 v1000 z1000 u850 v850 z850 u500 v500 z500 t500 z50 r500 r850 tcwv q500 q850'.split()
CI = {c: i for i, c in enumerate(CH)}
LAT = np.linspace(90, -90, 121)
LON = np.arange(240) * 1.5
G = 9.80665                       # m s-2, standard gravity
RD = 287.05                       # J kg-1 K-1
OMEGA = 7.292e-5                  # s-1 (WB2 value)
A_EARTH = 1000 * (6357 + 6378) / 2   # m; WB2 schema.EARTH_RADIUS_M, used for all derivatives and wavelengths
SEASONS = {'DJF': (12, 1, 2), 'JJA': (6, 7, 8)}
BANDS = [(90, 60), (60, 30), (30, 0), (0, -30), (-30, -60), (-60, -90)]
STORM_REGIONS = {'NPac': ((30, 60), (140, 220)), 'NAtl': ((30, 60), (280, 350))}   # lat range, lon range (deg E)
LANCZOS_HALF = 60                 # 121 weights over 6-hourly data = +/- 15 days
STORM_PERIODS_DAYS = (2.5, 6.0)


# ---------------------------------------------------------------- area weights (exact cell areas, as WB2)
def _lat_bounds():
    """cell bounds in latitude for the 121-row grid with poles: midpoints, +/-90 at the ends (WB2 _latitude_cell_bounds)"""
    asc = LAT[::-1]
    b = np.concatenate([[-90.], (asc[:-1] + asc[1:]) / 2, [90.]])
    return b[:-1][::-1], b[1:][::-1]          # lower, upper, in our north->south row order


LAT_LO, LAT_HI = _lat_bounds()
CELL = np.sin(np.deg2rad(LAT_HI)) - np.sin(np.deg2rad(LAT_LO))          # relative cell area per row
W = CELL / CELL.mean()                                                    # WB2 get_lat_weights (mean 1)


def band_weights(lat_hi, lat_lo):
    """per-row area weight of the part of each cell that lies inside [lat_lo, lat_hi] (boundary rows are split)"""
    hi = np.minimum(LAT_HI, lat_hi)
    lo = np.maximum(LAT_LO, lat_lo)
    return np.where(hi > lo, np.sin(np.deg2rad(hi)) - np.sin(np.deg2rad(lo)), 0.)


BAND_W = [band_weights(hi, lo) for hi, lo in BANDS]


def area_mean(x, roww=None, mask=None):
    """area-weighted mean over the last two axes (lat, lon); roww = per-row weights, mask = [121, 240] bool"""
    rw = CELL if roww is None else roww
    w = np.broadcast_to(rw[:, None], (121, 240)) if mask is None else rw[:, None] * mask
    return (x * w).sum((-2, -1)) / w.sum()


def zonal_bands(x):
    """x [..., 121, 240] -> [..., 6]"""
    return np.stack([area_mean(x, roww=bw) for bw in BAND_W], -1)


def monthly_index(times):
    return np.array([t.month - 1 for t in times])


# ---------------------------------------------------------------- dynamics helpers
def ddx(f):
    """d/dx along longitude, periodic centred difference (WB2 uses non-periodic xarray.differentiate; see spec)"""
    dl = np.deg2rad(1.5) * A_EARTH * np.cos(np.deg2rad(LAT))[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (np.roll(f, -1, -1) - np.roll(f, 1, -1)) / (2 * dl)
    out[..., [0, -1], :] = 0.                                             # poles (WB2 _zero_poles)
    return out


def ddy(f):
    """d/dy, northward; centred in the interior, one-sided at the poles (as numpy/xarray gradient, edge_order=1)"""
    dy = np.deg2rad(1.5) * A_EARTH
    out = np.empty_like(f)
    out[..., 1:-1, :] = (f[..., :-2, :] - f[..., 2:, :]) / (2 * dy)        # rows go north -> south
    out[..., 0, :] = (f[..., 0, :] - f[..., 1, :]) / dy
    out[..., -1, :] = (f[..., -2, :] - f[..., -1, :]) / dy
    return out


def geostrophic(z):
    """geopotential (m2 s-2) -> (u_g, v_g); rows with |lat| < 1 deg are NaN (f -> 0)"""
    f = 2 * OMEGA * np.sin(np.deg2rad(LAT))[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        ug, vg = -ddy(z) / f, ddx(z) / f
    bad = np.abs(LAT) < 1.0
    ug[..., bad, :] = np.nan
    vg[..., bad, :] = np.nan
    return ug, vg


def above_ground(sp_p1, level_hpa):
    """True where the pressure level is above ground: sp 1st percentile >= level + 10 hPa"""
    return sp_p1 >= (level_hpa + 10.) * 100.


def esat_mixed(T):
    """IFS mixed-phase saturation vapour pressure (Pa); identical to fetch_year.esat_mixed (kept here so the statistics
    do not depend on the downloader's imports)"""
    T0, Tice, a1 = 273.16, 250.16, 611.21
    ew = a1 * np.exp(17.502 * (T - T0) / (T - 32.19))
    ei = a1 * np.exp(22.587 * (T - T0) / (T + 0.7))
    alpha = np.clip((T - Tice) / (T0 - Tice), 0, 1) ** 2
    return alpha * ew + (1 - alpha) * ei


def q_from_rh(r, T, p_pa):
    """invert the IFS mixed-phase RH used in fetch_year.rh_ifs (models output r, not q)"""
    eps = 0.621981
    e = r / 100. * esat_mixed(T)
    return eps * e / (p_pa - (1 - eps) * e)


def lanczos_bandpass_weights(half=LANCZOS_HALF, dt_days=0.25, periods=STORM_PERIODS_DAYS):
    """Duchon (1979) Lanczos band-pass: difference of two low-pass filters with sigma factors; 2*half+1 weights"""
    fc_hi = dt_days / periods[0]          # cycles per sample, short-period cutoff (2.5 d)
    fc_lo = dt_days / periods[1]          # long-period cutoff (6 d)
    n = half + 1                          # Duchon's n: sigma = sin(pi k / n) / (pi k / n)
    k = np.arange(-half, half + 1)

    def low(fc):
        w = np.where(k == 0, 2 * fc, np.sin(2 * np.pi * fc * k) / (np.pi * np.where(k == 0, 1, k)))
        sig = np.where(k == 0, 1., np.sin(np.pi * k / n) / (np.pi * np.where(k == 0, 1, k) / n))
        return w * sig
    bp = low(fc_hi) - low(fc_lo)
    # Truncation leaves a small DC leak (sum = -2.6e-4 for 121 weights). Removing the mean, spread evenly over the
    # weights, makes the response exactly 0 at zero frequency; the change to the response elsewhere is < 3e-4.
    return bp - bp.mean()


def bandpass_series(z, half=LANCZOS_HALF):
    """z [T, ...] -> filtered values at steps half .. T-half-1 (only full windows inside the series), and their indices"""
    from scipy.ndimage import correlate1d
    w = lanczos_bandpass_weights(half)
    y = correlate1d(z, w, axis=0, mode='constant')
    return y[half:z.shape[0] - half], np.arange(half, z.shape[0] - half)


# ---------------------------------------------------------------- per-year statistics
def year_stats(x, times):
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    if x.shape[1] == 20:
        q5 = q_from_rh(x[:, CI['r500']].astype(np.float64), x[:, CI['t500']].astype(np.float64), 50000.)
        q8 = q_from_rh(x[:, CI['r850']].astype(np.float64), x[:, CI['t850']].astype(np.float64), 85000.)
        x = np.concatenate([x, q5[:, None].astype(np.float32), q8[:, None].astype(np.float32)], 1)
    mon = monthly_index(times)
    out = {'n_steps': np.array(T)}
    mm = np.stack([x[mon == m].astype(np.float64).mean(0) for m in range(12)])
    out['monthly_map'] = mm.astype(np.float32)
    out['monthly_zonal'] = zonal_bands(mm)
    out['monthly_min'] = np.stack([x[mon == m].min(0) for m in range(12)])
    out['monthly_max'] = np.stack([x[mon == m].max(0) for m in range(12)])
    out['monthly_p01'] = np.stack([np.percentile(x[mon == m], 1, axis=0) for m in range(12)]).astype(np.float32)
    out['monthly_p99'] = np.stack([np.percentile(x[mon == m], 99, axis=0) for m in range(12)]).astype(np.float32)
    ph = 2 * np.pi * (np.arange(12) + 0.5) / 12
    mz = out['monthly_zonal']
    out['harm'] = np.stack([(mz * np.cos(ph)[:, None, None]).mean(0) * 2,
                            (mz * np.sin(ph)[:, None, None]).mean(0) * 2], -1)
    gm = np.concatenate([area_mean(x[i:i + 200].astype(np.float64)) for i in range(0, T, 200)])
    out['gmean'] = gm
    out['gstd'] = np.concatenate([np.sqrt(area_mean((x[i:i + 200].astype(np.float64) - gm[i:i + 200, :, None, None]) ** 2))
                                  for i in range(0, T, 200)])
    dry = np.concatenate([area_mean(x[i:i + 200, CI['sp']].astype(np.float64) - G * x[i:i + 200, CI['tcwv']].astype(np.float64))
                          for i in range(0, T, 200)])
    days = np.array([(t - times[0]).total_seconds() / 86400 for t in times])
    out['dry_series'] = dry
    out['dry_slope'] = np.array(np.polyfit(days, dry, 1)[0])
    out['sp_p01'] = np.percentile(x[:, CI['sp']], 1, axis=0).astype(np.float32)
    # seasonal physics maps (unmasked)
    month_of = np.array([t.month for t in times])
    geo_g = np.full((2, 3, 121, 240), np.nan, np.float32)
    geo_a = np.full((2, 3, 121, 240), np.nan, np.float32)
    lapse = np.full((2, 121, 240), np.nan, np.float32)
    hyps2 = np.full((2, 121, 240), np.nan, np.float32)
    levs = [('u1000', 'v1000', 'z1000'), ('u850', 'v850', 'z850'), ('u500', 'v500', 'z500')]
    for si, s in enumerate(('DJF', 'JJA')):
        idx = np.where(np.isin(month_of, SEASONS[s]))[0]
        if len(idx) == 0:
            continue
        for li, (cu, cv, cz) in enumerate(levs):
            sg = np.zeros((121, 240))
            sa = np.zeros((121, 240))
            for j in range(0, len(idx), 120):
                ii = idx[j:j + 120]
                ug, vg = geostrophic(x[ii, CI[cz]].astype(np.float64))
                sg += np.hypot(ug, vg).sum(0)
                sa += np.hypot(x[ii, CI[cu]] - ug, x[ii, CI[cv]] - vg).sum(0)
            geo_g[si, li], geo_a[si, li] = sg / len(idx), sa / len(idx)
        xs = {c: x[idx, CI[c]].astype(np.float64) for c in ('z500', 'z850', 't500', 't850', 'q500', 'q850')}
        dz_km = (xs['z500'] - xs['z850']) / G / 1000.
        lapse[si] = ((xs['t850'] - xs['t500']) / dz_km).mean(0)
        tv5 = xs['t500'] * (1 + 0.608 * xs['q500'])
        tv8 = xs['t850'] * (1 + 0.608 * xs['q850'])
        res = (xs['z500'] - xs['z850']) - RD * 0.5 * (tv5 + tv8) * np.log(850. / 500.)
        hyps2[si] = (res ** 2).mean(0)
    out['geo_g_map'], out['geo_a_map'], out['lapse_map'], out['hyps2_map'] = geo_g, geo_a, lapse, hyps2
    # storm track: band-pass z500 height on the series, season variance from valid (full-window) steps
    zh = x[:, CI['z500']].astype(np.float64) / G
    y, valid = bandpass_series(zh)
    storm = np.full((2, 121, 240), np.nan, np.float32)
    for si, s in enumerate(('DJF', 'JJA')):
        sel = np.isin(month_of[valid], SEASONS[s])
        if sel.any():
            storm[si] = (y[sel] ** 2).mean(0)
    out['storm_var_map'] = storm
    return out


# ---------------------------------------------------------------- deferred masking (after all ERA5 years exist)
def merged_mask_p01(sp_p01_years):
    """merged mask input: per-gridpoint minimum of the yearly sp 1st percentiles (conservative)"""
    return np.min(np.stack(sp_p01_years), 0)


def masked_physics(st, sp_p1, min_points=50):
    """F6, F7, F8 from the unmasked season maps of one year:
       geo_ratio [2 hemis, 3 levels, 2 seasons] = sum(w m a) / sum(w m g) over 30-70 deg of that hemisphere
       lapse [6 bands, 2 seasons] = area mean over above-ground (850 hPa) points of the band
       hyps_rms [6, 2] = sqrt(area mean of hyps2) over the same points
       units with fewer than min_points gridpoints are NaN (dropped from the frozen list)"""
    geo = np.full((2, 3, 2), np.nan)
    lapse = np.full((6, 2), np.nan)
    hyps = np.full((6, 2), np.nan)
    hem = [band_weights(70, 30), band_weights(-30, -70)]
    for li, p in enumerate((1000, 850, 500)):
        m = above_ground(sp_p1, p)
        for h in range(2):
            mm = m & (hem[h] > 0)[:, None]
            if mm.sum() < min_points:
                continue
            w = hem[h][:, None] * mm
            for si in range(2):
                a, g = st['geo_a_map'][si, li], st['geo_g_map'][si, li]
                geo[h, li, si] = np.nansum(w * a) / np.nansum(w * g)
    m850 = above_ground(sp_p1, 850)
    for b, bw in enumerate(BAND_W):
        mm = m850 & (bw > 0)[:, None]
        if mm.sum() < min_points:
            continue
        w = bw[:, None] * mm
        for si in range(2):
            lapse[b, si] = np.nansum(w * st['lapse_map'][si]) / w.sum()
            hyps[b, si] = np.sqrt(np.nansum(w * st['hyps2_map'][si]) / w.sum())
    return geo, lapse, hyps


def storm_track(st):
    """F10: log of the area-mean band-pass z500 variance in each region, [2 regions, 2 seasons]"""
    out = np.full((2, 2), np.nan)
    for r, (name, ((la0, la1), (lo0, lo1))) in enumerate(STORM_REGIONS.items()):
        rw = band_weights(la1, la0)
        lonm = (LON >= lo0) & (LON <= lo1)
        mask = (rw > 0)[:, None] & lonm[None, :]
        for si in range(2):
            out[r, si] = np.log(area_mean(st['storm_var_map'][si], roww=rw, mask=mask))
    return out


def save_year(path, st):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in st.items()})
