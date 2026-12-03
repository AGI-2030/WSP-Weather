"""Gate-2 short-range skill, WeatherBench 2 definitions (Rasp et al. 2024, JAMES 16, e2023MS004019, Eqs. 1, 2, 4, 5;
and weatherbench2/metrics.py MSE and ACC).

  w(i)  = (sin theta_u - sin theta_l) / mean(...)        exact cell-area latitude weights (stats.W), 1.5 deg grid
  RMSE  = sqrt( (1/T) sum_t (1/(I J)) sum_ij w(i) (f - o)^2 )        time mean INSIDE the square root (WB2 Eq. 2)
  ACC_t = sum w f' o' / sqrt( sum w f'^2  sum w o'^2 ),  f' = f - c, o' = o - c (uncentred; c = climatology at the
          VALID time: day of year + hour, WB2 ERA5 1990-2017 6-hourly climatology regridded to 1.5 deg)
  ACC   = (1/T) sum_t ACC_t                                            (per-init then time mean, WB2 metrics.ACC)
Arrays: [T, 121, 240] (one variable, one lead time, T initialisations).
"""
import numpy as np

import stats as S


def _w():
    return S.W[:, None]


def rmse(f, o):
    w = _w()
    mse_t = ((np.asarray(f, np.float64) - o) ** 2 * w).mean((-2, -1))
    return float(np.sqrt(mse_t.mean()))


def acc(f, o, c):
    w = _w()
    fa = np.asarray(f, np.float64) - c
    oa = np.asarray(o, np.float64) - c
    acc_t = (w * fa * oa).sum((-2, -1)) / np.sqrt((w * fa ** 2).sum((-2, -1)) * (w * oa ** 2).sum((-2, -1)))
    return float(acc_t.mean())


def mse_per_init(f, o):
    """[T] per-initialisation weighted MSE (for the moving-block bootstrap of the RMSE ratio)"""
    w = _w()
    return ((np.asarray(f, np.float64) - o) ** 2 * w).mean((-2, -1))
