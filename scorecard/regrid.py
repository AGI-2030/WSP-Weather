"""0.25 deg (720 x 1440, model output) -> 1.5 deg (121 x 240, with poles) first-order conservative regridding.

Numpy port of WeatherBench 2 regridding.ConservativeRegridder (weatherbench2/regridding.py):
  * latitude: cell bounds are the midpoints between centres with +/-90 at the ends (include_poles=True for both
    grids); overlap area = sin(upper) - sin(lower); weights = overlap / row sum (rows sum to 1)
  * longitude: periodic, cell bounds are midpoints between neighbours (mod 360); weights = overlap length / row sum
  * result = lon_weights x field x lat_weights^T (separable), as WB2 _mean
The model grid has 720 rows (90 .. -89.75; FourCastNet drops the -90 row), so the source is completed with a copy of the
-89.75 row at -90 before regridding (with_south_pole): this keeps WB2's "source includes poles" convention and changes
only the southernmost 1.5 deg cell. ERA5 1.5 deg data come from WB2's own regridding of the 721-row field, so the two
sides use the same weights except for that one source row.
"""
import numpy as np

LAT25 = np.linspace(90, -90, 721)
LON25 = np.arange(1440) * 0.25
LAT15 = np.linspace(90, -90, 121)
LON15 = np.arange(240) * 1.5


def _lat_bounds_asc(x):
    return np.concatenate([[-90.], (x[:-1] + x[1:]) / 2, [90.]])


def lat_weights(src, dst):
    """src, dst ascending latitude centres (deg) -> [n_dst, n_src], rows sum to 1 (WB2 _conservative_latitude_weights)"""
    sb, tb = _lat_bounds_asc(src), _lat_bounds_asc(dst)
    upper = np.minimum(tb[1:, None], sb[None, 1:])
    lower = np.maximum(tb[:-1, None], sb[None, :-1])
    ov = (upper > lower) * (np.sin(np.deg2rad(upper)) - np.sin(np.deg2rad(lower)))
    return ov / ov.sum(1, keepdims=True)


def _lon_bounds(x):
    x = x % 360
    up = (x + np.roll(x, -1) + 360 * (np.roll(x, -1) < x)) / 2
    lo = (x + np.roll(x, 1) - 360 * (np.roll(x, 1) > x)) / 2
    return lo, up


def lon_weights(src, dst):
    """periodic longitude overlap weights [n_dst, n_src], rows sum to 1 (WB2 _conservative_longitude_weights)"""
    slo, sup = _lon_bounds(src)
    tlo, tup = _lon_bounds(dst)
    ov = np.zeros((len(dst), len(src)))
    for shift in (-360., 0., 360.):
        ov += np.maximum(np.minimum(tup[:, None], sup[None, :] + shift) - np.maximum(tlo[:, None], slo[None, :] + shift), 0)
    return ov / ov.sum(1, keepdims=True)


LAT_W = lat_weights(LAT25[::-1], LAT15[::-1])[::-1, ::-1]        # in north->south order, [121, 721]
LON_W = lon_weights(LON25, LON15)                                # [240, 1440]


def with_south_pole(f):
    """[..., 720, 1440] (90 .. -89.75) -> [..., 721, 1440] by repeating the last row at -90"""
    return np.concatenate([f, f[..., -1:, :]], axis=-2)


def to_1p5(f):
    """model field [..., 720 or 721, 1440] -> [..., 121, 240]"""
    f = np.asarray(f, dtype=np.float64)
    if f.shape[-2] == 720:
        f = with_south_pole(f)
    return np.einsum('ab,...bd,cd->...ac', LAT_W, f, LON_W, optimize=True)
