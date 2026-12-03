"""Decode the raw ERA5 chunks in weather/ic13_2016 (written by fetch_ic13.py) and assemble model states.

  use(name)                     switch to another directory of the same layout (weather/ic13_2019, ic13_2020,
                                ic13_dev1718; written by fetch_ic13_sets.py). Default: ic13_2016.
  verify_axes()                 check the stores' coordinate arrays against what the code assumes (run once; smoke.py runs it)
  raw(var, t, store, sub)       one decoded chunk: [13, 721, 1440] or [721, 1440] float32, rows 90N -> 90S
  state(channels, t, sub='')    [C, 721, 1440] float32 in the given channel order (names as in channels.py), ERA5 units
  static(name)                  'geopotential_at_surface' | 'land_sea_mask'  [721, 1440]

Both stores are ERA5 on the same 0.25 deg grid. Every array returned here is 90N -> 90S, 0 -> 359.75 E. The orientation
is read from each store's latitude coordinate, not assumed (see _flip()); measured: both the WB2 0.25 deg
store and the ARCO store are already 90 -> -90 (WB2's 1.5 deg store, by contrast, is ascending).

Guards: a field is decoded only for a valid time that is
listed in the directory's MANIFEST.json, and never for NO_DECODE_YEARS (2022, the final scoring year: its chunks are on
disk in weather/ic13_2022 for the final scoring only; they may be downloaded and checksummed, not decoded).
"""
import datetime as dt
import json
import os
from pathlib import Path

import numcodecs
import numpy as np

import channels as CHN
from fetch_ic13 import ARCO_T0, WB2_T0, arco_idx, wb2_idx

ROOT = Path(os.environ.get('LLMA_ROOT', Path(__file__).resolve().parent.parent))
IC = ROOT / 'weather' / 'ic13_2016'
NO_DECODE_YEARS = {2022}
_BLOSC = numcodecs.Blosc()
_CACHE = {}


def use(name):
    """decode from another directory: a name under weather/ (e.g. 'ic13_dev1718') or an absolute path"""
    global IC
    p = Path(name)
    IC = p if p.is_absolute() else ROOT / 'weather' / name
    _CACHE.clear()
    return IC


def manifest_times():
    """{valid time 'YYYYmmddHH': set of sub-directories that hold chunks of it}, from MANIFEST.json"""
    if 'times' not in _CACHE:
        out = {}
        for f in json.loads((IC / 'MANIFEST.json').read_text())['files']:
            out.setdefault(f['time'], set()).add(f['sub'])
        _CACHE['times'] = out
    return _CACHE['times']


def _dec(path, dtype, shape):
    return np.frombuffer(_BLOSC.decode(Path(path).read_bytes()), dtype=dtype).reshape(shape)


def coords():
    """coordinate arrays of both stores, decoded from meta/"""
    if 'coords' not in _CACHE:
        m = IC / 'meta'
        c = {'wb2_lat': _dec(m / 'wb2.latitude__0', '<f4', (721,)), 'wb2_lon': _dec(m / 'wb2.longitude__0', '<f4', (1440,)),
             'wb2_level': _dec(m / 'wb2.level__0', '<i8', (13,)),
             'arco_lat': _dec(m / 'arco.latitude__0', '<f4', (721,)), 'arco_lon': _dec(m / 'arco.longitude__0', '<f4', (1440,))}
        _CACHE['coords'] = c
    return _CACHE['coords']


def _flip(store):
    """True if the store's latitude is ascending (then rows are reversed to get 90N -> 90S)"""
    lat = coords()[f'{store}_lat']
    return bool(lat[0] < lat[-1])


def verify_axes():
    """assert everything the assembly relies on; returns a dict for the log"""
    c = coords()
    out = {}
    for s in ('wb2', 'arco'):
        lat = c[f'{s}_lat'][::-1] if _flip(s) else c[f'{s}_lat']
        assert np.allclose(lat, np.linspace(90, -90, 721)), s
        assert np.allclose(c[f'{s}_lon'], np.arange(1440) * 0.25), s
        out[f'{s}_latitude_ascending_in_store'] = _flip(s)
    assert list(c['wb2_level']) == CHN.WB2_LEVELS, c['wb2_level']
    m = IC / 'meta'
    # time axes: WB2 "hours since 1959-01-01", 6-hourly; ARCO "hours since 1900-01-01", hourly. Every valid time in
    # the manifest is looked up in the stores' own time coordinates (the chunks that hold it are in meta/).
    zm = json.loads((m / 'wb2.zmetadata').read_text())['metadata']
    assert zm['time/.zattrs']['units'] == 'hours since 1959-01-01', zm['time/.zattrs']
    n_per, n_tot = zm['time/.zarray']['chunks'][0], zm['time/.zarray']['shape'][0]
    ta = json.loads((m / 'arco.time.zarray').read_text())
    assert json.loads((m / 'arco.time.zattrs').read_text())['units'] == 'hours since 1900-01-01 00:00:00'
    ca, na = ta['chunks'][0], ta['shape'][0]
    tc = {}

    def tchunk(store, k, per, tot):
        if (store, k) not in tc:
            f = m / f'{store}.time__{k}'
            assert f.exists(), f'{f} missing (fetch it: time/{k})'
            tc[store, k] = _dec(f, '<i8', (min(per, tot - k * per),))
        return tc[store, k]
    n_arco = 0
    for s, subs in sorted(manifest_times().items()):
        t = dt.datetime.strptime(s, '%Y%m%d%H')
        i = wb2_idx(t)
        tv = tchunk('wb2', i // n_per, n_per, n_tot)
        assert WB2_T0 + dt.timedelta(hours=int(tv[i % n_per])) == t, (t, tv[i % n_per])
        if any(x.endswith('arco') for x in subs):
            j = arco_idx(t)
            av = tchunk('arco', j // ca, ca, na)
            assert ARCO_T0 + dt.timedelta(hours=int(av[j % ca])) == t, (t, av[j % ca])
            n_arco += 1
    for v in list(CHN.WB2_VAR.values()):
        a, at = zm[v + '/.zarray'], zm[v + '/.zattrs']
        want = ['time', 'level', 'latitude', 'longitude'] if len(a['shape']) == 4 else ['time', 'latitude', 'longitude']
        assert at['_ARRAY_DIMENSIONS'] == want and a['dtype'] == '<f4' and a['chunks'][0] == 1, (v, a, at)
    out['wb2_units'] = {k: zm[v + '/.zattrs'].get('units') for k, v in CHN.WB2_VAR.items()}
    for v in CHN.ARCO_VAR.values():
        a, at = json.loads((m / f'arco.{v}.zarray').read_text()), json.loads((m / f'arco.{v}.zattrs').read_text())
        assert at['_ARRAY_DIMENSIONS'] == ['time', 'latitude', 'longitude'] and a['dtype'] == '<f4' and a['chunks'] == [1, 721, 1440]
        out.setdefault('arco_units', {})[v] = at.get('units')
    out['times_checked'] = len(manifest_times())
    out['times_checked_arco'] = n_arco
    out['directory'] = IC.name
    return out


def raw(var, t, store='wb2', sub=''):
    """one decoded chunk at valid time t, rows 90N -> 90S. sub='' for initial conditions, 'truth' for the smoke-test
    truth chunks"""
    if t.year in NO_DECODE_YEARS:
        raise PermissionError(f'{t:%Y}: chunks of the final scoring year are not decoded (see the module docstring)')
    assert f'{t:%Y%m%d%H}' in manifest_times(), f'{t} is not in {IC.name}/MANIFEST.json'
    if store == 'wb2':
        nd = 4 if var in ('geopotential', 'specific_humidity', 'temperature', 'u_component_of_wind', 'v_component_of_wind') else 3
        key = f'{wb2_idx(t)}.0.0.0' if nd == 4 else f'{wb2_idx(t)}.0.0'
        shape = (13, 721, 1440) if nd == 4 else (721, 1440)
    else:
        key, shape = f'{arco_idx(t)}.0.0', (721, 1440)
    f = IC / sub / store / f'{var}__{key}'
    if not f.exists() and sub == '':
        f = IC / 'truth' / store / f'{var}__{key}'
    a = _dec(f, '<f4', shape)
    return a[..., ::-1, :] if _flip(store) else a


def state(chs, t, sub=''):
    """[C, 721, 1440] float32, channels in the order of chs"""
    out = np.empty((len(chs), 721, 1440), np.float32)
    cache = {}
    for i, name in enumerate(chs):
        store, var, li = CHN.source_of(name)
        if (store, var) not in cache:
            cache[store, var] = raw(var, t, store, sub)
        out[i] = cache[store, var] if li is None else cache[store, var][li]
    return out


def static(name):
    """time-independent WB2 field (meta/wb2.<name>__0.0), rows 90N -> 90S"""
    a = _dec(IC / 'meta' / f'wb2.{name}__0.0', '<f4', (721, 1440))
    return a[::-1] if _flip('wb2') else a


# ------------------------------------------------------------------ area weights on the 721-row grid
def cell_weights():
    """relative cell area per row of the 0.25 deg grid with poles (same construction as waterlevel/stats.py: bounds at
    the midpoints, +/-90 at the ends), normalized to mean 1"""
    lat = np.linspace(90, -90, 721)
    b = np.concatenate([[90.], (lat[:-1] + lat[1:]) / 2, [-90.]])
    w = np.sin(np.deg2rad(b[:-1])) - np.sin(np.deg2rad(b[1:]))
    return w / w.mean()


def wrmse(a, b):
    """latitude-weighted RMSE over the last two axes"""
    w = cell_weights()[:, None]
    return np.sqrt(((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2 * w).mean((-2, -1)))


def wmean(a):
    return (np.asarray(a, np.float64) * cell_weights()[:, None]).mean((-2, -1))
