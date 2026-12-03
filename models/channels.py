"""Channel tables for Pangu-Weather (6 h) and SFNO (sfno_73ch_small): how the model state is laid out, where each
channel comes from in the raw ERA5 chunks (weather/ic13_2016), and how the 22 scorecard channels are obtained from it.

WRITTEN BEFORE ANY MODEL OUTPUT WAS PRODUCED OR READ. Sources, all documentation:
  Pangu  official README of 198808xc/Pangu-Weather (commit 72bdd99): "input_surface.npy ... (4,721,1440) ... MSLP, U10,
         V10, T2M in the exact order"; "input_upper.npy ... (5,13,721,1440) ... Z, Q, T, U and V in the exact order ...
         13 pressure levels (1000hPa, 925hPa, 850hPa, 700hPa, 600hPa, 500hPa, 400hPa, 300hPa, 250hPa, 200hPa, 150hPa,
         100hPa and 50hPa in the exact order)"; latitude [90, -90], longitude [0, 359.75], 0.25 deg; "Z represents
         geopotential, not geopotential height"; float32; "the data format is exactly the same as the .nc file download
         from the ERA5 official website" (so ERA5 units, no normalization by the caller: it is inside the ONNX graph).
  SFNO   NGC model card of nvidia/modulus/sfno_73ch_small@0.1.0 (surface variables "u10m, v10m, u100m, v100m, t2m, sp,
         msl, tcwv", then u, v, t, z, q at 13 levels) and the VARIABLES list of earth2studio/models/px/sfno.py
         (0.12.1), which fixes the order: 8 surface channels, then u, v, z, t, q, each at 50 ... 1000 hPa (ascending
         pressure); input grid lat 90 -> -90 (721 rows, both poles), lon 0 -> 359.75; physical units, the wrapper
         normalizes with the package's global_means / global_stds (normalized_data=False).
         The package's config.json (channel_names) is checked against this table when the weights are loaded.
  Scorecard channels: waterlevel/stats.py CH (22 channels). RH: the ERA5 side's formula (waterlevel/fetch_year.rh_ifs,
         which is the inverse of waterlevel/stats.q_from_rh and uses waterlevel/stats.esat_mixed).

State convention of the adapters (wx_models.py): float32 torch tensor [B, C, 721, 1440], PHYSICAL (ERA5) units, rows
90N -> 90S (both poles), columns 0 -> 359.75 E. (FourCastNet v0's state is normalized and has 720 rows; here the
models' own interfaces take physical fields with 721 rows, so the state is kept that way.)
"""
import sys
from pathlib import Path

import numpy as np

# waterlevel/stats.py or waterlevel/code/stats.py (same file; read-only use: CH and esat_mixed)
_WL = Path(__file__).resolve().parent.parent / 'waterlevel'
WL_DIR = _WL if (_WL / 'stats.py').exists() else _WL / 'code'
sys.path.insert(0, str(WL_DIR))
import stats as WL  # noqa: E402

SCORECARD = list(WL.CH)                     # the 22 scorecard channels, in order
# level order of the WB2 13-level store (index along the 'level' axis of a raw chunk); checked in ic13.verify_axes()
WB2_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
WB2_VAR = {'z': 'geopotential', 'q': 'specific_humidity', 't': 'temperature', 'u': 'u_component_of_wind',
           'v': 'v_component_of_wind', 'msl': 'mean_sea_level_pressure', 'u10': '10m_u_component_of_wind',
           'v10': '10m_v_component_of_wind', 't2m': '2m_temperature', 'sp': 'surface_pressure',
           'tcwv': 'total_column_water_vapour'}
# 100 m winds are written u100m / v100m: 'u100' is u at 100 hPa (a first draft of this table used 'u100' for both;
# corrected before any model output existed)
ARCO_VAR = {'u100m': '100m_u_component_of_wind', 'v100m': '100m_v_component_of_wind'}
UNITS = {'z': 'm2 s-2 (geopotential)', 'q': 'kg kg-1', 't': 'K', 'u': 'm s-1', 'v': 'm s-1', 'msl': 'Pa', 'sp': 'Pa',
         'u10': 'm s-1', 'v10': 'm s-1', 'u100m': 'm s-1', 'v100m': 'm s-1', 't2m': 'K', 'tcwv': 'kg m-2', 'r': '%'}

# ------------------------------------------------------------------ Pangu-Weather
# ONNX inputs: 'input' [5, 13, 721, 1440] (Z, Q, T, U, V; levels 1000 -> 50) and 'input_surface' [4, 721, 1440]
# (MSLP, U10, V10, T2M). The adapter state is the two concatenated: 65 upper channels (variable-major, level-minor),
# then the 4 surface channels. This is also Earth2Studio's variable order for Pangu.
PANGU_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PANGU_UPPER = ['z', 'q', 't', 'u', 'v']
PANGU_SURFACE = ['msl', 'u10', 'v10', 't2m']
PANGU_CH = [f'{v}{p}' for v in PANGU_UPPER for p in PANGU_LEVELS] + PANGU_SURFACE       # 69 names

# ------------------------------------------------------------------ SFNO (sfno_73ch_small)
SFNO_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
SFNO_SURFACE = ['u10', 'v10', 'u100m', 'v100m', 't2m', 'sp', 'msl', 'tcwv']
SFNO_UPPER = ['u', 'v', 'z', 't', 'q']
SFNO_CH = SFNO_SURFACE + [f'{v}{p}' for v in SFNO_UPPER for p in SFNO_LEVELS]           # 73 names
# the same list in Earth2Studio / makani spelling (surface winds carry an 'm'); used to check config.json
SFNO_CH_E2S = [{'u10': 'u10m', 'v10': 'v10m'}.get(c, c) for c in SFNO_CH]


def source_of(name):
    """state channel name -> (store, variable, level index in the raw chunk or None)"""
    if name in ARCO_VAR:
        return 'arco', ARCO_VAR[name], None
    if name in WB2_VAR:
        return 'wb2', WB2_VAR[name], None
    v, p = name[0], int(name[1:])
    return 'wb2', WB2_VAR[v], WB2_LEVELS.index(p)


# ------------------------------------------------------------------ model state -> scorecard channels
# scorecard channel -> ('copy', state channel) | ('rh', t channel, q channel, pressure in Pa) | None (not available)
def _scorecard_map(have):
    m = {}
    for c in SCORECARD:
        if c[0] == 'r' and c[1:].isdigit():
            p = int(c[1:])
            m[c] = ('rh', f't{p}', f'q{p}', p * 100.)
        elif c in have:
            m[c] = ('copy', c)
        else:
            m[c] = None
    return m


PANGU_TO_SCORECARD = _scorecard_map(set(PANGU_CH))
SFNO_TO_SCORECARD = _scorecard_map(set(SFNO_CH))
# applicability lists (fixed here, before any model output was read)
PANGU_APPLICABLE = [c for c in SCORECARD if PANGU_TO_SCORECARD[c] is not None]
PANGU_NOT_APPLICABLE = [c for c in SCORECARD if PANGU_TO_SCORECARD[c] is None]          # ['sp', 'tcwv']
SFNO_APPLICABLE = [c for c in SCORECARD if SFNO_TO_SCORECARD[c] is not None]
SFNO_NOT_APPLICABLE = [c for c in SCORECARD if SFNO_TO_SCORECARD[c] is None]            # []
assert PANGU_NOT_APPLICABLE == ['sp', 'tcwv'] and SFNO_NOT_APPLICABLE == []
assert len(PANGU_CH) == len(set(PANGU_CH)) == 69 and len(SFNO_CH) == len(set(SFNO_CH)) == 73

EPS = 0.621981


def rh_ifs(T, q, p_pa):
    """relative humidity in percent, IFS mixed-phase definition: identical to waterlevel/fetch_year.rh_ifs (the ERA5
    side of the scorecard), with the saturation pressure taken from waterlevel/stats.esat_mixed. Works on numpy arrays
    (float64 recommended). No clipping: negative q gives negative RH, values above 100 are kept."""
    e = p_pa * q / (EPS + (1 - EPS) * q)
    return 100. * e / WL.esat_mixed(T)


def table(model):
    """rows of (scorecard channel, how, source state channels) for the README"""
    m, ch = (PANGU_TO_SCORECARD, PANGU_CH) if model == 'pangu6' else (SFNO_TO_SCORECARD, SFNO_CH)
    rows = []
    for c in SCORECARD:
        r = m[c]
        if r is None:
            rows.append((c, 'not available', ''))
        elif r[0] == 'copy':
            rows.append((c, 'copy', f'{r[1]} (state index {ch.index(r[1])})'))
        else:
            rows.append((c, f'rh_ifs(T, q, {int(r[3])} Pa)', f'{r[1]} ({ch.index(r[1])}), {r[2]} ({ch.index(r[2])})'))
    return rows


if __name__ == '__main__':
    for mdl, ch in (('pangu6', PANGU_CH), ('sfno', SFNO_CH)):
        print(mdl, len(ch), 'state channels')
        print('  ', ' '.join(f'{i}:{c}' for i, c in enumerate(ch)))
        for row in table(mdl):
            print('   %-6s %-28s %s' % row)
    # the RH formula inverts waterlevel/stats.q_from_rh
    T = np.linspace(200, 310, 111)
    q = np.linspace(1e-6, 2e-2, 111)
    for p in (50000., 85000.):
        assert np.allclose(WL.q_from_rh(rh_ifs(T, q, p), T, p), q, rtol=1e-12, atol=0)
    print('rh_ifs is the exact inverse of waterlevel/stats.q_from_rh: ok')
