"""SFNO Struct-GD / Adapter-GD ablations: shared pieces (model with modules, data, physical quantities).

Code base: an SFNO anneal export tree (written by anneal/export.py) is LLMA_ROOT, so the model, its adapter, the
module hooks and the scorecard helpers are the same code the WSP run measured with. Data of any year come from the
project's weather/ directory. All locations are read from paths.json beside this file (copy paths.example.json).

Years: development = 2017 + 2018 (as the WSP runs), final scoring = 2020. Nothing here reads 2016, 2019, 2021 or 2022.

Physical quantities, all on the 1.5 deg scorecard grid unless said (same grid, weights and differences as
scorecard/stats.py):
  a1      3 <t2m sin(lat)>  (K)       the north-minus-south temperature difference of the seasonal mode
  hmsl    3 <msl sin(lat)>  (Pa)      the same projection of mean-sea-level pressure (the side effect WSP found)
  ageo    u - u_g(z), v - v_g(z) at 500 and 850 hPa (stats.geostrophic), over 30-70 deg of each hemisphere
  KE      zonal kinetic-energy spectrum of u500, v500 on the 0.25 deg model grid, 30-60 N (spectra.py), bands
          1-9, 10-39, 40-89, 90+; ERA5 = the 1990-2015 monthly climatology of spectra_ref (15th, 00Z)
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PATHS = HERE / 'paths.json'
if not _PATHS.exists():
    raise SystemExit(f'{_PATHS} not found: copy {HERE / "paths.example.json"} to {_PATHS} and fill in your paths')
P = json.loads(_PATHS.read_text())
TREE = Path(P['tree'])
PROJ = Path(P['project'])
os.environ['LLMA_ROOT'] = str(TREE)
os.environ.setdefault('ANNEAL_MODEL', 'sfno')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('EARTH2STUDIO_CACHE', P.get('earth2studio_cache', '/tmp/earth2studio-cache'))
sys.path[:0] = [str(TREE / 'anneal'), str(TREE / 'models'), str(TREE / 'waterlevel' / 'code' / 'modelside'),
                str(TREE / 'waterlevel' / 'code')]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import model_base as MB  # noqa: E402
import stats as S  # noqa: E402

H6 = dt.timedelta(hours=6)
DEV_YEARS = (2017, 2018)
TEST_YEARS = (2020,)
FORBIDDEN_YEARS = {2016, 2019, 2021, 2022}
GATE2 = ['z500', 'z850', 't500', 't850', 'q500', 'u500', 'v500', 't2m', 'u10', 'v10']
READ = GATE2 + ['msl']
CH = list(S.CH)
LAT15 = S.LAT
SIN15 = np.sin(np.deg2rad(LAT15))
W15 = S.CELL / S.CELL.sum() / 240.0                      # per-cell area weight, sums to 1 over the globe
BANDS = {'1-9': (1, 9), '10-39': (10, 39), '40-89': (40, 89), '90+': (90, 720)}
HEMI = {'NH': (70, 30), 'SH': (-30, -70)}


def tstr(t):
    return f'{t:%Y%m%d%H}'


def tparse(s):
    return s if isinstance(s, dt.datetime) else dt.datetime.strptime(str(s), '%Y%m%d%H')


# ---------------------------------------------------------------- initial states of any allowed year
class States:
    """ERA5 0.25 deg states [1, 73, 721, 1440] from the ic13 directories named in paths.json"""

    def __init__(self, A):
        self.A = A
        self.where = {}
        for d in P['ic_dirs']:
            dd = PROJ / 'weather' / d['ic']
            if not (dd / 'MANIFEST.json').exists():
                continue
            for f in json.loads((dd / 'MANIFEST.json').read_text())['files']:
                if f['sub'] == 'wb2':
                    self.where.setdefault(f['time'], (str(dd), str(PROJ / 'weather' / d['w100'])))
        bad = {t for t in self.where if int(t[:4]) in FORBIDDEN_YEARS}
        for t in bad:
            del self.where[t]

    def times(self, years=None):
        out = sorted(tparse(t) for t in self.where)
        return [t for t in out if years is None or t.year in years]

    def __call__(self, t):
        t = tparse(t)
        assert t.year not in FORBIDDEN_YEARS
        ic, w = self.where[tstr(t)]
        os.environ['ANNEAL_IC'], os.environ['ANNEAL_W100'] = ic, w
        return self.A.state(t)


# ---------------------------------------------------------------- ERA5 on the 1.5 deg grid
class Era15:
    def __init__(self, dev):
        self.dev, self.f = dev, {}

    def row(self, t):
        t = tparse(t)
        assert t.year not in FORBIDDEN_YEARS, t
        if t.year not in self.f:
            self.f[t.year] = np.load(PROJ / 'waterlevel' / 'era5_1p5' / f'era5_1p5_{t.year}.npy', mmap_mode='r')
        i = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        return self.f[t.year][i]

    def get(self, t, chans):
        r = self.row(t)
        return torch.from_numpy(np.asarray(r[[CH.index(c) for c in chans]], np.float32)).to(self.dev).double()


def ke_clim():
    """[12, 4] ERA5 monthly NH 30-60N 500 hPa KE per band (1990-2015 mean of spectra_ref); and SH"""
    import spectra as SP
    out = {}
    for h in ('NH', 'SH'):
        E = np.mean([np.load(PROJ / 'waterlevel' / 'spectra_ref' / f'spec_era5_{y}.npz')[f'{h}_500'] for y in range(1990, 2016)], 0)
        out[h] = np.stack([E[:, a:b + 1].sum(-1) for a, b in BANDS.values()], -1)
    return out


# ---------------------------------------------------------------- the physics, in torch (differentiable)
class Phys:
    def __init__(self, A, dev):
        import runner as RN
        self.dev = dev
        self.chi = {c: i for i, c in enumerate(A.channels)}
        self.rg = RN.Regrid(np.asarray(A.lat, float), np.arange(1440) * 0.25, dev)
        self.w = torch.tensor(W15, dtype=torch.float64, device=dev)[:, None]          # [121, 1]
        self.s = torch.tensor(SIN15, dtype=torch.float64, device=dev)[:, None]
        self.hw = {h: torch.tensor(S.band_weights(*b), dtype=torch.float64, device=dev)[:, None] for h, b in HEMI.items()}
        f = 2 * S.OMEGA * np.sin(np.deg2rad(LAT15))
        f[np.abs(LAT15) < 1.0] = 1e30          # stats.py sets NaN there; every use here is 30-70 deg, and NaN would poison gradients
        self.f = torch.tensor(f, dtype=torch.float64, device=dev)[:, None]
        self.dl = torch.tensor(np.deg2rad(1.5) * S.A_EARTH * np.cos(np.deg2rad(LAT15)), dtype=torch.float64, device=dev)[:, None]
        self.dy = np.deg2rad(1.5) * S.A_EARTH
        lat25 = np.asarray(A.lat, float)
        m = (lat25 >= 30) & (lat25 <= 60)
        ms = (lat25 >= -60) & (lat25 <= -30)
        self.k_rows = {'NH': torch.tensor(np.where(m)[0], device=dev), 'SH': torch.tensor(np.where(ms)[0], device=dev)}
        self.k_w = {h: torch.tensor(np.cos(np.deg2rad(lat25[r.cpu().numpy()])), dtype=torch.float64, device=dev) for h, r in self.k_rows.items()}
        c = torch.full((721,), 2.0, dtype=torch.float64, device=dev)
        c[0] = c[-1] = 1.0
        self.k_c = c

    def to15(self, y, chans):
        """state [1, C, 721, 1440] -> [len(chans), 121, 240] float64"""
        return self.rg(y[:, [self.chi[c] for c in chans]].float()).double()[0]

    def gmean(self, f):
        return (f * self.w).sum((-2, -1))

    def proj(self, f):
        """3 <f sin(lat)>"""
        return 3.0 * (f * self.w * self.s).sum((-2, -1))

    def ddx(self, f):
        out = (torch.roll(f, -1, -1) - torch.roll(f, 1, -1)) / (2 * self.dl)
        out = out.clone()
        out[..., [0, -1], :] = 0.0
        return out

    def ddy(self, f):
        out = torch.empty_like(f)
        out[..., 1:-1, :] = (f[..., :-2, :] - f[..., 2:, :]) / (2 * self.dy)
        out[..., 0, :] = (f[..., 0, :] - f[..., 1, :]) / self.dy
        out[..., -1, :] = (f[..., -2, :] - f[..., -1, :]) / self.dy
        return out

    def ageo(self, u, v, z):
        """ageostrophic (u_a, v_a) on the 1.5 deg grid; NaN rows near the equator"""
        ug, vg = -self.ddy(z) / self.f, self.ddx(z) / self.f
        return u - ug, v - vg

    def hmean(self, f, h):
        """area mean over 30-70 deg of hemisphere h"""
        w = self.hw[h]
        return (f * w).sum((-2, -1)) / (w.sum() * f.shape[-1])

    def ke_bands(self, y, h='NH'):
        """state [1, C, 721, 1440] -> [4] KE of u500, v500 per band, 30-60 deg of hemisphere h, 0.25 deg"""
        r = self.k_rows[h]
        u = y[0, self.chi['u500']][r].double()
        v = y[0, self.chi['v500']][r].double()
        uh = torch.fft.rfft(u, dim=-1) / 1440
        vh = torch.fft.rfft(v, dim=-1) / 1440
        E = 0.5 * self.k_c * (uh.abs() ** 2 + vh.abs() ** 2)
        E = (E * self.k_w[h][:, None]).sum(0) / self.k_w[h].sum()
        return torch.stack([E[a:b + 1].sum() for a, b in BANDS.values()])


# ---------------------------------------------------------------- the model with modules
def load_model(dev='cuda:0'):
    import adapters
    A = adapters.get('sfno')
    A.load(dev)
    A.m.tf32 = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    for q in A.net.parameters():
        q.requires_grad_(False)
    return A


class Modules:
    """modules attached at their sites exactly as model_base.apply attaches them (h + g(h, p, info), in list order).
    Parameters given as torch.nn.Parameter stay trainable; the module code runs in fp32 even under autocast."""

    def __init__(self, A, mods, dev):
        self.A, self.hooks, self.mods = A, [], []
        sites = A.sites()
        for m in mods:
            g, inf = MB.compile_module(m['source']), dict(A.site_info(m['site']), site=m['site'])
            p = {k: (v if isinstance(v, torch.nn.Parameter) else v.to(dev).float()) for k, v in m['params'].items()}

            def hook(mod, inp, out, g=g, p=p, inf=inf):
                h = MB._first(out)
                with torch.autocast('cuda', enabled=False):
                    r = g(h.float(), p, inf)
                return MB._replace_first(out, h + r.to(h.dtype))
            self.hooks.append(sites[m['site']].register_forward_hook(hook))
            self.mods.append({'site': m['site'], 'source': m['source'], 'params': p})

    def remove(self):
        for h in self.hooks:
            h.remove()

    def candidate(self):
        return {'weights': {}, 'modules': [{'site': m['site'], 'source': m['source'],
                                            'params': {k: v.detach().cpu().float().clone() for k, v in m['params'].items()}} for m in self.mods]}


def load_candidate(path):
    return torch.load(path, map_location='cpu', weights_only=True) if path else {'weights': {}, 'modules': []}


def validate(A, cand, dev):
    """the anneal kit's own checks of the candidate format (g(0) = 0, continuity, determinism, parameter caps)"""
    class _M:
        pass
    M = _M()
    M.A, M.dev, M.sites, M.params = A, dev, A.sites(), dict(A.net.named_parameters())
    M.info = lambda site: dict(A.site_info(site), site=site)
    return MB.Model.validate(M, cand)
