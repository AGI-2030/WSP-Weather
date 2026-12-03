"""SFNO (NGC package sfno_73ch_small, makani), stepped through the package's ModelWrapper with physical units in and out.

State   [1, 73, 721, 1440] float32, physical (ERA5) units, rows 90N -> 90S; channels channels.SFNO_CH
        (u10 v10 u100m v100m t2m sp msl tcwv, then u v z t q at 13 levels 50 .. 1000 hPa).
Step    the wrapper normalizes, adds the cosine of the solar zenith angle at the valid time of x (plus orography and
        land mask) as 4 extra input channels, runs the network, de-normalizes. TF32 off (bit-reproducible).
Inside  encoder (1x1, 77 -> 384 features) -> 8 blocks -> decoder (1x1, 384 -> 73) + a 1x1 residual map of the input.
        Block 0 maps 721x1440 to the internal 240x480 grid, block 7 maps back. A block:
            x, residual = spectral filter(x)       spherical-harmonic transform, a 384x384 complex matrix per degree l
            x = norm0(x); x = GELU(x); x = MLP(x)  (MLP: 1x1 conv 384 -> 768, GELU, 768 -> 384)
            x = norm1(x); x = x + outer_skip(residual)     (outer_skip: a 1x1 conv 384 -> 384)
Sites   'B<b>'      the output of block b: [1, 384, 240, 480] (block 7: [1, 384, 721, 1440])
        'B<b>.mlp'  the hidden activation of block b's MLP after its GELU: [1, 768, H, W]
Editable  every parameter of blocks.0 .. blocks.7. Not: encoder, decoder, residual_transform, the wrapper's statistics.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from model_base import H6, tparse

ROOT = Path(os.environ.get('LLMA_ROOT', '/llma'))


class Adapter:
    name = 'sfno'
    grid_dims = (721, 1440, 240, 480, 241, 121, 1038240, 115200)
    editable_doc = 'parameters of blocks.0 .. blocks.7'
    forbidden_in_source = (r'\bencoder\b', r'\bdecoder\b', r'residual_transform', r'\bin_bias\b', r'\bin_scale\b', r'\bout_bias\b', r'\bout_scale\b')
    lat = np.linspace(90, -90, 721)
    lon = np.arange(1440) * 0.25

    def __init__(self):
        sys.path[:0] = [str(ROOT / 'models')]
        import channels as CHN
        self.CHN = CHN
        self.channels = list(CHN.SFNO_CH)
        self.ci = {c: i for i, c in enumerate(self.channels)}

    # ---- the model
    def load(self, dev):
        import wx_models as wx
        self.m = wx.load('sfno', device=dev)
        self.m.tf32 = False
        self.device = self.m.device
        core = self.m.core
        net = getattr(core, 'model', core)
        while not hasattr(net, 'blocks') and hasattr(net, 'model'):
            net = net.model
        self.wrapper, self.net = core, net
        self.n_blocks = len(net.blocks)

    def step(self, x, t):
        return self.m.step(x, t)

    def sites(self):
        s = {}
        for b, blk in enumerate(self.net.blocks):
            s[f'B{b}'] = blk
            s[f'B{b}.mlp'] = blk.mlp.fwd[1] if hasattr(blk.mlp, 'fwd') and len(blk.mlp.fwd) > 1 else blk.mlp
        return s

    def site_info(self, site):
        b = int(site[1:].split('.')[0])
        hw = (721, 1440) if b == self.n_blocks - 1 else (240, 480)
        if site.endswith('.mlp'):
            return {'shape': (1, 768) + hw, 'block': b, 'mlp': True, 'hw': hw, 'dim': 768}
        return {'shape': (1, 384) + hw, 'block': b, 'mlp': False, 'hw': hw, 'dim': 384}

    def editable(self, name):
        return name.startswith('blocks.')

    def is_last(self, name):
        return name.startswith(f'blocks.{self.n_blocks - 1}.')

    def site_is_last(self, site):
        return site.startswith(f'B{self.n_blocks - 1}')

    def normalized(self, x):
        return (x - self.wrapper.in_bias) / self.wrapper.in_scale

    # ---- data
    def _ic(self):
        import ic13
        ic13.use(os.environ.get('ANNEAL_IC', 'ic13_dev1718'))
        return ic13

    def times(self):
        return sorted(tparse(t) for t in self._ic().manifest_times())

    def state(self, t):
        """[1, 73, 721, 1440]: the 13-level ERA5 chunks + the 100 m wind chunks (directory ANNEAL_W100)"""
        ic13 = self._ic()
        from fetch_ic13 import arco_idx
        other = [c for c in self.channels if c not in self.CHN.ARCO_VAR]
        a = ic13.state(other, t)
        x = np.empty((len(self.channels), 721, 1440), np.float32)
        for i, c in enumerate(other):
            x[self.ci[c]] = a[i]
        w100 = Path(os.environ.get('ANNEAL_W100', str(ROOT / 'weather' / 'w100')))
        for c, var in self.CHN.ARCO_VAR.items():
            w = ic13._dec(w100 / f'{var}__{arco_idx(t)}.0.0', '<f4', (721, 1440))
            x[self.ci[c]] = w[::-1] if ic13._flip('arco') else w
        return torch.from_numpy(x[None]).to(self.device)

    def scorecard_src(self):
        """state channels to regrid, in the order the kit's to15 expects: the 18 copied scorecard channels, then q500, q850"""
        return 'copy_all'
