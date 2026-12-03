"""FourCastNet v0 (AFNO, original weights; baselines/lib/fcn_model.py). The model has no time input.

State   [1, 20, 720, 1440] float32, PHYSICAL units (the adapter normalizes around the network); channels in scorecard
        order (u10 v10 t2m sp msl t850 u1000 v1000 z1000 u850 v850 z850 u500 v500 z500 t500 z50 r500 r850 tcwv).
Inside  12 blocks on tokens [1, 90, 180, 768] (8x8 patches): norm1 -> spectral filter (+ its own pass-through) ->
        + residual -> norm2 -> MLP -> + residual. The output head is linear and has no bias.
Sites   'B<b>' the output of block b [1, 90, 180, 768];  'B<b>.mlp' the MLP hidden activation after GELU [1, 90, 180, 3072]
Editable  blocks.<b>.* (not the patch embedding, the position embedding or the head)
A BASE (ANNEAL_BASE: a file of weight deltas) may be added to the original weights before anything else; a run that
uses one says so in its seed material.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

from model_base import tparse

ROOT = Path(os.environ.get('LLMA_ROOT', '/llma'))
W_ALLOWED = re.compile(r'blocks\.\d+\..+')


class Adapter:
    name = 'fcn_v0'
    grid_dims = (90, 180, 91, 720, 1440, 16200, 121, 240)
    editable_doc = 'blocks.<b>.*'
    forbidden_in_source = (r'\.head\b', r'patch_embed', r'pos_embed')
    lat = np.linspace(90, -89.75, 720)
    lon = np.arange(1440) * 0.25

    def __init__(self):
        sys.path[:0] = [str(ROOT / 'baselines' / 'lib')]
        import fcn_model
        self.fm = fcn_model
        self.channels = list(fcn_model.CHANNELS)

    def load(self, dev):
        W = ROOT / 'weather' / 'weights'
        self.device = torch.device(dev)
        self._mu = torch.tensor(np.load(W / 'global_means.npy')[0, :20], dtype=torch.float32).reshape(1, 20, 1, 1).to(dev)
        self._sd = torch.tensor(np.load(W / 'global_stds.npy')[0, :20], dtype=torch.float32).reshape(1, 20, 1, 1).to(dev)
        sd = self.fm.load_state_dict(str(W / 'backbone.ckpt'))
        base = os.environ.get('ANNEAL_BASE')
        self.base_info = {'kind': 'original weights'}
        if base and Path(base).exists():
            b = torch.load(base, map_location='cpu', weights_only=True)
            for n, d in b['weights'].items():
                sd[n] = (sd[n].double() + d.double()).to(sd[n].dtype)
            self.base_info = b.get('info', {'kind': 'base file'})
        self.net = self.fm.build_model(sd, dev)
        self.n_blocks = len(self.net.blocks)

    def step(self, x, t):
        return self.net(self.normalized(x)) * self._sd + self._mu

    def sites(self):
        s = {}
        for b, blk in enumerate(self.net.blocks):
            s[f'B{b}'] = blk
            s[f'B{b}.mlp'] = blk.mlp.act
        return s

    def site_info(self, site):
        mlp = site.endswith('.mlp')
        return {'shape': (1, 90, 180, 3072 if mlp else 768), 'hw': (90, 180), 'dim': 3072 if mlp else 768, 'block': int(site[1:].split('.')[0]), 'mlp': mlp}

    def editable(self, name):
        return bool(W_ALLOWED.fullmatch(name))

    def is_last(self, name):
        return name.startswith(f'blocks.{self.n_blocks - 1}.')

    def site_is_last(self, site):
        return site.startswith(f'B{self.n_blocks - 1}')

    def normalized(self, x):
        return (x - self._mu) / self._sd

    def _frames(self):
        return Path(os.environ.get('ANNEAL_FRAMES', str(ROOT / 'weather' / 'frames_dev1718')))

    def times(self):
        return sorted(tparse(f.stem) for f in self._frames().glob('[12][0-9][0-9][0-9]??????.npy'))

    def state(self, t):
        return torch.tensor(np.load(self._frames() / f'{t:%Y%m%d%H}.npy')[:, :720].astype(np.float32), device=self.device)[None]
