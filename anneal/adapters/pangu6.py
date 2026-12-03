"""Pangu-Weather 6 h as a PyTorch module (the third-party port with the official ONNX weights; models/wx_models.py
Pangu6Torch). The model has no time input.

State   [1, 69, 721, 1440] float32, physical units; channels channels.PANGU_CH (z q t u v at 13 levels 1000 .. 50 hPa,
        then msl u10 v10 t2m). Normalization happens inside the network.
Inside  patch embedding (4x4 horizontally, 2 levels) -> layer 0 (2 blocks, 8x181x360 tokens, 192 features) ->
        downsample -> layer 1 (6 blocks, 8x91x180 tokens, 384) -> layer 2 (6 blocks) -> upsample -> layer 3 (2 blocks)
        -> concatenation with layer 0's output -> output layer (patch recovery). A block is 3-D window attention with an
        earth-specific position bias, then an MLP, each added to the stream after a LayerNorm.
Sites   'L<l>B<b>'  the output tokens of block b of layer l: [1, Z*H*W, C]
Editable  backbone.layers.*, backbone.downsample.*, backbone.upsample.* (not the patch embedding, not the output layer)
Speed   each block's forward is compiled (torch.compile, inductor, no autotuning): the same arithmetic in fused kernels,
        0.75 s per step instead of 0.92 s on an A100, one step within 1e-5 of the 6-hour tendency of the uncompiled
        block (as the port within 2e-5 of the official ONNX model), the same numbers in every process and on every card
        (checked bit for bit). Hooks on a site, on any submodule inside a block, and weight changes act as
        before: a block's own forward is compiled, the module calls around it are not. COMPILE_BLOCKS=0 turns it off.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

from model_base import tparse

ROOT = Path(os.environ.get('LLMA_ROOT', '/llma'))
W_ALLOWED = re.compile(r'backbone\.(layers|downsample|upsample)\..+')


def compile_blocks(blocks):
    """compile each block's forward with inductor, every kind of autotuning off: a tuned kernel choice can differ
    between processes, and with it the last bits of the result; without tuning every process makes the same kernels"""
    import torch._inductor.config as IC
    IC.max_autotune = IC.max_autotune_gemm = False
    IC.coordinate_descent_tuning = False
    IC.triton.autotune_pointwise = False
    IC.triton.autotune_cublasLt = False
    IC.fallback_random = True
    for b in blocks:
        b.forward = torch.compile(b.forward, dynamic=False)


class Adapter:
    name = 'pangu6'
    grid_dims = (181, 360, 91, 180, 186, 96, 721, 1440, 724, 131040, 521280, 65160, 121, 240)
    editable_doc = 'backbone.layers / downsample / upsample'
    forbidden_in_source = (r'_output_layer', r'PatchRecovery', r'_input_layer')
    lat = np.linspace(90, -90, 721)
    lon = np.arange(1440) * 0.25

    def __init__(self):
        sys.path[:0] = [str(ROOT / 'models')]
        import channels as CHN
        self.CHN = CHN
        self.channels = list(CHN.PANGU_CH)
        self.ci = {c: i for i, c in enumerate(self.channels)}

    def load(self, dev):
        import wx_models as wx
        self.m = wx.load('pangu6_torch', dev)
        self.device, self.net = self.m.device, self.m.port
        self.blocks = {f'L{li}B{bi}': blk for li, layer in enumerate(self.net.backbone.layers) for bi, blk in enumerate(layer.blocks)}
        self.last_site = list(self.blocks)[-1]
        self._mean = self._std = None
        if os.environ.get('COMPILE_BLOCKS', '1') != '0':
            compile_blocks(self.blocks.values())

    def step(self, x, t):
        return self.m.step(x)

    def sites(self):
        return dict(self.blocks)

    def site_info(self, site):
        blk = self.blocks[site]
        n = int(np.prod(blk.zhw))
        return {'shape': (1, n, int(blk.dim)), 'zhw': tuple(blk.zhw), 'dim': int(blk.dim), 'layer': int(site[1]), 'block': int(site[3:])}

    def editable(self, name):
        return bool(W_ALLOWED.fullmatch(name))

    def is_last(self, name):
        li, bi = self.last_site[1], self.last_site[3:]
        return f'EarthSpecificLayer{li}.blocks.EarthSpecificBlock{bi}' in name

    def site_is_last(self, site):
        return site == self.last_site

    def normalized(self, x):
        """per-channel global mean / standard deviation of the first available ERA5 state (a fixed affine map, used only
        to put channels on a common scale for the range check and the twin statistics)"""
        if self._mean is None:
            a = self.state(self.times()[0]).double()
            self._mean = a.mean((2, 3), keepdim=True).float()
            self._std = a.std((2, 3), keepdim=True).clamp_min(1e-12).float()
        return (x - self._mean) / self._std

    def _ic(self):
        import ic13
        ic13.use(os.environ.get('ANNEAL_IC', 'ic13_dev1718'))
        return ic13

    def times(self):
        return sorted(tparse(t) for t in self._ic().manifest_times())

    def state(self, t):
        return torch.from_numpy(self._ic().state(self.channels, t)[None]).to(self.device)
