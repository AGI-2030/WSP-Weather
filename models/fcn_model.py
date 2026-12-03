"""FourCastNet v0 (AFNO backbone), standalone. Faithful copy of NVlabs/FourCastNet networks/afnonet.py
(AFNO2D, Block, Mlp, PatchEmbed, AFNONet); timm/einops replaced by equivalent code. Use load_state_dict() /
build_model() below. The state dict keys have no 'module.' prefix."""

from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 'u10 v10 t2m sp msl t850 u1000 v1000 z1000 u850 v850 z850 u500 v500 z500 t500 z50 r500 r850 tcwv'.split()


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class AFNO2D(nn.Module):
    def __init__(self, hidden_size, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0,
                 hidden_size_factor=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.sparsity_threshold = sparsity_threshold
        self.num_blocks = num_blocks
        self.block_size = hidden_size // num_blocks
        self.hard_thresholding_fraction = hard_thresholding_fraction
        self.hidden_size_factor = hidden_size_factor
        bs, f = self.block_size, hidden_size_factor
        self.w1 = nn.Parameter(torch.zeros(2, num_blocks, bs, bs * f))
        self.b1 = nn.Parameter(torch.zeros(2, num_blocks, bs * f))
        self.w2 = nn.Parameter(torch.zeros(2, num_blocks, bs * f, bs))
        self.b2 = nn.Parameter(torch.zeros(2, num_blocks, bs))
        self.hook = None  # optional callable(name, tensor) for diagnostics

    def forward(self, x):
        bias = x
        dtype = x.dtype
        x = x.float()
        B, H, W, C = x.shape
        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        x = x.reshape(B, H, W // 2 + 1, self.num_blocks, self.block_size)
        o1_real = torch.zeros([B, H, W // 2 + 1, self.num_blocks, self.block_size * self.hidden_size_factor], device=x.device)
        o1_imag = torch.zeros_like(o1_real)
        o2_real = torch.zeros(x.shape, device=x.device)
        o2_imag = torch.zeros(x.shape, device=x.device)
        total_modes = H // 2 + 1
        kept = int(total_modes * self.hard_thresholding_fraction)
        sl = (slice(None), slice(total_modes - kept, total_modes + kept), slice(None, kept))
        xr, xi = x[sl].real, x[sl].imag
        o1_real[sl] = F.relu(torch.einsum('...bi,bio->...bo', xr, self.w1[0]) -
                             torch.einsum('...bi,bio->...bo', xi, self.w1[1]) + self.b1[0])
        o1_imag[sl] = F.relu(torch.einsum('...bi,bio->...bo', xi, self.w1[0]) +
                             torch.einsum('...bi,bio->...bo', xr, self.w1[1]) + self.b1[1])
        o2_real[sl] = (torch.einsum('...bi,bio->...bo', o1_real[sl], self.w2[0]) -
                       torch.einsum('...bi,bio->...bo', o1_imag[sl], self.w2[1]) + self.b2[0])
        o2_imag[sl] = (torch.einsum('...bi,bio->...bo', o1_imag[sl], self.w2[0]) +
                       torch.einsum('...bi,bio->...bo', o1_real[sl], self.w2[1]) + self.b2[1])
        x = torch.stack([o2_real, o2_imag], dim=-1)
        x = F.softshrink(x, lambd=self.sparsity_threshold)
        x = torch.view_as_complex(x)
        x = x.reshape(B, H, W // 2 + 1, C)
        x = torch.fft.irfft2(x, s=(H, W), dim=(1, 2), norm='ortho')
        return x.type(dtype) + bias


class Block(nn.Module):
    def __init__(self, dim, mlp_ratio=4., num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.filter = AFNO2D(dim, num_blocks, sparsity_threshold, hard_thresholding_fraction)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        residual = x
        x = self.filter(self.norm1(x))
        x = x + residual
        residual = x
        x = self.mlp(self.norm2(x))
        return x + residual


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class AFNONet(nn.Module):
    def __init__(self, img_size=(720, 1440), patch_size=8, in_chans=20, out_chans=20, embed_dim=768, depth=12,
                 mlp_ratio=4., num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0):
        super().__init__()
        self.img_size, self.p, self.out_chans, self.embed_dim = img_size, patch_size, out_chans, embed_dim
        self.patch_embed = PatchEmbed(img_size, (patch_size, patch_size), in_chans, embed_dim)
        self.h, self.w = img_size[0] // patch_size, img_size[1] // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, self.h * self.w, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, mlp_ratio, num_blocks, sparsity_threshold, hard_thresholding_fraction)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)  # present in the checkpoint; unused in forward (as upstream)
        self.head = nn.Linear(embed_dim, out_chans * patch_size * patch_size, bias=False)

    def forward_features(self, x, hook=None):
        B = x.shape[0]
        x = self.patch_embed(x) + self.pos_embed
        x = x.reshape(B, self.h, self.w, self.embed_dim)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if hook is not None:
                hook(i, x)
        return x

    def forward(self, x, hook=None):
        x = self.head(self.forward_features(x, hook))
        B = x.shape[0]
        p, c = self.p, self.out_chans
        # rearrange 'b h w (p1 p2 c) -> b c (h p1) (w p2)'
        x = x.reshape(B, self.h, self.w, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, c, self.h * p, self.w * p)


def _safe_ckpt_load(path):
    """torch.load(weights_only=True), plus inert stand-ins for the non-tensor globals that FourCastNet's training
    script pickled into the checkpoint (ruamel.yaml scalars inside the saved hyper-parameters). The stand-ins are
    plain float/int/str subclasses defined here: no external code is imported or executed. Any other unknown
    global still makes torch.load fail."""
    import sys
    import types

    class ScalarFloat(float):
        def __setstate__(self, state):
            pass

    class ScalarInt(int):
        def __setstate__(self, state):
            pass

    class ScalarBoolean(int):
        def __setstate__(self, state):
            pass

    stubs = {'ruamel.yaml.scalarfloat': {'ScalarFloat': ScalarFloat},
             'ruamel.yaml.scalarint': {'ScalarInt': ScalarInt},
             'ruamel.yaml.scalarbool': {'ScalarBoolean': ScalarBoolean}}
    allowed = []
    for mod, attrs in stubs.items():
        m = types.ModuleType(mod)
        for name, cls in attrs.items():
            cls.__module__, cls.__qualname__, cls.__name__ = mod, name, name
            setattr(m, name, cls)
            allowed.append(cls)
        sys.modules.setdefault(mod, m)
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def load(ckpt_path, device):
    net = AFNONet().to(device)
    # weights_only=True: the checkpoint is downloaded from an external mirror; never unpickle arbitrary objects.
    # If the file holds anything beyond tensors/dicts/primitive types this raises instead of executing code.
    ck = _safe_ckpt_load(ckpt_path)
    sd = ck['model_state'] if 'model_state' in ck else ck
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return net


class Norm:
    def __init__(self, means_path, stds_path, device):
        self.mu = torch.as_tensor(np.load(means_path)[0, :20], dtype=torch.float32, device=device)[None]
        self.sd = torch.as_tensor(np.load(stds_path)[0, :20], dtype=torch.float32, device=device)[None]

    def fwd(self, x):  # physical [B,20,720,1440] -> normalized
        return (x - self.mu) / self.sd

    def inv(self, x):
        return x * self.sd + self.mu


def load_state_dict(path='/workspace/model/backbone.ckpt'):
    """The original checkpoint as a plain state dict (weights_only load; ruamel scalars in its saved
    hyper-parameters are replaced by inert stand-ins)."""
    ck = _safe_ckpt_load(path)
    sd = ck['model_state'] if 'model_state' in ck else ck
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def build_model(state_dict, device='cuda'):
    net = AFNONet().to(device)
    net.load_state_dict(state_dict)
    net.eval()
    return net
