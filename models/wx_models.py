"""Thin adapters for Pangu-Weather (6 h, official ONNX) and SFNO (sfno_73ch_small), in the form a scoring script can
call directly. Interface modelled on baselines/export/fcn_baselines.py (FourCastNet v0):

    import sys; sys.path.insert(0, '<...>/llm-annealing/models')
    import wx_models as wx
    wx.names()                                 # ['pangu6', 'sfno']
    m = wx.load('pangu6', device='cuda:0')     # or 'sfno'
    x = m.initial_state(t)                     # from weather/ic13_2016 raw chunks (2016 month starts only)
    x_next = m.step(x, t)                      # x: [B, C, 721, 1440] float32 on m.device; t: valid time of x
                                               #    (datetime.datetime, UTC; one for the batch or a list of B);
                                               #    returns the state at t + 6 h
    y = m.to_scorecard(x)                      # [B, len(m.applicable), 721, 1440] float32, the scorecard channels this
                                               #    model can give, in scorecard order (m.applicable = their names,
                                               #    m.applicable_index = their positions among the 22)
    m.channels, m.not_applicable, m.units      # state channel names; scorecard channels the model cannot give

Differences from the v0 interface, on purpose:
  * the state is in PHYSICAL (ERA5) units, not normalized: both models' published interfaces take physical fields
    and normalize inside (Pangu inside the ONNX graph, SFNO in makani's ModelWrapper with the package's statistics);
  * 721 rows (90N .. 90S, both poles), not 720: neither model drops the south-pole row. waterlevel/regrid.to_1p5
    accepts 721 rows as they are;
  * there is no to_physical / to_normalized.
Channel tables, the scorecard map and the applicability lists live in channels.py (written before any model output).

Relative humidity: m.to_scorecard computes r500 / r850 from the model's T and q ON THE MODEL GRID (0.25 deg) with
channels.rh_ifs, the ERA5 side's formula. The ERA5 year files were built the other way round: T and q regridded to
1.5 deg first, RH computed there (waterlevel/fetch_year.py). RH is nonlinear in T and q, so the two orders differ.
For an exact match with the ERA5 side, regrid t and q first and call wx.rh_on_grid(y_1p5, names) (below); which order
the scorecard uses is the pipeline's decision, not made here.

Paths: weights live under $LLMA_ROOT/weather/models/<name>/.
Environment: see requirements.txt.
"""
import datetime as dt
import os
from pathlib import Path

import numpy as np

import channels as CHN

ROOT = Path(os.environ.get('LLMA_ROOT', Path(__file__).resolve().parent.parent))
WEIGHTS = {'pangu6': ROOT / 'weather' / 'models' / 'pangu_weather' / 'pangu_weather_6.onnx',
           'sfno': ROOT / 'weather' / 'models' / 'sfno_73ch_small'}
DT_HOURS = 6
_UTC = dt.timezone.utc


def names():
    return ['pangu6', 'pangu6_torch', 'sfno']


def load(name, device='cuda:0'):
    if name == 'pangu6':
        return Pangu6(device)
    if name == 'pangu6_torch':
        return Pangu6Torch(device)
    if name == 'sfno':
        return SFNO73(device)
    raise KeyError(name)


def rh_on_grid(y, names_, out_names=('r500', 'r850')):
    """recompute the RH channels of a scorecard-channel array from its own t and q channels (any grid, numpy or
    torch [..., C, H, W]); used when t and q were regridded first. Returns a copy."""
    import torch
    is_t = isinstance(y, torch.Tensor)
    a = y.detach().cpu().numpy().copy() if is_t else np.array(y, copy=True)
    for r in out_names:
        p = int(r[1:])
        T = a[..., names_.index(f't{p}'), :, :].astype(np.float64)
        q = a[..., names_.index(f'q{p}'), :, :].astype(np.float64)
        a[..., names_.index(r), :, :] = CHN.rh_ifs(T, q, p * 100.).astype(np.float32)
    return torch.as_tensor(a, device=y.device) if is_t else a


class _Base:
    name = None
    channels = None
    scorecard_map = None

    def _setup(self, device):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.units = [CHN.UNITS[c] if c in CHN.UNITS else CHN.UNITS[c[0]] for c in self.channels]
        self.applicable = [c for c in CHN.SCORECARD if self.scorecard_map[c] is not None]
        self.not_applicable = [c for c in CHN.SCORECARD if self.scorecard_map[c] is None]
        self.applicable_index = [CHN.SCORECARD.index(c) for c in self.applicable]
        self._ci = {c: i for i, c in enumerate(self.channels)}

    def initial_state(self, t, sub=''):
        """[1, C, 721, 1440] on the model's device, assembled from the raw ERA5 chunks in weather/ic13_2016"""
        import ic13
        return self.torch.from_numpy(ic13.state(self.channels, t, sub)[None]).to(self.device)

    def to_scorecard(self, x, full=False):
        """x [B, C, 721, 1440] -> [B, n, 721, 1440], physical units, 0.25 deg. full=False: the applicable channels in
        scorecard order; full=True: all 22 with NaN in the channels the model cannot give."""
        torch = self.torch
        names_ = CHN.SCORECARD if full else self.applicable
        out = torch.full((x.shape[0], len(names_), x.shape[-2], x.shape[-1]), float('nan'), dtype=torch.float32,
                         device=x.device)
        for i, c in enumerate(names_):
            r = self.scorecard_map[c]
            if r is None:
                continue
            if r[0] == 'copy':
                out[:, i] = x[:, self._ci[r[1]]]
            else:                                   # ('rh', t channel, q channel, pressure in Pa): ERA5-side formula
                T = x[:, self._ci[r[1]]].double().cpu().numpy()
                q = x[:, self._ci[r[2]]].double().cpu().numpy()
                out[:, i] = torch.from_numpy(CHN.rh_ifs(T, q, r[3]).astype(np.float32)).to(x.device)
        return out

    # ---- the names scorecard/modelside/runner.py asks of an Adapter. Not exercised by smoke.py beyond scorecard().
    lat = np.linspace(90, -90, 721)
    lon = np.arange(1440) * 0.25

    @property
    def provided(self):
        """scorecard channels this model outputs, plus 'spec500' (both models give 0.25 deg u/v at 500 and 850 hPa)"""
        return [c for c in CHN.SCORECARD[:20] if self.scorecard_map[c] is not None] + ['spec500']

    def init(self, t):
        return self.initial_state(t)

    def scorecard(self, x):
        """[B, 20, 721, 1440], scorecard channel order (stats.CH[:20]), physical units, NaN where not provided"""
        return self.to_scorecard(x, full=True)[:, :20]

    def uv500(self, x):
        return x[:, self._ci['u500']], x[:, self._ci['v500']]

    def uv850(self, x):
        return x[:, self._ci['u850']], x[:, self._ci['v850']]

    @staticmethod
    def _times(t, B):
        ts = list(t) if isinstance(t, (list, tuple)) else [t] * B
        assert len(ts) == B
        return [u if u.tzinfo is not None else u.replace(tzinfo=_UTC) for u in ts]


class Pangu6(_Base):
    """Pangu-Weather, 6-hour model, official ONNX weights through onnxruntime (CUDA). State: 69 channels,
    channels.PANGU_CH = 65 upper-air (Z, Q, T, U, V x 1000 .. 50 hPa) + MSLP, U10, V10, T2M. The model takes no time
    input; t is accepted and ignored. Session options are those of the official inference_gpu.py, except TF32.

    tf32: TensorFloat-32 on the A100 (onnxruntime's CUDA provider turns it on by default). Measured on one
    step: with TF32 the output differs from a float64 reference by up to 1e-2 of the 6-hour tendency, without it by
    2.5e-5 (as the CPU provider). Default here: OFF, so that this adapter and Pangu6Torch agree to ~2e-5. tf32=True
    gives what a default onnxruntime-gpu installation computes."""
    name = 'pangu6'
    channels = CHN.PANGU_CH
    scorecard_map = CHN.PANGU_TO_SCORECARD

    def __init__(self, device='cuda:0', onnx_path=None, tf32=False, provider_options=None):
        import torch  # noqa: F401  (imported first: loads the CUDA / cuDNN libraries onnxruntime needs)
        import onnxruntime as ort
        self._setup(device)
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()
        opt = ort.SessionOptions()
        opt.enable_cpu_mem_arena = False
        opt.enable_mem_pattern = False
        opt.enable_mem_reuse = False
        opt.intra_op_num_threads = 1
        opt.log_severity_level = 3
        self.onnx_path = str(onnx_path or WEIGHTS['pangu6'])
        if self.device.type == 'cuda':
            self._dev_id = self.device.index if self.device.index is not None else torch.cuda.current_device()
            providers = [('CUDAExecutionProvider', {'device_id': self._dev_id, 'arena_extend_strategy': 'kSameAsRequested',
                                                    'use_tf32': int(bool(tf32)), **(provider_options or {})})]
        else:
            self._dev_id = 0
            providers = ['CPUExecutionProvider']
        self.tf32 = bool(tf32)
        self.session = ort.InferenceSession(self.onnx_path, sess_options=opt, providers=providers)
        self.providers = self.session.get_providers()
        if self.device.type == 'cuda' and self.providers[0] != 'CUDAExecutionProvider':
            raise RuntimeError(f'onnxruntime did not start on CUDA (providers: {self.providers})')
        self.io = {'inputs': [(i.name, i.shape, i.type) for i in self.session.get_inputs()],
                   'outputs': [(o.name, o.shape, o.type) for o in self.session.get_outputs()]}

    def step(self, x, t=None):
        torch = self.torch
        assert x.shape[1:] == (69, 721, 1440) and x.dtype == torch.float32, (x.shape, x.dtype)
        out = torch.empty_like(x)
        for b in range(x.shape[0]):
            up = x[b, :65].reshape(5, 13, 721, 1440).contiguous()
            sf = x[b, 65:].contiguous()
            o_up, o_sf = torch.empty_like(up), torch.empty_like(sf)
            bind = self.session.io_binding()
            for nm, ten, fn in (('input', up, bind.bind_input), ('input_surface', sf, bind.bind_input),
                                ('output', o_up, bind.bind_output), ('output_surface', o_sf, bind.bind_output)):
                fn(name=nm, device_type=self.device.type, device_id=self._dev_id, element_type=np.float32,
                   shape=tuple(ten.shape), buffer_ptr=ten.data_ptr())
            self.session.run_with_iobinding(bind)
            out[b, :65] = o_up.reshape(65, 721, 1440)
            out[b, 65:] = o_sf
        return out


class Pangu6Torch(_Base):
    """Pangu-Weather 6 h as a PyTorch module: the third-party port Helmholtz-AI-Energy/pangu_weather (MIT) with the
    official ONNX weights loaded by the port's own loader, PLUS the output de-normalization that the ONNX graph applies
    after patch recovery (Mul / Add with the level-wise std / mean: nodes /b1/Mul_376, /b1/Add_56, /b1/Mul_377,
    /b1/Add_57) and that the port leaves to the caller. Without it the port returns normalized fields.
    Same state layout as Pangu6. Agreement with the ONNX model
    (1.9e-5 of the 6-hour tendency with TF32 off in both, which is the default of both adapters).
    self.port is the torch.nn.Module (223 parameter tensors, 276.7 M parameters) - the object to edit."""
    name = 'pangu6_torch'
    channels = CHN.PANGU_CH
    scorecard_map = CHN.PANGU_TO_SCORECARD

    def __init__(self, device='cuda:0', onnx_path=None, dtype=None, tf32=False):
        self._setup(device)
        torch = self.torch
        self.tf32 = bool(tf32)
        from pangu_weather import PanguWeather
        self.onnx_path = str(onnx_path or WEIGHTS['pangu6'])
        gen = torch.Generator().manual_seed(0)          # placeholders of the right shapes; all are overwritten
        stats = (torch.randn(4, generator=gen), torch.randn(4, generator=gen),
                 torch.randn((13, 1, 1, 5), generator=gen), torch.randn((13, 1, 1, 5), generator=gen))
        port = PanguWeather(stats, torch.randn((1, 3, 724, 1440), generator=gen),
                            torch.randn((1, 1, 1, 13, 721, 1440), generator=gen), 192, checkpoint=False)
        before = {n: p.detach().clone() for n, p in port.named_parameters()}
        port.load_pretrained_onnx_weights(self.onnx_path)
        left = [n for n, p in port.named_parameters() if torch.equal(p, before[n])]
        if left:
            raise RuntimeError(f'{len(left)} parameter tensors received no pretrained weight, e.g. {left[:3]}')
        self.dtype = dtype or torch.float32
        self.port = port.to(self.device, self.dtype).eval()

    def step(self, x, t=None):
        torch = self.torch
        assert x.shape[1:] == (69, 721, 1440), x.shape
        il = self.port.backbone._input_layer
        # TF32 is a process-wide PyTorch switch (cudnn: on by default; matmul: off by default). It is set for the
        # duration of this call only and restored, so that other models in the same process keep their setting.
        keep = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = self.tf32
        try:
            with torch.no_grad():
                xx = x.to(self.dtype)
                up, sf = self.port(xx[:, :65].reshape(-1, 5, 13, 721, 1440), xx[:, 65:])
                up = up * il.upper_std + il.upper_mean
                sf = sf * il.surface_std + il.surface_mean
                return torch.cat([up.reshape(-1, 65, 721, 1440), sf], 1).to(x.dtype)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = keep


class SFNO73(_Base):
    """SFNO, NGC package nvidia/modulus/sfno_73ch_small@0.1.0, loaded with Earth2Studio's SFNO.load_model and stepped
    through makani's ModelWrapper (normalized_data=False: physical in, physical out). State: 73 channels,
    channels.SFNO_CH. t (valid time of x) is used for the cosine of the solar zenith angle."""
    name = 'sfno'
    channels = CHN.SFNO_CH
    scorecard_map = CHN.SFNO_TO_SCORECARD

    def __init__(self, device='cuda:0', package_dir=None, tf32=None):
        # tf32=None (default): the process setting is left alone (PyTorch default: cudnn TF32 on, matmul TF32 off);
        # both smoke runs used that. tf32=True / False: set for the duration of each step and restored.
        # Measured: one step with the default differs from one with TF32 off
        # by up to 9e-3 of the 6-hour tendency (median 1.6e-3); TF32 off is bit-reproducible run to run and costs
        # 1.17 instead of 0.74 s/step. Which of the two is closer to exact arithmetic was NOT measured for SFNO (a
        # float64 run is not possible without changing makani: its spectral convolution casts to float32).
        self._setup(device)
        self.tf32 = tf32
        os.environ.setdefault('EARTH2STUDIO_CACHE', str(ROOT / 'models' / 'cache' / 'earth2studio'))
        from earth2studio.models.auto import Package
        from earth2studio.models.px import SFNO as E2S_SFNO
        self.package_dir = str(package_dir or WEIGHTS['sfno'])
        e2s = E2S_SFNO.load_model(Package(self.package_dir))
        got = [str(v) for v in e2s.variables]
        if got != CHN.SFNO_CH_E2S:
            raise RuntimeError('channel order of the package differs from channels.SFNO_CH: '
                               + str([(i, a, b) for i, (a, b) in enumerate(zip(got, CHN.SFNO_CH_E2S)) if a != b][:10]))
        self.e2s = e2s.to(self.device).eval()
        self.core = self.e2s.model                       # makani ModelWrapper
        self.params = self.core.params

    def step(self, x, t):
        torch = self.torch
        assert x.shape[1:] == (73, 721, 1440) and x.dtype == torch.float32, (x.shape, x.dtype)
        ts = self._times(t, x.shape[0])
        out = torch.empty_like(x)
        keep = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        if self.tf32 is not None:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = bool(self.tf32)
        try:
            with torch.no_grad():
                for b in range(x.shape[0]):
                    out[b:b + 1] = self.core(x[b:b + 1], [ts[b]], normalized_data=False)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = keep
        return out
