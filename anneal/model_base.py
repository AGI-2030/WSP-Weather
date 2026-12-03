"""The model-independent part of a model under repair: sites, hooks, the candidate format, its checks, accounting.

An ADAPTER (adapters/<name>.py) supplies what differs between models (how to load it, its state, one step, which
parameters are interior, where modules may attach, the grid sizes). Everything else is here, once, for every model.

Candidate  a directory with make_candidate.py:  make(M, tools) -> {'weights': {...}, 'modules': [...]}
   weights  {parameter name: DELTA tensor of the parameter's shape}; interior parameters only (adapter.editable)
   modules  [{'site': <a site of the adapter>, 'source': <python text>, 'params': {name: tensor}}]: at the activation h
            of that site the model continues with  h + g(h, p, info).  The source defines g and may import only torch
            and math. Checked: g(0) = 0 exactly (no stored reference state, no constant); g -> 0 continuously as h -> 0;
            deterministic; at most MODULE_PARAM_CAP numbers in all; no tensor with a dimension equal to a grid size
            (no table indexed by position).
   Values come from closed forms or reasoning: no optimiser, no autograd, no search library (source check).
Diagnostics are not restricted: M.net is the torch module, M.step(x, t, at={site: fn}) replaces an activation.
"""
import ast
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

H6 = dt.timedelta(hours=6)
MODULE_PARAM_CAP = 50_000
FORBIDDEN = [r'torch\.optim', r'\.backward\s*\(', r'autograd', r'torch\.func\b', r'requires_grad', r'scipy\.optimize',
             r'\b(cma|optuna|nevergrad|skopt|hyperopt|bayes_opt|pyswarms|deap)\b']
BAD_NAMES = {'open', 'eval', 'exec', 'compile', 'globals', 'locals', 'getattr', 'setattr', 'delattr', 'vars', 'dir', 'input',
             'breakpoint', 'type', 'object', 'super', 'memoryview', 'print'}
BAD_ATTRS = {'load', 'save', 'hub', 'jit', 'from_file', 'from_numpy', 'utils', 'cuda', 'backends', 'distributed', 'onnx',
             'multiprocessing', 'manual_seed', 'rand', 'randn', 'randint', 'randperm', 'normal_', 'uniform_', 'bernoulli',
             'optim', 'autograd', 'backward', 'requires_grad', 'grad', 'numpy', 'tolist', 'item'}


def tparse(s):
    return s if isinstance(s, dt.datetime) else dt.datetime.strptime(str(s), '%Y%m%d%H')


def tstr(t):
    return f'{t:%Y%m%d%H}'


# ---------------------------------------------------------------- source checks
def builder_issues(src, extra=()):
    out = []
    for pat in list(FORBIDDEN) + list(extra):
        out += [f'line {src.count(chr(10), 0, m.start()) + 1}: {m.group(0)}' for m in re.finditer(pat, src)]
    return out


def module_issues(src, extra=()):
    """a module source may hold imports of torch / math and function definitions, nothing else"""
    try:
        tree = ast.parse(src)
    except SyntaxError as ex:
        return [f'syntax error: {ex}']
    out = [f'forbidden: {h}' for h in builder_issues(src, extra)]
    for n in tree.body:
        if not (isinstance(n, (ast.Import, ast.FunctionDef)) or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))):
            out.append(f'line {n.lineno}: only `import torch`, `import math` and function definitions at the top level')
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [f'line {n.lineno}: import {a.name} is not allowed' for a in n.names if a.name not in ('torch', 'math')]
        elif isinstance(n, ast.ImportFrom):
            out.append(f'line {n.lineno}: from ... import is not allowed (use torch.<...>)')
        elif isinstance(n, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.Lambda, ast.AsyncFunctionDef, ast.With, ast.Try)):
            out.append(f'line {n.lineno}: {type(n).__name__} is not allowed in a module')
        elif isinstance(n, ast.Name) and (n.id in BAD_NAMES or n.id.startswith('__')):
            out.append(f'line {n.lineno}: name {n.id} is not allowed')
        elif isinstance(n, ast.Attribute) and (n.attr in BAD_ATTRS or n.attr.startswith('_')):
            out.append(f'line {n.lineno}: attribute .{n.attr} is not allowed')
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if any(isinstance(a, ast.Attribute) for a in ast.walk(t)):
                    out.append(f'line {n.lineno}: assigning to an attribute is not allowed')
        elif isinstance(n, ast.FunctionDef) and any(d is not None for d in n.args.defaults + n.args.kw_defaults):
            out.append(f'line {n.lineno}: default argument values are not allowed')
    return out[:12]


def compile_module(src):
    import builtins
    ns = {'__builtins__': {k: getattr(builtins, k) for k in ('range', 'len', 'int', 'float', 'bool', 'tuple', 'list', 'dict', 'min', 'max', 'abs',
                                                              'sum', 'enumerate', 'zip', 'isinstance', 'round', 'sorted', 'reversed', 'slice',
                                                              'str', '__import__')}}
    exec(compile(src, '<module>', 'exec'), ns)
    if not callable(ns.get('g')):
        raise ValueError('the module source must define g(h, p, info)')
    return ns['g']


def _first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def _replace_first(o, v):
    return (v,) + tuple(o[1:]) if isinstance(o, tuple) else [v] + list(o[1:]) if isinstance(o, list) else v


# ---------------------------------------------------------------- the model
class Model:
    """M = Model(adapter): one model process.
    M.net            the torch module (diagnostics may hook anything in it)
    M.params         {name: parameter};   M.sites {site: submodule whose OUTPUT is the site's activation h}
    M.channels, M.ci state channel names and their index;   M.state(t) the ERA5 state at t [1, C, H, W] physical units
    M.step(x, t)     one 6-hour step from the state x valid at t (t: datetime)
    M.orig_state(start, k)  the unmodified model's state after k free steps (read from /cache when there)"""

    def __init__(self, adapter, dev='cuda:0', cache=None):
        self.A = adapter
        adapter.load(dev)
        self.dev, self.net, self.channels = adapter.device, adapter.net, list(adapter.channels)
        self.ci = {c: i for i, c in enumerate(self.channels)}
        for q in self.net.parameters():
            q.requires_grad_(False)
        self.params = dict(self.net.named_parameters())
        self.sites = adapter.sites()
        self.cache = Path(cache or os.environ.get('ANNEAL_CACHE', '/cache'))
        self.nfwd = 0
        self.active_at, self.active_post = {}, None
        self.n_applied = 0
        self.net.register_forward_pre_hook(self._count)
        if os.environ.get('WSP_FORWARD_LOG'):
            import atexit
            atexit.register(self._log, os.environ['WSP_FORWARD_LOG'])

    def _count(self, mod, inp):
        x = inp[0] if inp else None
        self.nfwd += int(x.shape[0]) if hasattr(x, 'shape') else 1

    def _log(self, path):
        try:
            with open(path, 'a') as f:
                f.write(json.dumps({'argv': sys.argv[:3], 'forwards': int(self.nfwd)}) + '\n')
        except Exception:
            pass

    # ---- data
    def times(self):
        return self.A.times()

    def pairs(self):
        ts = set(self.times())
        return sorted(t for t in ts if t + H6 in ts and t - H6 not in ts)

    def state(self, t):
        return self.A.state(tparse(t))

    def orig_state(self, start, k):
        """the UNMODIFIED model's state after k free steps from the ERA5 state at `start` (k = 0: the analysis).
        From the controller's read-only cache when there (no forward spent); otherwise computed, which needs the
        unmodified model (no candidate or probe in force)."""
        t0 = tparse(start)
        if k == 0:
            return self.state(t0)
        f = self.cache / f'orig_{tstr(t0)}_{int(k):03d}.pt'
        if f.exists():
            return torch.load(f, map_location=self.dev, weights_only=True)
        if self.n_applied or self.active_at or self.active_post is not None:
            raise RuntimeError(f'orig_state({tstr(t0)}, {k}) is not in the cache and a candidate / probe is in force')
        x = self.state(t0)
        for j in range(int(k)):
            x = self.step(x, t0 + j * H6)
        return x

    def info(self, site):
        return dict(self.A.site_info(site), site=site)

    # ---- one step
    @torch.no_grad()
    def step(self, x, t, at=None):
        """one 6-hour step from x valid at t. at: {site: fn(h) -> h} replaces the site's activation (diagnostics)"""
        hooks = [self.sites[s].register_forward_hook(lambda mod, inp, out, fn=fn: _replace_first(out, fn(_first(out))))
                 for s, fn in {**self.active_at, **(at or {})}.items()]
        try:
            y = self.A.step(x, tparse(t))
            return self.active_post(y) if self.active_post is not None else y
        finally:
            for h in hooks:
                h.remove()

    # ---- candidates
    def validate(self, cand):
        A, issues = self.A, []
        if not isinstance(cand, dict) or set(cand) - {'weights', 'modules'}:
            return ['a candidate is {"weights": {name: delta}, "modules": [{"site", "source", "params"}]}']
        for n, d in (cand.get('weights') or {}).items():
            if n not in self.params or not A.editable(n):
                issues.append(f'weights: {n!r} is not an editable interior parameter ({A.editable_doc})')
            elif not isinstance(d, torch.Tensor) or tuple(d.shape) != tuple(self.params[n].shape) or not bool(torch.isfinite(d).all()):
                issues.append(f'weights: the delta of {n} must be a finite tensor of shape {tuple(self.params[n].shape)}')
        tot = 0
        for i, m in enumerate(cand.get('modules') or []):
            if not isinstance(m, dict) or set(m) - {'site', 'source', 'params'} or m.get('site') not in self.sites:
                issues.append(f'modules[{i}]: needs site (one of {", ".join(self.sites)}), source, params')
                continue
            issues += [f'modules[{i}]: {x}' for x in module_issues(str(m.get('source', '')), A.forbidden_in_source)]
            for k, v in (m.get('params') or {}).items():
                if not isinstance(v, torch.Tensor) or not bool(torch.isfinite(v).all()):
                    issues.append(f'modules[{i}]: parameter {k} must be a finite tensor')
                elif set(v.shape) & set(A.grid_dims):
                    issues.append(f'modules[{i}]: parameter {k} has a dimension equal to a grid size {tuple(v.shape)}: no tables indexed by position')
                else:
                    tot += v.numel()
        if tot > MODULE_PARAM_CAP:
            issues.append(f'modules hold {tot} parameters, cap {MODULE_PARAM_CAP}')
        if not issues:
            for i, m in enumerate(cand.get('modules') or []):
                try:
                    g, inf = compile_module(m['source']), self.info(m['site'])
                    p = {k: v.to(self.dev) for k, v in (m.get('params') or {}).items()}
                    shape = tuple(inf['shape'])
                    z = torch.zeros(shape, device=self.dev)
                    o = g(z, p, inf)
                    if tuple(o.shape) != shape or float(o.abs().max()) != 0.0:
                        issues.append(f'modules[{i}]: g(0) must be exactly 0 with the shape of h (got max |g(0)| = {float(o.abs().max()):.3g})')
                    n = int(np.prod(shape))
                    h = torch.linspace(-1, 1, n, device=self.dev).reshape(shape).sin()
                    if float(g(1e-6 * h, p, inf).abs().max()) > 1e-3:
                        issues.append(f'modules[{i}]: g must go to 0 continuously as h goes to 0 (|g(1e-6 h)| > 1e-3): no switched-on constants')
                    if not torch.equal(g(h, p, inf), g(h, p, inf)):
                        issues.append(f'modules[{i}]: g is not deterministic')
                    del z, o, h
                except Exception as ex:
                    issues.append(f'modules[{i}]: {type(ex).__name__}: {str(ex)[:300]}')
        return issues[:12]

    def apply(self, cand):
        """-> handle with .remove(); while applied, M.step runs the candidate. Weights are restored by COPYING the saved
        originals back (adding and subtracting a delta is not exact in floating point)."""
        saved, hooks = {}, []
        with torch.no_grad():
            for n, d in (cand.get('weights') or {}).items():
                saved[n] = self.params[n].detach().clone()
                self.params[n].add_(d.to(self.dev, self.params[n].dtype))
        for m in cand.get('modules') or []:
            g, inf = compile_module(m['source']), self.info(m['site'])
            p = {k: v.to(self.dev) for k, v in (m.get('params') or {}).items()}
            hooks.append(self.sites[m['site']].register_forward_hook(
                lambda mod, inp, out, g=g, p=p, inf=inf: _replace_first(out, _first(out) + g(_first(out), p, inf))))
        M = self
        M.n_applied += 1

        class Handle:
            def remove(self):
                M.n_applied -= 1
                with torch.no_grad():
                    for n, w in saved.items():
                        M.params[n].copy_(w)
                for h in hooks:
                    h.remove()
        return Handle()

    def accounting(self, cand):
        A, w = self.A, {}
        for n, d in (cand.get('weights') or {}).items():
            p = self.params[n].double()
            w[n] = {'shape': list(d.shape), 'n_changed': int((d != 0).sum()), 'rel_change': float(d.double().norm() / p.norm().clamp_min(1e-30))}
        mods = [{'site': m['site'], 'n_params': int(sum(v.numel() for v in (m.get('params') or {}).values())),
                 'n_code_lines': sum(1 for ln in m['source'].splitlines() if ln.strip() and not ln.strip().startswith('#'))}
                for m in cand.get('modules') or []]
        last = (bool(w) or bool(mods)) and all(A.is_last(n) for n in w) and all(A.site_is_last(m['site']) for m in mods)
        return {'weights': w, 'modules': mods, 'n_tensors': len(w), 'n_modules': len(mods), 'last_block_only': bool(last)}


def digest(cand):
    h = hashlib.sha256()
    for n in sorted(cand.get('weights') or {}):
        h.update(n.encode() + cand['weights'][n].detach().cpu().contiguous().numpy().tobytes())
    for m in cand.get('modules') or []:
        h.update((m['site'] + '|' + m['source']).encode())
        for k in sorted(m.get('params') or {}):
            h.update(k.encode() + m['params'][k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def randomized(cand, seed=0):
    """matched random control: the same tensors and module code, every delta / parameter replaced by Gaussian noise of
    the same norm"""
    gen = torch.Generator().manual_seed(int(seed))

    def rnd(v):
        r = torch.randn(v.shape, generator=gen, dtype=torch.float64)
        return (r * (v.double().norm() / r.norm().clamp_min(1e-30))).to(v.dtype)
    return {'weights': {n: rnd(d.cpu()) for n, d in (cand.get('weights') or {}).items()},
            'modules': [{'site': m['site'], 'source': m['source'], 'params': {k: rnd(v.cpu()) for k, v in (m.get('params') or {}).items()}}
                        for m in cand.get('modules') or []]}


def to_cpu(cand):
    return {'weights': {n: d.detach().cpu() for n, d in (cand.get('weights') or {}).items()},
            'modules': [{'site': m.get('site'), 'source': m.get('source'), 'params': {k: v.detach().cpu() for k, v in (m.get('params') or {}).items()}}
                        for m in cand.get('modules') or []]}


def build(cand_dir, M, tools, max_forwards=400):
    """run CAND/make_candidate.py -> (candidate, report); raises ValueError with the reason when refused"""
    src = (Path(cand_dir) / 'make_candidate.py').read_text()
    bad = builder_issues(src, M.A.forbidden_in_source)
    if bad:
        raise ValueError(f'make_candidate.py uses forbidden constructs: {bad[:5]}')
    n0, scope = M.nfwd, {}
    exec(compile(src, '<builder>', 'exec'), scope)
    cand = scope['make'](M, tools)
    used = M.nfwd - n0
    if used > max_forwards:
        raise ValueError(f'make() used {used} model forwards, cap {max_forwards}')
    if isinstance(cand, dict) and not set(cand) - {'weights', 'modules'}:
        cand = to_cpu(cand)
    issues = M.validate(cand)
    if issues:
        raise ValueError('invalid candidate: ' + '; '.join(issues[:6]))
    return cand, {'model_forwards': used, 'digest': digest(cand), 'accounting': M.accounting(cand)}


def load_built(cand_dir, M):
    """the built file of a candidate (.candidate.pt), validated again; never rebuilt from source"""
    cand = torch.load(Path(cand_dir) / '.candidate.pt', map_location='cpu', weights_only=True)
    bad = M.validate(cand)
    if bad:
        raise ValueError('invalid candidate: ' + '; '.join(bad[:6]))
    return cand, {'digest': digest(cand), 'accounting': M.accounting(cand), 'built_file': True}
