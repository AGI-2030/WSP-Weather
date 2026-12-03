# Workspace

- `/llma` (read-only): the model, the development data, the scoring code.
  - `/llma/anneal/kit.py` THE KIT: read its docstring and `model_base.py`'s first. `{KIT} sites` lists the {N_SITES}
    sites where a module may attach and every parameter (W = editable).
  - `/llma/waterlevel/code/`: the scoring code of the gates.
- `/workspace/card/` (read-only, from the controller): `DISTANCE.md` = how far the unmodified model and every kept
  version are from the three gates; `names.json` = the exact names of the gate-1 rules, gate-3 items, sites and editable
  parameters; `public/` = readings shown to every role; `best/` = the current best version's source; `diagnosis/` =
  starting material, if the run has any; students also find `taskcard.md` there (the teacher's advice) and
  `teacher_notes/` = a copy of the teacher's /workspace/notes/ (unverified: rerun before relying on them).
- `/cache` (read-only): free-run states of the UNMODIFIED model: `M.orig_state(start, k)` for start in
  `kit.cache_starts()` and k in (1, 4, 8, 20) costs no forward.
- `/workspace` (yours): `candidate/`, `probes/`, `notes/`, `forge/state/` (the controller's readings of YOUR requests).
Every role has its own workspace and conversation; nothing else is shared.

## The model
{MODEL_DESC}

## Using it
```python
import sys; sys.path.insert(0, '/llma/anneal')
import kit as K, torch
M = K.Model()                      # M.net = the torch module; M.params[name]; M.sites[site]; M.channels; M.ci['t2m']
t = M.pairs()[0]; x = M.state(t)   # ERA5 state at t, physical units
y = M.step(x, t)                   # one 6-hour step from x valid at t
y = M.step(x, t, at={'<site>': lambda h: h * 0.9})     # diagnostics: replace a site's activation
h = M.apply(candidate); y = M.step(x, t); h.remove()  # run a candidate
P = K.Panel(M); P.to15(y); P.era5(t)                   # 1.5 deg scorecard fields [20, 121, 240]
```
Run ONE model process at a time, and do not leave background jobs holding the model.
Forward hooks on any submodule of `M.net` work as usual. Diagnostics are not restricted in any way. Every forward is
counted against your forward budget for the round.
```
{KIT} check candidate
{KIT} panel candidate --short 6 --twin --out notes/p1.json            # with its constant twin
{KIT} panel candidate --short 6 --rollouts {YEAR_START} --steps 120 --out notes/p2.json
{KIT} panel candidate --short 0 --year {YEAR_START} --year-members 2 --out notes/y2.json   # two one-year members (2 x 1460 forwards)
{KIT} panel --original --short 6 --out notes/orig.json
{KIT} panel --probe probes/p1 --short 6 --out notes/probe1.json
```
A PROBE is a diagnostic intervention, never a candidate: `probes/<name>/probe.py` with
`make(M, tools) -> {'at': {site: fn(h) -> h}, 'post': fn(x) -> x, 'candidate': {...}}` (any part may be absent;
`post` is applied to the state after every step and may use anything, e.g. ERA5 through `tools.era5(t)`).

## A candidate (see model_base.py's docstring for the exact rules)
`candidate/make_candidate.py`: `make(M, tools) -> {'weights': {name: delta}, 'modules': [{'site', 'source', 'params'}]}`.
Editable parameters only; modules are residual maps `h + g(h, p, info)` at a site's activation with g(0) = 0, at most
50,000 parameters in all, no parameter with a grid dimension. A module may do what the network's own layers cannot
(act across the whole globe, across levels, across scales): g may use torch.fft, means over an axis, small convolutions.
A candidate REPLACES the model change as a whole: to build on the best version, start from /workspace/card/best/.

## Asking the controller to measure
Write `/workspace/requests.json` and end your turn:
`[{"kind": "probe" | "candidate", "dir": "probes/p1", "why": "what this tests and what you expect", "year": true}]`.
The controller runs the fixed panel on it in its own sandbox (with "year": a one-year ensemble of {N_PROBE_MEMBERS}
members) and gives you the numbers in forge/state/ at your next turn (forge/state/last_requests.json also says which
requests were not measured, and why). It gives no verdict. A directory is measured once per phase: to measure a
changed version, put it in a new directory.

## What the controller measures on a submission (two tiers)
1. Always: the short forecasts (skill of the gate-2 variables at steps 1-20) and the constant twin.
2. Only if the candidate carries no label and gate 2 is not worse than the reference's: the rollouts and a one-year
   ensemble of {N_MEMBERS} members from {YEAR_START} (gate 1 by rule, the gate-3 T and items, per member).

{SEED_NOTE}
