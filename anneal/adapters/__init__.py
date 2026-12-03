"""Model adapters. An adapter is a small class with:

  name, channels, grid (lat, lon arrays), grid_dims (sizes no module parameter may have)
  load(dev)              build the model: sets .net (torch module) and .device
  times()                the times at which an ERA5 state is available in the mounted data
  state(t)               the ERA5 state at t: torch [1, C, H, W], the model's own units and layout
  step(x, t)             one 6-hour step from x valid at t
  to_scorecard_src()     (list of state channel names to regrid, how to make each of the 20 scorecard channels)
  editable(name)         is this parameter interior (may a candidate change it)?    editable_doc: the rule in words
  sites()                {site name: submodule whose output is the site's activation}
  site_info(site)        {'shape': (...), ...} what g(h, p, info) receives as info
  is_last(name), site_is_last(site)   the change sits only at the output end
  forbidden_in_source    extra regular expressions a candidate source may not contain (output head, embedding)
  normalized_norm(x)     x -> the network's normalized units (for the blow-up check), or None

Adapters read paths only from the environment the kit sets (ANNEAL_* variables), never from literals.
"""
import importlib


def get(name):
    mod = importlib.import_module(f'adapters.{name}')
    return mod.Adapter()


NAMES = ('sfno', 'pangu6', 'fcn_v0')
