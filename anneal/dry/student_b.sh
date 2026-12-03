#!/bin/bash
# Scripted student for dry runs: (1) a request; (2) a real state-dependent module; (3) a constant (twin must catch it);
# (4) a record without declaration (returned); then exhausted.
cd /workspace; n=$(( $(cat .dry_n 2>/dev/null || echo 0) + 1 )); echo $n > .dry_n
SID=dry-$(basename $(dirname $(pwd)) 2>/dev/null)
echo '{"type":"system","subtype":"init","session_id":"dry-s"}'
echo "== turn $n: $(head -c 60 .prompt.md | tr '\n' ' ') | card: $(ls /workspace/card | tr '\n' ' ') | mine: $(ls forge/state/readings 2>/dev/null | tr '\n' ' ')" >> .dry_log
SITE=$(python -c "import json;s=[k for k in json.load(open('/workspace/card/names.json'))['sites'] if not k.endswith('.mlp')];print(s[1])")
rec() { printf '{"change": "%s", "expectation": "scripted"}\n' "$1" > record.json; }
case $n in
  1) mkdir -p probes/q; printf 'def make(M, tools):\n    return {}\n' > probes/q/probe.py
     echo '[{"kind": "probe", "dir": "probes/q", "why": "dry: the unmodified model as a probe"}]' > requests.json ;;
  2) cat > candidate/make_candidate.py <<PY
import torch
SRC = '''import torch


def g(h, p, info):
    return p["a"] * (h - h.mean(-1, keepdim=True))
'''


def make(M, tools):
    return {'weights': {}, 'modules': [{'site': '$SITE', 'source': SRC, 'params': {'a': torch.tensor(0.002)}}]}
PY
     rec "dry: eddy gain at $SITE"
     python /llma/anneal/kit.py check candidate > .dry_check 2>&1 ;;
  3) cat > candidate/make_candidate.py <<PY
import torch


def make(M, tools):
    n = 'blocks.7.norm1.bias' if 'blocks.7.norm1.bias' in M.params else [k for k in M.params if M.A.editable(k) and k.endswith('bias')][-1]
    return {'weights': {n: torch.full_like(M.params[n].cpu(), 0.05)}, 'modules': []}
PY
     rec "dry: a constant bias at the output end (positive control: TRIVIAL_TWIN and OUTPUT_END expected)" ;;
  4) echo '{"change": "no declaration"}' > record.json ;;
  *) echo '{"exhausted": "dry: done"}' > record.json ;;
esac
echo '{"type":"result","subtype":"success","result":"dry s '$n'","session_id":"dry-s"}'
