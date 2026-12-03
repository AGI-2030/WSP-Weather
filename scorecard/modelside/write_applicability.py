"""Write a model's applicability list  from its channel list ONLY, before any of its output is read.

  python write_applicability.py --model v0 --provided all+spec500 --out DIR
  python write_applicability.py --model pangu --provided "u10 v10 t2m msl t850 ..." --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as SC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--provided', required=True)
    ap.add_argument('--root', default=str(SC.ROOT_DEFAULT))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    prov = a.provided.replace('all', ' '.join(SC.CH20)).replace('+', ' ').split()
    bad = [p for p in prov if p not in SC.CH20 and p != 'spec500']
    if bad:
        raise SystemExit(f'unknown channels {bad}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / 'applicability.json'
    if dst.exists():
        raise SystemExit(f'{dst} exists: an applicability list is written once, before any output is read')
    if any(out.glob('year_*.json')) or any(out.glob('skill_*.json')):
        raise SystemExit('model outputs already exist in this directory; refusing to write the list after them')
    z = np.load(root / 'a2v3' / 'gate3_v3_ztables.npz')
    names, kinds = [str(v) for v in z['names']], [str(v) for v in z['kinds']]
    ap_ = SC.applicability(a.model, prov, names, kinds, ztab=z)
    ap_['ztables_sha256'] = SC.sha(root / 'a2v3' / 'gate3_v3_ztables.npz')
    dst.write_text(json.dumps(ap_, indent=1))
    print(json.dumps({k: ap_[k] for k in ('model', 'gate3_m', 'gate3_critical_T', 'gate3_nested_false_alarms')}))


if __name__ == '__main__':
    main()
