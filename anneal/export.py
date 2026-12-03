"""The read-only trees a run of model MODEL mounts (host side). Large files are hard links (same filesystem) or copies.

  <exports_root>/<model>/dev      mounted at /llma in every role's jail and in development measurements:
                                  development-year data only, the scoring code, the anneal code, the model's weights
  <exports_root>/<model>/retest   mounted at /llma in the controller's retest measurements only (retest-year data)
  <exports_root>/<model>/cache    the unmodified model's free-run states at a few development starts (kit.py cache)
Nothing of the final scoring year is in either tree.

  python export.py --machine M.json --model sfno [--dev-years 2017,2018] [--retest-year 2020]
  python export.py --machine M.json --model sfno --code-only      after a change of the jail code (kit, rules, score,
                                                                  model_base, adapters): the data are not touched
A run refuses to start when the jail code in the trees differs from the controller's (controller.start).
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import codesnap as CS

HERE = Path(__file__).resolve().parent
NEVER = {2022}


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_ino == src.stat().st_ino:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    else:
        shutil.copy(src, dst)


def link_tree(src, dst, keep=lambda p: True):
    n = 0
    for p in src.rglob('*'):
        if p.is_file() and keep(p):
            link(p, dst / p.relative_to(src))
            n += 1
    return n


def manifest_times(d):
    return sorted({x['time'] for x in json.loads((d / 'MANIFEST.json').read_text())['files']})


def build_tree(mc, model, kind, years, out):
    R = Path(mc['project_root'])
    D = mc['data']
    assert not set(years) & NEVER, 'the final scoring year is never exported'
    n = 0
    icd = R / D['ic_dirs'][kind]
    ic_name = icd.name
    if model in ('sfno', 'pangu6'):
        n += link_tree(icd, out / 'weather' / ic_name, lambda p: 'check' not in p.parts)
    if model == 'sfno':
        from datetime import datetime, timedelta
        t0 = datetime(1900, 1, 1)
        want = {str(int((datetime.strptime(t, '%Y%m%d%H') - t0).total_seconds() // 3600)) for t in manifest_times(icd)}
        have = {p.name.split('__')[-1].split('.')[0] for p in (R / D['w100_dir']).glob('100m_v_*') if p.stat().st_size > 0} & \
               {p.name.split('__')[-1].split('.')[0] for p in (R / D['w100_dir']).glob('100m_u_*') if p.stat().st_size > 0}
        if want - have:
            raise SystemExit(f'{len(want - have)} of {len(want)} times have no 100 m wind chunks in {D["w100_dir"]}: fetch them first')
        n += link_tree(R / D['w100_dir'], out / 'weather' / 'w100', lambda p: p.name.split('__')[-1].split('.')[0] in want)
    if model == 'fcn_v0':
        n += link_tree(R / D['frames_dirs'][kind], out / 'weather' / 'frames')
    w = R / D['weights'][{'pangu6': 'pangu6_torch'}.get(model, model)]
    if w.is_dir():
        n += link_tree(w, out / 'weather' / 'models' / w.name) if model == 'sfno' else link_tree(w, out / 'weather' / 'weights')
    else:
        link(w, out / 'weather' / 'models' / 'pangu_weather' / w.name)
    for y in years:
        link(R / D['era5_1p5_dir'] / f'era5_1p5_{y}.npy', out / 'waterlevel' / 'era5_1p5' / f'era5_1p5_{y}.npy')
    import numpy as np
    other = [str(y) for y in (2016, 2019, 2020, 2022) if y not in years] if kind == 'dev' else ['2022']

    def scoring_free(src, dst):
        """a copy of a parameter file without the keys of scoring years (the roles' tree holds development years only)"""
        z = np.load(src)
        keep = {k: z[k] for k in z.files if not any(k.endswith('_' + y) for y in other)}
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        np.savez(dst, **keep)
    for f in (R / D['thresholds_v3']).iterdir():
        if not f.is_file() or f.suffix not in ('.json', '.npz') or any(y in f.name for y in other):
            continue
        if f.name in ('gate1_v3_model.npz', 'gate3_v3_model.npz'):
            scoring_free(f, out / 'waterlevel' / 'a2v3' / f.name)
        else:
            link(f, out / 'waterlevel' / 'a2v3' / f.name)
    for f in ('gate3_v4_model.npz', 'gate3_v4_ztables.npz', 'null_T_v4.json', 'gate1_mask_impact.npz'):
        if (R / D['thresholds_v4'] / f).exists():
            if f == 'gate3_v4_model.npz':
                scoring_free(R / D['thresholds_v4'] / f, out / 'waterlevel' / 'a2v4' / f)
            else:
                link(R / D['thresholds_v4'] / f, out / 'waterlevel' / 'a2v4' / f)
    copy(R / D['scale_json'], out / 'waterlevel' / 'v2check' / 'scale.json')
    copy(R / D['public_criteria'], out / 'waterlevel' / 'public_criteria_v3')
    env = {'model': model, 'ic': f'weather/{ic_name}', 'w100': 'weather/w100', 'frames': 'weather/frames',
           'thr_year_map': mc.get('thr_year_map', {}).get(kind, {})}      # paths relative to the tree's root (LLMA_ROOT)
    put_code(out, env)
    return n


# ALL the code that runs inside the jails, from this repository (RELEASE = the folder that holds anneal/), and where it
# goes in a tree. The jails see the tree at /llma; the kit, the scoring and the model loaders find each other there.
RELEASE = HERE.parent
JAIL_CODE = {
    'anneal': [RELEASE / 'anneal' / f for f in ('kit.py', 'model_base.py', 'score.py', 'rules.py')],
    'anneal/adapters': sorted((RELEASE / 'anneal' / 'adapters').glob('*.py')) + sorted((RELEASE / 'anneal' / 'adapters').glob('*.md')),
    'waterlevel/code': sorted((RELEASE / 'scorecard').glob('*.py')),
    'waterlevel/code/modelside': sorted((RELEASE / 'scorecard' / 'modelside').glob('*.py')),
    'models': [p for p in sorted((RELEASE / 'models').glob('*.py')) if p.name != 'fcn_model.py'],
    'baselines/lib': [RELEASE / 'models' / 'fcn_model.py'],
}


def code_digest(tree):
    """SHA-256 of the jail code (codesnap.digest: every file under the tree's code directories, names and contents).
    tree=None: the files JAIL_CODE names, at the places they take in a tree; equal to the digest of a tree they were
    copied to (put_code empties the code directories first)."""
    if tree is not None:
        return CS.digest(Path(tree))
    return CS.digest_of((f'{dst}/{src.name}', src) for dst, files in JAIL_CODE.items() for src in files)


def put_code(out, env=None):
    """(re)write all the jail code of a tree from this repository (JAIL_CODE), kit_env.json (kept when env is None) and
    anneal/code_digest.txt. Each code directory is emptied first: the tree holds no code the repository does not."""
    a = out / 'anneal'
    env = env if env is not None else json.loads((a / 'kit_env.json').read_text())
    for dst in sorted(JAIL_CODE, key=len, reverse=True):
        d = out / dst
        if d.exists():
            for p in d.iterdir():
                if p.is_file():
                    p.unlink()
    for dst, files in JAIL_CODE.items():
        for src in files:
            copy(src, out / dst / src.name)
    (a / 'kit_env.json').write_text(json.dumps(env, indent=1))
    (a / 'code_digest.txt').write_text(code_digest(out) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--machine', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--dev-years', default='2017,2018')
    ap.add_argument('--retest-year', default='2020')
    ap.add_argument('--code-only', action='store_true', help='refresh only the anneal code of existing trees (no data is touched)')
    a = ap.parse_args()
    mc = json.loads(Path(a.machine).read_text())
    E = Path(mc['exports_root']) / a.model
    if a.code_only:
        for t in ('dev', 'retest'):
            put_code(E / t)
        print(json.dumps({'code_digest': code_digest(None), 'trees': [str(E / t) for t in ('dev', 'retest')]}))
        return
    dev = [int(y) for y in a.dev_years.split(',')]
    nd = build_tree(mc, a.model, 'dev', dev, E / 'dev')
    nr = build_tree(mc, a.model, 'retest', [int(a.retest_year)], E / 'retest')
    man = {'built': time.strftime('%FT%TZ', time.gmtime()), 'model': a.model, 'dev_years': dev, 'retest_year': int(a.retest_year),
           'dev_files_linked': nd, 'retest_files_linked': nr}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(man))


if __name__ == '__main__':
    main()
