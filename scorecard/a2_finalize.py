"""Stage A2 driver: gate-1 calibration, gate-3 calibration with the pre-written fallback ladder, threshold freezing.
ERA5 only; no model output is read. Writes ROOT/a2/thresholds_v1.json (+ sha256 next to it).

Gate-3 fallback ladder (fixed before the run):
  step 0: mode = trend.   accept if the nested end-to-end false-alarm count n_flagged <= 2 (of 28).
  step 1: if n_flagged >= 3 and at least half of the flagged years are end years {1990, 1991, 2016, 2017}:
          mode = const (no trend), rerun; accept if n_flagged <= 2.
  step 2: otherwise (or if step 1 fails): mode = rank, rerun; accept if n_flagged <= 2.
  step 3: if still >= 3: keep the step-2 result and report the actual end-to-end false-alarm rate; no further change.

  nice -n 15 python a2_finalize.py --root ROOT [--procs 2] [--skip-gate1]
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
END_YEARS = {1990, 1991, 2016, 2017}
CODE = ['stats.py', 'spectra.py', 'null_model.py', 'gate1_calib.py', 'era5_year_stats.py', 'regrid.py', 'skill.py',
        'check_year.py', 'a2_finalize.py']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(cmd, log):
    with open(log, 'a') as f:
        f.write(f'\n=== {time.strftime("%FT%T")} {" ".join(cmd)}\n')
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    if r.returncode:
        raise SystemExit(f'failed: {cmd} (see {log})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--skip-gate1', action='store_true')
    a = ap.parse_args()
    root = Path(a.root)
    a2 = root / 'a2'
    a2.mkdir(exist_ok=True)
    log = a2 / 'a2_run.log'
    py = sys.executable
    if not a.skip_gate1:
        run([py, '-u', 'gate1_calib.py', '--root', str(root), '--procs', str(a.procs)], log)
    g1 = json.loads((a2 / 'gate1_calib.json').read_text())
    ladder = []
    mode = 'trend'
    for step in range(3):
        run([py, '-u', 'null_model.py', 'calibrate', '--root', str(root), '--mode', mode], log)
        r = json.loads((a2 / f'null_T_{mode}.json').read_text())
        fl = r['end_to_end_flagged_gate3']
        ladder.append({'step': step, 'mode': mode, 'n_flagged': len(fl), 'flagged': fl,
                       'critical_for_model': r['critical_for_model']})
        if len(fl) <= 2:
            break
        if step == 0 and sum(y in END_YEARS for y in fl) * 2 >= len(fl):
            mode = 'const'
        else:
            mode = 'rank'
            if step == 2:
                break
    final_mode = ladder[-1]['mode']
    g3 = json.loads((a2 / f'null_T_{final_mode}.json').read_text())
    # gate1 model file is written by gate1_calib; gate3_model.npz is rewritten by every null_model run, so the frozen
    # one corresponds to the LAST run; if the last run is not the accepted mode, re-run it so the npz matches.
    if ladder[-1]['mode'] != final_mode:
        run([py, '-u', 'null_model.py', 'calibrate', '--root', str(root), '--mode', final_mode], log)
    oks = {p.name: p.read_text().strip() for p in sorted((root / 'era5_1p5').glob('*.npy.ok'))}
    thr = {
        'version': 'thresholds_v1', 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'basis': 'ERA5 1990-2017 only; no model output read; 2018 untouched',
        'spec': {'version': 'v1'},
        'code_sha256': {f: sha(HERE / f) for f in CODE},
        'stats_sha256_set': g3['stats_sha256_set'],
        'input_year_files_sha256': oks,
        'gate1': {'rules': 'R-a non-finite; R-c per channel, per-gridpoint same-month bounds [min-0.1r, max+0.1r], area '
                           'fraction > f*_c for K consecutive steps; R-d per channel, global mean/std outside '
                           '[min-f_rd r, max+f_rd r] of same-month fit-year values for K steps',
                  'final_rung': g1['final_rung'], 'K': g1['final']['K'], 'fstar_mult': g1['final']['fstar_mult'],
                  'rd_factor': g1['final']['rd_factor'], 'range_ext': g1['final']['range_ext'],
                  'fstar_model': g1['final']['fstar_model'], 'downgraded_to_diagnostic': g1['downgraded_to_diagnostic'],
                  'ladder_summary': [{k: r[k] for k in ('K', 'fstar_mult', 'rd_factor', 'n_years_triggered')}
                                     for r in g1['ladder']],
                  'model_file': 'a2/gate1_model.npz', 'model_file_sha256': sha(a2 / 'gate1_model.npz')},
        'gate2': {'metric': 'RMSE ratio vs original v0, paired, WB2 definitions on 1.5 deg', 'margin': 1.05,
                  'test': 'one-sided 95% upper bound <= 1.05, moving-block bootstrap, block 15 inits, 10000 resamples',
                  'co_primary_endpoints': ['z500 day 5', 't850 day 5'], 'inits': '2016 every 2nd day 00Z (183)'},
        'gate3': {'m': g3['m'], 'candidates': g3['candidates'], 'dropped': g3['dropped'],
                  'names_sha256': hashlib.sha256('\n'.join(g3['names']).encode()).hexdigest(),
                  'mode': final_mode, 'critical_T': g3['critical_for_model'], 'argmax_year': g3['argmax_year'],
                  'alpha3': g3['alpha3'], 'decision': 'deviates if T_model = max_i |z_i| (log1 kinds: z_i) > critical_T',
                  'fallback_ladder': ladder, 'end_to_end_flagged': g3['end_to_end_flagged_gate3'],
                  'n_non_normal_p01': g3['normality']['n_non_normal_p01'],
                  'formal_mask': g3['formal_mask'],
                  'bh_listing': 'BH-FDR q = 0.10 for listing only, parametric p from t(n_eff - 2)',
                  'model_file': 'a2/gate3_model.npz', 'model_file_sha256': sha(a2 / 'gate3_model.npz'),
                  'null_file': f'a2/null_T_{final_mode}.json', 'null_file_sha256': sha(a2 / f'null_T_{final_mode}.json')},
        'diagnostic_1000hPa_geostrophic_ratio': {
            'status': 'diagnostic only: excluded from thresholds, FWER and pass/fail',
            'mask': g3['diag_1000hPa']['mask'], 'points_30_70': g3['diag_1000hPa']['points_30_70'],
            'era5_mean': g3['diag_1000hPa']['era5_mean'], 'era5_sd': g3['diag_1000hPa']['era5_sd']},
        'revision_rule': 'only bug fixes or tightening; every revision reruns A2 as a new version; 2018 once, on the final '
                         'frozen version'}
    txt = json.dumps(thr, indent=1, ensure_ascii=False, default=float)
    (a2 / 'thresholds_v1.json').write_text(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    (a2 / 'thresholds_v1.json.sha256').write_text(h + '\n')
    print(json.dumps({'thresholds_sha256': h, 'gate1_rung': g1['final_rung'], 'gate3_mode': final_mode,
                      'm': g3['m'], 'critical_T': g3['critical_for_model'], 'flagged': g3['end_to_end_flagged_gate3']}))


if __name__ == '__main__':
    main()
