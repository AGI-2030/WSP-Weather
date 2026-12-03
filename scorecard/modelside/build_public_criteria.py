"""Public criteria package everything the agent and the no-LLM baselines may see about the
formal criteria, ready to copy into a sandbox unchanged. Built from frozen ERA5-only files; contains NO model output of
any year (checked: no file under scores/ or any rollout output is read).

  python build_public_criteria.py --root ROOT --out ROOT/public_criteria_v3
Contents:
  README.md                 the three gates, decision rules, item families and definitions, target years, what is
                            formal and what is a non-formal diagnostic
  criteria.json             190 item names, kinds (one/two-sided), requirements per item, critical T*, alpha3,
                            gate-1 rules per channel (adopted rung, K, f*_c) and gate-2 rule; per target year
  targets/gate3_<Y>.npz     frozen gate-3 parameters for the development years 2017 and 2018
  targets/gate1_<Y>.npz     frozen gate-1 parameters for the development years 2017 and 2018
  SHA256SUMS
The 2016 and 2022 parameter files are not included (2016 is for the controller and researchers, 2022 for the final
acceptance); their rules and the critical value are the same as stated in criteria.json.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorecard as SC  # noqa: E402

DEV = (2017, 2018)
FAMILY_DEF = {
    'F1': 't2m: annual mean of the monthly zonal means in 6 latitude bands (90-60N, 60-30N, 30N-0, 0-30S, 30-60S, '
          '60-90S); two-sided',
    'R1': 'annual mean of the regional monthly means (regions NH 30-90N, TR 30S-30N, SH 30-90S; exact cell areas) of '
          '10 core channels; two-sided',
    'R2': 'first annual harmonic of the regional monthly means: A_c = 2 mean_m(x_m cos phi_m), A_s = 2 mean_m(x_m sin '
          'phi_m), phi_m = 2 pi (m + 0.5)/12; two-sided',
    'F3r': 'log Gleckler space-time RMSE over the region: sqrt(mean_m area-mean (x_m - ref_m)^2), ref = per-gridpoint '
           'median of the fit years monthly maps; one-sided (larger = worse)',
    'WD': 'log of the 12-month mean of the 1-D Wasserstein-1 distance between the area-weighted distribution of 6-hourly '
          'anomalies (minus the own month mean) of the trajectory and the mean quantile function of the fit years; '
          '100 quantile levels; one-sided',
    'SW': 'log sliced Wasserstein-1 of the 10-channel standardised anomaly vector over 32 fixed directions, per region; '
          'one-sided',
    'F5m': 'log zonal kinetic-energy band energy at 500 hPa (0.25 deg u, v on the 15th 00Z of each month; 30-60 deg band '
           'mean), bands k 1-9, 10-39, 40-89, NH/SH x DJF/JJA; two-sided',
    'F6': 'log ratio of mean ageostrophic to geostrophic wind speed, 850 and 500 hPa, 30-70 deg per hemisphere, '
          'DJF/JJA, above-ground points only; two-sided',
    'F8r': 'log RMS hypsometric residual (z500 - z850 vs R_d Tv ln(850/500)), regions x DJF/JJA, 850 hPa above-ground '
           'mask; two-sided',
    'F9': 'in-year linear trend of the global mean dry-air surface pressure sp - g tcwv; two-sided, no trend fit across '
          'years',
    'F10': 'log area-mean variance of 2.5-6 day band-pass z500 (Lanczos, 121 weights), N Pacific 30-60N 140-220E and '
           'N Atlantic 30-60N 280-350E, DJF/JJA; two-sided',
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(SC.ROOT_DEFAULT))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    root = Path(a.root)
    a3 = root / 'a2v3'
    out = Path(a.out) if a.out else root / 'public_criteria_v3'
    if out.exists():
        raise SystemExit(f'{out} exists; a package is built once (rebuild into a new directory, e.g. --out .../public_criteria_v3_r2)')
    (out / 'targets').mkdir(parents=True)
    thr = json.loads((a3 / 'thresholds_v3.json').read_text())
    add = json.loads((a3 / 'addendum_v3_targets.json').read_text())
    tgt = {}
    for Y in DEV:
        T = SC.Thresholds(root, Y)
        z = np.load(T.g3file)
        np.savez(out / 'targets' / f'gate3_{Y}.npz', **{k: z[k] for k in z.files
                                                        if k.endswith(f'_{Y}') or k in ('names', 'kinds', 'flat',
                                                                                         'formal_mask_input', 'critical')})
        np.savez(out / 'targets' / f'gate1_{Y}.npz', **{k: v for k, v in T.g1.items()},
                 fit_years=np.array(T.fit_years))
        import shutil as _sh
        _sh.copy(root / 'a2v3' / f'monthly_ref_{Y}.npz', out / 'targets' / f'monthly_ref_{Y}.npz')
        tgt[str(Y)] = {'fit_years': T.fit_years, 'y0_formal_jan1': float(Y),
                       'gate1': {'K_rc': dict(zip(SC.CH20, [int(v) for v in T.g1['K_rc']])),
                                 'fstar': dict(zip(SC.CH20, [float(v) for v in T.g1['fstar']])),
                                 'K_rd': dict(zip(SC.CH20, [int(v) for v in T.g1['K_rd']]))},
                       'files': {'gate3': f'targets/gate3_{Y}.npz', 'gate1': f'targets/gate1_{Y}.npz'}}
    names, kinds = T.names, T.kinds
    crit = {'version': 'public criteria from thresholds_v3 + addendum (ERA5 1990-2018 only)',
            'thresholds_v3_sha256': sha(a3 / 'thresholds_v3.json'),
            'addendum_sha256': sha(a3 / 'addendum_v3_targets.json'),
            'contains_model_output': False,
            'gate1': {'R-a': 'any non-finite value -> unstable',
                      'R-c': 'per channel: area fraction outside the per-gridpoint same-month pooled [P1, P99] of the fit '
                             'years > f*_c for K_c consecutive 6-hourly steps -> unstable',
                      'R-d': 'per channel: global mean or global std outside [min - f_rd r, max + f_rd r] of the fit '
                             'years same-month values for K consecutive steps -> unstable',
                      'adopted_rung': thr['gate1']['adopted_rung'],
                      'ladder': [{k: r[k] for k in ('rung', 'K', 'fstar_mult', 'rd_factor')} for r in thr['gate1']['ladder']]},
            'gate2': {'rule': 'paired RMSE ratio to the original model, one-sided 95% upper bound <= 1.05 from a '
                              'moving-block bootstrap over consecutive starts (block 15); co-primary endpoints z500 and '
                              't850 at day 5; WB2 definitions on the 1.5 deg grid',
                      'margin': 1.05},
            'gate3': {'m': len(names), 'names': names, 'kinds': kinds,
                      'requires': {n: sorted(SC.item_requires(n)) for n in names},
                      'family_definitions': FAMILY_DEF,
                      'core_channels': SC.CORE, 'regions': {'NH': [90, 30], 'TR': [30, -30], 'SH': [-30, -90]},
                      'z': 'z = (s - a - b y0) / (sigma sqrt(1 + 1/n_eff + (y0 - ybar)^2 / Sxx n / n_eff)); trend fit '
                           'over the fit years; F9 without trend',
                      'statistic': 'T = max_i t_i, t_i = z_i for one-sided items (kind log1), |z_i| otherwise; the '
                                   'model value s of each item comes from ONE one-year trajectory',
                      'formal_reading': 'the trajectory started 1 January 00Z of the scoring year, 1460 steps, trend '
                                        'coordinate y0 = Y ; other one-year trajectories are '
                                        'reported per trajectory with y0 = Y + (m - 1)/12 and do not change the '
                                        'decision',
                      'reading_reference': 'T of a single real ERA5 year (29 held-out years): min 1.87, median 3.12, '
                                           '2nd largest 4.27, max 4.95',
                      'critical_T': thr['gate3']['critical_T'], 'alpha3': thr['gate3']['alpha3'],
                      'decision': 'deviates if T > critical_T'},
            'target_rule': add['target_rule'],
            'targets': tgt,
            'formal_vs_diagnostic': 'formal: gate 1 on 12 one-year rollouts from 00Z on the 1st of each month of a '
                                    'scoring year, gate 3 on the 1 January one, gate 2 on 183 starts (2016 for process '
                                    'checks, 2022 for the final acceptance). Anything else (other starts, shorter '
                                    'runs, development years) is a non-formal diagnostic.',
            'monthly_readings': {'what': 'as each calendar month completes inside a run: regional monthly means of the '
                                         '10 core channels, per-month W1 and sliced W1 of own-month anomalies, '
                                         '15th-00Z 500 hPa band energy; each placed among the fit years of the target '
                                         '(standardised anomaly, rank, outside-range flag)',
                                 'files': {str(Y): f'targets/monthly_ref_{Y}.npz' for Y in DEV},
                                 'status': 'readings, not gate-3 z values; partial months are skipped'},
            'development_tools': 'experiments.py rollout/paired/onestep/short; gate 1 judged online with optional '
                                 'stop at first trigger; every result states steps_run and the first rule/channel/step; '
                                 'forwards are counted by purpose'}
    (out / 'criteria.json').write_text(json.dumps(crit, indent=1))
    shutil.copy(HERE / 'PUBLIC-README.md', out / 'README.md')
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))
    print(json.dumps({'out': str(out), 'files': [str(p.relative_to(out)) for p in files]}))


if __name__ == '__main__':
    main()
