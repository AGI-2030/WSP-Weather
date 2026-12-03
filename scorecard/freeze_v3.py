"""Freeze thresholds v3: gate 1 v3 + gate 2 (unchanged) + gate 3 v3 -> ROOT/a2v3/thresholds_v3.json.
ERA5 1990-2018 only; no model output read; 2019 untouched.

  python freeze_v3.py --root ROOT
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

CODE = ['stats.py', 'spectra.py', 'null_model.py', 'gate1_calib.py', 'era5_year_stats.py', 'regrid.py', 'skill.py',
        'check_year.py', 'a2_finalize.py', 'dist_year.py', 'gate3_v2.py', 'tails_year.py', 'gate1_v3.py', 'gate3_v3.py',
        'freeze_v3.py']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    here = Path(__file__).parent
    a3 = root / 'a2v3'
    g1 = json.loads((a3 / 'gate1_v3_calib.json').read_text())
    g3 = json.loads((a3 / 'null_T_v3.json').read_text())
    v1 = json.loads((root / 'a2' / 'thresholds_v1.json').read_text())
    v2 = json.loads((root / 'a2v2' / 'thresholds_v2.json').read_text())
    years = g3['years']
    assert years == g1['years'] == list(range(1990, 2019))
    oks = {p.name: p.read_text().strip() for p in sorted((root / 'era5_1p5').glob('*.npy.ok'))
           if int(p.name.split('_')[-1][:4]) in years}
    assert len(oks) == len(years)
    tails = {str(y): sha(root / 'tails' / f'tails_{y}.npz') for y in years}
    thr = {
        'version': 'thresholds_v3', 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'declaration': 'Derived from ERA5 1990-2018 only. No model output of any kind was read. ERA5 2019 and 2020 '
                       'were not read.',
        'fit_years': '1990-2018', 'n_outer_years': len(years),
        'year_roles': {'development (agent and all baselines)': [2017, 2018], 'repeated scoring': 2016,
                       'final scoring, once': 2019},
        'supersedes': {'thresholds_v2': {'file': 'a2v2/thresholds_v2.json', 'sha256': sha(root / 'a2v2' / 'thresholds_v2.json')},
                       'thresholds_v1': {'file': 'a2/thresholds_v1.json', 'sha256': sha(root / 'a2' / 'thresholds_v1.json')}},
        'relaxations_and_reasons': [
            {'what': 'fit years extended to 1990-2018 and final scoring moved from 2018 to 2019; 2018 becomes a '
                     'development year visible to the agent and baselines',
             'reason': 'decided before any model output was read (year roles above); '
                       'adds one null year (alpha3 1/29 -> 1/30) and the most recent climate to the fit'},
            {'what': 'gate 1 R-c bounds: per-gridpoint min/max of the fit years +/- 10% range -> pooled P1/P99; '
                     'relaxation ladder applied per (rule, channel) instead of to all channels at once',
             'reason': 'v1 bounds were set by single events (sample extremes grow with the number of fit years) and '
                       'two channels (z50 R-d in 2002, z1000 R-c in 1990) forced K = 28 and f_rd = 1.0 on all 20 '
                       'channels; calibration uses ERA5 nested leave-one-year-out only'}],
        'spec': {'version': 'gate 1 v3, gate 3 v3'},
        'code_sha256': {f: sha(here / f) for f in CODE},
        'input_year_files_sha256': oks,
        'tails_files_sha256': tails,
        'gate1': {
            'rules': 'R-a non-finite; R-c per channel: per-gridpoint same-month bounds [P1, P99] of the pooled 6-hourly '
                     'samples of the fit years (numpy linear quantile, exact from 40-value per-year tails), area '
                     'fraction outside > f*_c for K_c consecutive steps; R-d per channel: global mean or std outside '
                     '[min - f_rd r, max + f_rd r] of the fit years same-month values for K consecutive steps',
            'ladder': [{'rung': i + 1, 'K': r['K'], 'fstar_mult': r['mult'], 'rd_factor': r['f_rd'],
                        'rc_trigger_years': r['rc_trigger_years'], 'rd_trigger_years': r['rd_trigger_years']}
                       for i, r in enumerate(g1['ladder'])],
            'adopted_rung': g1['adopted_rung'],
            'downgraded_to_diagnostic': g1['downgraded_to_diagnostic'],
            'outer_triggers_after_adoption': g1['outer_triggers_after_adoption'],
            'alpha1_upper95': g1['alpha1_upper95'],
            'alpha1_note': f'0 of {len(years)} outer years trigger any formal rule; rule of three gives 3/{len(years)}',
            'model': g1['model'],
            'model_file': 'a2v3/gate1_v3_model.npz', 'model_file_sha256': sha(a3 / 'gate1_v3_model.npz'),
            'calib_file': 'a2v3/gate1_v3_calib.json', 'calib_file_sha256': sha(a3 / 'gate1_v3_calib.json'),
            'proxy_test': g1['proxy']},
        'gate2': dict(v1['gate2'], inits={'2016': '2016 every 2nd day 00Z (183)', '2019': '2019 every 2nd day 00Z (183)'},
                      note='rule unchanged; the 6 extra 1st-of-month frames in the download are for one-year rollouts, '
                           'not gate 2'),
        'gate3': {'m': g3['m'], 'names_sha256': hashlib.sha256('\n'.join(g3['names']).encode()).hexdigest(),
                  'list_equal_to_v2': g3['names'] == json.loads((root / 'a2v2' / 'null_T_v2.json').read_text())['names'],
                  'mode': 'trend', 'critical_T': g3['critical_for_model'], 'argmax_year': g3['argmax_year'],
                  'alpha3': g3['alpha3'],
                  'decision': 'deviates if T_model = max_i |z_i| (log1 kinds: z_i) > critical_T',
                  'end_to_end_flagged': g3['end_to_end_flagged_gate3'], 'n_flagged': g3['n_flagged_gate3'],
                  'n_non_normal_p01': g3['normality']['n_non_normal_p01'],
                  'model_targets': g3['model_targets'],
                  'pi_halfwidth_ratio_2019_over_2016': g3['pi_halfwidth_ratio_2019_over_2016'],
                  'formal_mask': {'rule': v2['gate3']['formal_mask']['rule'].replace('28 yr', '29 yr'),
                                  'mask_input_sha256': g3['formal_mask_input_sha256']},
                  'bh_listing': 'BH-FDR q = 0.10 for listing only, parametric p from t(n_eff - 2)',
                  'model_file': 'a2v3/gate3_v3_model.npz', 'model_file_sha256': sha(a3 / 'gate3_v3_model.npz'),
                  'null_file': 'a2v3/null_T_v3.json', 'null_file_sha256': sha(a3 / 'null_T_v3.json')},
        'diagnostic_1000hPa_geostrophic_ratio': v1['diagnostic_1000hPa_geostrophic_ratio'],
        'diagnostics_from_v1_list': v2['diagnostics_from_v1_list'],
        'revision_rule': 'only bug fixes or tightening; every revision reruns A2 as a new version; 2019 once, on the '
                         'final frozen version'}
    txt = json.dumps(thr, indent=1, ensure_ascii=False, default=float)
    (a3 / 'thresholds_v3.json').write_text(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    (a3 / 'thresholds_v3.json.sha256').write_text(h + '\n')
    print(json.dumps({'thresholds_v3_sha256': h, 'gate3_crit': g3['critical_for_model'],
                      'gate3_flagged': g3['end_to_end_flagged_gate3'], 'gate1_adopted': g1['adopted_rung']}))


if __name__ == '__main__':
    main()
