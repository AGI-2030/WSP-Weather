"""Assemble the four final evaluation results from paired, saved rollouts."""

import datetime as dt
from pathlib import Path

import numpy as np

import scorecard as SC
import stats as S
from spectra import band_energy


HISTORICAL_YEARS = range(1990, 2019)
STORM_KEYS = [f'{region} {season}' for region in S.STORM_REGIONS for season in S.SEASONS]
SPECTRAL_KEYS = [f'{hemisphere} {season} {band}' for hemisphere in ('NH', 'SH')
                 for season in S.SEASONS for band in ('1-9', '10-39', '40-89')]


def _json_values(values):
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values), values, None).tolist()


def annual_climate(monthly_t2m, storm_var_map, spectra):
    """Keep physical units for monthly T2M, storm-track variance and 500 hPa band energy."""
    if monthly_t2m is not None and np.shape(monthly_t2m) != (12, len(S.BANDS)):
        raise ValueError('monthly_t2m must contain 12 months by six latitude bands')
    storm = {}
    if storm_var_map is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            variance = np.exp(S.storm_track({'storm_var_map': storm_var_map})).ravel()
        storm = dict(zip(STORM_KEYS, _json_values(variance)))

    energy = {}
    for hemisphere in ('NH', 'SH'):
        monthly = (spectra or {}).get(f'{hemisphere}_500')
        if monthly is None:
            continue
        for season, months in S.SEASONS.items():
            bands = band_energy(np.asarray(monthly)[[month - 1 for month in months]].mean(0))
            merged = (bands[0] + bands[1], bands[2] + bands[3], bands[4])
            for name, value in zip(('1-9', '10-39', '40-89'), _json_values(merged)):
                energy[f'{hemisphere} {season} {name}'] = value

    return {'t2m_monthly_k': None if monthly_t2m is None else _json_values(monthly_t2m),
            'storm_variance_m2': storm, 'ke500_band_m2_s2': energy}


def _historical_climate(root):
    history = {}
    for year in HISTORICAL_YEARS:
        stats_path = root / 'stats_era5' / f'stats_era5_{year}.npz'
        spectra_path = root / 'spectra_ref' / f'spec_era5_{year}.npz'
        t2m, storm, spectra = None, None, {}
        if stats_path.exists():
            with np.load(stats_path) as data:
                t2m = data['monthly_zonal'][:, S.CI['t2m']]
                storm = data['storm_var_map']
        if spectra_path.exists():
            with np.load(spectra_path) as data:
                spectra = {name: data[name] for name in ('NH_500', 'SH_500') if name in data}
        history[year] = annual_climate(t2m, storm, spectra)
    return history


def _schedule_records(records, starts, label):
    records = list(records)
    by_start = {record['start']: record for record in records}
    if len(records) != len(starts) or by_start.keys() != set(starts):
        raise ValueError(f'{label}: expected one annual result for each scheduled start {starts}')
    return {start: by_start[start] for start in starts}


def _stability(records):
    by_start = {}
    for start, record in records.items():
        bad_step = record['first_nonfinite_step']
        range_hits = {rule: step for rule, step in record['gate1_hits'].items() if rule != 'R-a'}
        first_range = min(range_hits.values(), default=None)
        by_start[start] = {'completed_finite': bool(record['finite']), 'range_hits_at_step': range_hits,
                           'first_nonfinite_day': None if bad_step is None else bad_step / 4,
                           'first_persistent_range_day': None if first_range is None else first_range / 4}
    nonfinite = [start for start, result in by_start.items() if not result['completed_finite']]
    range_hits = [start for start, result in by_start.items() if result['range_hits_at_step']]
    return {'completed_finite': len(records) - len(nonfinite), 'scheduled': len(records),
            'nonfinite_starts': nonfinite, 'persistent_range_starts': range_hits, 'by_start': by_start}


def _short_skill(skill, ref_skill, year):
    t0 = dt.datetime(year, 1, 1)
    inits = [(t0 + dt.timedelta(days=2 * k)).strftime('%Y%m%d%H') for k in range(183)]
    for label, source in (('model', skill), ('reference', ref_skill)):
        if source is not None and source.get('inits') != inits:
            raise ValueError(f'{label}: expected 183 paired starts every two days from January 1 at 00Z')

    results = {}
    for var, day in SC.GATE2_ENDPOINTS:
        arrays = [np.asarray((source or {}).get('mse', {}).get(var, {}).get(str(day)), dtype=float)
                  for source in (skill, ref_skill)]
        if any(a.shape != (len(inits),) or not np.isfinite(a).all() or np.any(a < 0) for a in arrays):
            results[var] = {'status': 'unavailable', 'reason': 'missing or invalid paired MSE values'}
            continue
        values, baseline = arrays
        if baseline.mean() == 0:
            results[var] = {'status': 'unavailable', 'reason': 'reference RMSE is zero'}
            continue
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            ratio, upper = SC.block_bootstrap_ratio_upper(values, baseline)
            rmse, reference_rmse = float(np.sqrt(values.mean())), float(np.sqrt(baseline.mean()))
        if not np.isfinite([rmse, reference_rmse, ratio, upper]).all():
            results[var] = {'status': 'unavailable', 'reason': 'paired RMSE or confidence bound is undefined'}
            continue
        results[var] = {'status': 'evaluated', 'rmse': rmse,
                        'reference_rmse': reference_rmse, 'ratio': ratio,
                        'upper95': upper, 'noninferior': upper <= SC.GATE2_MARGIN}

    available = all(result['status'] == 'evaluated' for result in results.values())
    return {'n_scheduled': len(inits), 'lead_days': 5, 'noninferiority_margin': SC.GATE2_MARGIN,
            'units': {'z500': 'm^2/s^2', 't850': 'K'}, 'endpoints': results,
            'noninferior': all(result['noninferior'] for result in results.values()) if available else None}


def _metric(climate, family, key):
    value = climate.get(family)
    if key is not None:
        value = (value or {}).get(key)
    return None if value is None else _json_values(value)


def _summary(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {'median': np.median(a, axis=0).tolist(), 'min': np.min(a, axis=0).tolist(),
            'max': np.max(a, axis=0).tolist()}


def _evidence(model, reference, history, family, key=None):
    by_start = {}
    model_values, reference_values, differences = {}, {}, {}
    for start in model:
        a = _metric(model[start], family, key)
        b = _metric(reference[start], family, key)
        by_start[start] = {'model': a, 'reference': b}
        if a is not None and np.isfinite(np.asarray(a, float)).all():
            model_values[start] = a
        if b is not None and np.isfinite(np.asarray(b, float)).all():
            reference_values[start] = b
        if start in model_values and start in reference_values:
            differences[start] = np.asarray(a, float) - np.asarray(b, float)
    era5 = {year: _metric(climate, family, key) for year, climate in history.items()}
    era5 = {year: value for year, value in era5.items()
            if value is not None and np.isfinite(np.asarray(value, float)).all()}
    return {'by_start': by_start, 'paired_starts': list(differences), 'n_paired_starts': len(differences),
            'model_available_starts': list(model_values), 'reference_available_starts': list(reference_values),
            'model': _summary(list(model_values.values())), 'reference': _summary(list(reference_values.values())),
            'paired_model_minus_reference': _summary(list(differences.values())),
            'era5_historical': {'years': list(era5), 'summary': _summary(list(era5.values()))}}


def assemble(root, model, reference, year, year_status, years, ref_years, skill, ref_skill):
    """Report evidence for a fixed set of 12 monthly starts, with a descriptive ERA5 reference."""
    starts = [f'{year}-{month:02d}-01' for month in range(1, 13)]
    model_records = _schedule_records(years, starts, model)
    ref_records = _schedule_records(ref_years, starts, reference)
    model_climate = {start: (row.get('climate') or {}) if row['finite'] else {}
                     for start, row in model_records.items()}
    ref_climate = {start: (row.get('climate') or {}) if row['finite'] else {}
                   for start, row in ref_records.items()}
    day5 = _short_skill(skill, ref_skill, year)
    history = _historical_climate(Path(root))
    seasonal = _evidence(model_climate, ref_climate, history, 't2m_monthly_k')
    seasonal.update({'calendar_months': list(range(1, 13)), 'latitude_bands_north_to_south': [list(b) for b in S.BANDS],
                     'unit': 'K'})
    storm = {key: _evidence(model_climate, ref_climate, history, 'storm_variance_m2', key) for key in STORM_KEYS}
    spectra = {key: _evidence(model_climate, ref_climate, history, 'ke500_band_m2_s2', key) for key in SPECTRAL_KEYS}
    return {'model': model, 'reference': reference, 'target_year': year, 'year_status': year_status,
            'stability': {'model': _stability(model_records), 'reference': _stability(ref_records)},
            'five_day_skill': day5, 'seasonal_cycle': seasonal,
            'weather_activity': {'storm_variance_m2': storm, 'ke500_band_m2_s2': spectra},
            'historical_reference': 'ERA5 calendar years 1990–2018; descriptive median and range, no cutoff'}
