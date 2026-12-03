# Data, Thresholds and Checkpoints

Everything below is built from public ERA5 data (WeatherBench 2 and ARCO-ERA5 on Google Cloud Storage, anonymous HTTPS) and the public model checkpoints. Nothing needs model output except the final experiments.

Pick one data root, `DATA`, and use it everywhere: it is `project_root` in `configs/machine.json`, and `export LLMA_ROOT=DATA` before running the scripts below (the initial-condition fetchers and `models/ic13.py` locate `DATA/weather/` through it). The scorecard files live in `DATA/waterlevel/` (the historical name the code expects); model inputs and checkpoints live in `DATA/weather/`.

Downloads use `curl`. An optional second HTTP route can be given with `WSP_HTTP_PROXY=http://host:port`; without it every transfer is direct. On links where long connections slow down, the `--seg` options switch to byte-range downloads (`data/seg_dl.py`).

Scorecard scripts are run from `scorecard/` (they import each other by module name). Long CPU steps take `--procs`; numbers in comments are what the paper's run used.

## 1. ERA5 at 1.5° for the scorecard (1990–2018, 2020, 2022)

```bash
cd data
for y in $(seq 1990 2018) 2020; do python fetch_year.py --year $y --out DATA/waterlevel/era5_1p5; done
python fetch_1p5.py --start 2022-01-01T00 --end 2023-01-01T00 --out DATA/waterlevel/era5_1p5/era5_1p5_2022.npy --raw /tmp/raw2022
cd ../scorecard
for y in $(seq 1990 2018) 2020 2022; do python check_year.py --year-file DATA/waterlevel/era5_1p5/era5_1p5_$y.npy --strict --write-ok; done
```

Output: `era5_1p5_<year>.npy`, float32 `[T, 22, 121, 240]`, 6-hourly, latitude 90 → −90. `fetch_year.py` reads the store that ends in 2021; `fetch_1p5.py` reads the newer store for 2022. `check_year.py --write-ok` writes the `.ok` file (the year file's SHA-256) that the statistics step requires; it is written only when the check finds no fatal error.

## 2. Scorecard calibration (ERA5 only, no model output)

All steps read `DATA/waterlevel` (`--root DATA/waterlevel`) and write into it.

| Step | Command (in `scorecard/`) | Writes |
|---|---|---|
| Zonal KE spectra | `python spectra.py fetch --years 1990-2018 --out DATA/waterlevel/spectra_ref` | `spectra_ref/spec_era5_<y>.npz` |
| Per-year statistics | `python era5_year_stats.py --root DATA/waterlevel --years 1990-2018 --once` | `stats_era5/stats_era5_<y>.npz` |
| Distribution scale (v2) | `python dist_year.py --root DATA/waterlevel --make-scale 2003` | `v2check/scale.json` |
| Distribution quantiles (v2) | `python dist_year.py --root DATA/waterlevel --years 1990-2018` | `v2check/dist/dist_<y>.npz` |
| Thresholds v1 | `python a2_finalize.py --root DATA/waterlevel` (runs `gate1_calib.py` and `null_model.py`) | `a2/thresholds_v1.json`, `a2/gate1_model.npz`, `a2/gate3_model.npz` |
| Gate 3 v2 | `python gate3_v2.py --root DATA/waterlevel` | `a2v2/null_T_v2.json`, `a2v2/thresholds_v2.json` |
| Per-year tails | `python tails_year.py --root DATA/waterlevel --years 1990-2018` | `tails/tails_<y>.npz` |
| Gate 1 v3 | `python gate1_v3.py pool --root DATA/waterlevel` then `python gate1_v3.py calib --root DATA/waterlevel` | `a2v3/pooled_tails.npz`, `a2v3/gate1_v3_model.npz` |
| Gate 3 v3 | `python gate3_v3.py --root DATA/waterlevel` | `a2v3/null_T_v3.json`, `a2v3/gate3_v3_model.npz` |
| Freeze v3 | `python freeze_v3.py --root DATA/waterlevel` | `a2v3/thresholds_v3.json` |
| Target years | `python targets_v3.py --root DATA/waterlevel --years 2017,2018,2020,2022` and `python gate1_targets.py --root DATA/waterlevel --years 2016,2019,2017,2018` | `a2v3/gate3_target_<Y>.npz`, `a2v3/gate1_target_<Y>.npz`, `a2v3/gate3_v3_ztables.npz` |
| Monthly references | `python monthly_refs.py --root DATA/waterlevel --years 2017,2018,2020` | `a2v3/monthly_ref_<Y>.npz` |
| Gate 3 v4 (above-ground mask) | `python gate3_v4.py dist --root DATA/waterlevel`, then `check`, then `calib` | `a2v4/dist/`, `a2v4/null_T_v4.json`, `a2v4/gate3_v4_model.npz`, `a2v4/gate3_v4_ztables.npz` |
| Gate 1 mask readings | `python gate1_mask_impact.py --root DATA/waterlevel --years 2017,2018` | `a2v4/gate1_mask_impact.npz` |
| Public criteria package | `python modelside/build_public_criteria.py --root DATA/waterlevel --out DATA/waterlevel/public_criteria_v3` | `public_criteria_v3/` (what the agents read) |

Each step records the SHA-256 of its inputs and of the scorecard code. `gate3_v4.py check` must reproduce the v3 null with the masks switched off before `calib` is trusted. The 2020 held-out scoring uses the 2019 target parameters (`thr_year_map` in `configs/machine.example.json`): fit years 1990–2018, so 2019 and 2020 are never fit.

`results/calibration/` in this repository holds the resulting v4 parameter summary used for the paper's 2020 scoring, for comparison.

## 3. Model inputs

**Pangu-Weather and SFNO: 13-level initial conditions** (raw WeatherBench 2 chunks, decoded by `models/ic13.py`):

```bash
cd data
python fetch_frames.py --set dev1718 --out DATA/weather/frames_dev1718 --status /tmp/st --no-upload   # also the time list of batch B
python fetch_ic13_sets.py --batches A2,B,D --status /tmp/ic13_status  # ic13_2020, ic13_dev1718, ic13_2020x
python fetch_w100.py --out DATA/weather/sfno_w100_dev/arco            # SFNO's 100 m wind for the 2017/2018 starts
```

`ic13_dev1718` holds every development time (2017–2018); `ic13_2020` the 2020 month starts. Batch D (`ic13_2020x`) holds the 36 extra 2020 starts that, with the 12 month starts of `ic13_2020`, make up the 48 held-out starts of the SFNO ablation (`baselines/paths.example.json`). The ablation's 2016 starts come from `python ../models/fetch_ic13.py --out DATA/weather/ic13_2016`.

**FourCastNet v0: 20-channel frames** `[20, 721, 1440]` (`frames_dev1718` from the first command above; 2020 is built from the 2020 initial conditions):

```bash
python ic13_to_frames.py --ic DATA/weather/ic13_2020 --out DATA/weather/frames_2020
```

**Short-range skill climatology** (anomaly correlation, optional): `python fetch_clim.py --out DATA/clim`.

## 4. Checkpoints

| Model | Where the code expects it | Source |
|---|---|---|
| SFNO (73 channels, small) | `DATA/weather/models/sfno_73ch_small/` | NVIDIA Earth2Studio SFNO package (downloaded on first load by `earth2studio`) |
| Pangu-Weather 6h | `DATA/weather/models/pangu_weather/pangu_weather_6.onnx` | official Pangu-Weather release; the editable PyTorch module is the `pangu_weather` port (see `requirements.txt`), which loads these weights |
| FourCastNet v0 | `DATA/weather/weights/backbone.ckpt` | official FourCastNet release (backbone checkpoint, global means/stds) |

These paths are the defaults in `configs/machine.example.json` (`data.weights`) and `models/wx_models.py`.

## 5. Export trees for a run

```bash
cp configs/machine.example.json configs/machine.json   # fill in DATA and the other paths
python anneal/export.py --machine configs/machine.json --model sfno
```

`export.py` builds `exports_root/<model>/dev` (development data only, mounted in every agent's sandbox) and `exports_root/<model>/retest` (2020, mounted only for the controller's final retest), with scoring-year keys removed from the parameter files. The year 2022 is never exported.
