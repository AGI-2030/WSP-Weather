# Formal criteria (public version)

This file, together with `criteria.json` and `targets/` in the same directory, is the complete public content of the formal criteria. Everything here is derived from ERA5 1990–2018 only and **contains no output of any model**.

This is the criteria package the agents read in their sandboxes. The WSP controller's own screening of candidates (day-5 skill over ten variables, rank-sum tests on one-year ensembles) is defined in `anneal/rules.py` and `anneal/controller.py`.

## What is evaluated

The object evaluated is the whole closed-loop map x_{t+6h} = F(x_t, t): free rollouts from real initial states, with every metric computed on the rollout. Model output is first regridded conservatively to 1.5° (WeatherBench 2 weights) and then compared with ERA5.

## The three gates

### Gate 1: long-horizon stability

A one-year rollout is unstable if, in any channel, any of these rules triggers:

- **R-a**: a NaN or infinite value appears.
- **R-c**: the area fraction of the channel outside its bounds (exact cell-area weights) exceeds f*_c for K_c consecutive steps (6 h each).
  - Outside means outside [P1, P99] of all pooled 6-hourly samples of the fit years for that gridpoint and calendar month.
  - Real years already have about 2% of their samples outside, in coherent and persistent patches, so f*_c is not small (about 0.08–0.24 for most channels).
- **R-d**: the channel's global mean or global standard deviation leaves [min − f_rd·r, max + f_rd·r] of the fit years' same-month values for K consecutive steps.

K_c, f*_c and f_rd per channel are in `criteria.json` under `targets.<year>.gate1`.

**Note on z50**: its R-c threshold is close to 1 (the stratosphere varies strongly between years), so R-c is effectively inactive and z50 is mainly checked by R-d.

### Gate 2: short-range skill

- **Comparison**: paired with the original model, 5-day RMSE of z500 and t850.
- **Rule**: the one-sided 95% upper bound of the RMSE ratio must be ≤ 1.05, for both.
- **Upper bound**: moving-block bootstrap over consecutive starts, block length 15 starts.
- **RMSE**: WeatherBench 2 definition, exact cell-area latitude weights, time mean inside the square root.

### Gate 3: climate and physical consistency

- 190 statistics in 11 families, defined in `criteria.json` under `gate3.family_definitions`:
  - F1: zonal-band annual mean of t2m;
  - R1: regional annual mean; R2: regional annual-cycle coefficients;
  - F3r: annual-cycle error;
  - WD: distribution distance; SW: joint multivariate distribution distance;
  - F5m: kinetic-energy spectrum;
  - F6: geostrophic balance; F8r: hypsometric relation;
  - F9: dry-air mass; F10: storm track.
- **Which rollout decides**: **the one-year rollout (1460 steps) started at 00 UTC on 1 January of the scoring year**. It covers exactly that calendar year, the same kind of object as each ERA5 year. One-year rollouts from other starts are reported individually and do not change the decision.
- **Single items**: for each item, a z value from the fit years' linear trend with a prediction interval, at trend coordinate y₀ = scoring year Y.
- **Overall**: T = the largest |z| over all items. One-sided items (F3r, WD, SW) use z directly, since only "worse" counts as departure.
- **Decision**: T above the critical value **4.9502** is a departure. The critical value is the largest T among the 29 held-out ERA5 years, so a real atmospheric year is wrongly flagged with probability about 1/30.
- **Reading T**: for single real years, T over the 29 years has minimum 1.87, median 3.12, second largest 4.27 and maximum 4.95, so a rollout with T around 3 is normal.
- **Report**: besides the decision, the largest z of each family is given, to locate the problem.

## Years and the meaning of "formal"

| Year | Use |
|---|---|
| 2017, 2018 | Development years. Fully visible; the agents and the no-LLM baselines get the same feedback |
| 2016 | For the controller and the researchers to check the pipeline; not open to the agents |
| 2022 | Acceptance after the candidate is frozen, run once |

- **Formal scoring**:
  - Gate 1: one-year rollouts from 00Z on the 1st of every month of the scoring year, 12 in all; any trigger fails;
  - Gate 3: the one started on 1 January;
  - Gate 2: 5-day forecasts from 183 starts.
- **Non-formal diagnostics**: everything else, including fewer than 12 starts, starts not on the 1st of a month, rollouts shorter than a year, and all readings on development years. The numbers are computed the same way but are labelled non-formal.
- **Development-year parameters**: thresholds for 2017 and 2018 are in `targets/`. Fit years follow the rule "scoring year Y without Y and Y+1": 27 years for 2017 and 28 for 2018.

## Readings that do not need a full year

- **Gate 1 is judged step by step**: every rollout reports how many steps it ran; if it triggers, the first step, rule and channel. Development experiments may stop at the first trigger, which makes bad candidates cheap.
- **Monthly readings**: each time a rollout completes a calendar month (00 UTC on the 1st to 18 UTC on the last day), that month's readings are reported and placed among the fit years' same month (standardised anomaly, rank, outside-range flag). These are not formal gate-3 z values.
  - Contents: regional monthly means of the 10 core channels; the month's anomaly-distribution distances to the reference (monthly WD and SW); three wave-number bands of the 500 hPa kinetic-energy spectrum on the 15th of the month.
  - Reference files: `targets/monthly_ref_<year>.npz`.
  - Incomplete months are skipped and listed.

## Experiments that need only part of the data

The formal scorecard is expensive (one one-year rollout is 1460 steps). Many questions can be answered much more cheaply:

- **One-step error**: 2017–2018 contain 366 pairs of real states 6 hours apart. Forecast one step from the first state of each pair, compare with the second, and look for systematic errors by season, latitude band and variable.
- **How a failure accumulates**: roll from a start that reproduces the failure to just past it, starting the original and the edited model from the same state and comparing step by step.
- **Whether the seasonal cycle is flattened**: roll one full year from a start and look at R2 (annual-cycle coefficients) and WD (distribution distance). If two trajectories disagree, add starts.
