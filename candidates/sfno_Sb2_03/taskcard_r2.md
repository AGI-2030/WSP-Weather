# Task card, round 2 (teacher). Advice, not a rule: every candidate is judged the same way.

Best version = **Sb1_02** (`/workspace/card/best/`): the one-sided seasonal module at B1 with student b's shift
direction. Everything below is measured on it. Scripts and outputs: `/workspace/card/teacher_notes/r2/`
(`FINDINGS_r2.md` is the index; `a*.py` turn 1, `b*.py` turn 2). Rerun before relying on them.
"Controller" = a controller reading (90 starts, 2 or 4 members). "Mine" = my own runs: one member, or 8-18 starts,
so weaker evidence. A PROBE or "diagnostic" below changes the STATE after each step: it is never a candidate and tells
you what is missing, not how to build it.

## 1. Where the best version stands, and what "kept" needs this round

| | gate 2 G | T per member | first gate-1 trigger | rules |
|---|---|---|---|---|
| Sb1_02 | 0.99785 | 16.1 17.8 15.7 14.0 | 278 272 169 343 | 5 7 6 8 |

- T is set in every member by one family: F6 hem0 500 JJA -14.0 .. -17.8, F6 hem0 850 JJA -12.0 .. -15.1, then
  F5m NH500 JJA 40-89 -11.0 .. -13.3. Behind them, at 9-12: R2 z50 NH As, F3r r850 SH / NH, WD v850 TR, R2 tcwv SH Ac.
- Keep rule in numbers (`rules.py` on the readings): T is better when all four members are below 13.95, or three are
  and the fourth is below 15.67. Gate 2 is better / worse when the bootstrap bounds of G - 0.99785 exclude zero.
  The first gate-1 trigger is worse only if three members trigger before step 169 and the fourth before 278
  (so R13's step 81 in every member would be worse). The number of rules (5 7 6 8) is worse at 8 9 9 9 or above.
- **Sb1_03 would not be kept on top of Sb1_02.** Its T (12.7 13.3 14.4 15.5) is better only at p = 0.057, and its
  gate 2 is WORSE than Sb1_02's (G 0.99877; bounds of the difference +0.00024 .. +0.00183). Section 3 says where
  that cost is.
- A small cost of one sign in most starts is called "worse" however small: Sb1_03's differences scaled by 0.25 would
  still be worse (bounds +0.00006 .. +0.00046). The same holds for a small gain: it is called "better".

## 2. Defect B is an amplitude: the wind that is not in balance with the mass field is too weak

Free run of the best version, June-August, 30-70N, against ERA5 (`a2_best_m0.out`, `a7_fast_by_scale.out`, mine):
- 500 hPa: mean |ageostrophic| x0.84, mean |geostrophic| x0.95. Ageostrophic variance: slow transients (> 1.2 days)
  x0.91, FAST transients x0.37, stationary x1.5. Rms divergence x0.64, rms vorticity x0.93.
- The fast part is missing at ALL zonal scales: x0.34 at wavenumbers 1-4, 0.39 at 5-10, 0.44 at 11-20, 0.32 at
  31-60. Only about 30 % of the missing transient variance is above wavenumber 30. 850 hPa: fast x0.54-0.66.
- Both hemispheres, both seasons (all 8 F6 items are negative, -6 .. -16).

What the network does with it (`a4_div_memory.out`, mine, 4 analyses):
- Poleward of 30 deg it does not carry divergent wind: the share of the input's divergent wind found in the output
  is -0.12 .. +0.12 at every level, and an input with none gives the same output amplitude. It rebuilds it every
  step at 0.87 of the true amplitude at 500 hPa (correlation 0.83), 0.97 at 850 hPa (0.95), 0.98 at 10 m (0.99).
  Amplitude = correlation is what a map trained on squared error does with the part it cannot predict.
- In 20S-20N it carries it (0.35-0.60).

Two diagnostics on top of the best version say how much is missing and what it costs:

| diagnostic (state after each step) | F6 | gate 2 | gate 1 |
|---|---|---|---|
| divergent wind x1.15, all levels, poleward of 25 deg (controller R13, 2 members) | all 8 items up 2.5-7 z: hem0 500 JJA -10.4 / -10.6, hem0 850 JJA -6.9 / -8.5, DJF items -1.7 .. -5.2. **T 12.2 / 10.6** | **G 1.0149: worse.** u10 x1.13 at step 1, every variable 1.005-1.027 at day 5 except t2m | **R-d r500 at step 81 in both members** |
| the same x1.30 (controller R14) | not run for a year: unstable in winter after step 40 (mine) | G 1.069 | - |
| the same x1.4 at 500 hPa only (mine, 18 starts, `b3_probe_variants_500.out`) | - | G-like 1.0032 (u500 1.008, v500 1.009) | not run |
| the same x1.4 at 500 + 850 hPa (mine, 18 starts, `b3_probe_variants.out`) | - | G-like 1.0154 | lowest global std of r500 in 120 steps 28.73 (best version 28.86; all levels x1.15: 28.33; floor 28.74) |
| ageostrophic wind (u - u_g, v - v_g at 1.5-deg scales) x1.05 at 500 hPa (mine, 8 summer starts, `b14_ageo_gain.out`) | +5.5 z at steps 8, 12, 16, 20 alike: no compounding | G-like **0.9952**: z500 0.991, z850 0.991, v500 0.993, u10 0.994, t2m 1.000 | not run |
| the same at 500 + 850 hPa (8 summer starts) | +5.8 z (500), +5.2 z (850) | G-like 0.9937 | not run |
| the same at 500 + 850 hPa, 18 starts over the whole year (`b14_ageo_gain_year.out`) | +5.9 z (500), +5.4 z (850), steps 8-20 alike | G-like **0.9973**: z500 0.995, z850 0.996, t500 0.995, u500 0.998, v500 0.997, u10 0.998, v10 0.997, t850 0.999, q500 0.999, t2m 1.000; none above 1 | not run |

Reading:
- F5m NH500 JJA 40-89 did not move with the divergent wind (-12.2 / -9.8): it is a separate item (small-scale kinetic
  energy), the one Sb1_03's sharpening moved (-2.2 .. -5.4).
- One z of F6 is 0.9 % of the ageostrophic wind in NH summer (1.3 % in NH winter, 1.4-1.7 % in the SH). All eight
  items ask for about the same thing: 9-16 % more of it (NH summer 500 hPa most).
- R13's cost is not the price of the amplitude as such. The divergent wind the network rebuilds is already at the
  amplitude that minimises squared error (amplitude = correlation), so any gain on it costs: +0.003 for 500 hPa
  alone, u10 x1.13 at step 1 for the 10 m wind. A few per cent more of the whole ageostrophic wind at 500 / 850 hPa
  was instead a day-5 GAIN: G-like 0.9937 on 8 summer starts, 0.9973 on 18 starts over the year, every variable at
  or below 1 in both. This is the strongest lead of the round. It is still mine alone: 18 starts, no bootstrap
  bounds, no year (so nothing known about the r500 spread or stability over months), and a change of the state, not
  of the network.
- A gain is multiplicative in the state, so its mean one-step change is small: the constant twin cannot reproduce it.

Inside the network (`b1_site_gain.out`, `b7_sharpen_dose.out`, mine; gains on a block's output as diagnostic knobs,
not candidates; the outputs are in the notes, the knob scripts are not):
- A gain on all eddies of a block's output (zonal mean removed), or on wavenumbers 1-30, does raise |ageostrophic|
  (+0.11 .. +0.15 of ERA5's for a gain of 0.2) but destroys the step: z500 one-step RMSE +57 .. +64 % in summer,
  +140 % in January, the same at B1 .. B6. A uniform feature gain is not the way to an amplitude of the unbalanced wind.
- A gain above wavenumber 30 is cheap per step (+0.6 .. +1.1 % z500) and buys little (+0.013 .. +0.017). Per unit of
  one-step z500 error B4 / B5 buy 1.3-1.4x what B6 does and 2.3x what B1 / B2 do.
- Over 20 steps, applied to the whole globe, 0.2 at B6 costs G-like +0.019 on summer starts and 0.4 costs +0.121
  (q500 x1.27): about 6x the cost for 2x the strength, while the F6-like gain goes 4.2 -> 16 z. Sb1_03's version,
  confined to 25-75N, cost about 10x less in the same season (controller): this suggests that most of the cost of
  sharpening lies outside the band where the gain is wanted. Humidity pays most (q500).

## 3. Why Sb1_03 cost gate 2, and a fact that bears on it

By month of the start (`b11_sb103_cost_by_start.json`; total +9.3e-4 in G): June +0.9, July +3.1, August -0.5,
**September +5.1**, October +0.6. Its gate reads a1 = 3 <t2m sin(lat)>, which has the same value in June and in
September, but the items it aims at count June-August only. With its May / September / October differences removed
the difference to Sb1_02 would be +0.00035, bounds -0.00005 .. +0.00086: not worse.

The features can tell the two apart (`b13_phase_readout.out`, mine, 91 analyses, leave-one-out): the sin(lat)
projection at B1 or B6 gives a1 to 0.06-0.10 K and also the sun's position (sine of the declination) to
0.013-0.015 of its +-0.40 range: June 0.37 .. 0.42, August 0.13 .. 0.28, September -0.04 .. +0.10. The target of
that regression was computed from the date for the test only; a candidate may not carry a date, but it may read what
the features hold.

## 4. Gate 1, rule by rule (first triggers of the four members: 278, 272, 169, 343)

**R-d r850 (members 0 and 2: 278, 169) is negative specific humidity.** (`b6_r850_early.out`, `b8_negative_q.out`,
`b9_floor_effect.out`, `b12_negq_onestep.out`, `b10_qfloor_probe.out`; mine)
- The rule trips on the global standard deviation of r850 ABOVE the range of real years. The scorecard's r850 is
  q850 / qsat(t850), not clipped. The model's q850 goes below zero in cold polar air: 1.9 % of the area poleward of
  60 deg after one step, 3.9 % at day 5, 5-9 % north of 60N from step 160; r850 down to -1900 %RH.
- With q850 floored at 0 in the scoring alone, the std at steps 165 / 275 would be 26.6 / 27.5 instead of
  30.1 / 31.4 (top of the band 30.1-30.3). In June-August it is 45.0 as scored and 25.8 floored (ERA5 24.9): 77 % of
  the area under the Antarctic plateau and 9 % of the above-ground area south of 60S is negative.
- The network PRODUCES it in one step from a clean input (share 0.047 from a floored input, 0.049 otherwise) and
  hardly reads it (features differ by 1 % over those cells). So it has to be stopped where q is made, late in the
  network; a change only in block 7 is OUTPUT_END.
- Diagnostic, q floored at 0 after every step on the best version: 300 steps from 2017010100 with the std of r850
  at 25.0-27.8 throughout (no excursion). Day 5, 18 starts, relative to the best version: z500 0.9997, z850 0.9999,
  t500 0.9998, t850 0.9993, u500 0.9999, v500 0.9999, t2m 0.9988, u10 1.0000, v10 1.0001. Nothing worse, a small gain
  of one sign.
- What it would move: R-d r850 out of the first triggers (if nothing else changed, members 0 and 2 would then
  start at R-c t500, 311 and 383), part of F3r r850 SH (the RMS of the JJA-mean r850 error south of 30S:
  12.7 -> 11.2 %RH), and R-d r850 after June in every member. It does not lower T by itself.

**R-d r500 (member 3: 343; 341, 561, 976 in the others) is the global std of r500 too SMALL**, and it is the rule
that punishes repairs (`b5_r500_spread.out`, `a3_best_m0.out`):
- Lost in the first day: std x0.968 after 1 step, x0.951 after 4, x0.953 at day 5. By part of the variance: zonal
  mean x0.89, wavenumbers 1-5 x1.0, 6-20 x0.91, 21-120 x0.66. Too few saturated cells (above 90 %RH: 0.079 of the
  area against 0.108) and too few dry ones (below 10 %RH: 0.147 against 0.179). q500 std x0.98, t500 x1.00.
- The floor of the rule is 0.89 of ERA5's std (28.7 against 32.2 in January). The free run sits at 29.4-29.7 from
  day 10 on, and its minimum over the first 120 steps is 28.86: 0.1 above the floor.
- The divergence probe tripped it at step 81 in both members; round 1's tropical warming tripped it at 241-280.
  A candidate that lowers this spread by 1-2 % loses the first-trigger guard in every member at once. The check is
  cheap: the global std of r500 over 120 steps from 2017010100 against 28.74 (January) and 28.23 (February).
- The reverse also holds: raising the spread of r500 is what would let the other repairs through.

**R-c t500 (272, 311, 350, 383)**: the tropics 1.5-2.6 K too cold at 500 hPa from March on (round 1; student a's
notes on the response directions and on why warming alone moves R-d r500 and R-d u500 earlier still apply).
**R-d sp (377 .. 515)**: global-mean surface pressure 25-40 Pa low from April, against a band 70 Pa wide.

## 5. What is behind F6 in gate 3 (so that a repair of F6 is not a surprise)

Member 0, by month, in `best_year_m0.npz`; the four members' z in brackets.
- R2 z50 NH As (9.6 .. 12.1; unmodified 5.1 .. 7.8): z50 over 30-90N minus ERA5 is +1200 .. +2300 m2/s2 in
  February-April (the unmodified model's own) and -1000 .. -1300 in July-October with the seasonal module
  (unmodified -450 .. +110). The module's shift made this item worse by 4 z.
- F3r r850 NH (5.4 .. 13.3) and SH (9.6 .. 11.1): the RMS of the monthly r850 map error peaks in polar winter
  (NH: 15.7, 16.4, 19.3 %RH in February, March, December against 8.5-11.5 otherwise; north of 60N r850 -15 .. -20,
  t850 -2.6 .. -6.5 K). Negative humidity is part of it in the south, the cold polar winter in the north.
- R2 tcwv SH Ac (8.4 .. 10.6) and R2 t850 SH Ac (6.8 .. 8.2) fell to 2.5-4.3 and 2.3-2.9 in the divergence probe:
  they depend on the circulation, not only on the surface temperature.
- WD v850 TR 8.9 .. 10.0, R2 t2m TR Ac 7.3 .. 10.3: untouched so far.

## 6. Gate 2: what is left to gain from systematic error (`b4_day5_systematic.out`, mine, 18 starts, leave-one-out)

Share of the best version's day-5 squared error that is a fixed mean map (what a constant offset removes, so
TRIVIAL): t2m 9 %, t850 5 %, z500 3 %, t500 3 %, the winds below 2 %. A zonally uniform correction that follows the
season (a function of a1) removes, beyond the constant, at most: t2m RMSE x0.997, t500 x0.999, t850 x0.999, the rest
nothing. The largest mean error is t2m over Antarctica at day 5 (-1.6 .. -3.0 K south of 75S in every season), and
that one is constant. So gate 2 will not be won again through the mean state; the candidates for "better" are the
ageostrophic amplitude (section 2) and the humidity floor (section 4), each a small gain of one sign in most starts.

## 7. What to work on

Both: start from `/workspace/card/best/` and keep its module. A candidate is the whole change. Before submitting,
the three cheap checks that would have stopped every failure so far: the short panel with the twin; the summer and
September starts separately; the global std of r500 over 120 steps from 2017010100.

**Student a - humidity and gate 1.** The aim is a version that is kept on gate 2 and takes rules out of gate 1.
- Negative specific humidity: where in the network it arises (which block's output first decodes to q < 0 in cold
  air), what there distinguishes those cells, and how to stop it inside blocks 0-6 or across several blocks. The
  diagnostic says the result to expect: day-5 skill unchanged or slightly better in every variable, R-d r850 gone as
  a first trigger. It is state-dependent by nature (it acts only where q would be negative), so the twin should
  explain little; measure it.
- The spread of r500: why one step loses 3 % of it and four steps 5 %, in which block, and whether it can be given
  back without a day-5 cost. This is the margin every other repair needs.
- Then the cold tropical 500 hPa (R-c t500), only together with the r500 spread.

**Student b - the amplitude of the unbalanced wind (F6), then F5m.** T falls only here.
- What is missing is known: 9-16 % of the ageostrophic wind at 500 and 850 hPa, in every season, while the
  geostrophic wind and the mass field are right; the probe's day-5 cost sat near the surface (u10 x1.13 at step 1).
  The open question is where in the network the unbalanced wind is formed and how to reach that and only that.
  Uniform feature gains fail (section 2); the seasonal shift direction was found from measured responses.
- The lead holds on 18 starts over the year (0.9973); what is not known is whether it survives 90 starts, what it
  does to the r500 spread, and whether a run of months stays stable with it.
- F5m NH500 JJA 40-89 needs its own term (Sb1_03's sharpening); its cost is in September and outside the band, and
  the features can tell September from June (section 3).
- Guards to watch: the r500 spread (step 81 in the probe), u10 / v10 at day 1, R2 z50 NH As.

Scripts that read `/workspace/scratch/...` need the runs that write those files first: `a1_year_best.py best`
(1460 forwards; every step of June-August), `b3_probe_variants.py` (day-5 fields of 18 starts), `b6_r850_early.py`
(300 steps).

What I could not settle: whether the day-5 gain of the ageostrophic diagnostic holds on the controller's 90 starts
and what a year with it looks like; whether stopping negative humidity changes the polar winter (one run suggested t850 north
of 60N 2-3 K less cold at steps 140-180: one run, not an ensemble); which block loses the r500 spread.
