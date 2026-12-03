# Task card, round 1 (teacher). Advice, not a rule: every candidate is judged the same way.

Everything is measured on the unmodified model (= the best version). Scripts and data are in
`/workspace/card/teacher_notes/` (`FINDINGS.md`, `s*.py`, `data/`, `cand_*/`). Rerun before relying on them.
"Controller" = the controller's reading; "mine" = my own run, one member or a few starts, so weaker evidence.

## 1. What is wrong: two separate defects

**Defect A - the seasonal cycle runs away. It sets gate 3 today (T = 23.6 .. 26.9).**
The leading items (R2 tcwv / t2m / t850 / z500 "As" in NH and SH, F3r tcwv NH, R1 t2m SH, F1 t2m band4/5) are one
error: the seasonal cycle of temperature, moisture and thickness lags by 8-16 days and is 13-47 % too large.
- The surface temperature is the pacemaker. Controller, probe `t2m_prescribed` (t2m replaced by ERA5 after every
  step, the rest free), 2 members: every R1 / R2 / F1 / F3r item falls below |z| 8.5; gate-1 rules 8 -> 1 and 2.
- It is not the one-step bias on analyses (the free run drifts 10x slower), so a fixed offset is the wrong tool.
- It is a missing restoring of the seasonal mode a1 = 3 <t2m sin(lat)> (area mean; -8 K in January, +11 K in July),
  and only in the northern-summer half: one-step error of a1 on analyses = 0.047 + 0.0057 a1 K per step (zero at
  a1 = -8.3). Free-run error of a1, Jan..Dec: -0.2 -0.4 -0.2 0.4 2.2 3.0 3.4 3.8 4.4 5.7 5.8 3.8 K.

**Defect B - too little ageostrophic wind and small-scale energy. It sets gate 3 as soon as A is repaired.**
Controller, same probe: T is still 20.6 and 22.1, from F6 hem0 500 JJA (-20.6, -22.1), F6 hem0 850 JJA (-13.7, -16.7),
F5m NH500 JJA 40-89 (-14.8, -14.9). F6 = log(mean |ageostrophic wind| / mean |geostrophic wind|), 30-70 deg;
F5m 40-89 = 500 hPa kinetic energy at zonal wavenumbers 40-89, 30-60 deg.
- Both are lost in the first day and then stay (`s15_blur.py`, `s19_f6_day5.py`; cached states, 7 starts):
  KE k = 40-89: x0.68 after 1 step, x0.52 after 4, x0.51 at day 5 (k = 10-39: x0.88; k = 1-9: x1.0).
  |ageostrophic| at 500 hPa: x0.93 after 1 step, x0.85 after 4, x0.85 at day 5; |geostrophic|: x0.98-1.0.
- The ageostrophic deficit is NOT only blur (`s22_ageo_scale.py`): after a zonal low-pass at wavenumber 10 it is still
  x0.93 at 4 steps (x0.87 unfiltered). The part in phase with the truth is damped: slope on ERA5's ageostrophic wind
  0.88 after 1 step, 0.75 after 4 (500 hPa).
- Scale of the task: one z of F6 is 1.0-1.8 % of the ratio, one z of F5m is 8-13 % of the energy.

**Defect C - the troposphere is too cold in the mean (gate 1).** Tropics 1-2.5 K too cold at 500 hPa from March on,
also with t2m prescribed (rule R-c t500, first trigger 272-383 in every member: the violating cells are all in
30S-30N). With A repaired it shows in the global means too (rules R-d t500, R-d z500; section 2).
Separate: R2 z50 NH As 7-11 and gate-1 rule R-d z50 near step 950 with the module (stratosphere).

## 2. A working repair of defect A (use it as the base)

`teacher_notes/cand_seasfb_relu/make_candidate.py`: one module at site B1, 769 numbers, 61 forwards in make():
```
a1  = r . P1[h]                         P1[h] = area mean of h * sin(lat) (384 numbers); a1 in kelvin
h  += -kappa * relu(a1) * sin(lat) * u  u = how 3 x P1[h] moves per kelvin of a1 (regression over 61 analyses)
```
Why it works: a1 is readable from the features of every block 0-6 to 0.1-0.3 K, also in the free run
(`s14_readout.py`, `s18_fit_n.py`); the network answers a shift along u with a tendency of the same sign, t2m
+0.03..+0.07 K per step per kelvin, the same at B1, B3, B5, B6 and linear (`s16_response.py`). So the blocks compute
the tendency of a less advanced season. Restoring t2m alone at the output does nothing (probe D).

| version (kappa 0.08, B1) | gate 3 T (mine, formal scoring) | gate 1 (mine) | gate 2 G | twin explains |
|---|---|---|---|---|
| unmodified (controller, 4 members) | 23.6 .. 26.9 | 7-8 rules, first 169 .. 343 | 1 | - |
| two-sided, `cand_seasfb_self` | member 0: 16.85 | member 0: 6 rules, first 226 | 1.00045, neither better nor worse (controller, 90 starts) | 0.093 (controller) |
| one-sided, `cand_seasfb_relu` | members 0, 1, 2: 16.75, 19.05, 19.15 (unmodified: 23.7, 26.9, 26.5) | rules 5, **9**, 8 (unmodified 8, 7, 8); first trigger 278, 272, 169 (unmodified: the same) | **0.99893, BETTER** by the keep rule: bounds of the difference -0.0021 .. -0.0003 (controller, 90 starts) | 0.27 (controller) |

- Why one-sided: the controller's per-start reading of the two-sided version has its whole day-5 cost in the starts
  with a1 < -4 (G 1.0044, t2m ratio 1.026) and its gain where a1 > 0 (t2m ratio 0.963); the model has no seasonal
  error to repair in northern winter.
- Controller, one-sided version, day-5 RMSE ratios: t2m 0.983, t850 0.996, z500 0.999, q500 1.000, u10 1.001,
  v10 1.001, u500 1.001, v500 1.001, t500 1.003, z850 1.004 (worst upper bound 1.0066, z850). The gain is t2m; every
  other variable is flat or slightly worse. By season of the start: DJF exactly 1.0 for every variable (module off),
  MAM G 0.9981, JJA 0.9986 (t2m 0.964, but z850 1.012, t500 1.010), SON 0.9989. Its constant twin has G 1.0004
  (t2m 0.994, the rest 1.001-1.003), so the twin does not reproduce the gain; the twin's share of the day-5 effect is
  0.27 (two-sided: 0.09) because relu(a1) has a non-zero mean. Limit 0.5: do not raise that share further.
- By the keep rule a version with gate 2 better is kept if no guard (T, first gate-1 trigger, number of rules,
  leaving) is worse across the 4 members. This version has gate 2 better; the controller has not measured its year.
- Guards, from my three members (seeds 0, 1, 2, the kit's own year scoring): T lower in all three; first gate-1
  trigger identical to the unmodified member's in all three (see below); number of gate-1 rules 5, 9, 8 against
  8, 7, 8, 8, which the rank test cannot call worse whatever the fourth member gives (p >= 0.31). T is better at
  p = 1/70 if the fourth member is below 23.6. So I expect this version, submitted as it is, to be KEPT.
- The weak point is the number of gate-1 rules: the rules change, their number does not fall. With the module
  R-c tcwv disappears in all three members and R-c r850 in the two that had it (member 0 also loses R-c t2m and
  R-c t850), but R-d z50 appears in all three (steps 958, 943, 870), R-d z500 in two (731, 731) and R-d t500 in
  one (611). R-d = the GLOBAL mean or global spread of a field outside
  the range of real years. The module removes the NH summer warmth that was hiding a cold troposphere: global-mean
  error at step 1080 (late September) with the module t500 -1.34 / -1.53 / -1.12 K, z500 -178 / -188 / -131,
  tcwv -1.4 / -1.7 / -1.4, t2m -0.6 / -0.5 / -0.3; unmodified members t500 -0.55 .. -1.20, z500 -16 .. -159,
  tcwv -0.07 .. -1.09, t2m +0.23 .. -0.55.
  The module itself does not cool the global mean in one step (`s25_globalmean.py`: global t2m +0.0004, t500 +0.002 K
  per step; NH -0.03, SH +0.02): the cold troposphere is the model's own (it is there with t2m prescribed too).
- In both versions T is now set by defect B: F6 hem0 500 JJA -16.8, -19.0, -19.1 in members 0, 1, 2; F6 hem0 850 JJA
  -14.9, -13.1, -14.3. Repairing A further cannot lower T below about 16-19. F6 hem0 500 JJA gets WORSE when A is
  repaired (unmodified -12 .. -15; t2m prescribed -20.6, -22.1): the unmodified model's warm NH summer hides part of
  defect B.
- What the one-sided version leaves (member 0; in brackets members 1, 2 where they differ): R2 z50 NH As 11.3
  (11.4, 13.5), R2 tcwv SH Ac 8.9 (10.2, 13.0; unmodified 6.7-10.4), F5m NH500 JJA 40-89 -10.6, F3r r850 SH 9.5 /
  NH 9.1, WD v850 TR 8.8. The two-sided version had R2 tcwv SH Ac at 0.0: the southern summer wants its own term.
- The one-sided module is exactly zero while the read a1 is negative, so its run is bit-identical to the unmodified
  model's until a1 turns positive: step 398 in the free run of member 0 (read-out error 0.1-0.3 K, so 380-410).
  All four unmodified members have their first gate-1 trigger before that (278, 272, 169, 343), so with this module
  the first trigger is the same as the unmodified model's in every member: tied, not worse (member 0: 278 in both).
  The two-sided version moved it to 226.
- One member is one draw: the unmodified model's members differ by 3.3 in T and 170 steps in the first trigger.

## 3. Defect B: what I measured, and no solution yet

Response after 1 and 4 steps from 3 analyses (`s23_filter_gain_test.py`, `s24_knobs.py`; RMSE against ERA5 relative
to the unmodified model). Unmodified at 4 steps: KE 40-89 x0.60, |ageo| 500 x0.871, 850 x0.887.

| change | KE 40-89 | ageo 500 | ageo 850 | cost at 4 steps |
|---|---|---|---|---|
| filter gain +15 % above l = 50, block 1, 3, 5 or 6 | 0.55-0.61 | 0.82-0.86 | 0.86-0.88 | z500 +9..19 %: wrong direction |
| the same in block 0 | 0.68 | 0.870 | 0.884 | z500 +5 %, u500 +3 % |
| features sharpened in longitude (m > 30, +15 %) at B6 | 1.03 | 0.894 | 0.916 | u500 +1.9 %, t850 +2.7 %, tcwv +7 % |
| nonlinear path of block 3 x1.15 (norm1 weight and bias) | 0.94 | 0.979 | 0.918 | z500 +13 %, u500 +11 % |
| nonlinear path of block 6 x1.15 | 0.87 | 0.955 | 0.891 | z500 +11 %, u500 +7 % |
| skip path of block 3 or 6 x1.15 | 1.10 | 1.10-1.12 | 1.12-1.17 | z500 x2.2-2.4: destroys the forecast |

Reading: the small-scale energy can be restored cheaply by sharpening features, but that moves the ageostrophic
wind only by 0.02-0.03. The ageostrophic wind responds to the gain of the nonlinear path (the MLP branch against the
skip branch), at about 1 % of u500 RMSE per 0.01 of the ratio at day 1. The day-5 cost of these was not measured.
The norms of the spectral filters fall only mildly with degree l (x0.76-1.2 at l = 40-89 relative to l = 1-9,
`s21_filter_gain.py`), so I could not pin the loss on one filter. `data/s23.log` is incomplete (it stopped after block 0).

## 4. What to work on

Both: build on `cand_seasfb_relu` (keep its module in your candidate), because without it T is set by defect A and
nothing else you do can show. Gate 2 worse is never kept. The one-sided module alone has G = 0.99893 with an upper
bound of the difference of -0.0003: anything added that costs more than about 0.0003 in G loses "better", and
about 0.002 makes it "worse" (the bounds are 0.001 wide on either side).

**Student 1 - secure the repair of A, then gate 1.** First make sure a version is kept: submitting
`cand_seasfb_relu` unchanged is a legitimate first submission. Then:
1. Gate 2 is better on the controller's 90 starts (G 0.99893). Keep it: a change that improves t2m at day 5 in the
   starts with a1 < 0 (where the module is off) or removes the small z850 / t500 cost (1.004, 1.003) widens the margin.
2. The number of gate-1 rules does not fall (5, 9, 8 in my three members against 8, 7, 8, 8), and the run only ends
   when no rule triggers at all. Aim at defect C so that R-d t500 / R-d z500 do not appear and R-c t500 comes
   later: a state-dependent warming of the tropical / global troposphere inside the network (a constant warming
   would be TRIVIAL). The seasonal module's
   recipe carries over: regress a feature direction on the quantity over analyses, read the quantity from the
   features, shift along the direction, measure the one-step response (`s16_response.py`, `s25_globalmean.py`).
   First attempt, NOT usable as it is (`s26_meanresp.py`, `data/s26.log`): a uniform shift at B1 along the direction
   regressed on global-mean or tropical-mean t500 (the season removed) warms t500 by only +0.014 / +0.026 K per
   unit and cools t2m and t850 by 0.07-0.12 K: the regression picks up the lapse rate, not a warming. Build the
   direction from measured responses instead (least squares over a few shifted directions so that t500 and z500
   rise and t2m does not move), and make its strength depend on the state.
   R-d z50 (step 870-958) is new with the module in all three members: check what the shift does at 50 hPa
   (per kelvin, z50 responds 3-7 where the real season moves 534). If kappa = 0.08 over-corrects (R2 tcwv NH As
   +5.6: sign reversed), try 0.06.
3. Then the leftovers that A can reach: moisture (F3r r850: the shift moves temperature but tcwv answers only
   -0.01..+0.07 per K where the real season moves 0.93 per K) and the southern summer (R2 tcwv SH Ac 8.9-13.0), e.g. a
   second one-sided term for the southern hemisphere only. Neither lowers T until B is repaired.
Check a year with `s17_yearcand.py` + `s8_proxy.py` (1460 forwards; the proxy has no F6 / F5m / WD / SW items), or
with the kit's `--year` for the formal items.

**Student 2 - defect B, on top of the same module.** T falls only if F6 hem0 500 JJA and F6 hem0 850 JJA fall.
The response tables above cost 36-108 forwards each; day-5 cost needs the short panel. Look for a change in blocks
0-6 that raises the ageostrophic wind per unit of day-5 RMSE better than a uniform gain does: a gain on the eddy
part (zonal mean removed) of selected feature directions, chosen by least squares from measured responses, is within
the rules. The loss is strongest in NH summer (F6 hem0 JJA), so a state-dependent strength may spend skill only
there. A change only in block 7 is OUTPUT_END; a pure mean shift is TRIVIAL.
