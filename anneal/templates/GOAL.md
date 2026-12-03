THE GOAL: the pretrained weather model in /llma, run freely as x(t+6h) = F(x(t)), is to come closer to three gates:
  gate 2  short-range skill (required): the day-5 RMSE of z500 z850 t500 t850 q500 u500 v500 t2m u10 v10 (those the
          model has). It must not get worse; lower is better.
  gate 1  stability: no field of a one-year free run leaves the range of real data ({N_RULES} rules). A later first
          trigger is better; it passes with no trigger.
  gate 3  climate: the yearly statistics of a one-year free run ({N_ITEMS} items) lie within the range of real years.
          T = the largest |z| over the items: lower is better; it passes below the critical value.
Rule and item names: /workspace/card/names.json. Where each version stands: /workspace/card/DISTANCE.md.

THE MEANS: changes INSIDE the network - its interior weights and small added modules - found by reasoning and
closed-form computation. No back-propagation, no optimiser, no search library.

NOT A RESULT (measured, labelled, set aside):
- a TRIVIAL change: one whose effect a fixed output offset reproduces. The controller builds each candidate's CONSTANT
  TWIN (the candidate's mean change to the one-step output, added as a fixed field to the unmodified model at every
  step); if the twin reproduces more than {TWIN_MAX} of the candidate's day-5 effect (TRIVIAL_TWIN), it is set aside.
  Only what a change does beyond its twin counts.
- a change only in the last block before the output (OUTPUT_END).
- anything that carries the answer into the model (a climatology, per-position tables, a date); the candidate format
  does not allow these.
