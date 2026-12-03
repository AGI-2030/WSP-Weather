Helpers for reading a run (not needed to run one):

- `organize_by_round.py RUN_DIR OUT_DIR`: lays out the per-turn snapshots of a run (`RUN_DIR/turns/`) by round:
  round-0 (the baseline), then for every round the teacher's turns, each student's turns (prompt, card, workspace after
  the turn, what changed, the transcript), the card, the measurements, the verdicts and the round's end.
