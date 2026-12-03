"""The controller loop for a DRY run (scripted roles, years of a few steps; started by `controller.py start` when the run
config has "dry": true). It is controller.loop unchanged, with one test hook: with "test_force_first_keep": true, the
first candidate that reaches the one-year tier is kept, so that the keep path (kept.jsonl, close_round, the best
version seen from the next round) is exercised although a few-step "year" can never beat anything. The verdict it
writes says so. Nothing of this is in controller.py.

  python tests/dry_loop.py loop --run-dir RUN
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import controller as C  # noqa: E402

real_verdict = C.verdict_of


def dry_verdict(run, res, ref, targets, g2_vs_ref):
    keep, why, table = real_verdict(run, res, ref, targets, g2_vs_ref)
    if run.cfg.get('test_force_first_keep') and not keep and ref['id'] is None and not run.rows('kept'):
        return (
            True,
            'HARNESS TEST ONLY (dry run): the first measured candidate is kept to exercise the keep path; ' + why,
            table,
        )
    return keep, why, table


if __name__ == '__main__':
    C.verdict_of = dry_verdict
    C.main()
