"""The keep rule: when is a candidate closer to the three gates than the current best version? One implementation,
used by the controller (the verdict) and by the kit (stopping a one-year ensemble early once the verdict is settled).

Every comparison is between ENSEMBLES of one-year free runs from the same start (member 0 from the analysis, member
s > 0 from the analysis changed by one part in a million): one year alone is one draw. Per member, the criteria are

  T          the formal gate-3 T (lower is better; a member without a gate-3 reading counts as +inf)
  g1_first   the first trigger of any formal gate-1 rule (later is better; no trigger = the length of the run + 1)
  n_rules    the number of formal gate-1 rules that trigger (lower is better)
  leave      the step at which the run leaves the range of real data (later is better; never = length + 1)
  target     the task card's own target, when it names one:
               target_rules (gate-1 rules): the first trigger of any of them (later is better)
               target_items (gate-3 items): the largest |z| over them, signed for one-sided items (lower is better)

Two versions are compared on a criterion by an exact one-sided permutation test of the rank sum (mid-ranks for ties):
no assumption about the distribution, and with 4 members against 4 the smallest p is 1/70.

  KEEP when (a) the PRIMARY criterion is better at p <= alpha, OR gate 2 is better than the best version's (below),
       and  (b) no GUARD criterion is worse at p <= alpha_worse, and gate 2 is not worse.
  primary = gate 3: T when the best version has a gate-3 reading in at least half of its members, else `leave`.
            With 4 members against 4, one overlap of the two ensembles still passes (p = 2/70).
  guards  = T, g1_first, n_rules, leave: the overall distance can never get worse.

GATE 2 (short-range skill) is read from the short forecasts, paired start by start, with the scorecard's moving-block
bootstrap over consecutive starts:
  formal pass  for EVERY gate-2 variable, the one-sided 95 % upper bound of the day-5 RMSE ratio candidate / unmodified
               model is finite and <= the tolerance of the public criteria (gate2_entry): read for the end of the run
               (a version that passes all three gates), not used to keep or set aside a candidate.
  G            the mean over the gate-2 variables of the day-5 RMSE relative to the unmodified model's (1 = the
               unmodified model, lower is better). Gate 2 is BETTER than the best version's when the one-sided
               (1 - alpha) upper bound of G(candidate) - G(best) is below zero, WORSE when the lower bound is above
               zero (gate2_versus). Better is rewarded; worse is never kept (and the one-year ensemble is not run).
A version whose every member passes all three gates ends the run.
"""

import itertools
import math

import numpy as np

GATE2_RESAMPLES, GATE2_SEED = 10000, 20261119  # the scorecard's (scorecard/modelside/scorecard.py)

INF = float('inf')
LOWER = ('T', 'n_rules', 'target_z')
HIGHER = ('g1_first', 'leave', 'target_g1')


def _midranks(v):
    srt = sorted(v)
    return {x: (srt.index(x) + 1 + len(srt) - srt[::-1].index(x)) / 2 for x in set(v)}


def p_greater(a, b):
    """exact one-sided p that the values a are larger than the values b (rank sum, mid-ranks)"""
    a, b = [float(x) for x in a], [float(x) for x in b]
    if not a or not b:
        return 1.0
    allv = a + b
    rk = _midranks(allv)
    r = [rk[v] for v in allv]
    obs, n, tot = sum(r[: len(a)]), 0, 0
    for cmb in itertools.combinations(range(len(allv)), len(a)):
        tot += 1
        n += sum(r[i] for i in cmb) >= obs - 1e-9
    return n / tot


def p_better(name, a, b):
    """p that a is BETTER than b on criterion `name`"""
    if name in LOWER:
        return p_greater([-x for x in a], [-x for x in b])
    return p_greater(a, b)


def member_values(m, targets=None, cap=1460, gate3_formal='v4', gate1_formal='v3'):
    """the criteria of one member reading m (as written by the kit: m['gate1'], m['gate1_above_ground'], m['gate3'][v],
    m['z'][v], m['leave_step'])"""
    targets = targets or {}
    g1 = m.get('gate1_above_ground') if gate1_formal == 'above_ground' else m.get('gate1')
    g1 = g1 or {}
    g3 = (m.get('gate3') or {}).get(gate3_formal) or {}
    T = g3.get('T')
    out = {
        'T': float(T) if T is not None else INF,
        'g1_first': float(g1['first_step']) if g1.get('first_step') is not None else float(cap + 1),
        'n_rules': float(g1.get('n_rules_triggered') if g1.get('n_rules_triggered') is not None else 99),
        'leave': float(m['leave_step']) if m.get('leave_step') is not None else float(cap + 1),
    }
    if not m.get('finite', True):
        out['g1_first'] = min(out['g1_first'], float(m.get('steps_run', 0)) + 1)
    tr = [r for r in targets.get('target_rules') or []]
    if tr:
        by = g1.get('first_step_by_rule') or {}
        f = [by[r] for r in tr if by.get(r) is not None]
        out['target_g1'] = float(min(f)) if f else float(cap + 1)
        if not m.get('finite', True):
            out['target_g1'] = min(out['target_g1'], float(m.get('steps_run', 0)) + 1)
    ti = [i for i in targets.get('target_items') or []]
    if ti:
        z = (m.get('z') or {}).get(gate3_formal) or {}
        kinds = targets.get('kinds') or {}
        vals = [
            (z[i] if kinds.get(i) == 'log1' else abs(z[i])) for i in ti if z.get(i) is not None and math.isfinite(z[i])
        ]
        out['target_z'] = float(max(vals)) if vals and T is not None else INF
    return out


def target_criterion(targets):
    """which target criterion the card names: its gate-3 items when it names any (the largest |z| over them),
    otherwise its gate-1 rules (their first trigger). One primary criterion, so no correction for multiple tests."""
    if not targets:
        return None
    if targets.get('target_items'):
        return 'target_z'
    if targets.get('target_rules'):
        return 'target_g1'
    return None


def overall_criterion(best_vals):
    has3 = sum(v['T'] < INF for v in best_vals)
    return 'T' if best_vals and 2 * has3 >= len(best_vals) else 'leave'


def passes(vals, crit_T, day5_ok):
    return bool(day5_ok) and bool(vals) and all(v['T'] <= crit_T and v['n_rules'] == 0 for v in vals)


def judge(new, best, targets, alpha=0.05, alpha_worse=0.05, gate2=None):
    """new, best: lists of member_values(...). gate2: gate2_versus(...) of the candidate against the same best version,
    or None. -> (keep, text, table). best None/empty: the first comparison is with the unmodified model, whose ensemble
    the caller passes as `best`."""
    tc = target_criterion(targets)
    oc = overall_criterion(best)
    primary = [tc or oc]
    guards = [c for c in ('T', 'g1_first', 'n_rules', 'leave', tc) if c]
    a_p = alpha
    table, better, worse = {}, [], []
    for c in sorted(set(primary) | set(guards)):
        a = [v[c] for v in new if c in v]
        b = [v[c] for v in best if c in v]
        pb, pw = p_better(c, a, b), p_better(c, b, a)
        table[c] = {'new': sorted(a), 'best': sorted(b), 'p_better': round(pb, 4), 'p_worse': round(pw, 4)}
        if c in primary and pb <= a_p:
            better.append(c)
        if c in guards and pw <= alpha_worse:
            worse.append(c)
    g2b = bool(gate2 and gate2.get('better'))
    if gate2 and gate2.get('worse'):
        worse.append('gate2_G')
    if gate2:
        table['gate2_G'] = {
            k: gate2.get(k) for k in ('G_new', 'G_best', 'diff', 'upper', 'better', 'n_starts', 'issue')
        }
        if g2b:
            better.append('gate2_G')
    keep = bool(better) and not worse
    g2t = (
        ''
        if not gate2
        else f"; gate 2 against the best version: G {gate2.get('G_new')} vs {gate2.get('G_best')}, "
        f"upper bound of the difference {gate2.get('upper')} -> {'better' if g2b else 'not better'}"
        + (f" ({gate2['issue']})" if gate2.get('issue') else '')
    )
    txt = (
        f"primary {primary} at p <= {a_p:.4f}: better on {[b for b in better if b != 'gate2_G'] or 'none'}{g2t}; "
        f"guards {guards} at p <= {alpha_worse}: worse on {worse or 'none'} -> {'KEEP' if keep else 'not kept'}"
    )
    return keep, txt, table


# ---------------------------------------------------------------- gate 2 (short-range skill)
def _blocks(n, block, B=GATE2_RESAMPLES, seed=GATE2_SEED):
    """the scorecard's moving-block resampling of n consecutive starts -> indices [B, n] (blocks of `block` starts,
    start uniform over all n - block + 1 positions, concatenated and truncated to n)"""
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, n - block + 1, size=(B, nb))
    return (st[..., None] + np.arange(block)).reshape(B, -1)[:, :n]


def gate2_mse(short, names, lead=20):
    """per-start MSE at `lead` steps [n_starts, n_names] from a kit short reading (NaN where a name is not read)"""
    sv, lv = list(short.get('skill_vars') or []), list(short.get('leads') or [])
    m = np.asarray(short.get('mse') or [], float)
    out = np.full((m.shape[0] if m.ndim == 3 else 0, len(names)), np.nan)
    if m.ndim == 3 and lead in lv:
        j = lv.index(lead)
        for k, v in enumerate(names):
            if v in sv:
                out[:, k] = m[:, j, sv.index(v)]
    return out


def _paired(shorts, names):
    """the per-start day-5 MSE of several readings on the same starts, rows kept where the LAST (the unmodified model)
    is finite; -> (arrays, issue)"""
    st = [s.get('starts') for s in shorts]
    if any(x != st[-1] for x in st):
        return None, 'the readings were not made on the same starts'
    A = [gate2_mse(s, names) for s in shorts]
    keep = np.isfinite(A[-1]).all(1)
    A = [a[keep] for a in A]
    bad = [int((~np.isfinite(a)).any(1).sum()) for a in A[:-1]]
    if any(bad):
        return None, f'{max(bad)} of {len(A[0])} starts have no finite day-5 forecast'
    return A, None


def gate2_entry(cand, orig, names, tol=1.05, block=4):
    """GATE 2, entry: for EVERY variable in `names`, the one-sided 95 % upper bound of the day-5 RMSE ratio
    candidate / unmodified model is finite and <= tol. cand, orig: kit short readings on the same starts."""
    out = {
        'ok': False,
        'tol': tol,
        'block': block,
        'vars': list(names),
        'n_starts': 0,
        'ratio': {},
        'upper95': {},
        'worst': None,
        'worst_upper95': None,
        'issue': None,
    }
    A, issue = _paired([cand, orig], names)
    if A is None:
        out['issue'] = issue
        return out
    a, o = A
    out['n_starts'] = len(a)
    if len(a) < block:
        out['issue'] = f'{len(a)} starts: fewer than one bootstrap block ({block})'
        return out
    idx = _blocks(len(a), block)
    for k, v in enumerate(names):
        r = float(np.sqrt(a[:, k].mean() / o[:, k].mean()))
        u = float(np.quantile(np.sqrt(a[idx, k].mean(1) / o[idx, k].mean(1)), 0.95))
        out['ratio'][v], out['upper95'][v] = r, u
    w = max(out['upper95'], key=lambda v: out['upper95'][v] if math.isfinite(out['upper95'][v]) else INF)
    out['worst'], out['worst_upper95'] = w, out['upper95'][w]
    out['ok'] = all(math.isfinite(u) and u <= tol for u in out['upper95'].values())
    return out


def gate2_versus(cand, best, orig, names, block=4, alpha=0.05):
    """GATE 2, improvement: G = mean over `names` of the day-5 RMSE relative to the unmodified model's (lower is
    better). Better than `best` when the one-sided (1 - alpha) upper bound of G(cand) - G(best) is below zero."""
    out = {
        'better': False,
        'worse': False,
        'G_new': None,
        'G_best': None,
        'diff': None,
        'upper': None,
        'lower': None,
        'alpha': alpha,
        'n_starts': 0,
        'issue': None,
    }
    A, issue = _paired([cand, best, orig], names)
    if A is None:
        out['issue'] = issue
        return out
    a, b, o = A
    out['n_starts'] = len(a)
    if len(a) < block:
        out['issue'] = f'{len(a)} starts: fewer than one bootstrap block ({block})'
        return out
    G = lambda x, ix: np.sqrt(x[ix].mean(-2) / o[ix].mean(-2)).mean(-1)  # noqa: E731
    full = np.arange(len(a))
    idx = _blocks(len(a), block)
    d = G(a, idx) - G(b, idx)
    out.update(
        G_new=round(float(G(a, full)), 5),
        G_best=round(float(G(b, full)), 5),
        diff=round(float(G(a, full) - G(b, full)), 5),
        upper=round(float(np.quantile(d, 1 - alpha)), 5),
        lower=round(float(np.quantile(d, alpha)), 5),
    )
    out['better'] = bool(out['upper'] < 0)
    out['worse'] = bool(out['lower'] > 0)
    return out


def futile(new_partial, best, targets, n_total, alpha=0.05):
    """True when no outcome of the remaining members can make a primary criterion better at the required level:
    the remaining members are given the most favourable values possible (beyond every value of the best version)."""
    if not best or len(new_partial) >= n_total:
        return False
    primary = [target_criterion(targets) or overall_criterion(best)]
    a_p = alpha
    k = n_total - len(new_partial)
    for c in primary:
        b = [v[c] for v in best if c in v]
        a = [v[c] for v in new_partial if c in v]
        if not b:
            return False
        fin = [x for x in b + a if math.isfinite(x)] or [0.0]
        extreme = (min(fin) - 1.0) if c in LOWER else (max(fin) + 1.0)
        if p_better(c, a + [extreme] * k, b) <= a_p:
            return False
    return True
