"""Lay out a run's per-turn snapshots (<run>/turns/, written by controller.snapshot_turn) by round, for reading:

  OUT/
    README.md                      the rounds at a glance
    round-0-baseline/              what the controller measured before any agent turn (the unmodified model)
    round-1/
      README.md                    the round in order: each turn of each role (prompt, what it changed), the card,
                                   every measurement and verdict, the round's end (best version)
      taskcard.md                  the card the students worked on
      1-teacher/turn-1/            prompt.md, card/ (what it saw), workspace/ (after the turn), changes.md, transcript.md
      1-teacher/turn-2/ ...
      2-student_a/turn-1/ ...
      3-student_b/turn-1/ ...
    round-2/ ...

  python organize_by_round.py RUN_DIR OUT_DIR      (RUN_DIR holds turns/, state/, REPORT.md)
"""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

run, out = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
ORDER = {'teacher': 1, 'student_a': 2, 'student_b': 3}


def rows(name):
    f = run / 'state' / f'{name}.jsonl'
    out_ = []
    for line in (f.read_text().splitlines() if f.exists() else []):
        try:
            out_.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out_


def files_of(d):
    """{relative path: sha1} of the files under d"""
    return {str(p.relative_to(d)): hashlib.sha1(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob('*')) if p.is_file()} if d.exists() else {}


def transcript_md(src):
    """the turn's stream-json transcript in a few readable lines"""
    L = []
    for line in (src.read_text(errors='replace').splitlines() if src.exists() else []):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            L.append(line[:300])
            continue
        t = d.get('type')
        if t == 'assistant':
            for c in (d.get('message') or {}).get('content') or []:
                if c.get('type') == 'text' and c.get('text', '').strip():
                    L += ['**assistant:** ' + c['text'].strip()[:2000], '']
                elif c.get('type') == 'tool_use':
                    L += [f"**tool {c.get('name')}:**", '```', json.dumps(c.get('input'), ensure_ascii=False, indent=1)[:2000], '```', '']
        elif t == 'user':
            for c in (d.get('message') or {}).get('content') or []:
                if isinstance(c, dict) and c.get('type') == 'tool_result':
                    r = c.get('content')
                    r = '\n'.join(x.get('text', '') for x in r if isinstance(x, dict)) if isinstance(r, list) else str(r)
                    L += ['result:', '```', r[:1200], '```', '']
        elif t == 'result':
            L += [f"**end of turn:** {d.get('terminal_reason') or d.get('subtype')}; {str(d.get('result', ''))[:500]}", '']
    return '\n'.join(L) or '(no transcript)'


# ---- the snapshots, by round and role
snaps = sorted(p for p in (run / 'turns').iterdir() if p.is_dir()) if (run / 'turns').exists() else []
by_round = {}
for p in snaps:
    m = re.match(r'(\d+)_(teacher|student_a|student_b)_(card|repair)-(\d+)-(.*)', p.name)
    if not m:
        continue
    n, role, phase, rnd, rest = int(m[1]), m[2], m[3], int(m[4]), m[5]
    by_round.setdefault(rnd, []).append({'n': n, 'role': role, 'phase': phase, 'kind': rest, 'dir': p})

events = rows('events')
measured = rows('measured')

# ---- round 0: the baseline (no agent)
r0 = out / 'round-0-baseline'
r0.mkdir()
base_ev = [e for e in events if e['event'] in ('loop_start', 'cache_built', 'baseline_members_missing')][:5]
orig = json.loads((run / 'state' / 'original_members.json').read_text()) if (run / 'state' / 'original_members.json').exists() else []
(r0 / 'README.md').write_text('\n'.join([
    '# Round 0: the baseline (no agent works here)', '',
    'The controller measures the unmodified model: the short forecasts (gate 2), the rollouts, and the one-year ensemble '
    '(gates 1 and 3). Every role later sees this as /workspace/card/public/ and DISTANCE.md.', '',
    f'- members of the one-year ensemble: {len(orig)}',
    *[f"- {e['t']} {e['event']}" for e in base_ev]]) + '\n')
for f in ('names.json', 'noise.json'):
    if (run / 'state' / f).exists():
        shutil.copy(run / 'state' / f, r0 / f)

# ---- rounds 1 ..
top = ['# The run, round by round', '', f'Run: `{run.name}`. Round 0 is the baseline; the agents work from round 1 on.', '']
for rnd in sorted(by_round):
    rd = out / f'round-{rnd}'
    rd.mkdir()
    card = run / 'state' / f'taskcard_r{rnd}.md'
    if card.exists():
        shutil.copy(card, rd / 'taskcard.md')
    L = [f'# Round {rnd}', '']
    ref = run / 'state' / f'ref_r{rnd}.json'
    if ref.exists():
        L += [f"Reference of the round (what every candidate is judged against): **{json.loads(ref.read_text())['name']}**", '']
    prev = {}  # the files of each role's workspace after its previous turn
    turn_no = {}
    for s in sorted(by_round[rnd], key=lambda x: x['n']):
        role = s['role']
        turn_no[role] = turn_no.get(role, 0) + 1
        k = turn_no[role]
        td = rd / f"{ORDER[role]}-{role}" / f'turn-{k}'
        td.mkdir(parents=True)
        src = s['dir']
        if (src / 'prompt.md').exists():
            shutil.copy(src / 'prompt.md', td / 'prompt.md')
        for sub in ('card', 'workspace'):
            if (src / sub).exists():
                shutil.copytree(src / sub, td / sub)
        if (src / 'not_copied.txt').exists():
            shutil.copy(src / 'not_copied.txt', td / 'not_copied.txt')
        (td / 'transcript.md').write_text(transcript_md(src / 'transcript.jsonl'))
        now = files_of(src / 'workspace')
        before = prev.get(role, {})
        added = [f for f in now if f not in before]
        changed = [f for f in now if f in before and now[f] != before[f]]
        removed = [f for f in before if f not in now]
        prev[role] = now
        hidden = lambda f: f.startswith('.') or '/.' in f  # noqa: E731
        ch = ['# What this turn changed in the workspace', '',
              f'(compared with the workspace after this role\'s previous turn in this round{"" if before else "; first turn of the round: everything is listed as added"})', '']
        for title, lst in (('added', added), ('changed', changed), ('removed', removed)):
            vis = [f for f in lst if not hidden(f)]
            ch += [f'## {title} ({len(vis)})', ''] + [f'- `{f}`' for f in vis] + ['']
        (td / 'changes.md').write_text('\n'.join(ch))
        first_line = ((src / 'prompt.md').read_text().strip().splitlines() or [''])[0][:140] if (src / 'prompt.md').exists() else ''
        L += [f"## {role}, turn {k} ({s['phase']} `{s['kind']}`)", '',
              f'- prompt: "{first_line}" -> [`{ORDER[role]}-{role}/turn-{k}/prompt.md`]({ORDER[role]}-{role}/turn-{k}/prompt.md)',
              f"- wrote or changed: {', '.join(f'`{f}`' for f in added + changed if not hidden(f)) or 'nothing'}",
              f'- workspace after the turn: [`{ORDER[role]}-{role}/turn-{k}/workspace/`]({ORDER[role]}-{role}/turn-{k}/workspace/)', '']
    # the controller's side of the round
    ms = [m for m in measured if m.get('round') == rnd]
    if ms:
        L += ['## Measurements and verdicts of the round', '', '| reading | who | kind | name | verdict | why |', '|---|---|---|---|---|---|']
        for m in ms:
            L.append(f"| {m['id']} | {m['who']} | {m['kind']} | `{m['name']}` | {m.get('verdict') or ''} | "
                     f"{str(m.get('verdict_why') or m.get('why') or '').replace('|', '/')[:180]} |")
        L.append('')
    ev = [e for e in events if e.get('round') in (rnd, str(rnd)) and e['event'] in
          ('taskcard', 'taskcard_returned', 'taskcard_carried', 'kept', 'new_best', 'round_end', 'round_incomplete', 'track_end')]
    if ev:
        L += ['## Controller events of the round', ''] + [f"- {e['t'][11:19]} **{e['event']}** " + ', '.join(
            f'{k}={str(v)[:120]}' for k, v in e.items() if k not in ('t', 'event', 'round')) for e in ev] + ['']
    (rd / 'README.md').write_text('\n'.join(L) + '\n')
    roles = sorted({s['role'] for s in by_round[rnd]}, key=lambda r: ORDER[r])
    top.append(f"- [round {rnd}](round-{rnd}/README.md): " + ', '.join(f"{r} {turn_no.get(r, 0)} turns" for r in roles))
if (run / 'REPORT.md').exists():
    shutil.copy(run / 'REPORT.md', out / 'REPORT.md')
    top += ['', 'The controller\'s report at the end: [REPORT.md](REPORT.md)']
(out / 'README.md').write_text('\n'.join(top) + '\n')
print('rounds:', sorted(by_round), '->', out)
