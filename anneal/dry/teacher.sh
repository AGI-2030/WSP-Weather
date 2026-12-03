#!/bin/bash
# Scripted teacher for dry runs. Round 1: turn 1 asks for two probes (one with a one-year ensemble, measured member by
# member on several slots) and one bad request; turn 2 writes a card with an own diagnostic and its script.
# Round 2 (if the run has one): every turn ends without a card, so the round-1 card is carried over.
cd /workspace; n=$(( $(cat .dry_n 2>/dev/null || echo 0) + 1 )); echo $n > .dry_n
echo '{"type":"system","subtype":"init","session_id":"dry-t"}'
RND=$(grep -o 'round [0-9]*' .prompt.md | head -1 | tr -dc '0-9')
echo "== turn $n round $RND: $(head -c 60 .prompt.md | tr '\n' ' ') | goal lines: $(grep -c 'three gates' .prompt.md) | budget: $(grep -o 'MEASUREMENTS: [^.]*' .prompt.md | head -1)" >> .dry_log
if [ "$RND" = 1 ] && [ $n = 1 ]; then
  mkdir -p probes/p1 probes/p2 notes/diag
  printf 'def make(M, tools):\n    s = [k for k in M.sites if not k.endswith(".mlp")][1]\n    return {"at": {s: lambda h: h * 0.999}}\n' > probes/p1/probe.py
  printf 'def make(M, tools):\n    return {}\n' > probes/p2/probe.py
  printf 'print("dry diagnostic: drift 0.01 K/step")\n' > notes/diag/drift.py
  echo '[{"kind": "probe", "dir": "probes/p1", "why": "dry: damp one block output slightly", "year": true},
         {"kind": "probe", "dir": "probes/p2", "why": "dry: the unmodified model as a probe"},
         {"kind": "probe", "dir": "probes/missing", "why": "dry: a bad request (no such directory)"}]' > requests.json
elif [ "$RND" = 1 ]; then
  printf '# dry card\n\nFree text from the scripted teacher (harness test). Evidence: %s. Script: notes/diag/drift.py.\n' "$(grep -o 'R[0-9]*' .prompt.md | tail -1)" > taskcard.md
else
  rm -f taskcard.md   # no card on purpose: the controller returns the turn, then the round-1 card stands
fi
echo '{"type":"result","subtype":"success","result":"dry t '$n'","session_id":"dry-t"}'
