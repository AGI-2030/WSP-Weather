#!/bin/bash
# One agent turn: Claude Code (or a scripted stand-in) inside the jail of one role.
#
#   agent_turn.sh <role_dir> <gpu> <mem_gib> <model> <timeout_s> <prompt_file_in_workspace> <transcript> [resume_sid] [ro args...]
#
# <role_dir>/workspace is the role's /workspace; <role_dir>/llm.sock is that role's LLM proxy socket (started by the controller).
# A fresh `claude -p` per turn unless resume_sid is given (then the same conversation continues with the prompt file as
# the new user message). Stream-json is appended to <transcript>. On an API/transport failure the turn is resumed up to
# 4 times while time remains. DRY_AGENT=<script> replaces Claude Code with a script run in the same jail
# (it must print stream-json-like lines, at least one {"type":"result","result":"..."}).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${ANNEAL_PY:?}
GW=${ANNEAL_GATEWAY:?}
ROLE=$1; GPU=$2; MEM=$3; MODEL=$4; TMO=$5; PROMPT=$6; TR=$7; SID=${8:-}; shift 8 2>/dev/null || shift $#
RO=("$@")
SETTINGS='{"permissions":{"defaultMode":"bypassPermissions","deny":["WebSearch","WebFetch"]},"autoUpdates":false,"includeCoAuthoredBy":false}'
DEADLINE=$(( $(date +%s) + TMO ))
if [ -n "${DRY_AGENT:-}" ]; then
  cp "$DRY_AGENT" "$ROLE/workspace/.dry_agent.sh"
  timeout -k 30 "$TMO" bash $HERE/launch_jail.sh "$ROLE" "$GPU" "$MEM" "${RO[@]}" -- \
    /bin/bash -c 'export LLMA_ROOT=/llma WSP_FORWARD_LOG=/workspace/.forwards.jsonl PYTHONDONTWRITEBYTECODE=1 DRY_SID="$1"; exec /bin/bash /workspace/.dry_agent.sh "$0"' "$PROMPT" "$SID" >> "$TR" 2>> "$ROLE/agent.stderr"
  exit $?
fi
ATTEMPT=0
while true; do
  LEFT=$(( DEADLINE - $(date +%s) )); [ $LEFT -le 30 ] && exit 124
  if [ -z "$SID" ]; then MODE=start; P="$PROMPT"; else MODE=resume; P="$PROMPT"; fi
  timeout -k 30 "$LEFT" bash $HERE/launch_jail.sh "$ROLE" "$GPU" "$MEM" "${RO[@]}" -- /bin/bash -c '
      socat TCP-LISTEN:4000,bind=127.0.0.1,fork,reuseaddr UNIX-CONNECT:/run/llm.sock &
      sleep 1
      export ANTHROPIC_BASE_URL=http://127.0.0.1:4000 ANTHROPIC_API_KEY=jail-placeholder-not-a-real-key
      M="$0"; S="$1"; MODE="$2"; SID="$3"; P="$4"
      export ANTHROPIC_DEFAULT_OPUS_MODEL="$M" ANTHROPIC_DEFAULT_SONNET_MODEL="$M"
      export ANTHROPIC_DEFAULT_HAIKU_MODEL="${WSP_SMALL_MODEL:-$M}" ANTHROPIC_SMALL_FAST_MODEL="${WSP_SMALL_MODEL:-$M}"
      export LLMA_ROOT=/llma WSP_FORWARD_LOG=/workspace/.forwards.jsonl PYTHONDONTWRITEBYTECODE=1
      export DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1 DISABLE_ERROR_REPORTING=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
      R=(); [ "$MODE" = resume ] && R=(--resume "$SID")
      exec claude -p "$(cat "$P")" "${R[@]}" --model "$M" --effort "$5" \
           --dangerously-skip-permissions --output-format stream-json --verbose \
           --disallowedTools WebSearch WebFetch --settings "$S"
    ' "$MODEL" "$SETTINGS" "$MODE" "$SID" "$P" "${WSP_EFFORT:-high}" >> "$TR" 2>> "$ROLE/agent.stderr"
  CODE=$?
  [ $CODE -eq 124 ] && exit 124
  read -r REASON NEWSID < <($PY - "$TR" <<'PYEOF'
import json, sys
reason, sid = 'none', ''
for line in open(sys.argv[1], errors='replace'):
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        continue
    if d.get('session_id'):
        sid = d['session_id']
    if d.get('type') == 'result':
        reason = d.get('terminal_reason') or d.get('subtype') or 'unknown'
print(reason, sid or '-')
PYEOF
)
  [ "$NEWSID" != "-" ] && SID="$NEWSID"
  if [ "$REASON" = "api_error" ] && [ $ATTEMPT -lt 4 ] && [ -n "$SID" ]; then
    ATTEMPT=$((ATTEMPT+1))
    for i in $(seq 60); do curl -s -m 10 -o /dev/null $GW/health/readiness && break; sleep 30; done
    # continue the same conversation; the prompt file is replaced by a short continuation note
    echo "The connection to the model API was interrupted. Continue from where you left off." > "$ROLE/workspace/.resume_prompt.md"
    PROMPT=/workspace/.resume_prompt.md
    continue
  fi
  exit $CODE
done
