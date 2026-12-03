#!/bin/bash
# A stand-in for jail/launch_jail.sh in tests (no bubblewrap, no GPU): it lays the --ro mounts out as a directory of
# copies (later mounts over earlier ones, as bind mounts do), points /llma and /workspace at them by rewriting those
# paths in the command, and runs the command. Enough to see which code a task ran.
#   fake_jail.sh <role_dir> <gpu> <mem> [--ro SRC DST]... -- CMD...
set -eu
ROLE=$1; shift 3
ROOT=$(mktemp -d)
while [ "${1:-}" = "--ro" ]; do
  mkdir -p "$ROOT$3"; cp -R "$2/." "$ROOT$3/"; shift 3
done
[ "${1:-}" = "--" ] && shift
mkdir -p "$ROOT/workspace"; rm -rf "$ROOT/workspace"; ln -s "$(cd "$ROLE/workspace" && pwd)" "$ROOT/workspace"
ARGS=()
for a in "$@"; do a=${a//\/llma/$ROOT\/llma}; a=${a//\/workspace/$ROOT\/workspace}; a=${a//\/ops/$ROOT\/ops}; ARGS+=("$a"); done
"${ARGS[@]}"
rc=$?
rm -rf "$ROOT"
exit $rc
