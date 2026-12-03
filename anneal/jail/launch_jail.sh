#!/bin/bash
# Run one command inside a role's jail (bubblewrap, private network namespace with loopback only, one GPU).
#
#   launch_jail.sh <role_dir> <gpu_index> <mem_gib> [--ro <host_path> <jail_path>]... -- <command...>
#
# Inside: /workspace rw (= <role_dir>/workspace, HOME=/workspace/.home); /env ro (the Python environment, ANNEAL_ENV);
# /opt/node, /opt/claude ro (ANNEAL_NODE, ANNEAL_CLAUDE); /usr /lib /lib64 /bin /sbin /etc ro; /run/llm.sock = the
# role's LLM proxy socket (<role_dir>/llm.sock) if present; one GPU device node (CUDA device 0 inside); a per-process
# GPU memory cap of <mem_gib>. Nothing else of the host is mounted.
# Read-only extra mounts must lie under one of the prefixes in ANNEAL_ALLOW (colon-separated; the controller sets it to
# the run's export tree and the run directory). A role's card directory may only be mounted at /workspace/card.
set -euo pipefail
RUN=$(readlink -f "$1"); GPU=$2; MEM=$3; shift 3
: "${ANNEAL_ENV:?}" "${ANNEAL_BWRAP:?}" "${ANNEAL_NODE:?}" "${ANNEAL_CLAUDE:?}" "${ANNEAL_ALLOW:?}"
EXTRA=()
while [ "${1:-}" = "--ro" ]; do
  src=$(readlink -f "$2"); ok=0
  IFS=: read -ra PFX <<< "$ANNEAL_ALLOW"
  for p in "${PFX[@]}"; do p=$(readlink -f "$p"); case "$src" in "$p"|"$p"/*) ok=1;; esac; done
  [ $ok = 1 ] || { echo "refusing read-only mount outside the allowed prefixes: $2" >&2; exit 2; }
  case "$src" in */card_ro) [ "$3" = /workspace/card ] || { echo "a card directory only at /workspace/card" >&2; exit 2; };; esac
  EXTRA+=(--ro-bind "$src" "$3"); shift 3
done
[ "${1:-}" = "--" ] && shift
[ -d "$RUN/workspace" ] || { echo "no $RUN/workspace" >&2; exit 2; }
mkdir -p "$RUN/workspace/.home" "$RUN/jail_site"
# written to a temporary file and renamed: jobs of one split measurement start side by side in the same role directory
SITE_TMP=$(mktemp "$RUN/jail_site/.sitecustomize.XXXXXX")
cat > "$SITE_TMP" <<EOF
try:
    import os
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    if os.environ.get('JAIL_GPU_MEM_GIB'):
        import torch
        if torch.cuda.is_available():
            _t = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ['JAIL_GPU_MEM_GIB']) * 2**30 / _t), 0)
except Exception:
    pass
EOF
chmod 644 "$SITE_TMP"; mv -f "$SITE_TMP" "$RUN/jail_site/sitecustomize.py"
# the nvidia-smi index is not the /dev/nvidiaN minor number: resolve the device node through the PCI bus id
BUS=$(nvidia-smi -i "$GPU" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-Z' 'a-z' | sed 's/^0000//')
INFO=$(grep -l -i "Bus Location:.*$BUS" /proc/driver/nvidia/gpus/*/information | head -1)
MINOR=$(awk '/Device Minor/{print $3}' "$INFO")
UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
[ -n "$MINOR" ] && [ -e "/dev/nvidia$MINOR" ] || { echo "cannot resolve device node for GPU $GPU" >&2; exit 2; }
DEVS=(--dev-bind "/dev/nvidia$MINOR" "/dev/nvidia$MINOR")
for d in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps; do
  [ -e "$d" ] && DEVS+=(--dev-bind "$d" "$d")
done
SOCK=()
[ -S "$RUN/llm.sock" ] && SOCK=(--bind "$RUN/llm.sock" /run/llm.sock)
exec "$ANNEAL_BWRAP" \
  --unshare-all --die-with-parent --new-session \
  --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --ro-bind /bin /bin --ro-bind /sbin /sbin \
  --ro-bind /etc /etc \
  --ro-bind "$ANNEAL_ENV" /env \
  --ro-bind "$ANNEAL_NODE" /opt/node --ro-bind "$ANNEAL_CLAUDE" /opt/claude \
  --ro-bind "$RUN/jail_site" /opt/jail_site \
  --proc /proc --dev /dev "${DEVS[@]}" \
  --tmpfs /tmp --tmpfs /run "${SOCK[@]}" \
  --bind "$RUN/workspace" /workspace \
  "${EXTRA[@]}" \
  --chdir /workspace \
  --clearenv \
  --setenv HOME /workspace/.home \
  --setenv USER agent \
  --setenv PATH /opt/claude/bin:/opt/node/bin:/env/bin:/usr/local/bin:/usr/bin:/bin \
  --setenv PYTHONPATH /opt/jail_site \
  --setenv CUDA_VISIBLE_DEVICES 0 \
  --setenv JAIL_GPU_UUID "$UUID" \
  --setenv JAIL_GPU_MEM_GIB "$MEM" \
  --setenv PYTORCH_CUDA_ALLOC_CONF expandable_segments:True \
  --setenv LANG C.UTF-8 \
  --setenv TMPDIR /tmp \
  "$@"
