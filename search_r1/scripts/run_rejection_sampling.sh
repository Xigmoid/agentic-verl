#!/usr/bin/env bash
# Usage: TEACHER_MODEL=/path/to/model bash search_r1/scripts/run_rejection_sampling.sh [N_TASKS] [N]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/search_r1"
N_TASKS="${1:-5000}"
N="${2:-8}"
GPUS=(${REJECTION_GPUS:-0 1 2 3})

mkdir -p "$SUB_ROOT/logs"
cd "$REPO_ROOT"

PIDS=()
for i in "${!GPUS[@]}"; do
    g="${GPUS[$i]}"
    echo "[launch] shard $i on GPU $g"
    CUDA_VISIBLE_DEVICES="$g" python "$SUB_ROOT/scripts/rejection_sampling.py" \
        --n-tasks "$N_TASKS" --n "$N" --shard "$i" --n-shards "${#GPUS[@]}" \
        > "$SUB_ROOT/logs/rejection_shard${i}.log" 2>&1 &
    PIDS+=($!)
done

FAIL=0
for p in "${PIDS[@]}"; do
    wait "$p" || FAIL=1
done
if [[ "$FAIL" != "0" ]]; then
    echo "[error] one or more shards failed" >&2
    exit 1
fi
