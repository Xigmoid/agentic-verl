#!/usr/bin/env python3
"""Launch one 27B rejection-sampling process per idle GPU, then merge shards.

Usage:  bash search_r1/run_rejection_sampling.sh [N_TASKS] [N]
        bash search_r1/run_rejection_sampling.sh 100 4   # smoke
"""

set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
N_TASKS=${1:-5000}
N=${2:-8}
GPUS=(${REJECTION_GPUS:-5 6 7})

export TMPDIR=/sharedata/djx_oss/tmp
export HF_HOME=/sharedata/djx_oss/hf_home
export VLLM_CACHE_ROOT=/sharedata/djx_oss/.vllm_cache
mkdir -p "$TMPDIR" "$ROOT/search_r1/logs"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate sft35rl

cd "$ROOT"
PIDS=()
for i in "${!GPUS[@]}"; do
    g=${GPUS[$i]}
    echo "[launch] shard $i on GPU $g"
    CUDA_VISIBLE_DEVICES=$g python search_r1/rejection_sampling.py \
        --n-tasks "$N_TASKS" --n "$N" --shard "$i" --n-shards "${#GPUS[@]}" \
        > "search_r1/logs/rejection_shard${i}.log" 2>&1 &
    PIDS+=($!)
done

FAIL=0
for p in "${PIDS[@]}"; do
    wait "$p" || FAIL=1
done
if [[ "$FAIL" != "0" ]]; then
    echo "[merge] some shards failed, skipping merge" >&2
    exit 1
fi

python search_r1/merge_sft_shards.py --n "$N"
