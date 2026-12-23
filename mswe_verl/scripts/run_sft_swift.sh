#!/usr/bin/env bash
# Usage: MODEL_PATH=/path/to/model bash mswe_verl/scripts/run_sft_swift.sh [extra swift args...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/mswe_verl"
DATA="${DATA:-$SUB_ROOT/data/sft/train_mswe.jsonl}"
OUT="${OUT:-$REPO_ROOT/checkpoints/sft/mswe-swift}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-2B}"
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NG=$(python3 -c "print(len('$GPUS'.split(',')))")

mkdir -p "$OUT"

CUDA_VISIBLE_DEVICES="$GPUS" \
NPROC_PER_NODE="$NG" \
swift sft \
    --model "$MODEL_PATH" \
    --dataset "$DATA" \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --use_liger_kernel true \
    --num_train_epochs 2 \
    --learning_rate 2e-5 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --max_length 32768 \
    --save_steps 20 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --deepspeed zero2 \
    --output_dir "$OUT" \
    --save_only_model true \
    "$@"
