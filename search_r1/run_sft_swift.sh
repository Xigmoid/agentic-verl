#!/usr/bin/env bash
# SFT Qwen3.5-2B on Search-R1 rejection-sampled traces (Qwen3.8-27B teacher).
# Input : search_r1/data/sft_rejection_27b.jsonl (1862 multi-turn messages)
# Output: checkpoints/sft/searchr1-qwen35-2b-swift (HF weights, ready for RL)
# Usage: bash search_r1/run_sft_swift.sh [extra swift args...]
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
DATA=$ROOT/search_r1/data/sft_rejection_27b.jsonl
OUT=$ROOT/checkpoints/sft/searchr1-qwen35-2b-swift
GPUS=${GPUS:-5,6,7}
NG=$(python3 -c "print(len('$GPUS'.split(',')))")

export TMPDIR=/sharedata/djx_oss/tmp
export HF_HOME=/sharedata/djx_oss/hf_home
mkdir -p "$TMPDIR" "$OUT"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate swift

# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPUS \
NPROC_PER_NODE=$NG \
swift sft \
    --model /sharedata/mdl/Qwen/Qwen3.5-2B \
    --dataset "$DATA" \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --use_liger_kernel true \
    --num_train_epochs 2 \
    --learning_rate 1e-5 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --max_length 8192 \
    --save_steps 39 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --deepspeed zero2 \
    --output_dir "$OUT" \
    --save_only_model true \
    "$@"
