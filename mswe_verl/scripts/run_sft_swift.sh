#!/usr/bin/env bash
# SFT on the mswe-protocol traces (frozen mini-swe-agent 2.4.6 format) with ms-swift.
# Input : data/sft/smith_nothink_train_mswe.jsonl (833 traces, multi-turn messages)
# Output: checkpoints/sft/qwen35-2b-sft-smith-swift (HF weights, ready for RL)
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
DATA=$ROOT/mswe_verl/data/sft/smith_nothink_train_mswe.jsonl
OUT=$ROOT/checkpoints/sft/qwen35-2b-sft-smith-swift
GPUS=${GPUS:-4,5,6,7}
NG=$(python3 -c "print(len('$GPUS'.split(',')))")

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
