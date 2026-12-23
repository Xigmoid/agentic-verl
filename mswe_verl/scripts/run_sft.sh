#!/usr/bin/env bash
# Usage: VERL_ROOT=/path/to/verl MODEL_PATH=/path/to/model bash mswe_verl/scripts/run_sft.sh [extra overrides...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/mswe_verl"
VERL_ROOT="${VERL_ROOT:?Please set VERL_ROOT to your verl repository path}"
DATA="${DATA:-$SUB_ROOT/data/sft/train.parquet}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
CKPT_DIR="${CKPT_DIR:-$REPO_ROOT/checkpoints/sft/mswe-sft}"
PORT="${MASTER_PORT:-29511}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
N_GPUS=$(python3 -c "print(len('$CUDA_VISIBLE_DEVICES'.split(',')))")

mkdir -p "$CKPT_DIR"
cd "$VERL_ROOT"

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m torch.distributed.run --nnodes=1 --nproc-per-node="$N_GPUS" --master-port="$PORT" \
    "$VERL_ROOT/verl/trainer/sft_trainer.py" \
    data.train_files="$DATA" \
    data.train_batch_size=32 \
    data.max_token_len_per_gpu=32768 \
    data.max_length=32768 \
    data.micro_batch_size_per_gpu=1 \
    data.num_workers=4 \
    data.ignore_input_ids_mismatch=True \
    model.path="$MODEL_PATH" \
    model.use_fused_kernels=True \
    model.fused_kernel_options.impl_backend=torch \
    engine.attn_implementation=sdpa \
    optim.lr=2e-5 \
    optim.lr_warmup_steps_ratio=0.03 \
    optim.lr_scheduler_type=cosine \
    trainer.total_epochs=2 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.project_name=mswe-sft \
    trainer.experiment_name=mswe-sft \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.logger='[console]' \
    trainer.test_freq=-1 \
    "$@"
