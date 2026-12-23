#!/usr/bin/env bash
# Usage: MODEL_PATH=/path/to/model bash alfworld/scripts/run_grpo.sh [extra hydra overrides...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/alfworld"
DATA_DIR="${DATA_DIR:-$SUB_ROOT/data}"
CKPT_DIR="${CKPT_DIR:-$REPO_ROOT/checkpoints/rl/alfworld}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
export PYTHONPATH="$REPO_ROOT:$SUB_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$CKPT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
N_GPUS=$(python3 -c "print(len('$CUDA_VISIBLE_DEVICES'.split(',')))")

export ALFWORLD_DATA_ROOT="${ALFWORLD_DATA_ROOT:-$DATA_DIR/json_2.1.1}"
export ALFWORLD_MAX_STEPS="${ALFWORLD_MAX_STEPS:-25}"
export ALFWORLD_PER_TURN_MAX_TOKENS="${ALFWORLD_PER_TURN_MAX_TOKENS:-96}"
export ALFWORLD_SHOW_ADMISSIBLE="${ALFWORLD_SHOW_ADMISSIBLE:-first}"
export ALFWORLD_POOL_THREADS="${ALFWORLD_POOL_THREADS:-1}"
export RAY_DEDUP_LOGS=0
export NCCL_DEBUG=WARN

python -m verl.trainer.main_ppo \
    data.train_files="$DATA_DIR/alfworld_train.parquet" \
    data.val_files="$DATA_DIR/alfworld_val.parquet" \
    data.train_batch_size=16 \
    data.return_raw_chat=false \
    data.max_prompt_length=4096 \
    data.max_response_length=8192 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.entropy_coeff=0.005 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.prompt_length=4096 \
    actor_rollout_ref.rollout.response_length=8192 \
    actor_rollout_ref.rollout.max_model_len=16384 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=25 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.agent.default_agent_loop=alfworld_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$SUB_ROOT/configs/agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.total_epochs=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.val_before_train=false \
    trainer.project_name=alfworld-rl \
    trainer.experiment_name=alfworld-grpo \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.logger='[console]' \
    "$@"
