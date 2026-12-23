#!/usr/bin/env bash
# Usage: MODEL_PATH=/path/to/model bash v2code/scripts/run_grpo.sh [extra hydra overrides...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/v2code"
DATA_DIR="${DATA_DIR:-$SUB_ROOT/data}"
CKPT_DIR="${CKPT_DIR:-$REPO_ROOT/checkpoints/rl/v2code}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
export PYTHONPATH="$REPO_ROOT:$SUB_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export V2CODE_WORKDIR_ROOT="${V2CODE_WORKDIR_ROOT:-$SUB_ROOT/outputs/workspaces}"
export V2CODE_JUDGE_LOG_DIR="${V2CODE_JUDGE_LOG_DIR:-$SUB_ROOT/outputs/val_judge}"
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-$SUB_ROOT/outputs/metrics.jsonl}"
mkdir -p "$CKPT_DIR" "$V2CODE_WORKDIR_ROOT" "$V2CODE_JUDGE_LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
N_GPUS=$(python3 -c "print(len('$CUDA_VISIBLE_DEVICES'.split(',')))")

export V2CODE_MAX_TURNS="${V2CODE_MAX_TURNS:-3}"
export V2CODE_PER_TURN_MAX_TOKENS="${V2CODE_PER_TURN_MAX_TOKENS:-2048}"
export V2CODE_EXEC_TIMEOUT="${V2CODE_EXEC_TIMEOUT:-60}"
export V2CODE_FEEDBACK_IMAGE="${V2CODE_FEEDBACK_IMAGE:-1}"
export V2CODE_SHOW_CLIP_IN_OBS="${V2CODE_SHOW_CLIP_IN_OBS:-1}"
export V2CODE_FORMAT_SCORE="${V2CODE_FORMAT_SCORE:-0.2}"
export V2CODE_CLIP_SCORE="${V2CODE_CLIP_SCORE:-0.8}"
export V2CODE_SIM_EMB_W="${V2CODE_SIM_EMB_W:-0.5}"
export V2CODE_SIM_SSIM_W="${V2CODE_SIM_SSIM_W:-0.5}"
export V2CODE_INK_GUARD="${V2CODE_INK_GUARD:-1.0}"
export V2CODE_EMB_FLOOR="${V2CODE_EMB_FLOOR:-0.69}"
export V2CODE_MAX_IMAGE_PIXELS="${V2CODE_MAX_IMAGE_PIXELS:-1400000}"
export V2CODE_EXEC_PENALTY="${V2CODE_EXEC_PENALTY:-0.0}"
export V2CODE_SIM_BACKEND="${V2CODE_SIM_BACKEND:-dinov2}"
export V2CODE_SIM_MODEL_PATH="${V2CODE_SIM_MODEL_PATH:-facebook/dinov2-base}"
export V2CODE_SIM_DEVICE="${V2CODE_SIM_DEVICE:-cpu}"

# Optional LLM Judge for validation (disabled by default)
export V2CODE_JUDGE_ENABLE="${V2CODE_JUDGE_ENABLE:-0}"
export V2CODE_JUDGE_BASE_URL="${V2CODE_JUDGE_BASE_URL:-http://127.0.0.1:8777/v1}"
export V2CODE_JUDGE_MODEL="${V2CODE_JUDGE_MODEL:-qwen3-vl-32b}"
export V2CODE_JUDGE_VAL_ONLY="${V2CODE_JUDGE_VAL_ONLY:-1}"

export RAY_DEDUP_LOGS=0
export NCCL_DEBUG=WARN

python -m verl.trainer.main_ppo \
    data.train_files="$DATA_DIR/v2code_train_pool.parquet" \
    data.val_files="$DATA_DIR/v2code_val_pool.parquet" \
    data.train_batch_size=32 \
    data.return_raw_chat=false \
    data.max_prompt_length=16384 \
    data.max_response_length=16384 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    algorithm.adv_estimator=grpo \
    +algorithm.filter_groups.enable=True \
    +algorithm.filter_groups.metric=score \
    +algorithm.filter_groups.max_num_gen_batches=4 \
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
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.prompt_length=16384 \
    actor_rollout_ref.rollout.response_length=16384 \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.agent.default_agent_loop=v2code_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$SUB_ROOT/configs/agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.total_epochs=2 \
    trainer.total_training_steps=150 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.val_before_train=false \
    trainer.project_name=v2code-rl \
    trainer.experiment_name=v2code-grpo \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.logger='[console,file]' \
    "$@"
