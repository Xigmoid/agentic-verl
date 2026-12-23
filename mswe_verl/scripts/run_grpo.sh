#!/usr/bin/env bash
# Prerequisite: bash mswe_verl/scripts/setup_sandbox_dockerd.sh && bash mswe_verl/scripts/download_images.sh --tasks <tasks.parquet>
# Usage: MODEL_PATH=/path/to/model bash mswe_verl/scripts/run_grpo.sh [extra hydra overrides...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/mswe_verl"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export LITELLM_LOCAL_MODEL_COST_MAP=True
export DOCKER_HOST="${DOCKER_HOST:-unix:///var/run/docker.sock}"
export MSWE_TRAJECTORY_DIR="${MSWE_TRAJECTORY_DIR:-$SUB_ROOT/outputs/trajectories}"
export MSWE_LEDGER_DIR="${MSWE_LEDGER_DIR:-$SUB_ROOT/outputs/ledger}"
export MSWE_REWARD_BACKEND="${MSWE_REWARD_BACKEND:-sync}"
export MSWE_SANDBOX_MAX_CONCURRENT="${MSWE_SANDBOX_MAX_CONCURRENT:-64}"

mkdir -p "$MSWE_TRAJECTORY_DIR" "$MSWE_LEDGER_DIR"

CONFIG_NAME="${CONFIG_NAME:-grpo_qwen35_2b_mini}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-2B}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

python -m "${GRPO_ENTRY:-verl.trainer.main_ppo}" \
    --config-path "$SUB_ROOT/configs" \
    --config-name "$CONFIG_NAME" \
    ++actor_rollout_ref.model.path="$MODEL_PATH" \
    "$@"
