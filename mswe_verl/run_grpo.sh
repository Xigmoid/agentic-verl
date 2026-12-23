#!/usr/bin/env bash
# P2 GRPO 启动(D-Q3: 8 卡整周窗口;K=8、batch 12 起步)
# 前置(只做一次): bash scripts/setup_sandbox_dockerd.sh && bash scripts/download_images.sh
# 用法: bash mswe_verl/run_grpo.sh [extra hydra overrides...]
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/hf_home
export LITELLM_LOCAL_MODEL_COST_MAP=True
export DOCKER_HOST=${DOCKER_HOST:-unix:///data/docker-sandbox/docker.sock}
export MSWE_TRAJECTORY_DIR=${MSWE_TRAJECTORY_DIR:-/data/mswe_trajectories}
export MSWE_LEDGER_DIR=${MSWE_LEDGER_DIR:-$ROOT/mswe_verl/data/ledger}
export MSWE_REWARD_BACKEND=${MSWE_REWARD_BACKEND:-sync}
export MSWE_SANDBOX_MAX_CONCURRENT=${MSWE_SANDBOX_MAX_CONCURRENT:-96}
export NVIDIA_VISIBLE_DEVICES=all
# qwen3_5 架构需要 sft35rl(transformers 5.x + torch 2.11 + vllm 0.20,editable verl)
export VERL_ENV=${VERL_ENV:-sft35rl}
export MSWE_TRAJECTORY_DIR=${MSWE_TRAJECTORY_DIR:-$ROOT/mswe_trajectories}
# 根盘 / 只剩 ~17G:ray 会话、triton/torch 缓存全部重定向到 /sharedata
export RAY_TMPDIR=${RAY_TMPDIR:-/data/rtg}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT/.cache/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$ROOT/.cache/torchinductor}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$ROOT/.cache}
mkdir -p "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

CFG=$ROOT/mswe_verl/configs/grpo_qwen3_4b_mini.yaml
CMD=${GRPO_ENTRY:-verl.trainer.main_ppo}

# 训练卡与 SFT 初值(0-3 被其他作业占用,勿改;可用 RL_GPUS/SFT_MODEL 覆盖)
RL_GPUS=${RL_GPUS:-4,5,6,7}
SFT_MODEL=${SFT_MODEL:-$ROOT/checkpoints/sft/qwen35-2b-sft-smith-swift/v2-20261120-102815/checkpoint-26}

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$VERL_ENV"

# 定板配置全部在 configs/grpo_qwen35_2b_mini.yaml(batch 12×K8=96 episodes、
# GRPO、vLLM 非 sleep 模式 — sleep→wake_up 重建与 FSDP 共存余量不足会随机 OOM)
CUDA_VISIBLE_DEVICES=$RL_GPUS python -m "$CMD" \
    --config-path "$ROOT/mswe_verl/configs" \
    --config-name grpo_qwen35_2b_mini \
    ++actor_rollout_ref.model.path="$SFT_MODEL" \
    "$@"
