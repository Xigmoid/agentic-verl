#!/usr/bin/env bash
# Search-R1 GRPO 训练启动(NQ, Qwen3.5-4B, 经典 think/search/answer 协议)
# 卡位: batch 15 x n 8 = 120 轨迹, 须被 3 卡整除(GPU 4 检索, 0-3 他用)
# 配置方式: 内置 verl ppo_trainer 架构 + CLI 覆盖(同 alfworld/run_grpo.sh)
# 前置: 检索服务已起 -> bash search_r1/start_retriever.sh
# 用法: bash search_r1/run_grpo.sh [extra hydra overrides...]
#       冒烟: SMOKE=1 bash search_r1/run_grpo.sh
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
DATA_DIR=$ROOT/search_r1/data
CKPT_DIR=$ROOT/checkpoints/rl/searchr1-qwen35-4b
export PYTHONPATH=$ROOT:$ROOT/search_r1${PYTHONPATH:+:$PYTHONPATH}

# / 已 100% 满: 临时目录一律收在 /sharedata/djx_oss 下(同 alfworld)
export TMPDIR=${TMPDIR:-/sharedata/djx_oss/tmp}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/sharedata/djx_oss/hf_home}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/sharedata/djx_oss/.vllm_cache}
export RAY_TMPDIR=${RAY_TMPDIR:-/sharedata/djx_oss/ray_tmp}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/sharedata/djx_oss/.triton_cache}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/sharedata/djx_oss/.torchinductor_cache}
mkdir -p "$TMPDIR" "$HF_HOME" "$VLLM_CACHE_ROOT" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CKPT_DIR"

# 训练卡: 默认 5,6,7(GPU 4 独占给检索服务, fp16 index ~31GB; 0-3 有其他作业, 勿动)
GRPO_GPUS=${GRPO_GPUS:-5,6,7}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$GRPO_GPUS}
N_GPUS=$(python3 -c "print(len('$CUDA_VISIBLE_DEVICES'.split(',')))")

# Search-R1 检索服务(sft35rl 包内 config.py 读取)
export SEARCHR1_RETRIEVE_URL=${SEARCHR1_RETRIEVE_URL:-http://127.0.0.1:8808/retrieve}
export SEARCHR1_TOPK=${SEARCHR1_TOPK:-3}
export SEARCHR1_MAX_CONCURRENT=${SEARCHR1_MAX_CONCURRENT:-8}
export SEARCHR1_MAX_TURNS=${SEARCHR1_MAX_TURNS:-4}
export SEARCHR1_PER_TURN_MAX_TOKENS=${SEARCHR1_PER_TURN_MAX_TOKENS:-512}
export SEARCHR1_DOC_MAX_CHARS=${SEARCHR1_DOC_MAX_CHARS:-500}
export SEARCHR1_OBS_MAX_CHARS=${SEARCHR1_OBS_MAX_CHARS:-3000}
export SEARCHR1_ACC_SCORE=${SEARCHR1_ACC_SCORE:-0.7}
export SEARCHR1_FORMAT_SCORE=${SEARCHR1_FORMAT_SCORE:-0.3}
export RAY_DEDUP_LOGS=0
export NCCL_DEBUG=WARN
# 注意: 不能设 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# (vllm async server 的 sleep/wake 内存池 CuMemAllocator 与其不兼容)

source /root/miniconda3/etc/profile.d/conda.sh
conda activate sft35rl

if [[ "${SMOKE:-0}" == "1" ]]; then
    echo "[smoke] tiny run: batch 6 x n 2 (divisible by 3 gpus), 2 steps, no ckpt"
    set -- \
        data.train_batch_size=6 \
        actor_rollout_ref.rollout.n=2 \
        actor_rollout_ref.actor.ppo_mini_batch_size=6 \
        actor_rollout_ref.rollout.agent.num_workers=4 \
        trainer.total_training_steps=2 \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.val_before_train=false \
        "$@"
fi

# DAPO-lite (verl-native; Dynamic Sampling 配置存在但 trainer 未实现, 见
# verl/trainer/config/algorithm.py FilterGroupsConfig vs ray_trainer.py 无引用):
#   Clip-Higher(epsilon_low 0.2 / epsilon_high 0.28)+ token-mean + KL(0.001)。
#   KL 按用户要求加回(纯 no-KL 版 run1 的策略漂移到了无检索直猜, 见
#   searchr1-grpo_dapo.log);reward 端配套堵漏: format 分要求 >=1 次检索
#   (qa_reward.compute_reward), 直猜捷径不再有保底收益。
# 对照: ALGO=grpo(默认) = 基模 GRPO run
if [[ "${ALGO:-grpo}" == "dapo" ]]; then
    set -- "$@" \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        trainer.experiment_name=searchr1-qwen35-4b-dapo-kl \
        trainer.default_local_dir=$ROOT/checkpoints/rl/searchr1-qwen35-4b-dapo-kl
fi

python -m verl.trainer.main_ppo \
    data.train_files=$DATA_DIR/searchr1_train.parquet \
    data.val_files=$DATA_DIR/searchr1_val.parquet \
    data.train_batch_size=15 \
    data.return_raw_chat=false \
    data.max_prompt_length=4096 \
    data.max_response_length=8192 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.path=/sharedata/mdl/Qwen/Qwen3.5-4B \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=15 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.prompt_length=4096 \
    actor_rollout_ref.rollout.response_length=8192 \
    actor_rollout_ref.rollout.max_model_len=16384 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.agent.default_agent_loop=searchr1_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$ROOT/search_r1/configs/agent_loop.yaml \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.total_epochs=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.val_before_train=false \
    trainer.project_name=searchr1-rl \
    trainer.experiment_name=searchr1-qwen35-4b \
    trainer.default_local_dir=$CKPT_DIR \
    trainer.logger='[console]' \
    "$@"
