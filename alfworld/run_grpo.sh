#!/usr/bin/env bash
# ALFWorld GRPO 训练启动(Qwen3.5-4B, 最后 4 张卡: GPU 4-7)
# 配置方式: 内置 verl ppo_trainer 架构 + CLI 覆盖(verl 官方推荐; 自定义 yaml 缺 defaults 不可用)
# 用法: bash alfworld/run_grpo.sh [extra hydra overrides...]
#       冒烟: SMOKE=1 bash alfworld/run_grpo.sh
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
DATA_DIR=$ROOT/alfworld/data
CKPT_DIR=$ROOT/checkpoints/rl/alfworld-qwen35-4b
export PYTHONPATH=$ROOT:$ROOT/alfworld${PYTHONPATH:+:$PYTHONPATH}

# / 已 100% 满: 临时目录一律不写 / 或 /tmp; 按要求全部收在 /sharedata/djx_oss 下
# (不用 /data: 共享 NVMe 常 97% 满, 其他用户写入波动大会瞬时挤满, 已两次踩坑)
# TMPDIR 必须重定向: fast_downward.load_lib() 每次 env 加载都在 $TMPDIR 建临时目录
export TMPDIR=${TMPDIR:-/sharedata/djx_oss/tmp}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/sharedata/djx_oss/hf_home}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/sharedata/djx_oss/.vllm_cache}
export RAY_TMPDIR=${RAY_TMPDIR:-/sharedata/djx_oss/ray_tmp}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/sharedata/djx_oss/.triton_cache}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/sharedata/djx_oss/.torchinductor_cache}
mkdir -p "$TMPDIR" "$HF_HOME" "$VLLM_CACHE_ROOT" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CKPT_DIR"

# 最后 4 张 GPU(4-7)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}

# ALFWorld agent loop 环境变量
export ALFWORLD_DATA_ROOT=${ALFWORLD_DATA_ROOT:-/sharedata/djx_oss/data/alfworld-data/json_2.1.1}
export ALFWORLD_MAX_STEPS=${ALFWORLD_MAX_STEPS:-25}
export ALFWORLD_PER_TURN_MAX_TOKENS=${ALFWORLD_PER_TURN_MAX_TOKENS:-96}
export ALFWORLD_SHOW_ADMISSIBLE=${ALFWORLD_SHOW_ADMISSIBLE:-first}
export ALFWORLD_POOL_THREADS=1          # 关键: env 步进是 GIL 密集型, 多线程只会更慢
export RAY_DEDUP_LOGS=0
export NCCL_DEBUG=WARN
# 注意: 不能设 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# vllm async server(sleep/wake 内存池 CuMemAllocator)与其不兼容, 会 assert 失败

source /root/miniconda3/etc/profile.d/conda.sh
conda activate sft35rl

if [[ "${SMOKE:-0}" == "1" ]]; then
    echo "[smoke] tiny run: batch 4 x n 2, 2 steps, no ckpt"
    set -- \
        data.train_batch_size=4 \
        actor_rollout_ref.rollout.n=2 \
        actor_rollout_ref.actor.ppo_mini_batch_size=4 \
        trainer.total_training_steps=2 \
        trainer.save_freq=-1 \
        trainer.test_freq=-1 \
        trainer.val_before_train=false \
        "$@"
fi

python -m verl.trainer.main_ppo \
    data.train_files=$DATA_DIR/alfworld_train.parquet \
    data.val_files=$DATA_DIR/alfworld_val.parquet \
    data.train_batch_size=16 \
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
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$ROOT/alfworld/configs/agent_loop.yaml \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    trainer.total_epochs=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.val_before_train=false \
    trainer.project_name=alfworld-rl \
    trainer.experiment_name=alfworld-qwen35-4b \
    trainer.default_local_dir=$CKPT_DIR \
    trainer.logger='[console]' \
    "$@"
