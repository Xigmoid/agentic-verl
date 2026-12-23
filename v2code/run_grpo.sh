#!/usr/bin/env bash
# visual2code (看图写代码) GRPO 训练启动(Qwen3.5-4B 多模态, GPU 0-3)
# 配置方式: 内置 verl ppo_trainer 架构 + CLI 覆盖(同 alfworld/run_grpo.sh)
# 用法: bash v2code/run_grpo.sh [extra hydra overrides...]
#       冒烟: SMOKE=1 bash v2code/run_grpo.sh
#
# 多任务说明: parquet 每行带 agent_name=v2code_agent 列(verl 按样本路由 loop),
# 与 alfworld/searchr1 parquet 拼接即可混训, default_agent_loop 仅作回退。
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
DATA_DIR=$ROOT/v2code/data
CKPT_DIR=$ROOT/checkpoints/rl/v2code-qwen35-4b-v2
export PYTHONPATH=$ROOT:$ROOT/v2code${PYTHONPATH:+:$PYTHONPATH}

# / 已 100% 满: 临时目录一律不写 / 或 /tmp(同 alfworld/search_r1)
export TMPDIR=${TMPDIR:-/sharedata/djx_oss/tmp}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/sharedata/djx_oss/hf_home}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/sharedata/djx_oss/.vllm_cache}
export RAY_TMPDIR=${RAY_TMPDIR:-/sharedata/djx_oss/ray_tmp}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/sharedata/djx_oss/.triton_cache}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/sharedata/djx_oss/.torchinductor_cache}
mkdir -p "$TMPDIR" "$HF_HOME" "$VLLM_CACHE_ROOT" "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CKPT_DIR" "$TMPDIR/v2code_workspaces"

# 训练用 GPU(默认 0-3)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

# visual2code agent loop 环境变量
export V2CODE_WORKDIR_ROOT=${V2CODE_WORKDIR_ROOT:-/sharedata/djx_oss/tmp/v2code_workspaces}
export V2CODE_MAX_TURNS=${V2CODE_MAX_TURNS:-3}
export V2CODE_PER_TURN_MAX_TOKENS=${V2CODE_PER_TURN_MAX_TOKENS:-2048}
export V2CODE_EXEC_TIMEOUT=${V2CODE_EXEC_TIMEOUT:-60}
export V2CODE_FEEDBACK_IMAGE=${V2CODE_FEEDBACK_IMAGE:-1}   # 渲染图回传上下文
export V2CODE_SHOW_CLIP_IN_OBS=${V2CODE_SHOW_CLIP_IN_OBS:-1}
# 奖励 = 0.2 * format + 0.8 * sim, sim = (0.5*emb' + 0.5*ssim) * ink_guard
# (v2 反作弊: emb' 为去白边后的 DINOv2 余弦按 floor=0.69 重标定;
#  ink_guard = min(1, ink(render)/ink(ref)), ink=非白像素占比 ->
#  白板渲染 sim 直接归零, v1 的 SSIM 白底捷径(emb'=0 仍拿 0.5-0.6 分)被堵死;
#  emb/ssim 权重 0.3/0.7 -> 0.5/0.5, 语义项无法被背景技巧绕过)
export V2CODE_FORMAT_SCORE=${V2CODE_FORMAT_SCORE:-0.2}
export V2CODE_CLIP_SCORE=${V2CODE_CLIP_SCORE:-0.8}
export V2CODE_SIM_EMB_W=${V2CODE_SIM_EMB_W:-0.5}
export V2CODE_SIM_SSIM_W=${V2CODE_SIM_SSIM_W:-0.5}
export V2CODE_INK_GUARD=${V2CODE_INK_GUARD:-1.0}
export V2CODE_EMB_FLOOR=${V2CODE_EMB_FLOOR:-0.69}
# cap per-image pixels (~1536 vision tokens) so large pool images cannot
# blow rollout.prompt_length through the default 16.7M-pixel VL budget
export V2CODE_MAX_IMAGE_PIXELS=${V2CODE_MAX_IMAGE_PIXELS:-1400000}
export V2CODE_EXEC_PENALTY=${V2CODE_EXEC_PENALTY:-0.0}
export V2CODE_SIM_BACKEND=${V2CODE_SIM_BACKEND:-dinov2}    # dinov2 | clip
export V2CODE_SIM_MODEL_PATH=${V2CODE_SIM_MODEL_PATH:-facebook/dinov2-base}  # 已缓存于 HF_HOME
export V2CODE_SIM_DEVICE=${V2CODE_SIM_DEVICE:-cpu}         # 奖励模型不占训练卡; 可设 cuda:N
# val 时 LLM 评审(Qwen3-VL-32B via vLLM, 仅观测不改奖励):
# 白板/错误图表类型/内容缺失 -> 判 severe, 记录 jsonl + 保存图片证据
# 启动: CUDA_VISIBLE_DEVICES=6 vllm serve /sharedata/mdl/Qwen/Qwen3-VL-32B-Instruct ...
export V2CODE_JUDGE_ENABLE=${V2CODE_JUDGE_ENABLE:-1}
export V2CODE_JUDGE_BASE_URL=${V2CODE_JUDGE_BASE_URL:-http://127.0.0.1:8777/v1}
export V2CODE_JUDGE_MODEL=${V2CODE_JUDGE_MODEL:-qwen3-vl-32b}
export V2CODE_JUDGE_LOG_DIR=${V2CODE_JUDGE_LOG_DIR:-$ROOT/v2code/outputs/rl_logs/val_judge}
export V2CODE_JUDGE_VAL_ONLY=${V2CODE_JUDGE_VAL_ONLY:-1}
# 逐步指标 JSONL 落盘(console 会随日志覆盖丢失, file logger 持久化训练动态)
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$ROOT/v2code/outputs/rl_logs/metrics_v2_150steps.jsonl}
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
    data.train_files=$DATA_DIR/v2code_train_pool.parquet \
    data.val_files=$DATA_DIR/v2code_val_pool.parquet \
    data.train_batch_size=32 \
    data.return_raw_chat=false \
    data.max_prompt_length=16384 \
    data.max_response_length=16384 \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    algorithm.adv_estimator=grpo \
    +algorithm.filter_groups.enable=True \
    +algorithm.filter_groups.metric=score \
    +algorithm.filter_groups.max_num_gen_batches=4 \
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
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$ROOT/v2code/configs/agent_loop.yaml \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    trainer.total_epochs=2 \
    trainer.total_training_steps=150 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.val_before_train=false \
    trainer.project_name=v2code-rl \
    trainer.experiment_name=v2code-qwen35-4b-v2 \
    trainer.default_local_dir=$CKPT_DIR \
    trainer.logger='[console,file]' \
    "$@"
