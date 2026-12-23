#!/bin/bash
# Qwen3.5-2B-SFT RL 全量训练启动脚本 (GPU 4-7, 端口 8081, 避开生产 8080 栈)
# 环境: conda sft35rl (docker 镜像提取 torch 2.11 + vllm 0.20 + tf 5.6.2, 原生 qwen3_5)
# 数据: train_full_local.jsonl (1273 条, F2P/P2P 已正确解析)
# 3 epochs, 每 step 16 提示 x 8 rollout = 128 episodes
set -euo pipefail

MODEL=/sharedata/djx_oss/agentic_rl/checkpoints/qwen35-2b-sft-smith
TRAIN_DATA=/sharedata/djx_oss/agent-lightning/examples/swe_smith/train_full_local.jsonl
VAL_DATA=/sharedata/djx_oss/agent-lightning/examples/swe_smith/val_subset.jsonl
LOGDIR=/tmp/opencode
export TMPDIR=/sharedata/djx_oss/tmp
mkdir -p /sharedata/djx_oss/ray_tmp /sharedata/djx_oss/tmp

cd /sharedata/djx_oss/agent-lightning
source /root/miniconda3/etc/profile.d/conda.sh && conda activate sft35rl
export LITELLM_LOCAL_MODEL_COST_MAP=True

# 清理旧的冒烟/训练进程 (精确匹配, 不动生产的 8080 栈)
ps -ef | grep "[A]GL_SERVER_PORT=8081" | awk '{print $2}' | xargs -r kill 2>/dev/null || true
# 杀掉占用 8081 端口的残留进程 (env 变量不出现在 cmdline, 必须按端口清)
fuser -k 8081/tcp 2>/dev/null || true
# 关键: 杀掉 sft35rl 环境的残留 ray 集群 (否则 ray.init 重连旧集群, 代码修复不生效)
ps -ef | grep "[s]ft35rl" | grep -E "raylet|gcs_server|ray::|ray_" | awk '{print $2}' | xargs -r kill -9 2>/dev/null || true
rm -rf /tmp/ray-q35smoke /sharedata/djx_oss/ray_tmp/agl-q35
export RAY_TMPDIR=/sharedata/djx_oss/ray_tmp/agl-q35
sleep 5
curl -sf http://localhost:8081/healthz > /dev/null && echo "ERROR: port 8081 still occupied" && exit 1 || true

# (1) agl-server: 端口 8081
AGL_SERVER_PORT=8081 AGL_MODEL_NAME="$MODEL" \
  setsid nohup bash examples/swe_smith/run_local.sh server > "$LOGDIR/agl_server_q35full.log" 2>&1 < /dev/null &
sleep 12
curl -sf http://localhost:8081/healthz > /dev/null && echo "server(8081) ready"

# (2) controller
AGL_SERVER_PORT=8081 AGL_LOCAL_POOL_SIZE=24 AGL_MAX_TOKENS=8192 \
  setsid nohup bash examples/swe_smith/run_local.sh controller > "$LOGDIR/agl_controller_q35full.log" 2>&1 < /dev/null &
sleep 6

# (3) trainer: NOSET + 偏移量 set_device (worker.py 补丁), sdpa 注意力
RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
RAY_DEDUP_LOGS=0 \
NCCL_DEBUG=WARN \
AGL_SERVER_PORT=8081 \
AGL_MAX_TOKENS=8192 \
AGL_MODEL_NAME="$MODEL" \
AGL_TRAIN_DATASET_PATH="$TRAIN_DATA" \
AGL_VAL_DATASET_PATH="$VAL_DATA" \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
  setsid nohup bash examples/swe_smith/run_local.sh trainer \
    actor_rollout_ref.rollout.max_model_len=131072 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    trainer.total_epochs=3 \
    trainer.save_freq=40 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.resume_mode=auto \
    trainer.val_before_train=False \
    trainer.logger='[console]' \
    trainer.default_local_dir=/sharedata/djx_oss/agentic_rl/checkpoints/rl/smith-qwen35-2b \
    > "$LOGDIR/agl_trainer_q35full.log" 2>&1 < /dev/null &
echo "Qwen3.5-2B full RL launched; log: $LOGDIR/agl_trainer_q35full.log"
