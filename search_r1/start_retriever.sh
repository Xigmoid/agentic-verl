#!/usr/bin/env bash
# Search-R1 检索服务启动(wiki-18 + e5 Flat index, FastAPI POST /retrieve)
# 用法: bash search_r1/start_retriever.sh          # 前台
#       RETRIEVER_GPUS=6 bash search_r1/start_retriever.sh
#       nohup bash search_r1/start_retriever.sh > search_r1/logs/retriever.log 2>&1 &
# 健康检查: curl -s http://127.0.0.1:8808/retrieve -H 'Content-Type: application/json' \
#           -d '{"queries":["who wrote Hamlet"],"topk":3,"return_scores":true}'
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
IDX_DIR=/sharedata/djx_oss/data/wiki-18-e5-index
LAUNCHER=$ROOT/search_r1/launch_retriever.py
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-/sharedata/djx_oss/hf_home}
export TMPDIR=${TMPDIR:-/sharedata/djx_oss/tmp}
mkdir -p "$TMPDIR" "$ROOT/search_r1/logs"

# fp16 单卡克隆 index约占 31GB 显存(faiss 1.14 multiple-cloner 不支持 fp16, 走 launch_retriever.py 的 monkeypatch);
# 独占 1 张空闲卡(默认 4), 训练默认用 5,6,7, 严禁与已有作业抢卡
export CUDA_VISIBLE_DEVICES=${RETRIEVER_GPUS:-4}

source /root/miniconda3/etc/profile.d/conda.sh
conda activate sft35rl

exec python "$LAUNCHER" \
    --index_path "$IDX_DIR/e5_Flat.index" \
    --corpus_path "$IDX_DIR/wiki-18.jsonl" \
    --topk "${SEARCHR1_TOPK:-3}" \
    --retriever_name e5 \
    --retriever_model /sharedata/mdl/intfloat/e5-base-v2 \
    --faiss_gpu
