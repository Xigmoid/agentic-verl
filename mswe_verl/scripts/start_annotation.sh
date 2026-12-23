#!/bin/bash
# Multi-GPU SFT trajectory annotation: Qwen3.8-27B teachers + mini-swe-agent workers.
# Env: NGPUS (default 8), WORKERS (default 5, per GPU), BASE_PORT (default 8000)
set -u
NGPUS="${NGPUS:-8}"
WORKERS="${WORKERS:-5}"
BASE_PORT="${BASE_PORT:-8000}"
CACHE=/data/vllm_cache_qwen38
mkdir -p "$CACHE"

echo "=== starting $NGPUS vllm instances (GPUs 0..$((NGPUS-1)), ports $BASE_PORT..) ==="
for i in $(seq 0 $((NGPUS - 1))); do
  PORT=$((BASE_PORT + i))
  docker rm -f "qwen3.8-g$i" 2>/dev/null || true
  docker run -d --name "qwen3.8-g$i" --restart unless-stopped \
    --gpus "\"device=$i\"" --network host --ipc=host --shm-size=16g \
    -v /sharedata:/sharedata -v "$CACHE:/root/.cache/vllm" \
    vllm/vllm-openai:latest /sharedata/mdl/Qwen/Qwen3.8-27B \
    --tensor-parallel-size 1 --max-model-len 131072 --max-num-seqs 256 \
    --gpu-memory-utilization 0.95 --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --served-model-name qwen3.8 --host 0.0.0.0 --port "$PORT" > /dev/null
done

echo "=== waiting for health ==="
for i in $(seq 0 $((NGPUS - 1))); do
  PORT=$((BASE_PORT + i))
  ok=0
  for _ in $(seq 1 60); do
    if curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then ok=1; break; fi
    sleep 10
  done
  if [ "$ok" != 1 ]; then echo "ERROR: g$i not healthy"; docker logs "qwen3.8-g$i" 2>&1 | tail -5; exit 1; fi
  echo "g$i healthy (port $PORT)"
done

echo "=== launching sharded annotation ($NGPUS shards x $WORKERS workers) ==="
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl
export LITELLM_LOCAL_MODEL_COST_MAP=True
cd /sharedata/djx_oss/agentic_rl
for i in $(seq 0 $((NGPUS - 1))); do
  PORT=$((BASE_PORT + i))
  setsid nohup python scripts/annotate_miniswe.py \
    --api-base "http://127.0.0.1:$PORT/v1" \
    --shard "$i" --num-shards "$NGPUS" --workers "$WORKERS" \
    > "/tmp/opencode/annotate_g$i.log" 2>&1 < /dev/null &
done
echo "annotation launched"
