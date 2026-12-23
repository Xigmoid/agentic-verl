#!/bin/bash
# Keep a vLLM server alive on GPU0 (machine has an external process reaper that
# SIGKILLs idle engine cores). Start with: setsid nohup scripts/vllm_watchdog.sh &
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/data/hf_home
MODEL=/sharedata/mdl/Qwen/Qwen3-4B-Instruct-2507
PORT=8000

while true; do
  if ! curl -s --max-time 3 "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1; then
    echo "$(date '+%F %T') vllm down -> starting" >> /tmp/opencode/vllm_watchdog.log
    pkill -f "vllm.entrypoints.openai.api_server" 2>/dev/null
    sleep 5
    python -m vllm.entrypoints.openai.api_server \
      --model "$MODEL" --served-model-name qwen3-4b-instruct-2507 \
      --port "$PORT" --max-model-len 32768 --gpu-memory-utilization 0.92 \
      --no-enable-prefix-caching >> /tmp/opencode/vllm_server.log 2>&1 &
    for _ in $(seq 1 60); do
      sleep 5
      curl -s --max-time 3 "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1 && break
    done
    echo "$(date '+%F %T') vllm up" >> /tmp/opencode/vllm_watchdog.log
  fi
  # keepalive: idle engine cores get SIGKILLed on this box after ~5min; ping with a 1-token gen
  curl -s --max-time 20 http://127.0.0.1:${PORT}/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-4b-instruct-2507","prompt":"hi","max_tokens":1}' > /dev/null 2>&1
  sleep 60
done
