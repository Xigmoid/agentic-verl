#!/usr/bin/env bash
# 在 172.16.0.100 部署临时 vLLM 服务(visual2code 在线冒烟/调试用)
# 前置: sshpass/scp 已配置, 或手动执行; 镜像 lazymio/vllm-backport:v0.13.0-sm80
#       (vllm 0.13.0 + transformers 5.17.0, 支持 qwen3_5 架构)
# 用法: bash deploy_vllm_100.sh [GPU_INDEX]   (默认 GPU 1)
#
# 重要: 必须带 --no-enable-prefix-caching — 该镜像(vllm 0.13 backport)的
# 多模态 prefix caching 有状态污染 bug, 间歇性输出乱码(2026-12-03 定位)。
# verl 侧对应: actor_rollout_ref.rollout.enable_prefix_caching=False
# 注意: 该机 GPU6(PCIe 0000:D0:00.0)已从 PCI 树移除(故障卡会拖垮整机 cuInit,
# 见 2026-12-03 修复记录); 重启机器后故障卡会重新出现, CUDA 将再次不可用,
# 届时需要重新移除或检修该卡。
set -euo pipefail

GPU=${1:-1}
HOST=root@172.16.0.100

ssh $HOST "docker rm -f v2code-vllm 2>/dev/null; \
docker run -d --name v2code-vllm --gpus '\"device=$GPU\"' \
  -v /sharedata:/sharedata -p 8999:8999 --shm-size 16g \
  lazymio/vllm-backport:v0.13.0-sm80 \
  --model /sharedata/mdl/Qwen/Qwen3.5-4B \
  --served-model-name qwen35-4b \
  --port 8999 --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching"

echo "等待服务就绪(约 3-4 分钟, 含 torch.compile)..."
for i in $(seq 1 60); do
    sleep 5
    if ssh $HOST "curl -sf http://127.0.0.1:8999/v1/models >/dev/null 2>&1"; then
        echo "vLLM ready: http://172.16.0.100:8999/v1 (model=qwen35-4b)"
        exit 0
    fi
done
echo "超时未就绪, 查看: ssh $HOST docker logs --tail 50 v2code-vllm"
exit 1
