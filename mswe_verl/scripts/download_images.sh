#!/usr/bin/env bash
# 按训练 batch 滚动拉 sweb.eval 镜像(D-Q3 磁盘策略: /data 沙盒盘, ≤60 镜像滚动 + prune)
# 用法:
#   bash scripts/download_images.sh --tasks data/tasks.parquet --limit 20
#   bash scripts/download_images.sh --ids-file ids.txt
set -euo pipefail

export DOCKER_HOST=${DOCKER_HOST:-unix:///data/docker-sandbox/docker.sock}
ROOT=/sharedata/djx_oss/agentic_rl
MAX_IMAGES=${MAX_IMAGES:-60}

declare -a ARGS=()
TASKS=""; IDS=""; LIMIT=20
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks) TASKS=$2; shift 2;;
    --ids-file) IDS=$2; shift 2;;
    --limit) LIMIT=$2; shift 2;;
    *) echo "unknown $1"; exit 1;;
  esac
done

source /root/miniconda3/etc/profile.d/conda.sh && conda activate verl
export HF_ENDPOINT=https://hf-mirror.com

# 统一从 tasks.parquet 取镜像名(与 mini get_swebench_docker_image_name 同款逻辑)
python - "$TASKS" "$IDS" "$LIMIT" <<'PY' > /tmp/opencode/images_to_pull.txt
import sys, pandas as pd
tasks_path, ids_path, limit = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "", int(sys.argv[3]) if len(sys.argv) > 3 else 20
df = pd.read_parquet(tasks_path)
if ids_path:
    ids = {l.strip() for l in open(ids_path) if l.strip()}
    df = df[df.instance_id.isin(ids)]
for name in df["image_name"].head(limit):
    print(name)
PY

n=0
while read -r img; do
  [[ -z "$img" ]] && continue
  echo "[pull $((n+1))] $img"
  docker pull "$img" || echo "  [warn] pull failed: $img"
  n=$((n+1))
  # 滚动上限: 超过 MAX_IMAGES 清理最旧的无标签镜像
  count=$(docker images -q | wc -l)
  if (( count > MAX_IMAGES )); then
    docker image prune -f >/dev/null 2>&1 || true
  fi
done < /tmp/opencode/images_to_pull.txt

echo "done; images on disk: $(docker images -q | wc -l)"
docker system df | head -4
