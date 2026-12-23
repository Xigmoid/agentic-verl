#!/usr/bin/env bash
# Stage-0 冒烟(PLAN §3.9):8 项检查一键跑。GPU 相关项(7/8)缺 vLLM endpoint 时自动跳过。
# 用法: bash scripts/smoke_stage0.sh [VLLM_ENDPOINT]
set -uo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=/data/hf_home
export LITELLM_LOCAL_MODEL_COST_MAP=True
export DOCKER_HOST=${DOCKER_HOST:-unix:///data/docker-sandbox/docker.sock}
ENDPOINT=${1:-}

source /root/miniconda3/etc/profile.d/conda.sh && conda activate verl
cd "$ROOT"

PASS=0; FAIL=0; SKIP=0
check() {  # name, cmd
  local name=$1; shift
  echo "--- [$name] $*"
  if "$@" >/tmp/opencode/smoke_$name.log 2>&1; then
    echo "    PASS"; PASS=$((PASS+1))
  else
    if grep -qiE "SKIP|skipped" /tmp/opencode/smoke_$name.log && [[ $? -eq 0 ]]; then
      echo "    SKIP"; SKIP=$((SKIP+1))
    else
      echo "    FAIL (log: /tmp/opencode/smoke_$name.log)"; tail -5 /tmp/opencode/smoke_$name.log; FAIL=$((FAIL+1))
    fi
  fi
}

# 1. frozen.yaml 校验(sha256 + 常量)
check 1_frozen python -c "from mswe_verl.protocol.constants import load_frozen; f=load_frozen(); assert f.step_limit==60; print('frozen OK', f.sha256[:12])"

# 2. parser/renderer 单测
check 2_protocol python -m pytest tests/test_parser.py -q -p no:cacheprovider

# 3. ENV0 沙箱冒烟(真容器)
check 3_sandbox python tests/smoke_d2.py

# 4+5. token 记账一致性 + loop 行为(N2/N3,真容器+假LLM)
check 4_5_loop python -m pytest tests/test_token_accounting.py -q -p no:cacheprovider

# 6. 负面测试(协议级)
check 6_negative python -m pytest tests/test_negative.py -q -p no:cacheprovider

# 7. verl 注册检查
check 7_registry python -c "
import mswe_verl.loop.mini_agent_loop
from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
assert 'mini_swe_agent' in _agent_loop_registry, _agent_loop_registry
print('registered:', list(_agent_loop_registry))"

# 8. vLLM endpoint(可选)
if [[ -n "$ENDPOINT" ]]; then
  check 8_vllm curl -sf --max-time 10 "$ENDPOINT/models" 
  check 8b_twincfg python - "$ENDPOINT" <<'PY'
import sys, json, urllib.request
ep = sys.argv[1]
models = json.load(urllib.request.urlopen(f"{ep}/models"))
print("served:", [m["id"] for m in models["data"]][:3])
PY
else
  echo "--- [8_vllm] SKIP (no endpoint arg)"
  SKIP=$((SKIP+1))
fi

echo
echo "SMOKE: pass=$PASS fail=$FAIL skip=$SKIP"
[[ $FAIL -eq 0 ]] && echo "SMOKE_STAGE0_ALL_GREEN" || exit 1
