# mini-SWE (`mswe_verl`) · verl AgentLoop GRPO

基于 `verl` 自定义 `AgentLoop`（`@register("mini_swe_agent")`）复现 `mini-swe-agent 2.4.6` 协议的 SWE 代码修复强化学习训练，包含数据构建、多轮 SFT、GRPO 训练与 dev 评测。

## 基本思路

- **冻结的 mini-swe-agent 协议**：`harness/frozen.yaml` 冻结了系统提示、实例模板与采样配置。模型每轮在思考后输出恰好一个 `mswea_bash_command` 代码围栏，由 `protocol/parser.py` 解析并在容器 `/testbed` 目录中通过独立子 shell 执行（自动注入超时包装与环境）。
- **Docker 沙箱并发池**：`envs/local_docker.py` 与 `envs/pool.py` 管理多轨迹并发容器实例，隔离执行命令并将 stdout 与退出码渲染为独立 user turn 回注（`response_mask = 0`），仅 assistant token 参与策略梯度（`response_mask = 1`）。
- **内联 SWE-bench 验证器**：GRPO 配置关闭独立 `reward_model` 与 `custom_reward_function`；轨迹结束后由 `reward/swebench_verifier.py` 在容器内应用测试补丁并运行 F2P/P2P pytest，通过返回 `1.0`，否则返回 `0.0`，直接写入 `AgentLoopOutput.reward_score`。

## 数据流

<p align="center">
  <img src="assets/dataflow.svg" alt="mini-SWE 训练数据流" width="100%" />
</p>

## 环境与数据准备

### 1. 基础依赖与沙箱 Docker

安装 `verl`、`vLLM` 以及 `docker`、`swebench`、`datasets`、`pandas`。如需将沙箱容器与系统 Docker 隔离，可先启动独立 `dockerd`：

```bash
export SANDBOX_ROOT=./docker-sandbox
bash mswe_verl/scripts/setup_sandbox_dockerd.sh
export DOCKER_HOST="unix://$SANDBOX_ROOT/docker.sock"
```

### 2. 数据构建与镜像拉取

`mswe_verl/data/` 支持将 Hugging Face 上游数据集（`SWE-Gym/SWE-Gym`、`SWE-bench/SWE-smith`、`nebius/SWE-rebench`）归一化为统一任务表，并内置 SWE-bench Verified 仓库去污染与按 `pass_rate` 难度分桶工具：

```bash
# 拉取原始数据集并构建统一任务 Parquet
python -m mswe_verl.data.pull_datasets
python -m mswe_verl.data.build_tasks --raw-dir ./data/raw --out mswe_verl/data/rl/train.parquet

# 可选：按预计算 pass_rate 过滤全 0 / 过易样本（默认保留 0 < pass_rate < 0.9）
python -m mswe_verl.data.bucket \
  --tasks mswe_verl/data/rl/train.parquet \
  --pass-rate-file /path/to/pass_rates.json \
  --out mswe_verl/data/rl/train_bucketed.parquet

# 预拉取任务对应的 Docker 镜像（支持滚动上限 MAX_IMAGES）
bash mswe_verl/scripts/download_images.sh --tasks mswe_verl/data/rl/train.parquet --limit 60
```

任务表关键字段：`instance_id`、`image_name`、`problem_statement`、`spec_json`（验证器必需）、`repo`、`base_commit`、`version`、`agent_name="mini_swe_agent"`。目录内同时随附 `data/dev_tasks_sbv200.parquet`（200 条 SWE-bench Verified dev 任务）。

## 配置说明

- **AgentLoop 注册**：`mswe_verl/configs/agent_loop.mini.yaml` 将 `mini_swe_agent` 映射至 `mswe_verl.loop.mini_agent_loop.MiniSweAgentLoop`。
- **训练预设**：
  - `configs/grpo_qwen35_2b_mini.yaml`：4 卡预设，`train_batch_size=12`、`rollout.n=8`（96 episodes/step）、`max_length=24576`（prompt 8192 + response 16384）、`enable_sleep_mode=false`、`gpu_memory_utilization=0.35`。
  - `configs/grpo_qwen3_4b_mini.yaml`：8 卡预设，`train_batch_size=12`、`rollout.n=8`、`max_length=32768`。
  - `configs/sft_qwen3_4b.yaml`：多轮 SFT 参考配置（`multiturn.enable=true`，仅 assistant token 计入 loss）。

常用环境变量：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MODEL_PATH` | `Qwen/Qwen3.5-2B` | 策略模型或 SFT checkpoint 路径 |
| `CONFIG_NAME` | `grpo_qwen35_2b_mini` | `mswe_verl/configs/` 下的 Hydra 配置名 |
| `DOCKER_HOST` | `unix:///var/run/docker.sock` | 沙箱 Docker daemon 地址 |
| `MSWE_SANDBOX_MAX_CONCURRENT` | `64` | 最大并发沙箱容器数 |
| `MSWE_TRAJECTORY_DIR` | `mswe_verl/outputs/trajectories` | 逐轮轨迹 JSONL 输出目录 |
| `MSWE_LEDGER_DIR` | `mswe_verl/outputs/ledger` | 评测台账目录 |
| `MSWE_REWARD_BACKEND` | `sync` | 奖励验证执行模式 |

## 启动训练、评测与测试

```bash
# 1. 启动 GRPO 训练
export MODEL_PATH=/path/to/sft-checkpoint
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash mswe_verl/scripts/run_grpo.sh

# 2. 可选：多轮 SFT（verl 或 ms-swift）
VERL_ROOT=/path/to/verl MODEL_PATH=/path/to/model bash mswe_verl/scripts/run_sft.sh
MODEL_PATH=/path/to/model bash mswe_verl/scripts/run_sft_swift.sh

# 3. dev 评测（需先启动 OpenAI 兼容推理服务，并传入 --endpoint）
python -m mswe_verl.eval.run_dev emit --endpoint "<VLLM_OPENAI_BASE_URL>" --model /path/to/model --out outputs/dev_run

# 4. 单元测试
pytest mswe_verl/tests/test_parser.py mswe_verl/tests/test_token_accounting.py
```
