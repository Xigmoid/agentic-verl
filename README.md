<div align="center">

# agentic-verl

**基于 [verl](https://github.com/volcengine/verl) 自定义 `AgentLoop` 的多环境 Agentic RL（GRPO）训练代码库**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Engine-verl_AgentLoop-orange.svg)](https://github.com/volcengine/verl)
[![Algorithm](https://img.shields.io/badge/RL-GRPO-green.svg)](https://github.com/volcengine/verl)

</div>

`agentic-verl` 收录了四个面向不同交互环境的 Agentic Reinforcement Learning 训练项目，涵盖文本具身交互、多轮检索问答、Docker 沙箱代码修复与多模态看图写代码。所有子项目均**不修改 `verl` 的 PPO/GRPO Trainer 核心逻辑**，通过继承 `verl.experimental.agent_loop.AgentLoopBase` 实现多轮异步 rollout、精确的增量 token mask 记账与环境内联奖励计算。

## 项目总览

| 子项目 | 注册 `AgentLoop` | 任务场景 | 交互协议与环境反馈 | 默认奖励机制 | 核心依赖 | 详细文档 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[ALFWorld](alfworld/)** | `alfworld_agent` | 文本具身交互任务 | ReAct (`Thought` / `Act`)；动作执行后的文本 observation | 任务成功 `1.0`，否则 `0.0`（可选非法动作/超时惩罚） | `alfworld`, `textworld`, `fast_downward` | [alfworld/README.md](alfworld/README.md) |
| **[Search-R1](search_r1/)** | `searchr1_agent` | 多轮检索开放域 QA | `<think>` / `<search>` / `<information>` / `<answer>`；检索器返回文档段落 | `0.7 × EM(answer) + 0.3 × format_valid`（需至少一次有效检索） | FAISS + Wikipedia 检索服务, `httpx` / `aiohttp` | [search_r1/README.md](search_r1/README.md) |
| **[mini-SWE](mswe_verl/)** | `mini_swe_agent` | Docker 沙箱 SWE 代码修复 | mini-swe-agent 2.4.6 (`mswea_bash_command` 代码围栏)；命令输出与退出码 | SWE-bench verifier 验证通过 `1.0`，否则 `0.0` | Docker, SWE-bench / SWE-smith 镜像与数据 | [mswe_verl/README.md](mswe_verl/README.md) |
| **[V2Code](v2code/)** | `v2code_agent` | 多模态看图写代码（matplotlib） | Python 代码围栏；执行结果、报错信息与可选回渲图像 | 格式分 + 视觉相似度分（DINOv2 / CLIP embedding + SSIM，带 ink guard） | `matplotlib`, `transformers`, `Pillow`, `opencv-python`, `numpy` | [v2code/README.md](v2code/README.md) |

## 架构与核心设计

### 统一训练数据流

<p align="center">
  <img src="assets/training_dataflow.svg" alt="agentic-verl 统一训练数据流" width="100%" />
</p>

### 跨项目共通实现要点

1. **插件式注册与自定义协议**：不复用 `verl` 内置 `tool_agent_loop` 的固定提示词，各子项目通过 `@register("<name>")` 注册 `AgentLoopBase` 子类，并在 `configs/agent_loop*.yaml` 中以 `name` / `_target_` 声明加载；动作解析与提示词模板均在各自模块内独立维护。
2. **增量 Token 记账与精确 Mask**：将模型生成的 assistant `token_ids` 原样追加（`response_mask = 1`），将环境 observation 渲染为独立 user turn 后追加（`response_mask = 0`，含下一轮生成提示的模板 token），避免整段重渲染带来的 tokenization 漂移。
3. **轻量 GRPO 接线**：设置 `algorithm.adv_estimator=grpo`，由异步 vLLM 引擎驱动多轮采样；`AgentLoopOutput.reward_score` 直接写入轨迹末尾有效 token 的 `rm_scores`，交由 GRPO 做组内归一化，无需独立 Critic 或 Reward Model。
4. **环境并发隔离**：针对同组 rollout 并发访问环境的场景，各项目分别实现了进程内环境池（`alfworld`）、Docker 沙箱池（`mswe_verl`）、异步检索限流（`search_r1`）与独立工作目录（`v2code`）。

## 快速开始

### 1. 基础环境

- Linux + NVIDIA GPU（CUDA、PyTorch、vLLM、Ray）
- 包含 `verl.experimental.agent_loop` 与 `verl.trainer.main_ppo` 的 `verl` 环境
- HuggingFace 格式基础模型（示例配置默认面向 Qwen3 / Qwen3.5 系列）
- 各子项目的专属依赖与数据见对应子目录 `README.md`

### 2. 克隆仓库并设置路径

```bash
git clone https://github.com/Xigmoid/agentic-verl.git
cd agentic-verl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### 3. 运行单元测试与启动训练

所有启动脚本均统一收敛在各子目录的 `scripts/` 下，通过环境变量（`MODEL_PATH`、`DATA_DIR`、`CKPT_DIR`、`CUDA_VISIBLE_DEVICES` 等）配置路径与资源：

```bash
# 运行离线单元测试
python alfworld/tests/test_agent_loop.py
python search_r1/tests/test_agent_loop.py
python v2code/tests/test_agent_loop.py
pytest mswe_verl/tests/test_parser.py mswe_verl/tests/test_token_accounting.py

# 启动对应子项目的 GRPO 训练（示例）
MODEL_PATH=Qwen/Qwen3.5-4B bash alfworld/scripts/run_grpo.sh
MODEL_PATH=Qwen/Qwen3.5-4B bash search_r1/scripts/run_grpo.sh
MODEL_PATH=Qwen/Qwen3.5-2B bash mswe_verl/scripts/run_grpo.sh
MODEL_PATH=Qwen/Qwen3.5-4B bash v2code/scripts/run_grpo.sh
```

## 致谢

- [verl](https://github.com/volcengine/verl) — Volcano Engine Reinforcement Learning for LLMs
- [ALFWorld](https://github.com/alfworld/alfworld) — Aligning Text and Embodied Environments for Interactive Learning
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1) — Training LLMs to Reason and Leverage Search Engines with RL
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) & [SWE-bench](https://github.com/SWE-bench/SWE-bench) — Software Engineering Agent Protocol & Evaluation Harness

## 许可证

本仓库代码基于 [Apache License 2.0](LICENSE) 开源。
