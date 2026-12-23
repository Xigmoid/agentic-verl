<div align="center">

# agentic-verl

**基于 [verl](https://github.com/volcengine/verl) 自定义 `AgentLoop` 的多环境 Agentic RL（GRPO）训练代码库**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Engine-verl_AgentLoop-orange.svg)](https://github.com/volcengine/verl)
[![Algorithm](https://img.shields.io/badge/RL-GRPO-green.svg)](https://github.com/volcengine/verl)

</div>

`agentic-verl` 收录了四个面向不同交互环境的 Agentic Reinforcement Learning 训练项目，涵盖文本具身交互、多轮检索问答、Docker 沙箱代码修复与多模态看图写代码。所有子项目均**不修改 `verl` 的 PPO/GRPO Trainer 核心逻辑**，而是通过继承 `verl.experimental.agent_loop.AgentLoopBase` 实现多轮异步 rollout、精确的增量 token mask 记账以及环境内联奖励计算。

> [!NOTE]
> 本仓库是对多个内部实验项目的代码、配置与文档整理，并非可直接 `pip install` 的统一 PyPI 软件包。各子项目的依赖版本与启动脚本风格存在差异，且未包含模型权重、大型训练集、Docker 镜像或训练 checkpoint，复现前请先阅读对应子目录的 `README.md`。

## 项目总览

| 子项目 | 注册 `AgentLoop` | 任务场景 | 交互协议与环境反馈 | 默认奖励机制 | 核心依赖 | 详细文档 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[ALFWorld](alfworld/)** | `alfworld_agent` | 文本具身交互任务 | ReAct (`Thought` / `Act`)；动作执行后的文本 observation | 任务成功 `1.0`，否则 `0.0`（可选非法动作/超时惩罚，默认关闭） | `alfworld`, `textworld`, `fast_downward` | [alfworld/README.md](alfworld/README.md) |
| **[Search-R1](search_r1/)** | `searchr1_agent` | 多轮检索开放域 QA | `<think>` / `<search>` / `<information>` / `<answer>` 标签；检索器返回文档段落 | `0.7 × EM(answer) + 0.3 × format_valid`（格式分要求至少一次有效检索） | FAISS + Wikipedia 检索服务, `httpx` / `aiohttp` | [search_r1/README.md](search_r1/README.md) |
| **[mini-SWE](mswe_verl/)** | `mini_swe_agent` | Docker 沙箱 SWE 代码修复 | mini-swe-agent 2.4.6 (`mswea_bash_command` 代码围栏)；命令输出与退出码 | SWE-bench verifier 验证通过 `1.0`，否则 `0.0` | Docker, SWE-bench / SWE-smith 镜像与数据 | [mswe_verl/README.md](mswe_verl/README.md) |
| **[V2Code](v2code/)** | `v2code_agent` | 多模态看图写代码（matplotlib） | Python 代码围栏；执行结果、报错信息与可选回渲图像 | 格式分 + 视觉相似度分（DINOv2 / CLIP embedding + SSIM，带 ink guard；可选 LLM Judge） | `matplotlib`, `transformers`, `Pillow`, `opencv-python`, `numpy` | [v2code/README.md](v2code/README.md) |

部分子项目（如 `search_r1/`、`mswe_verl/`）同时提供轨迹筛选、拒绝采样（Rejection Sampling）与多轮 SFT 辅助脚本。

## 架构与核心设计

### 统一训练数据流

<p align="center">
  <img src="assets/training_dataflow.svg" alt="agentic-verl 统一训练数据流" width="100%" />
</p>

### 跨项目共通实现要点

1. **插件式注册与自定义协议**：不复用 `verl` 内置 `tool_agent_loop` 的固定提示词，各子项目通过 `@register("<name>")` 注册 `AgentLoopBase` 子类，并在 `configs/agent_loop*.yaml` 中以 `name` / `_target_` 声明加载；动作解析与提示词模板（ReAct、XML 标签、Bash / Python 代码围栏）均在各自模块内独立维护。
2. **增量 Token 记账与精确 Mask**：将模型生成的 assistant `token_ids` 原样追加（`response_mask = 1`），将环境 observation 渲染为独立 user turn 后追加（`response_mask = 0`，含下一轮生成提示的模板 token）。这避免了整段对话重渲染导致的 tokenization 漂移，尤其适用于 Qwen3 / Qwen3.5 的 thinking 模板。
3. **无 Critic / 无独立 RM 的轻量 GRPO 接线**：设置 `algorithm.adv_estimator=grpo`，由异步 vLLM 引擎驱动多轮采样；`AgentLoopOutput.reward_score` 直接写入轨迹末尾有效 token 的 `rm_scores`，交由 GRPO 做组内归一化，除特定可选 judge 外无需部署独立 Reward Model。
4. **环境并发隔离**：针对同组 rollout 并发访问环境的场景，各项目分别实现了进程内环境池与线程安全补丁（`alfworld`）、Docker 沙箱池（`mswe_verl`）、异步检索并发限流（`search_r1`）以及按轨迹隔离的独立工作目录（`v2code`）。

## 快速开始

### 1. 环境要求

复现前需准备以下基础环境：

- **硬件与基础栈**：Linux + NVIDIA GPU，配置可用的 CUDA、PyTorch、vLLM 与 Ray。
- **verl 版本**：需包含 `verl.experimental.agent_loop`（`AgentLoopBase`、`AgentLoopOutput`、`register`）以及 `verl.trainer.main_ppo`。
- **基础模型**：HuggingFace 格式权重（示例配置主要面向 Qwen3 / Qwen3.5 系列或其 SFT checkpoint）。
- **子项目专属依赖**：按各子项目 `README.md` 准备对应的数据集、Docker 镜像或检索索引。

参考已验证过的两套实验环境（`verl.experimental` API 迭代较快，请按所用 `verl` 版本对齐配置，勿跨版本混用）：

| 环境组合 | Python | PyTorch | vLLM | Ray | verl / Transformers |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 常规环境 | 3.12 | `2.9.0+cu130` | `0.11.2` | `2.58.0` | `verl 0.9.0.dev0` |
| Qwen3.5 环境 | 3.12 | `2.11` | `0.20` | — | editable `verl` + `transformers 5.x` |

### 2. 克隆仓库并配置 `PYTHONPATH`

```bash
git clone https://github.com/Xigmoid/agentic-verl.git
cd agentic-verl
export REPO_ROOT="$PWD"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

`PYTHONPATH` 必须包含仓库根目录，确保 Ray worker 能正确导入顶层 `mswe_verl` 包及各子项目的 `*_rl` 模块。

### 3. 适配本地路径与集群资源

> [!IMPORTANT]
> 仓库中的示例启动脚本与 YAML 保留了原始实验集群的绝对路径、conda 环境名与 GPU 编号。直接运行将会报路径或环境错误，请务必先检查并替换为本机配置，且不要将历史超参（batch size、学习率、总步数）直接用于生产。

可使用以下命令快速定位所有需要替换的硬编码路径与环境激活语句：

```bash
grep -RIn '/sharedata/' --include='*.sh' --include='*.py' --include='*.yaml' .
grep -RIn 'conda activate' --include='*.sh' .
```

重点核对以下配置项：

- **脚本环境变量**：各 `run_*.sh` 中的 `ROOT`、`DATA_DIR`、`CKPT_DIR`、`HF_HOME`、`TMPDIR` 与缓存目录；
- **数据与模型路径**：GRPO YAML 中的 `data.train_files`、`data.val_files`、`actor_rollout_ref.model.path`；
- **AgentLoop 注册路径**：`actor_rollout_ref.rollout.agent.agent_loop_config_path` 与 `hydra.searchpath`；
- **并行与卡数**：`CUDA_VISIBLE_DEVICES`、`trainer.n_gpus_per_node`、`tensor_model_parallel_size`；
- **外部服务地址**：Search-R1 的检索服务 URL、V2Code 的 LLM Judge 服务与相似度模型缓存路径、mini-SWE 的 `DOCKER_HOST`。

### 4. 单元测试与启动训练

建议先在纯 CPU 环境下运行单元测试，校验协议解析、token 拼接与 `response_mask` 边界，再按各子项目文档启动 GRPO 训练：

```bash
# 运行各子项目离线单元测试
python alfworld/test_agent_loop.py
python search_r1/test_agent_loop.py
python v2code/test_agent_loop.py
pytest mswe_verl/tests/test_parser.py mswe_verl/tests/test_token_accounting.py

# 启动对应子项目的 GRPO 训练（运行前请先完成上方路径替换与数据准备）
bash alfworld/run_grpo.sh
bash search_r1/run_grpo.sh
bash mswe_verl/run_grpo.sh
bash v2code/run_grpo.sh
```

## 致谢

本仓库的实现参考并依赖以下优秀开源项目，复现与二次开发时请遵守各上游仓库的许可证与使用条款：

- [verl](https://github.com/volcengine/verl) — Volcano Engine Reinforcement Learning for LLMs
- [ALFWorld](https://github.com/alfworld/alfworld) — Aligning Text and Embodied Environments for Interactive Learning
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1) — Training LLMs to Reason and Leverage Search Engines with RL
- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) & [SWE-bench](https://github.com/SWE-bench/SWE-bench) — Software Engineering Agent Protocol & Evaluation Harness

## 许可证

本仓库代码基于 [Apache License 2.0](LICENSE) 开源。