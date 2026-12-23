# Agentic RL：基于 verl 自定义 AgentLoop 的 GRPO 训练框架

本仓库汇总了四个面向不同环境的 agentic reinforcement learning 训练项目。它们共享同一套基本思路：

- **训练引擎**：沿用 [verl](https://github.com/volcengine/verl) 的 PPO/GRPO trainer，不修改 trainer 核心逻辑；
- **自定义交互**：用 `verl.experimental.agent_loop` 的 `AgentLoopBase` 实现一个异步 `AgentLoop`，通过 `@register` 注册，并由 YAML 的 `_target_` 加载；
- **在线 rollout**：同一个 prompt 采样 `n` 条轨迹（GRPO 的组大小），每条轨迹在多轮循环中交替调用 vLLM 和外部环境；
- **精确的 token mask**：把模型生成的 assistant token 与环境返回的 observation token 拼进同一个 `response_ids`，分别赋 `response_mask=1/0`，使 loss 只训练模型自己生成的部分；
- **奖励接线**：`AgentLoopOutput.reward_score` 写入该轨迹最后一个有效 token 的 `rm_scores`，随后交给 GRPO 做组内标准化。除个别项目支持额外 reward function 外，不需要独立的 reward model；
- **SFT 辅助**：部分项目额外提供轨迹筛选、rejection sampling 或多轮 SFT 入口。

四个子项目：

| 目录 | 任务 | 环境反馈 | 默认奖励 |
|---|---|---|---|
| [`alfworld/`](alfworld/) | ALFWorld 文本交互任务 | 动作执行后的文本 observation | 任务成功为 1，否则为 0；可选无效动作/超时惩罚（默认关闭） |
| [`search_r1/`](search_r1/) | 基于检索的开放域 QA | 检索器返回的 passages | `0.7 × EM(answer) + 0.3 × format_valid` |
| [`mswe_verl/`](mswe_verl/) | 在 Docker 沙箱中修复 SWE 任务 | 沙箱命令输出、退出码；评测时执行 SWE-bench verifier | SWE-bench 验证通过为 1，否则为 0 |
| [`v2code/`](v2code/) | 看图写 matplotlib 代码 | 执行结果、报错与可选的回渲图片 | 格式分 + 视觉相似度分（DINOv2/CLIP embedding + SSIM，带 ink guard） |

## 共同训练流程

```text
Parquet(prompt + env metadata)
          │
          ▼
verl ppo_trainer ── rollout.n = K ──► 自定义 AgentLoop × K（每个 prompt 一组）
          │                               │
          │                               ├─ server_manager.generate()  → vLLM token 生成
          │                               ├─ 环境 step / 检索 / 代码执行
          │                               ├─ observation 以 user-turn token 回注（mask=0）
          │                               └─ 循环直到 answer、终止条件或预算上限
          │
          ◄── AgentLoopOutput(prompt_ids, response_ids, response_mask, reward_score)
          │
          ├─ reward_score → rm_scores → GRPO group-normalized advantage
          ├─ actor / ref forward → PPO-clip + KL loss
          └─ 更新后的权重同步回 vLLM，继续下一轮 rollout
```

几个实现细节在四个项目中是共通的：

1. **不复用 `tool_agent_loop` 的固定提示词**。每个项目在各自的 `*_rl/` 包里实现自己的协议：ALFWorld 的 ReAct 文本动作、Search-R1 的 `think/search/answer` 标签、mini-swe-agent 的 `mswea_bash_command` 代码围栏、V2Code 的 Python 代码围栏。
2. **增量 token 记账**。assistant 的 `token_ids` 原样追加（mask=1）；observation 作为独立的 user turn 渲染后追加（mask=0，其中也包含下一轮生成提示的模板 token）。这样避免了整段对话重渲染带来的 token 不一致问题，尤其对 Qwen3.x 的 thinking 模板很重要。
3. **GRPO 不需要 critic**。`algorithm.adv_estimator=grpo`，vLLM 以 async 模式提供多轮生成。各子项目的示例脚本主要使用 Qwen3.5 / Qwen3 系列。
4. **环境并发要单独设计**。ALFWorld 有进程内 game env 池和线程安全补丁；mini-SWE 有 Docker sandbox 池；Search-R1 限制并发检索请求；V2Code 为每条轨迹创建独立工作目录。

## 仓库结构

```text
agentic-rl/
├── README.md
├── alfworld/
│   ├── alfworld_rl/            # AgentLoop、GameEnv、环境池、ALFWorld 线程安全补丁
│   ├── configs/                # agent loop 注册 YAML 与 GRPO 配置
│   ├── preprocess_alfworld.py  # 生成训练/验证 parquet
│   ├── run_grpo.sh             # GRPO 启动脚本
│   └── test_agent_loop.py      # 不依赖 GPU 的 loop 单元测试
├── search_r1/
│   ├── search_r1_rl/           # AgentLoop、retriever client、QA/format reward
│   ├── data/                   # 预处理后的 QA parquet（需自行生成）
│   ├── preprocess_nq.py        # 数据准备
│   ├── launch_retriever.py     # 启动检索服务
│   ├── start_retriever.sh
│   ├── rejection_sampling.py   # 轨迹筛选 / SFT 数据生成
│   └── run_grpo.sh
├── mswe_verl/
│   ├── protocol/               # mini-swe-agent 2.4.6 的动作解析、模板渲染、冻结常量
│   ├── loop/                   # MiniSweAgentLoop、token accounting、metrics
│   ├── envs/                   # Docker sandbox 与 sandbox pool
│   ├── reward/                 # SWE-bench verifier、自检、reward hook
│   ├── harness/                # frozen.yaml、协议文档与重建脚本
│   ├── data/                   # 数据构建脚本与小型清单文件
│   ├── configs/
│   ├── tests/
│   └── run_grpo.sh
└── v2code/
    ├── v2code_rl/              # AgentLoop、代码执行环境、相似度奖励、LLM judge
    ├── configs/
    ├── preprocess_v2code.py
    ├── calibrate_reward.py
    ├── eval_v2code.py
    ├── demo_trajectory.py
    ├── test_agent_loop.py
    └── run_grpo.sh
```

每个子目录中的 `README.md` 给出了对应项目的完整使用方法、配置项和实现说明。

## 运行前需要准备的环境

这些代码来自实际集群训练环境，**不是开箱即用的 PyPI 包**。复现时需要准备：

- Linux + NVIDIA GPU，以及可用的 CUDA、PyTorch、vLLM、Ray；
- 一个包含 `verl.experimental.agent_loop`（`AgentLoopBase`、`AgentLoopOutput`、`register`）的 verl 版本，并确保 `verl.trainer.main_ppo` 可用；
- HuggingFace 模型（默认示例是基于 Qwen3/Qwen3.5 的模型或对应的 SFT checkpoint）；
- 每个子项目 README 中列出的环境依赖、数据集、Docker 镜像或检索索引。

原始训练使用过 `verl 0.9.0.dev0` / `torch 2.9.0+cu130` / `vLLM 0.11.2` / `ray 2.58.0` / Python 3.12，以及面向 Qwen3.5 的较新环境（`torch 2.11`、`vLLM 0.20`、`transformers 5.x`）。verl 的 `experimental` API 变动较快，**请按所用 verl 版本的 API 对齐**，不要直接把不同版本的配置混用。

### 1. 获取代码

```bash
git clone https://github.com/Xigmoid/agentic-verl.git
cd agentic-verl
export REPO_ROOT=$PWD
export PYTHONPATH=$REPO_ROOT:$PYTHONPATH
```

`PYTHONPATH` 必须包含仓库根目录，因为 `mswe_verl` 包位于根目录下；各启动脚本会在内部再次设置。

### 2. 修改集群内路径

原脚本中保留了运行机器上的绝对路径（`/sharedata/djx_oss/...`、`/sharedata/mdl/...`）、conda 环境名和卡号。运行前请按本机环境替换：

```bash
# 查看所有需要调整的路径
grep -RIn '/sharedata/' --include='*.sh' --include='*.py' --include='*.yaml' .
grep -RIn 'conda activate' --include='*.sh' .
```

重点检查：

- 各 `run_*.sh` 的 `ROOT`、`DATA_DIR`、`CKPT_DIR`、`HF_HOME`；
- 各 GRPO 配置里的 `data.train_files`、`data.val_files`、`actor_rollout_ref.model.path`；
- `actor_rollout_ref.rollout.agent.agent_loop_config_path` 和 `hydra.searchpath`；
- `CUDA_VISIBLE_DEVICES`、`trainer.n_gpus_per_node` 与 `tensor_model_parallel_size`；
- Search-R1 的检索服务地址，以及 V2Code 的 judge service / 相似度模型缓存路径。

仓库不包含模型权重、大型训练集、图片、沙箱镜像、checkpoint、训练日志和 `outputs/`。这些内容需要按各子项目 README 准备。

### 3. 最小冒烟

在路径和依赖配置完成后，四个项目各自提供 `SMOKE=1` 小步数入口或独立测试，建议先跑测试再启动完整训练：

```bash
# 示例：ALFWorld 一个极小的 GRPO smoke run
SMOKE=1 bash alfworld/run_grpo.sh

# 查看各项目提供的测试 / demo
ls alfworld/test_agent_loop.py search_r1/test_agent_loop.py \
   mswe_verl/tests/ v2code/test_agent_loop.py
```

不要直接把示例启动脚本用于生产：其中的 batch size、卡数、学习率、模型路径和总步数都是为原集群的具体资源设置的历史配置。

## 每个项目的入口

| 项目 | 详细 README | 训练启动 | 关键依赖 |
|---|---|---|---|
| ALFWorld | [alfworld/README.md](alfworld/README.md) | `bash alfworld/run_grpo.sh` | `alfworld`、`textworld`、`fast_downward` |
| Search-R1 | [search_r1/README.md](search_r1/README.md) | `bash search_r1/run_grpo.sh` | 检索服务（FAISS + Wikipedia 索引）、`httpx`/`aiohttp` |
| mini-SWE | [mswe_verl/README.md](mswe_verl/README.md) | `bash mswe_verl/run_grpo.sh` | Docker、SWE-bench/SWE-smith 任务与镜像、mini-swe-agent 2.4.6 协议 |
| V2Code | [v2code/README.md](v2code/README.md) | `bash v2code/run_grpo.sh` | 可执行 matplotlib 的 Python、DINOv2/CLIP、Pillow、SCIPY/SSIM 依赖 |

## 贡献约定

如果要把某个子项目接入新的环境，最小改动集合是：

1. 新建一个 `AgentLoopBase` 子类并注册唯一名称；
2. 在 `configs/agent_loop.yaml` 中添加 `name` 与 `_target_`；
3. 确保每个 environment 返回 observation 文本后，按“user turn → 模板渲染 → mask=0”追加到响应；
4. 在 `AgentLoopOutput.reward_score` 返回一个标量奖励，并确认 `data.train_files` 中的行带有 loop 所需的 `raw_prompt` / `extra_info`；
5. 用纯 CPU 的脚本先验证 `prompt_ids + response_ids == 完整对话 token`、mask 位置和 reward 边界，再上多卡训练。

## 说明与边界

- 这是对多个内部实验项目的代码与配置整理，**不是经过统一版本管理的单一软件包**；四个项目的依赖与脚本风格并不完全一致。
- 当前仓库只整理代码、配置、文档和少量数据准备清单；没有上传用户数据、模型权重、日志、输出或 checkpoint。
- 开源依赖归各自作者所有：verl、ALFWorld、Search-R1、mini-swe-agent、SWE-bench 等。请在复现前阅读对应仓库的许可证与使用条款。
- 生产/对外部署前请自行检查并替换任何仅在内网有效的地址和路径。
