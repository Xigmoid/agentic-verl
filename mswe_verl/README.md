# mswe_verl：在 verl 中复现 mini-swe-agent 的 Agentic GRPO

本目录是一套面向代码修复任务的研究型训练代码：把 mini-swe-agent 的文本动作协议、单容器沙箱和 SWE-bench 验证器接进 verl 的自定义 `AgentLoop`，用 GRPO 训练模型执行多轮“思考 → Bash 动作 → 观测”轨迹。它还包含教师模型轨迹采集、多轮 SFT、dev 评测和审计台账脚本。

这是一个**源码快照**，不是开箱即用的软件包：没有依赖锁文件、安装入口、完整原始数据集、模型权重或评测结果；`data/` 中仅随附轻量元数据、200 条 dev 任务和镜像清单。若干脚本硬编码了原实验机器的路径和 conda 环境。下文中的命令均来自脚本或代码中的用法说明，使用前需要按本机环境调整。

顶层目录为 `mswe_verl/`；文中代码块假定从仓库父目录运行，因此把包目录写作 `mswe_verl/...`。跨文件的相对 Markdown 链接则相对于 `mswe_verl/` 本身。

## 总体流程

```text
任务行 instance_id / image_name / problem_statement / spec_json
        │
        ▼
verl PPO/GRPO ──► 注册名 mini_swe_agent ──► MiniSweAgentLoop
                                                │
                       ┌────────────────────────┴─────────────────────┐
                       ▼                                              ▼
           system/instance prompt                          Docker 沙箱
                       │                               docker exec → 解析动作 → 观测
                       ▼                                              │
                   vLLM 生成 ───── 动作文本 / 格式错误 ◄──────────────┘
                       │
                       ▼
        AgentLoopOutput(prompt_ids, response_ids, response_mask,
                        reward_score, num_turns, extra_fields)
                       │
                       ├──► verl：reward_score → rm_scores → GRPO 组内标准化与更新
                       ├──► 逐轮 token/mask JSONL 轨迹
                       └──► 记录/台账（设计上供 eval ledger 聚合）
```

与常见 verl agentic RL 配置相比，这里有几个关键选择：

- **不另起 reward model 服务**：`reward_model.enable` 和 `custom_reward_function` 在 GRPO 配置中均为关闭/null，奖励在 `MiniSweAgentLoop` 内调用验证器后写入 `AgentLoopOutput.reward_score`。
- **使用 verl 原生 GRPO 训练器**：配置指定 `algorithm.adv_estimator: grpo`；hack 的部分主要是 agent loop、环境和处理奖励的钩子，不是自定义优势估计器。
- **协议和 reward 共用同一份实现**：训练、SFT 重渲染和 mini-runner dev 评测都通过 `protocol/constants.py::load_frozen()` 读取 `harness/frozen.yaml`；SWE-bench 训练奖励与 dev 评分复用 `reward/swebench_verifier.py`。
- **环境按 episode 创建 Docker 容器**：`LocalDockerSandbox` 通过 `docker exec` 在镜像内执行动作，`SandboxPool` 负责并发和容器生命周期。

## 核心模块

| 路径 | 作用 |
|---|---|
| [`harness/frozen.yaml`](harness/frozen.yaml)、[`harness/PROTOCOL.md`](harness/PROTOCOL.md)、[`harness/build_frozen.py`](harness/build_frozen.py) | 冻结协议常量、模板及可读说明；生成器从已安装的 mini-swe-agent wheel 复制模板并写入自校验 SHA256。 |
| [`data/`](data/) | 数据集下载、任务归一化、去污染、难度分桶和 D4→SFT 重渲染脚本；另有元数据、200 条 dev 任务、镜像清单和去污染报告，完整数据不在目录中。 |
| [`protocol/constants.py`](protocol/constants.py) | 加载并校验 frozen 配置，提供协议常量和台账指纹。 |
| [`protocol/parser.py`](protocol/parser.py)、[`protocol/renderer.py`](protocol/renderer.py) | 动作围栏解析、格式错误渲染、提交判定，以及 system/instance/observation 模板渲染。 |
| [`envs/base.py`](envs/base.py)、[`envs/local_docker.py`](envs/local_docker.py)、[`envs/pool.py`](envs/pool.py) | 沙箱接口、提交语义、Docker 容器、全局并发池。 |
| [`loop/mini_agent_loop.py`](loop/mini_agent_loop.py) | 注册给 verl 的 `mini_swe_agent` AgentLoop：生成、执行、token 拼接、奖励、轨迹落盘。 |
| [`loop/token_accounting.py`](loop/token_accounting.py)、[`loop/metrics.py`](loop/metrics.py) | delta 记账工具、轨迹 JSONL 写入、逐 episode 指标集合。 |
| [`reward/swebench_verifier.py`](reward/swebench_verifier.py)、[`reward/loop_hook.py`](reward/loop_hook.py) | SWE-bench 风格的补丁验证器和奖励后端选择。 |
| [`reward/selfcheck.py`](reward/selfcheck.py) | 奖励自检 S1/S2/S3：变异补丁、空策略、重复验证一致性。 |
| [`eval/run_dev.py`](eval/run_dev.py)、[`eval/ledger.py`](eval/ledger.py)、[`eval/noise_floor.py`](eval/noise_floor.py) | mini-runner dev 评测、台账聚合、配对 bootstrap 噪声下界。 |
| [`scripts/annotate_miniswe.py`](scripts/annotate_miniswe.py)、[`scripts/make_sft_parquet.py`](scripts/make_sft_parquet.py) | 用教师模型在 SWE-smith 任务上采集成功轨迹，以及转换为多轮 SFT parquet。 |
| [`scripts/setup_sandbox_dockerd.sh`](scripts/setup_sandbox_dockerd.sh)、[`scripts/download_images.sh`](scripts/download_images.sh)、[`scripts/pull_swegym_oci.py`](scripts/pull_swegym_oci.py) | 沙箱 dockerd、任务镜像和 SWE-Gym 镜像下载工具。 |
| [`tests/`](tests/) | 协议单测、token 记账/loop 行为测试、沙箱与 reward E2E、mini 对照 twin test。 |

## 协议、沙箱与奖励

### 冻结的 mini-swe-agent 协议

`harness/frozen.yaml` 记录 `mini_swe_agent_version: 2.4.6`。协议修改应改 `build_frozen.py` 的常量或从对应 wheel 重新生成，而不是只改 JSON/YAML；SHA256 会写入轨迹、记录和台账指纹。

动作与终止语义：

1. 模型回复中必须**恰好有一个** `mswea_bash_command` 文本围栏；正则匹配结果 `strip()` 后作为命令。匹配不到或匹配多个时，不执行命令，把格式错误模板渲染为下一条 user 消息反馈给模型。
2. **提交不是由文本内容直接判定的**。命令先在沙箱执行；若输出经 `lstrip()` 后第一行 `.strip()` 等于 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 且返回码为 0，才视为提交，后续行的输出去掉首行后作为 submission。返回码非零或标记不在首行都不会终止。
3. 每条命令都是新的子 shell，默认工作目录为 `/testbed`；环境变量、`BASH_ENV=/root/.bashrc` 和超时包装由 `envs/base.py::build_command` 注入。
4. system/instance 提示来自冻结模板；instance 中的系统信息来自**沙箱容器内** `uname`（`envs/local_docker.py` 启动时探测），不是训练主机。

冻结限制的主要值：

| 限制 | 值 | 行为 |
|---|---:|---|
| 单 episode 步数 | 60 | 用尽后 `finish_reason=step_limit`、`truncated=true` |
| 单 episode 墙钟时间 | 1800 秒 | 超时为 `finish_reason=timeout` |
| 连续格式错误 | 3 次 | 达到后 `finish_reason=format` |
| 每轮生成上限 | 2048 token | 截断往往导致没有完整围栏，随后走格式错误路径 |
| 观测长度 | 10000 字符 | 模板保留头 5000 和尾 5000 字符，中间提示省略 |
| 上下文预算 | 每轮生成前检查 prompt 长度 | 不足 2048 token 余量时失败关闭；生成后也检查 response 预算 |
| 命令超时 | 60 秒 | `timeout -k 5 ... bash -c` |
| `cost_limit` | 2.0 美元 | 本地 vLLM 下没有可靠价格、记账值为 0；当前 loop 实际依靠步数/上下文限制 |

`harness/PROTOCOL.md` 和 `loop/token_accounting.py` 描述了“每轮全量重渲染后取 delta”的记账法，但当前 `MiniSweAgentLoop` **没有调用 `TokenAccountant`**：代码注释称 Qwen3.5 聊天模板重渲染 assistant 内容时不满足前缀稳定，因此 loop 改为直接拼接本轮生成 token、模板粘合 token 和观测 token。返回给 verl 的是：

- `prompt_ids`：初始 system、user 消息加 generation prompt 的 token；
- `response_ids`：首轮 assistant token 到最后一个观测/终止粘合 token，包括模板连接符；
- `response_mask`：仅模型生成的 assistant 段为 1，模板粘合和观测为 0。

两条实现及其测试同时存在；阅读或修改训练行为时应以 `loop/mini_agent_loop.py` 的实际拼接路径为准。

### Docker 与工具

`LocalDockerSandbox` 每个 episode 启动一个 `sleep infinity` 容器，使用 `--network=host`、4 CPU、8 GB 内存和 1 GB shared memory，命令通过 `docker exec` 在 `/testbed` 执行。`SandboxPool` 以 `(instance_id, group_idx)` 为键并发获取容器，防止超过 `MSWE_SANDBOX_MAX_CONCURRENT`。

`scripts/setup_sandbox_dockerd.sh` 用独立数据目录启动额外 dockerd；`envs/local_docker.py` 默认访问 `unix:///data/docker-sandbox/docker.sock`，可用 `DOCKER_HOST` 覆盖。`scripts/download_images.sh` 从任务 parquet 的 `image_name` 拉取镜像；`scripts/pull_swegym_oci.py` 是独立的 SWE-Gym OCI 下载器，按 blob 去重并支持断点续传，不参与训练进程启动。

> 沙箱以 host network 运行模型生成的任意命令，没有完整的网络隔离；只应在隔离的训练主机上使用，不要把它当成安全的多租户执行环境。

### 奖励与验证器

`reward/loop_hook.py` 只实现了 `sync` 后端（`MSWE_REWARD_BACKEND=sync`，也是默认值）。`SyncReward` 从数据集行的 `spec_json` 读取 SWE-bench 实例，调用 `swebench_verifier.verify()`，奖励为 **0 或 1**：只有当 SWE-bench 评测报告 `resolved` 为真时才返回 1，而不是测试通过比例。

验证过程在 **同一个 episode 容器** 中进行：

1. 先保存模型工作树的 `git diff`，再按 `base_commit`（或数据集提供的 `reset_cmd`）重置并清理仓库。
2. 从 `HEAD~1` 恢复 `FAIL_TO_PASS` 指向的测试文件（SWE-smith 的“移除 F2P 测试”镜像需要这一步），再尝试应用 `test_patch`；补丁已存在时用反向检查跳过。
3. 应用模型 diff，调用 `swebench` 的 `make_test_spec(instance)` 获得评测脚本并执行，再用 `get_eval_report` 按 F2P/P2P 结果评分。
4. 评测后恢复工作树，方便重复验证；返回 `Verdict(resolved, passed, patch_applied, report, error)`。

这一验证器服务 SWE-bench 风格实例，并没有单独的 SWE-Gym 评分实现；SWE-Gym 虽有数据归一化脚手架和 OCI 镜像下载脚本，评分仍复用这里的 SWE-bench verifier。`reward/selfcheck.py` 提供 S1（变异补丁）、S2（空策略应为 0）、S3（同一补丁重复验证一致）检查，命令行通过 `--instance-file`、`--image-map`、`--check` 使用。

## 训练、SFT 与数据流

### 数据准备、过滤与选择

`data/` 把三条 GRPO 数据来源统一为任务表，并提供 SFT 轨迹重渲染、去污染和难度筛选工具。数据流为：

```text
pull_datasets.py → data/raw/*.parquet
                        │
                        ├→ build_tasks.py → data/tasks.parquet（统一任务 + spec_json）
                        ├→ contamination.py → reports/contamination.json
                        └→ bucket.py + pass-rate 文件 → 难度过滤后的任务表

D4 教师轨迹（不在仓库） → build_sft_from_d4.py → data/sft/sft_5k.parquet
annotate_miniswe.py → sft_success_*.jsonl → make_sft_parquet.py → SFT parquet
```

[`data/pull_datasets.py`](data/pull_datasets.py) 通过 Hugging Face `datasets` 拉取 D1–D3，逐个 split 写到 `data/raw/<name>.<split>.parquet`，并维护 `datasets_summary.json`；同名文件已存在时跳过，写 `--force` 才重拉。代码默认设置 Hugging Face 镜像端点，没有实现 D4 教师轨迹下载：

```bash
python -m mswe_verl.data.pull_datasets
```

随附的 [`data/raw/datasets_summary.json`](data/raw/datasets_summary.json) 记录的行数和字段（这是数据资产摘要，不是训练结果）：

| 来源 | Hugging Face 数据集 | split / 规模 | 摘要中的关键字段或问题 |
|---|---|---|---|
| D1 | `SWE-Gym/SWE-Gym` | train，2438 行 | 有 `FAIL_TO_PASS` / `PASS_TO_PASS`，但没有 `eval_script` 或显式镜像字段 |
| D2 | `SWE-bench/SWE-smith` | train，59136 行 | 有 `patch`、F2P/P2P、`image_name`；`patch` 是用于注入 bug 的数据集补丁，不等同模型提交的修复 |
| D3 | `nebius/SWE-rebench` | test，21336 行；另记 filtered 6542 行 | 有 `base_commit`、`test_patch`、`docker_image` 等；`d3_swe_rebench.filtered` 是摘要中的预处理版本，不由 `pull_datasets.py` 生成 |

[`data/build_tasks.py`](data/build_tasks.py) 读取 raw 目录下全部 `*.parquet`，按文件名首段标记 `data_source`，把 `instance_id`、问题、镜像、`spec_json` 等归一化后写成一个表。它内置 12 个 SWE-bench Verified 仓库的黑名单，并优先使用实例自带的镜像字段，否则按 SWE-bench 命名规则推导镜像。对缺少 `eval_script` 的 SWE-smith / SWE-rebench 实例，它合成一个在 `/testbed` 里跑 F2P+P2P pytest 的脚本；SWE-smith 的 `reset_cmd` 会切到该实例的 bug 分支并恢复 `main` 上的测试目录，SWE-rebench 则按 `base_commit` 重置。

```bash
python -m mswe_verl.data.build_tasks \
  --raw-dir /path/to/raw --out /path/to/tasks.parquet
```

输出包含 `data_source`、`instance_id`、`repo`、`base_commit`、`version`、`problem_statement`、`image_name`、`spec_json`、`agent_name`、`split`。生成器文档还提到 `raw_prompt`，但当前实现没有写这一列；实际 `MiniSweAgentLoop` 会用沙箱平台重新渲染初始 prompt，并不依赖该列。只有 `spec_json` 非空的行才能走通 `SyncReward`，所以构建后应查看脚本打印的覆盖率；当前 D1 很可能覆盖率为 0：随附字段没有 `eval_script`，且 `build_spec_json()` 没有使用 `docker_image_for()` 已经推导出的镜像（见“已知限制”）。

[`data/contamination.py`](data/contamination.py) 对 raw parquet 做随机抽样并报告 12 个 SWE-bench Verified 仓库的命中率，报告写往 `data/reports/contamination.json`。`build_tasks.py` 在汇总时按仓库黑名单剔除，而不是靠这个报告临时过滤。随附报告（`sample=2000`，属于数据审计数字）记录：D1、D2 抽样命中率为 0；D3 全量 test 为 7.75%，`d3_swe_rebench.filtered` 为 0.85%。脚本会写报告，但不会因为命中率超过 docstring 中的 1% 而退出失败：

```bash
python -m mswe_verl.data.contamination --raw-dir /path/to/raw --sample 2000
```

[`data/bucket.py`](data/bucket.py) 用预先算好的 `instance_id -> pass_rate` JSON 给任务打难度标签：`pass_rate == 0`（无正梯度信号）和 `pass_rate >= --drop-at`（默认 0.9，过易）不进入训练池，保留 `0 < pass_rate < 0.9` 的行，并输出 K=4/8/16 下“至少一个正样本”的曲线统计：

```bash
python -m mswe_verl.data.bucket \
  --tasks /path/to/tasks.parquet \
  --pass-rate-file /path/to/pass_rates.json \
  --out /path/to/tasks_bucketed.parquet
```

未提供 pass-rate 的任务会被报告为 unrated 并排除出输出；脚本不会自己运行 base model 或验证预测，docstring 中提到的 `--preds` 模式并未实现。统计写到输出名替换 `.parquet` 为 `_stats.json` 的同目录文件。这是训练数据选择，不是评测成绩。

[`data/build_sft_from_d4.py`](data/build_sft_from_d4.py) 从 D4 原始轨迹（`*.json*`、含 `messages` 或 `steps`）回放 assistant 文本，用冻结 renderer 重建 system/instance/observation 消息，要求每条 assistant 都通过“恰好一个 `mswea_bash_command`”解析、整段含提交标记、内容字符数不超过 90,000，写最多 `--n`（默认 5000）条到 `messages` parquet，并另写 `build_report.json`（含样本围栏命中率和哈希）：

```bash
python -m mswe_verl.data.build_sft_from_d4 \
  --d4-dir /path/to/d4-trajectories \
  --out /path/to/sft_5k.parquet --n 5000
```

它不跑环境，只按记录中的 assistant 原文和随后 user 文本近似还原 observation；D4 来源和完整轨迹不在仓库中，`pull_datasets.py` 也没有下载 D4。`data/dev_tasks_sbv200.parquet` 是随附的 200 行 SWE-bench Verified dev 子集（列：`instance_id`、`problem_statement`、`image_name`、`base_commit`、`repo`、`version`），可用于 `run_dev emit` 的 `--tasks`，但缺少 `spec_json`，不能直接作为 `run_dev grade` 的完整任务表。`data/image_lists/` 是预先生成的镜像集合（`p0_e2e.txt` 为空，`p1_sbv200.txt`、`p2_rebench_unique.txt`、`p2_smith_unique.txt`）；当前仓库脚本没有显式引用这些清单。

### GRPO 配置

[`configs/grpo_qwen35_2b_mini.yaml`](configs/grpo_qwen35_2b_mini.yaml) 和 [`configs/grpo_qwen3_4b_mini.yaml`](configs/grpo_qwen3_4b_mini.yaml) 是两组实验预设，不是已复现结论：

- 两组都使用 `mini_swe_agent`、`n: 8`（每个 prompt 8 条 rollout）、`algorithm.adv_estimator: grpo`，并由 loop 直接产出奖励。
- Qwen3.5-2B 预设初始化为 4 卡、训练 batch 12（每步 12×8=96 episodes）、最大长度 24576、2 epoch / 200 step；读取从 SFT checkpoint 继续训练。
- Qwen3-4B-Instruct-2507 预设初始化为 8 卡、batch 12、K=8、全局 PPO mini-batch 96、最大长度 32768，并打开 MLflow trace。
- 训练中的采样温度为 1.0、top-p 1.0；配置注释称 dev/val 为贪心，但 loop 目前会用 frozen sampling 覆盖传入的 `sampling_params`（见“已知限制”）。

`configs/agent_loop.mini.yaml` 把 Hydra 的 agent 注册名映射到 `mswe_verl.loop.mini_agent_loop.MiniSweAgentLoop`。因此任务数据至少要能被 verl 的 agent loop 以这些 kwargs 调用：`instance_id`、`image_name`、`problem_statement`（或 `task`）、`group_idx`、`spec_json`；`validate` 会被读取但当前未用于控制行为。

### SFT 与拒绝采样

这部分是**教师轨迹采集 + 过滤后的多轮 SFT**，与 GRPO 的在线奖励路径分开：

1. [`scripts/annotate_miniswe.py`](scripts/annotate_miniswe.py) 启动 SWE-smith 镜像，注入 bug、运行本地教师模型驱动的 `mini-swe-agent`，用 F2P/P2P 测试判断是否成功；只把 `resolved` 的轨迹写入 `sft_success_*.jsonl`，失败和无效任务分别写入 `failed_*.jsonl`、`invalid_*.jsonl`。补丁会过滤掉 F2P 测试文件及测试风格的文件路径。
2. 采集器依赖原环境中的 `smith_agent` 提示/禁用动作辅助模块，并使用 smith 的 Bash 围栏协议；它和本目录冻结的 `mswea_bash_command` 协议**不是同一套模板**。`data/build_sft_from_d4.py` 实现的是另一条 D4 轨迹→mswe 协议重渲染路线，面向 D4 的 JSON/JSONL 文件，不直接把手写的 `sft_success_*.jsonl` shard 转成 `mswe` JSONL。
3. [`scripts/make_sft_parquet.py`](scripts/make_sft_parquet.py) 从成功 JSONL 去重、只保留 system/user/assistant 非空消息，并要求最后一条 assistant 消息包含提交标记；按 `--max-tokens` 过滤过长样本，输出 `messages`、`enable_thinking`、`instance_id`、`image_name`、`reward=1.0`、`data_source=swe_smith` 等字段。
4. `configs/sft_qwen3_4b.yaml` 描述了 verl 的多轮 SFT（`multiturn.enable: true`、`messages_key: messages`，注释称 assistant token 才计 loss）；`run_sft.sh` 则直接调用 `verl/trainer/sft_trainer.py` 并传覆盖参数。`scripts/run_sft_swift.sh` 是使用 ms-swift 的另一种 SFT 路线，预期读取已经按 mswe 协议重渲染的 JSONL。

随附数据只够查看字段和做小规模冒烟，完整 raw parquet、D4 轨迹及训练数据不在目录中。`build_tasks.py` 产出的是统一 `data/tasks.parquet`，而 Qwen3.5 GRPO 配置读取 `data/rl/smith_train.parquet` 和 `smith_val.parquet`，仓库中没有这两个文件的切分/采样脚本；SFT 配置/启动脚本/ms-swift 脚本期待 `sft_5k.parquet`、`smith_nothink_train.parquet`、`smith_nothink_train_mswe.jsonl`，需要从上述构建脚本、采集器或外部管线生成并放到脚本指定的路径。

## 环境与安装

没有 `pyproject.toml`、`setup.py` 或 `requirements*.txt`。代码按 `mswe_verl.*` 导入，所以顶层目录必须命名为 `mswe_verl`，并让它所在的父目录位于 `PYTHONPATH`；在目录内部直接 `import` 或使用其他目录名都不能按脚本的方式导入。脚本还假定同一父目录中有 `verl-main` 的 verl 检出。

主要运行条件：

- Linux、Docker CLI 与可用的 Docker daemon，能以脚本指定的身份启动 dockerd、拉镜像并运行容器；GPU 机器与 NVIDIA 容器运行时用于训练和 teacher vLLM。
- 安装了带 `verl.experimental.agent_loop` 接口的 verl 版本（可 editable 安装，脚本注释称使用自建 fork）；此外按导入需要安装 PyTorch、vLLM、Transformers、mini-swe-agent、swebench、Jinja2、PyYAML、pandas/pyarrow、datasets、httpx、requests、litellm、pytest/pytest-asyncio 等。
- **mini-swe-agent 必须匹配冻结的 2.4.6**：生成器会导入它并读取 `config/default.yaml`，协议对照测试也会调用其解析器。`swebench` 的注释称按 5.x 的实例/评分接口使用。
- Qwen3.5 相关脚本注释要求 `transformers` 5.x、较新的 PyTorch/vLLM 与带 fused kernel 支持的 verl，并分别使用 `sft35`、`sft35rl` 等 conda 环境；这些是原环境的注释性记录，仓库并没有在锁文件中固定所有版本。Qwen3-4B 路线使用 `verl` 环境。
- 脚本默认从 `/root/miniconda3` 激活 conda，且常在 `ROOT=/sharedata/...` 下运行；这些都是实验机假设，必须按实际路径修改。

按脚本布局准备（假定目录已放到 `/path/to/agentic-rl/mswe_verl`，路径为占位符）：

```bash
export PYTHONPATH=/path/to/agentic-rl${PYTHONPATH:+:$PYTHONPATH}
python -c 'from mswe_verl.protocol.constants import load_frozen; print(load_frozen().sha256)'
```

安装依赖时应保证 `minisweagent` 版本为 2.4.6，以及 verl、vLLM 和当前 CUDA/PyTorch 环境兼容。若重新生成协议文件，运行 `python mswe_verl/harness/build_frozen.py`；它会覆盖 `frozen.yaml` 并改变哈希，哈希应作为一次新的实验指纹对待。

## 使用

以下命令都假定已经编辑脚本中的内部路径、conda 环境名、模型/数据路径和 `DOCKER_HOST`。脚本还可能写入固定临时目录或使用固定端口；不要直接在共享机器上照抄运行。

### 1. 准备沙箱镜像

```bash
bash mswe_verl/scripts/setup_sandbox_dockerd.sh
export DOCKER_HOST=unix:///path/to/docker-sandbox/docker.sock
bash mswe_verl/scripts/download_images.sh --tasks /path/to/tasks.parquet --limit 20
```

也可用 `--ids-file /path/to/ids.txt` 限定实例。启动脚本默认使用原机的数据目录和镜像代理，需先替换。`scripts/smoke_stage0.sh` 与部分测试会使用 `tests/` 里的固定镜像或任务 parquet，需分别准备。

### 2. GRPO

[`run_grpo.sh`](run_grpo.sh) 激活 `VERL_ENV`（默认 `sft35rl`），设置 `DOCKER_HOST`、轨迹/台账目录和缓存目录后执行 `verl.trainer.main_ppo`。默认调用 `configs/grpo_qwen35_2b_mini.yaml`，并用 `SFT_MODEL` 覆盖模型路径：

```bash
RL_GPUS=0,1,2,3 \
SFT_MODEL=/path/to/sft/checkpoint \
GRPO_ENTRY=verl.trainer.main_ppo \
bash mswe_verl/run_grpo.sh [额外的 Hydra override，例如 trainer.total_epochs=1]
```

脚本会追加 `--config-name grpo_qwen35_2b_mini`；要跑 Qwen3-4B 预设，可按同一 `python -m ... --config-path ... --config-name grpo_qwen3_4b_mini` 的入口方式启动，或修改脚本。`GRPO_ENTRY` 的默认值就是 `verl.trainer.main_ppo`。模型、数据、Hydra searchpath、输出目录和 `agent_loop_config_path` 在配置中都是绝对路径，应先替换为占位路径。`scripts/run_rl_full_qwen35_2b.sh` 是另一套依赖 Agent Lightning 的全量 RL 启动脚本，会清理特定端口的进程和 Ray 进程，不是上面这个 `mswe_verl` loop 的通用启动器。

GRPO 的预期训练产物遵循 verl/Hydra 的 `trainer.experiment_name` 和 checkpoint 配置；标准输出、模型 checkpoint 与 trace 的实际位置由 `trainer`/`hydra` 配置决定，仓库不含输出样例。

### 3. SFT

[`run_sft.sh`](run_sft.sh) 接受模型键 `qwen3-4b`、`qwen35-2b`、`qwen35-4b`，默认是 `qwen35-4b`。脚本读取 `data/sft/smith_nothink_train.parquet`，用 torchrun 调用 verl 的 `sft_trainer.py`，并传 batch、长度、学习率、epoch 等覆盖参数：

```bash
SFT_GPUS=0,1,2,3 bash mswe_verl/run_sft.sh qwen35-2b [额外 override...]
```

输出目录和 FSDP→HF 权重的合并命令见脚本注释。`configs/sft_qwen3_4b.yaml` 是可选的独立 verl SFT 配置，但当前启动脚本没有引用它；其中 `/data/checkpoints/mswe_sft` 等路径同样需要修改。`scripts/run_sft_swift.sh` 则激活 `swift` 环境、使用 ms-swift 训练 `smith_nothink_train_mswe.jsonl`，也要先准备该数据和相应模型路径。

采集教师轨迹可先用 `scripts/start_annotation.sh` 启动教师 vLLM 与分片 worker，再按需要直接运行：

```bash
python mswe_verl/scripts/annotate_miniswe.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model openai/<teacher-model> --workers 6 --limit 200
python mswe_verl/scripts/make_sft_parquet.py --max-tokens 30720 --out /path/to/sft.parquet
```

采集脚本默认的模型/SWE-smith parquet、`smith_agent` 目录、输出目录和镜像均硬编码；`make_sft_parquet.py` 的 tokenizer 也硬编码，且没有 `--model` 选项，需要修改脚本常量后才能换 tokenizer。`--thinking` 会用另一组成功 shard 并设置 `enable_thinking=true`。

### 4. dev 评测与台账

[`eval/run_dev.py`](eval/run_dev.py) 分三步：生成 mini-swe-agent runner 配置和任务目录、运行 mini runner、用同一 `swebench_verifier` 评分。`sbv200` 从 SWE-bench Verified 用固定 seed 42 选 200 个实例，因此需要能访问 Hugging Face（代码默认设置镜像端点）。`emit` 产出的 runner 脚本调用已安装的 `python -m minisweagent.run.benchmarks.swebench`，并要求目标模型有 OpenAI 兼容 vLLM endpoint。

```bash
python -m mswe_verl.eval.run_dev emit \
  --tasks /path/to/tasks.parquet \
  --endpoint http://127.0.0.1:8000/v1 \
  --model /path/to/served/model \
  --out /path/to/dev_run
bash /path/to/dev_run/run_mini.sh
python -m mswe_verl.eval.run_dev grade \
  --run-dir /path/to/dev_run --tasks /path/to/tasks.parquet
```

`grade` 会写 `grade.json`，训练轨迹的聚合入口是 `python -m mswe_verl.eval.ledger --aggregate /path/to/trajectory/day`（输出 parquet 和 `.meta.json`）；`eval/noise_floor.py --scores run1.json run2.json ...` 用 `per_instance` 0/1 列表做配对 bootstrap，输入文件格式见脚本 docstring。这些入口依赖训练轨迹中完整的字段，当前记录schema存在下文所列缺口。

### 5. 测试与冒烟

在把目录作为 `mswe_verl` 放到 `PYTHONPATH`、安装好 mini-swe-agent 2.4.6 并启动 Docker 后，从代码父目录运行：

```bash
python -m pytest mswe_verl/tests/test_parser.py mswe_verl/tests/test_negative.py \
  mswe_verl/tests/test_token_accounting.py -q
python mswe_verl/tests/smoke_d2.py
python mswe_verl/tests/smoke_reward_e2e.py
python mswe_verl/tests/smoke_reward_e2e_rebench.py
python mswe_verl/tests/twin_test.py --endpoint http://127.0.0.1:8000/v1
bash mswe_verl/scripts/smoke_stage0.sh http://127.0.0.1:8000/v1
```

这些命令的依赖并不相同：解析器测试需要 mini 2.4.6；`test_token_accounting.py` 需要本地 Qwen3-4B-Instruct-2507 tokenizer、`bitnami/git` 镜像和真实 Docker，并用 FakeLLM 跑 loop；两个 reward E2E 需要 `/path/to/data/tasks.parquet`、原始 SWE-smith/rebench parquet 和固定实例镜像；twin test 需要真实 vLLM endpoint 与任务镜像。`smoke_stage0.sh` 依次检查冻结哈希、协议测试、沙箱、token/loop 测试、负例和 verl 注册；不传 endpoint 时跳过 endpoint 检查。测试文件中的模型、任务和 DOCKER_HOST 路径同样是硬编码的，需先调整。本 README 不对这些测试是否在当前机器通过作任何声明。

## 已知限制与待办（代码审阅所见）

这些点会直接影响复现或结果解释，公开使用前应优先核对：

- **奖励没有回填到指标记录**：`MiniSweAgentLoop.run()` 将 `_compute_reward()` 的返回值交给 `AgentLoopOutput.reward_score`，但没有写入 `m.reward` / `m.reward_source`。因此返回给 verl 的训练奖励存在，而写入轨迹/`MetricsCollector.to_record()` 的 `reward_score` 是空值，台账无法直接反映真实奖励（[`loop/mini_agent_loop.py`](loop/mini_agent_loop.py) 的奖励赋值与 [`loop/metrics.py`](loop/metrics.py) 的记录定义）。
- **训练轨迹与台账 schema 尚不闭合**：loop 的 `dump_trajectory_jsonl()` 的 `meta.extra` 只写 finish/reward/hash，`eval/ledger.py::aggregate()` 却只从 `meta.extra` 收集并强制要求 `instance_id`、`group_idx`、`truncated`、`trajectory_path` 等字段；按当前格式直接聚合会缺列。另有一些指标字段（如 `context_overflow`、`wall_time_exceeded`、`obs_chars`）在 loop 中未更新或初值不正确。
- **eval 采样参数可能被覆盖**：loop 将 `sampling_params` 与 frozen 的 `{"temperature": 1.0, "top_p": 1.0}` 合并，frozen 值排在后面；配置中的 `val_kwargs.temperature: 0.0` 因而可能不会在训练内验证时生效。当前代码应视为与配置注释不一致。
- **assistant 前缀是硬编码且含可疑残留**：loop 直接编码 `<|im_start|>assistant\n住户\n\n` 作为下一轮 assistant 前缀（[`loop/mini_agent_loop.py#L82`](loop/mini_agent_loop.py#L82)）。这与常见 Qwen ChatML 前缀不一致，疑似实验环境中的模板残片；在换 tokenizer/模型或把 token 记账结果用于训练前必须核对。
- **异步 reward 未实现，异步/远程环境也未并入**：`MSWE_REWARD_BACKEND` 只接受 `sync`，`AsyncRewardStub` 会抛 `NotImplementedError`；`envs/base.py` 注释提到的 swerex ENV1 和 `test_negative.py` 提到的 P3 Harbor 协议注入均不在本快照。
- **自检 S1 没有真正应用变异补丁**：`s1_mutations()` 构造变异后丢弃了 `mutated`，实际仍只验证原始容器状态，不能据此宣称 anti-reward-hacking 已覆盖（[`reward/selfcheck.py`](reward/selfcheck.py) 的 S1 实现）。
- **数据脚本的默认目录落在包外**：`data/` 下各脚本用 `ROOT = Path(__file__).resolve().parents[2]`，对 `mswe_verl/data/*.py` 来说这是 `mswe_verl/` 的父目录，因此默认的 `data/raw`、`data/tasks.parquet`、`data/sft` 不在随附的 `mswe_verl/data/` 下。命令示例请显式传 `--raw-dir`、`--out`、`--tasks` 等参数或修正 `ROOT`，不要假设默认值指向本目录。
- **统一任务表并不能保证所有来源可奖励**：`build_tasks.py` 的 D2/D3 会合成 `eval_script`，但 D1（SWE-Gym）摘要没有 `eval_script`，且 `build_spec_json()` 没有使用先前推导的 `docker_image_for()` 镜像字段，因此 D1 的 `spec_json` 很可能是 `None`，`SyncReward` 会把这些任务判为 0 分；另 `raw_prompt` 只写在生成器 docstring，实际输出没有该列。构建后必须检查 `spec_json` 覆盖率，不能把整表都视为有效训练任务。
- **D4→SFT 门禁实现与文档有差距**：`build_sft_from_d4.py` 的 glob 是 `*.json*`，但用整文件 `json.loads()` 读取，真正的多行 `.jsonl` 会被跳过；质量门只检查字符串含提交标记而没有检查 `finish_reason=stop`，文档所说的“其他围栏占比过高触发过滤模式”只计算并记录 `filter_mode_triggered`，没有执行过滤，90,000 字符长度阈值也没有冻结在 `frozen.yaml`。这些文件可用于理解数据设计，但在宣称通过协议/质量/长度门禁前需要修复和重验。`make_sft_parquet.py` 也只做成功消息筛选，不能替代协议重渲染。
- **完整数据与配置路径尚未接通**：仓库只有元数据、200 条 dev 子集和镜像清单，没有 D1–D3 raw parquet、D4 轨迹或 RL 的 `smith_train/val.parquet` 切分结果；D4 下载来源也未实现。`dev_tasks_sbv200.parquet` 缺 `spec_json`，不能直接用于 `run_dev grade`。`data/image_lists/` 与部分随附文件没有脚本引用。
- **脚本并非可移植入口**：内部绝对路径、conda 环境、本地端口、HF 镜像和 Docker 镜像代理遍布配置与脚本；`scripts/run_rl_full_qwen35_2b.sh` 包含精确匹配后杀进程、`fuser -k`、清理 Ray 目录等危险操作；`scripts/start_annotation.sh` 使用 `vllm/vllm-openai:latest` 而非固定镜像。执行前逐项审阅并替换。

## 输出与可复现性指纹

- **逐轮训练轨迹**：由 `MiniSweAgentLoop` 写到 `MSWE_TRAJECTORY_DIR/<YYYYMMDD>/<instance>-g<group>-<id>.jsonl`。首行是包含初始 prompt token ids 和 extra 的 meta，后续行包含每轮 prompt 长度、response token ids、mask、finish reason、执行返回码/异常等；轨迹记录包含 frozen SHA256。
- **记录与台账**：`loop/metrics.py` 生成逐 episode record；设计上由 `eval/ledger.py` 聚合为 `ledger_<timestamp>.parquet` 和带 runtime fingerprint 的 `.meta.json`。由于上文 schema 缺口，当前版本冻结前需先验证聚合。
- **dev 输出**：`run_dev emit` 生成 `mini_config.yaml`、`dev_tasks/`、`run_mini.sh`、`meta.json`；`grade` 生成 `grade.json`。
- **训练 checkpoint/log**：由 verl、ms-swift 或 Agent Lightning 的配置决定；仓库没有内嵌运行结果、性能数字或权重。

协议指纹是 `harness/frozen.yaml::meta.sha256`；`load_frozen()` 每次加载都会重算并校验。修改模板、限制或从不同 mini 版本重建配置都会改变它，应同步更新实验记录，而不是把不同协议的轨迹混在一起比较。
