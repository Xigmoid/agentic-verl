# ALFWorld × verl AgentLoop × GRPO

本目录提供一套用于 **ALFWorld** 文本具身任务的智能体强化学习训练代码：用 verl 的自定义 `AgentLoop` 驱动多轮 ReAct 交互，把每条完整轨迹的 token 贡献与奖励交回 verl，再由 **GRPO** 做组内优势估计与策略更新。

模型、环境和任务本身都不在本目录内；这里只包含环境池、提示词/动作解析、`verl` AgentLoop 适配、数据预处理脚本、两份参考配置以及启动/冒烟脚本。

## 核心思路

- **一条训练样本 = 一个 ALFWorld 游戏（任务）**。预处理后的 parquet 每行通过 `extra_info.game_file` 指向一个游戏，不预存对话轨迹。这样 verl 对同一行采样的 `rollout.n` 条轨迹会玩**同一个**游戏，GRPO 组内比较才具有意义。
- **自定义 AgentLoop 负责整条多轮轨迹**。`AlfWorldAgentLoop` 自己维护对话与 token 账本：先放入 system prompt 和初始 observation，然后每一轮让 LLM 生成 `Thought: ... / Act: ...`，解析动作、推进环境、把环境反馈作为下一条 user 消息拼回上下文，直到成功、回合数上限或 token 预算耗尽。
- **奖励在 AgentLoop 内直接产生**：环境 `won=True` 时 `reward_score=1.0`，否则为 `0.0`；可选的非法动作/超时惩罚默认均为 0。verl 不需要单独的 reward function / reward manager（参考 YAML 中显式关闭了 `reward_model.enable`）。
- **只有模型生成的 token 参与训练**。初始 prompt 不进入 `response_ids`；observation 及其 chat-template 胶水 token 的 `response_mask` 为 0，助手生成的 token 为 1；最终由 verl 的 GRPO 对组内奖励归一化并更新。
- **并发与补丁**：同一 GRPO 组的多条 rollout 并发访问同一游戏，因此每个并发轨迹独占一个 `GameEnv`；按 worker 进程缓存、复用环境，并用 monkey patch 修复 TextWorld/TatSu/fast-downward 的线程安全与性能问题（见下文）。

## 数据流

```text
alfworld_{train,val}.parquet         每行一个 game，extra_info.game_file 指向 .tw-pddl
        │
        ▼
verl async rollout (n=8)             同一行 → 同一 game 的 8 条 rollout
        │
        ▼
AlfWorldAgentLoop.run()
   ├─ EnvPool.acquire(game) → reset → 初始 Observation
   ├─ LLM 生成（每轮 max_tokens=96）→ parse_action
   ├─ 合法动作 → env.step → 新 observation / won
   ├─ 非法或格式错误 → 不推进环境，返回提示性 observation
   ├─ observation 渲染成 user turn，token 追加到 response，mask=0
   └─ 直到 won / steps 上限 / context_overflow / response_budget
        │
        ▼
AgentLoopOutput(reward_score=1.0 iff won, response_ids, response_mask, ...)
        │
        ▼
verl GRPO 组内标准化 → actor 更新
```

### 与 verl 的数据契约

`alfworld_rl/agent_loop.py` 顶部给出了契约，实际实现如下：

| 字段 | 含义 |
| --- | --- |
| `prompt_ids` | system prompt + 第一条 observation（含 chat template）。**只包含初始 prompt**，后续 observation 也算作 response。 |
| `response_ids` | 初始 prompt 之后的全部 token：助手生成（mask=1）+ 环境 observation/user-turn 胶水（mask=0）。 |
| `response_mask` | 与 `response_ids` 对齐；1 仅表示助手 token。 |
| `reward_score` | 成功为 1.0，否则 0.0（加上可配置 shaping）。在循环的各条正常结束路径上都会返回（未捕获的异常除外）。 |
| `num_turns` | 实际执行的环境/生成轮数。 |
| `extra_fields` | `game_file`、`alfworld_steps`、`alfworld_won`、`alfworld_finish_reason`、`alfworld_invalid_actions`、`alfworld_format_errors`。 |

实现方式是增量拼接，而不是每轮重新渲染整个对话：每轮把 `server_manager.generate()` 返回的 `token_ids` 原样加入（mask=1），再用 `apply_chat_template([user], remove_system_prompt=True)` 把 observation 渲染成下一段 user turn（mask=0）。这样能正确处理 Qwen3.x 思考模板中「生成前缀」与「完整 assistant 消息」渲染不一致的问题。结束时还会按 `response_length` 做**硬截断**，以满足 verl padding 后 `torch.cat` 的要求（`agent_loop.py:199-202`）。

每轮 `generate` 的 `max_tokens` 由 `ALFWORLD_PER_TURN_MAX_TOKENS`（默认 96）覆盖；`max_assistant_turns`（YAML）优先于 `ALFWORLD_MAX_STEPS`（`agent_loop.py:76-78`）。预算检查发生在每次生成前（`prompt_length`）以及每步环境反馈之后（`response_length`），可能的结束原因有 `success`、`step_limit`、`context_overflow`、`response_budget`。

## 仓库结构

```text
.
├── alfworld_rl/
│   ├── __init__.py        # 包声明
│   ├── config.py          # 全部运行时配置：环境变量驱动，便于 Ray worker 继承
│   ├── prompts.py         # ReAct system prompt、observation 模板、动作解析
│   ├── game_env.py        # 单个 TextWorld/ALFWorld 游戏的加载、reset、step
│   ├── env_pool.py        # 进程内异步环境池（acquire / reset / step / release）
│   ├── patches.py         # TatSu 线程局部化、fast-downward 串行化、解析缓存等补丁
│   └── agent_loop.py      # verl AgentLoop 实现，注册名 alfworld_agent
├── configs/
│   ├── agent_loop.yaml    # verl 自定义 agent loop 注册表
│   └── grpo_qwen35_4b_alfworld.yaml  # 完整参考训练配置（见「配置」一节）
├── preprocess_alfworld.py # 生成 train/val parquet
├── run_grpo.sh            # 实际训练启动入口（verl main_ppo + CLI 覆盖）
├── smoke_test.py          # 环境层冒烟脚本（不需要 GPU/verl）
└── test_agent_loop.py     # 用 scripted LLM 离线验证 AgentLoop 的 token/奖励逻辑
```

## 前置依赖与安装

本目录**没有** `requirements.txt`、`pyproject.toml` 或安装脚本，也**没有固定 verl / ALFWorld / TextWorld 版本**。从源码 import 可以确认所需组件：

- **verl**：需要包含 `verl.experimental.agent_loop.agent_loop` 及 `AgentLoopBase`、`register`、`AgentLoopOutput`、`AgentLoopMetrics`、`DictConfigWrap` 的版本；还需存在 `verl.trainer.main_ppo`。代码依赖其 async rollout / vLLM server manager 的 `generate(request_id, prompt_ids=..., sampling_params=...)` 接口。该 API 属 `experimental`，不同 verl 版本可能不兼容，本仓库未给出锁定的 commit 或版本号，需自行选择与代码匹配的 verl。
- **ALFWorld + TextWorld**：`alfworld.agents.environment.alfred_tw_env`（`AlfredDemangler`、`AlfredInfos`）、`textworld.start`、`textworld.EnvInfos`。
- **fast-downward**：`patches.py` 会尝试 import 并 patch `fast_downward.pddl2sas`；ALFWorld 的 TextWorld 环境依赖它。
- Python 包：`pandas`、`pyarrow`（写 parquet）、`transformers`（仅 `test_agent_loop.py` 加载 tokenizer）、`omegaconf`（仅测试）、`vllm`（由 verl 的 rollout 使用）。

因此安装步骤是：先按 [verl](https://github.com/volcengine/verl) 官方文档安装与当前代码兼容的版本并装好 vLLM；再按 [ALFWorld](https://github.com/alfworld/alfworld) 官方文档安装 ALFWorld、TextWorld 和 fast-downward；最后把本目录加入 `PYTHONPATH`。仓库没有可直接照抄的、经过验证的锁定安装命令。

`run_grpo.sh` 假设一台 4 卡机器，并通过 `conda activate sft35rl` 进入环境（环境名和 conda 路径是集群私有的，见下文）。

## 数据准备

需要 ALFWorld 的 **`json_2.1.1`** 数据布局：`<data-root>/{train,valid_seen,valid_unseen}/...`，每个游戏目录下同时有 `traj_data.json` 和 `game.tw-pddl`。预处理默认读取 `train` 和 `valid_unseen`。

```bash
cd /path/to/alfworld

export ALFWORLD_DATA_ROOT=/path/to/alfworld-data/json_2.1.1

python preprocess_alfworld.py \
  --data-root "$ALFWORLD_DATA_ROOT" \
  --out-dir data
```

常用参数（均来自脚本 `argparse`）：

- `--train-split train`、`--val-split valid_unseen`：划分目录名。
- `--max-train N`：过滤后只保留前 N 个训练游戏；默认全量。
- `--val-size 256`：验证集上限，默认 256。
- `--task-types pref1,pref2`：按任务类型目录名前缀过滤。
- `--seed 0`：训练/验证各自洗牌，验证用 `seed+1`。
- `--no-solvable-check`：跳过 `game.tw-pddl` 中 `solvable` 的检查（默认会跳过不可解游戏）。

预处理会：

1. 递归寻找同时包含 `traj_data.json` 和 `game.tw-pddl` 的目录；
2. 跳过路径中含 `movable` 或 `Sliced` 的游戏（与 ALFWorld 自身的行为一致）；
3. 用目录名第一段（如 `pick_two_obj_and_place-TissueBox-...` 的 `pick_two_obj_and_place`）作为 `task_type`；
4. 默认读游戏 JSON 的 `solvable` 字段过滤不可解游戏；
5. 输出 `<out-dir>/alfworld_train.parquet` 与 `alfworld_val.parquet`。

每条记录的字段为：`data_source="alfworld"`、`agent_name="alfworld_agent"`、`prompt`（只含 system prompt 的 chat 列表；AgentLoop 不读取它，而是使用 `prompts.py` 的常量，见「已知限制」）、`ability="agent"`、`reward_model={"style":"rule","ground_truth":"1"}`（占位，训练奖励不依赖它）、`extra_info`（`split`、`index`、`game_file`、`task_type`）。**`extra_info.game_file` 是 AgentLoop 唯一必需的游戏定位信息**；缺少时会抛错并提示先运行预处理脚本。

`run_grpo.sh` 从 `$ROOT/alfworld/data/alfworld_{train,val}.parquet` 读取数据。如果把 `--out-dir` 指向别处，需要同步修改脚本中的 `DATA_DIR` 或其后的 `data.train_files` / `data.val_files` 参数。

## 配置

### 实际生效的训练配置：`run_grpo.sh`

`run_grpo.sh` 使用 **verl 自带的 `verl.trainer.main_ppo` Hydra 配置**，再通过命令行覆盖参数（脚本注释说明：自定义 YAML 缺少 `defaults`，不能直接当入口配置使用）。它**没有**把 `configs/grpo_qwen35_4b_alfworld.yaml` 传给 Hydra，因此**真正生效的是脚本中的 CLI 值**。脚本末尾的 `"$@"` 可以追加/覆盖任意 Hydra 参数。

脚本中可确认的主要取值：

| 项 | 值 |
| --- | --- |
| 算法 | `algorithm.adv_estimator=grpo` |
| 数据 | `train_batch_size=16`，`return_raw_chat=false`，`max_prompt_length=4096`，`max_response_length=8192` |
| rollout | `name=vllm`、`mode=async`、`n=8`、`tensor_model_parallel_size=1`、`prompt_length=4096`、`response_length=8192`、`max_model_len=16384`、`temperature=1.0`、`top_p=0.95`、`gpu_memory_utilization=0.6` |
| 多轮 | `multi_turn.max_assistant_turns=25`（同时作为环境步数上限） |
| 验证 | `val_kwargs.do_sample=False`、`temperature=0`、`top_p=1`、`n=1`；`val_before_train=false` |
| actor | `ppo_mini_batch_size=16`、`use_dynamic_bsz=True`、`ppo_max_token_len_per_gpu=16384`、`lr=5e-7`、`kl_loss_coef=0.01`、`kl_loss_type=low_var_kl`、`use_kl_loss=True`、`clip_ratio=0.2`、`entropy_coeff=0.005` |
| 模型 | `use_fused_kernels=True`、`enable_gradient_checkpointing=True`、`attn_implementation=sdpa` |
| 训练 | `nnodes=1`、`n_gpus_per_node=4`、`total_epochs=1`、`save_freq=20`、`test_freq=20` |
| AgentLoop | `default_agent_loop=alfworld_agent`、`num_workers=8`、`agent_loop_config_path=$ROOT/alfworld/configs/agent_loop.yaml` |
| 输出 | `trainer.default_local_dir=$CKPT_DIR`、`logger='[console]'` |

脚本设置 `CUDA_VISIBLE_DEVICES=4,5,6,7`（脚本注释称使用 GPU 4–7 的最后四张卡），并 `source /root/miniconda3/... && conda activate sft35rl`。这些都属于集群环境假设。

### 参考配置 `configs/grpo_qwen35_4b_alfworld.yaml`

该 YAML 是一份完整参考配置，头注释也指向 `run_grpo.sh`，但脚本**并未加载它**。它与脚本的取值并不一致，例如：`lr` 为 `1.0e-6` vs `5e-7`，`kl_loss_coef` 为 `0.001` vs `0.01`，`ppo_mini_batch_size` 为 `128` vs `16`，`gpu_memory_utilization` 为 `0.7` vs `0.6`，`top_p` 为 `1.0` vs `0.95`，`return_raw_chat` 为 `true` vs `false`，项目/实验名也不同；此外 YAML 显式写了 `reward_model.enable: false`，而 `run_grpo.sh` 没有传该参数（生效值取决于所用 verl 的默认配置）。使用前请以脚本为准核对，或自行把 YAML 转成可用的 Hydra defaults 结构。

### AgentLoop 注册：`configs/agent_loop.yaml`

```yaml
- name: alfworld_agent
  _target_: alfworld_rl.agent_loop.AlfWorldAgentLoop
```

该注册表以顶层列表形式被 verl 读取，要求 `alfworld_rl` 在每个 Ray worker 的 `PYTHONPATH` 中可 import。`run_grpo.sh` 通过 `export PYTHONPATH=$ROOT:$ROOT/alfworld...` 满足这一点。YAML 注释里提到的 `run_alfworld.sh` 在本目录中不存在（实际脚本是 `run_grpo.sh`），属于陈旧注释。

### 运行时环境变量（`alfworld_rl/config.py`）

所有配置在模块 import 时从环境变量读取，因此要在启动 Python/verl 之前设置（`run_grpo.sh` 已导出若干项）：

| 变量 | 代码默认 | `run_grpo.sh` 取值 | 作用 |
| --- | --- | --- | --- |
| `ALFWORLD_DATA_ROOT` | 一个 `/sharedata/...` 绝对路径 | 同左 | ALFWorld 数据根目录 |
| `ALFWORLD_MAX_STEPS` | 30 | 25 | 环境步数上限；**若 YAML/CLI 设置了 `multi_turn.max_assistant_turns`，后者优先** |
| `ALFWORLD_PER_TURN_MAX_TOKENS` | 96 | 96 | 每轮 LLM 生成上限 |
| `ALFWORLD_SHOW_ADMISSIBLE` | `error` | `first` | 是否在 observation 中追加合法命令列表 |
| `ALFWORLD_POOL_MAX_ENVS` | 64 | 未设置 | 每个 worker 进程**保留缓存**的环境上限（见限制） |
| `ALFWORLD_POOL_THREADS` | 1 | 强制为 1 | 阻塞式环境调用线程池大小（注释建议保持 1） |
| `ALFWORLD_POOL_MAX_IDLE_PER_GAME` | 16 | 未设置 | 每个游戏最多缓存的空闲环境数 |
| `ALFWORLD_INVALID_ACTION_PENALTY` | 0.0 | 未设置 | 非法动作惩罚系数（仅失败轨迹，最多计 3 次） |
| `ALFWORLD_TIMEOUT_PENALTY` | 0.0 | 未设置 | `step_limit` / `response_budget` 失败时的惩罚 |

`SHOW_ADMISSIBLE` 的配置注释写 `never` / `error` / `always`，而 `agent_loop.py` 实现还接受 `first`（脚本用的就是它）；模式的真实行为见「已知限制」。

## 运行

### 1. 修改内部路径

本仓库是从内部集群直接拷贝的，**不能原样在新环境运行**。至少把以下位置替换成自己的路径/环境（括号内为行号）：

- `run_grpo.sh:8` 的 `ROOT`、`:16-22` 的临时/缓存目录、`:29` 的 `ALFWORLD_DATA_ROOT`、`:39-40` 的 conda 路径与环境名、`:64` 的模型路径（以及由 `ROOT` 拼出的数据、checkpoint、agent loop 配置路径）。
- `configs/grpo_qwen35_4b_alfworld.yaml:11-12`（数据）、`:21`（模型）、`:52`（agent loop 配置）、`:68`（checkpoint）。
- `alfworld_rl/config.py:12`、`preprocess_alfworld.py:32`、`smoke_test.py:23`、`test_agent_loop.py:38` 中的数据根路径默认值；`test_agent_loop.py:40` 还硬编码了模型路径（可用 `ALFWORLD_TEST_MODEL` 覆盖），`:92` 又内联了同一默认数据路径。建议用环境变量覆盖，或把默认值改成自己的占位路径。
- 模型使用 **Qwen3.5-4B**，不在本仓库内；若换模型，还需重新核对 `use_fused_kernels`、`apply_chat_template_kwargs.enable_thinking`、prompt/response 长度和 `max_model_len` 等假设。

### 2. 准备数据与模型

见上一节；确保 `ALFWORLD_DATA_ROOT` 下确有 `train` / `valid_unseen`，且已经生成 `data/alfworld_train.parquet` 与 `alfworld_val.parquet`。

### 3. 启动 GRPO

脚本可接受任意额外的 Hydra 覆盖：

```bash
# 在修改好 run_grpo.sh 中的路径/环境后
bash /path/to/alfworld/run_grpo.sh
```

等价的核心入口是 `bash run_grpo.sh` 中的 `python -m verl.trainer.main_ppo`，所有参数为命令行覆盖；例如可临时改动训练长度或组大小（参数名均与脚本一致）：

```bash
bash /path/to/alfworld/run_grpo.sh \
  trainer.total_epochs=2 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8
```

### 4. 小规模冒烟训练

```bash
SMOKE=1 bash /path/to/alfworld/run_grpo.sh
```

`SMOKE=1` 会追加覆盖：`data.train_batch_size=4`、`rollout.n=2`、`ppo_mini_batch_size=4`、`trainer.total_training_steps=2`、`save_freq=-1`、`test_freq=-1`、`val_before_train=false`。它仍要求有 GPU、可用的 vLLM/verl 环境和有效模型；不会保存 checkpoint。命令行中再追加的参数会覆盖这些冒烟值。

### 5. 不依赖 GPU 的脚本级测试

```bash
# 环境层冒烟：随机选合法动作推进若干步（需要 ALFWorld/TextWorld，不需要 verl、vllm 或 GPU）
ALFWORLD_DATA_ROOT=/path/to/alfworld-data/json_2.1.1 \
  python smoke_test.py --games 8 --steps 5

# AgentLoop 离线测试：用 scripted LLM 代替真实生成，校验 token/mask/reward
ALFWORLD_DATA_ROOT=/path/to/alfworld-data/json_2.1.1 \
ALFWORLD_TEST_MODEL=/path/to/Qwen3.5-4B \
  python test_agent_loop.py --turns 4
```

- `smoke_test.py` 用 `glob` 从 `<data-root>/train/*/*/game.tw-pddl` 取样，随机选 admissible command，用 `parse_action` 格式化反解后逐步执行，并打印耗时/是否 won。**它不会过滤不可解或 movable/Sliced 游戏，接受 `--concurrency` 参数但并未使用**（`asyncio.gather` 会同时起所有游戏）。
- `test_agent_loop.py` 需要 tokenizer（`ALFWORLD_TEST_MODEL`）、verl 和 ALFWorld 数据；检查 `response_ids`/`response_mask` 长度一致、mask 中助手 token 数 > 0、响应中含 `Thought:`/`Act:`、`reward_score` 属于 `{0,1}`、长度不超预算。它**不是 pytest 测试套件**：`test_parse_action` 在异步主流程里被调用，直接用 `python` 运行整个脚本。
- 这两者都是脚本级冒烟/机制测试，并不验证真实模型的训练效果。

## 输出与 checkpoint

- 脚本创建并写入 `CKPT_DIR=$ROOT/checkpoints/rl/alfworld-qwen35-4b`（`trainer.default_local_dir`）。具体子目录/文件名由所用 verl 版本的 checkpoint manager 决定。
- `trainer.save_freq=20`、`trainer.test_freq=20`，`trainer.total_epochs=1`；验证集来自 `valid_unseen` 预处理出的 `alfworld_val.parquet`，使用 `val_kwargs`（贪心、`n=1`）。`val_before_train=false`。`SMOKE=1` 时保存和验证都被关闭。
- 日志只配置了 `console`（`trainer.logger='[console]'`），没有启用 W&B/TensorBoard 等远程 logger。
- 训练奖励直接来自 AgentLoop 的 `reward_score`；每条轨迹的 `alfworld_*` 统计在 `AgentLoopOutput.extra_fields` 里返回（是否有对应日志字段取决于 verl 版本）。脚本把 `generate_sequences`/`tool_calls` 等耗时写入 `AgentLoopMetrics`。
- 本目录**没有提供任何训练结果、成功率或性能基准数据**。

## 关键实现说明

### 环境：`game_env.py`

- 不用 `AlfredTWEnv.init_env` / `textworld.gym`：前者把 `auto_reset=False` 写死、把参数藏在 config 里；后者的 batch env 会一次性 reset 所有 slot，无法把一条轨迹绑定到指定的游戏文件。
- 直接 `textworld.start(game_file, REQUEST_INFOS, wrappers=[AlfredDemangler(shuffle=False), AlfredInfos()])`。`REQUEST_INFOS` 请求 `won`、`admissible_commands` 以及 extras 中的 `gamefile`。
- 每个 `GameEnv` 是**有状态且不可重入**的，内部有锁；`reset()` 重建 PDDL 状态，`step(action)` 推进并返回 `StepResult(obs, won, done, admissible_commands, score)`。`done` 为 TextWorld 的 done 或 `won`；**训练奖励只看 `won`**，`score` 未参与奖励。
- 每个并发轨迹需要独立实例；加载（含 dlopen fast-downward）较贵，所以池会按 `game_file` 复用空闲实例。

### 提示词与动作解析：`prompts.py`

- 固定 ReAct system prompt（先 `Thought:` 再 `Act:`），observation 形如 `Observation: ...`；格式错误和非法动作各有固定反馈文本（`FORMAT_ERROR_OBS`、`INVALID_ACTION_OBS`）。
- `parse_action` 取最后一条 `Act:`（模型可能先说废话）；没有 `Act:` 时回退到逐行寻找一条可识别的裸动作。会去掉 markdown/引号、压缩空白、去掉句末句点并**转小写**，再用动作模板正则校验。
- 接受的动作模板包括 `go to`、`open`、`close`、`take ... from`、`put ... in/on`、`move ... to`、`clean/heat/cool/slice ... with`、`toggle`、`use`、`examine`、`look|inventory|help`。其中 `use` 在正则里存在，但 system prompt 的模板列表没有列出。
- 解析出的动作还会与当前 `admissible_commands` 的小写集合比对；不在集合里就当作非法动作，**不调用 `env.step`**。

### 奖励

- `won` → `1.0`；否则 `0.0`。
- 仅对失败轨迹可选地叠加 shaping：`INVALID_ACTION_PENALTY * min(n_invalid, 3)`，以及 `TIMEOUT_PENALTY`（在 `step_limit` 或 `response_budget` 结束时）。两者默认都是 0，所以默认奖励是二值的。
- 奖励不是通过独立 reward model/函数计算的；`reward_model.ground_truth` 只是 parquet 的占位字段。advantage 估计由 verl 的 `algorithm.adv_estimator=grpo` 完成。

### 并发环境池与 Ray

- `env_pool.py` 是**每进程**单例（`get_pool()`），由每个 verl Ray AgentLoopWorker 各自持有。`acquire(game_file)` 先复用该游戏空闲实例，没有则新建 `GameEnv`；`release` 放回按游戏分桶的空闲缓存或关闭。
- 池暴露 `acquire / reset / step / release` 异步接口；`reset` 和 `step` 是同步阻塞调用，因此丢进 `ThreadPoolExecutor`，避免阻塞 asyncio 事件循环。默认 `POOL_THREADS=1`。代码注释指出环境步进是 GIL 密集型的纯 Python（TatSu）工作，加线程反而更慢；并行度来自 **8 个 Ray worker 进程**。
- 因此 GRPO 组的 n 条 rollout 同时玩同一游戏时，会需要多个并发的 `GameEnv` 实例（不能共享一个）。

### 线程安全与性能补丁：`patches.py`

补丁在 `GameEnv.__init__` 中调用 `patches.apply()`（幂等，进程级 `_APPLIED`）；测试脚本会提前调用。它们修改 TextWorld/fast-downward 私有内部，属于对上游版本的强假设。处理三类问题：

1. **TatSu 解析器非线程安全**：模块级 `_PARSER` 实例同时持有规则栈/状态栈/记忆化缓存，并发解析会互相破坏（症状如 `IndexError: pop from empty list`）。补丁为 `textworld.logic`、`textworld.envs.pddl.logic`、`textworld.envs.pddl.textgen`、`textworld.textgen` 的 `_PARSER` 换成 `_ThreadLocalParser` 代理，每个线程一个独立解析器。若一个都没替换成功，`apply()` 抛 `RuntimeError`。
2. **fast-downward 的 PDDL 翻译不可重入**：`fast_downward.pddl2sas` 被包上锁 + 按 `(domain, problem, optimize)` 记忆化的 LRU（最多 32 条），避免并发重置时崩溃（症状如 `KeyError` in `build_sas_operator`），也把每个游戏的翻译从「每次 reset」降到「一次」。
3. **每步都重新解析动作模板太慢**：给 `textworld.envs.pddl.textgen._parse_and_convert` 加锁 + LRU（最多 4096），命中时返回 `deepcopy`（结果后续会被修改）；并把 `textgen.copy_context` 的深拷贝换成对 `state/facts/entity_infos` 共享、对 `variables/mapping` 浅拷贝。代码注释报告 step 从 ~90ms 降到 ~25ms，但这是**作者注释中的测量，仓库没有附带可复现的 benchmark**。

## 已知限制与 TODO

- **硬编码内部路径**：见「运行 → 修改内部路径」。`config.py`/预处理/测试脚本里的 `/sharedata/...` 默认值、`run_grpo.sh` 的 `ROOT`、缓存变量、conda 环境、模型路径，以及参考 YAML 的数据/模型/配置/checkpoint 路径，都必须在发布/移植前改成环境变量或占位符。`run_grpo.sh` 还默认只可见 `CUDA_VISIBLE_DEVICES=4,5,6,7`，并假设 `/root/miniconda3` 下有名 `sft35rl` 的 conda 环境。
- **两份配置不一致，且参考 YAML 未被启动脚本加载**：实际训练以 `run_grpo.sh` 的 CLI 覆盖为准，不要把它当成 YAML 的复现。
- **没有锁定 verl 版本**：依赖 `verl.experimental.agent_loop` 的实验性 API 和 async vLLM server manager，升级 verl 可能破坏兼容。
- **`SHOW_ADMISSIBLE` 模式语义与注释不完全一致**：配置注释只列 `never/error/always`，实现另有 `first`（脚本使用）。代码只在第一条 observation 对 `first`/`always` 追加合法命令；后续步中 `first/error/always` 共用同一条件——仅当 observation 含 "nothing happens" 或**推进后的**结果里不再包含刚执行的动作时，才追加 `Valid commands`。因此 `always` 并不意味着每步都展示，`first` 也并非严格只展示第一次；格式错误分支不会触发展示。如需稳定的观察格式，应明确修改这里。
- **`ALFWORLD_MAX_STEPS` 可能被覆盖**：`multi_turn.max_assistant_turns` 存在时优先；默认脚本两者都是 25，但只改环境变量而不改配置可能不生效。
- **环境池上限不是硬上限**：`POOL_MAX_ENVS` 实际只在 `release` 时判断 `_n_created <= max_envs` 来决定是否缓存；`acquire` 没有限制新建实例，`_n_created` 也只增不减。高并发时 live 环境数可以超过该值，超过后释放的实例会被关闭。这与其「max number of live envs」的注释不完全一致，是大规模训练时 RSS 的风险点。
- **冒烟脚本覆盖面有限**：`smoke_test.py` 未复用预处理过滤（可能抽到不可解/movable 游戏），`--concurrency` 未生效；`test_agent_loop.py` 用固定的脚本动作（`look`）而非真实 LLM，也不是 pytest 套件。二者不能代替真实训练验证。
- **训练循环忽略 parquet 里的 `prompt`**：`AlfWorldAgentLoop.run` 用固定的 `REACT_SYSTEM_PROMPT` 和初始 observation 自己构造 messages，只从 `extra_info` 读 `game_file`；因此修改 parquet 的 `prompt` 不会改变策略输入。要换 prompt 请改 `alfworld_rl/prompts.py`。
- **截断处理的细节**：上下文预算在生成前检查 `prompt_length`，response 预算在追加 observation 后检查；最后对 `response_ids`/`response_mask` 按 `response_length` 硬截断。极端情况下可能在 observation 之后才触发上限，或发生截断（token 账本仍长度一致）。
- **解析器/补丁对上游私有实现敏感**：`patches.py` 依赖 TextWorld 模块属性 `_PARSER`、`fast_downward.pddl2sas`、`textgen._parse_and_convert`、`textgen.copy_context` 的具体实现；上游版本变化时补丁可能失效或只部分生效。`patches.apply()` 若没找到任何 TatSu parser 会显式报错，但 fast-downward/textgen 补丁失败只返回 `False`，不一定报错。
- **仅支持文本、单游戏**：没有图像/多模态输入，也没有多任务联合训练或跨游戏共享状态；`GameEnv` 的 `score` 未使用，奖励只看 `won`。
