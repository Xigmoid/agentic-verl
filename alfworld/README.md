# ALFWorld · verl AgentLoop GRPO

基于 `verl` 自定义 `AgentLoop`（`@register("alfworld_agent")`）的 ALFWorld 文本具身交互强化学习训练。

## 基本思路

- **单样本 = 单游戏**：预处理后的 Parquet 每行通过 `extra_info.game_file` 指向一个 `.tw-pddl` 游戏。GRPO 对同一行采样 `rollout.n` 条轨迹时，同组 rollout 玩同一个游戏，组内相对优势对比才有意义。
- **多轮 ReAct 与增量 Token 记账**：`AlfWorldAgentLoop` 维护初始 prompt（system + 首条 observation）与逐轮响应。每轮将 `server_manager.generate()` 生成的 assistant `token_ids` 原样追加（`response_mask = 1`），再把环境 observation 渲染为独立 user turn 追加（`response_mask = 0`），避免整段对话重渲染导致的 tokenization 漂移；结束时按 `response_length` 硬截断。
- **内联奖励**：环境 `won=True` 时 `reward_score = 1.0`，否则为 `0.0`（可选非法动作/超时惩罚，默认关闭），无需单独部署 Reward Model。
- **并发隔离与线程补丁**：同组多条 rollout 并发访问同一游戏，因此每条活跃轨迹从进程内 `EnvPool` 独占一个 `GameEnv`，并通过 `alfworld_rl/patches.py` 修复 TextWorld / TatSu / fast-downward 的线程安全与性能问题。

## 数据流

<p align="center">
  <img src="assets/dataflow.svg" alt="ALFWorld 训练数据流" width="100%" />
</p>

`AgentLoopOutput` 返回字段与 `verl` 的数据契约：

| 字段 | 说明 |
| :--- | :--- |
| `prompt_ids` | system prompt + 初始 observation（含 chat template） |
| `response_ids` | 初始 prompt 之后的全部 token：助手生成（`mask=1`）+ 环境 observation 胶水（`mask=0`） |
| `response_mask` | 与 `response_ids` 对齐，仅助手生成部分为 `1` |
| `reward_score` | 任务成功为 `1.0`，否则为 `0.0`（含可选惩罚项） |
| `num_turns` | 实际执行的交互轮数 |
| `extra_fields` | `game_file`、`alfworld_steps`、`alfworld_won`、`alfworld_finish_reason`、`alfworld_invalid_actions`、`alfworld_format_errors` |

## 依赖与数据准备

安装 ALFWorld 并下载 `json_2.1.1` 游戏数据：

```bash
pip install alfworld textworld
alfworld-download
```

运行预处理脚本生成 `alfworld_train.parquet` 与 `alfworld_val.parquet`：

```bash
export ALFWORLD_DATA_ROOT=/path/to/alfworld-data/json_2.1.1
python alfworld/scripts/preprocess.py \
  --data-root "$ALFWORLD_DATA_ROOT" \
  --out-dir alfworld/data
```

常用参数：
- `--train-split train`、`--val-split valid_unseen`：数据划分目录名。
- `--max-train N`、`--val-size 256`：限制训练/验证游戏数量。
- `--task-types pref1,pref2`：按任务类型目录名前缀过滤（如 `pick_and_place_simple`）。
- `--seed 0`、`--no-solvable-check`：随机种子与是否跳过 `solvable` 检查（默认过滤不可解及含 `movable`/`Sliced` 的游戏）。

Parquet 每行包含 `data_source="alfworld"`、`agent_name="alfworld_agent"`、`prompt`、`ability="agent"`、`reward_model` 与 `extra_info`（含 `split`、`index`、`game_file`、`task_type`），其中 **`extra_info.game_file` 为运行必需字段**。

## 配置说明

- **AgentLoop 注册**：`alfworld/configs/agent_loop.yaml` 将 `alfworld_agent` 映射至 `alfworld_rl.agent_loop.AlfWorldAgentLoop`。
- **训练超参**：`alfworld/scripts/run_grpo.sh` 通过 Hydra CLI 覆盖 `verl.trainer.main_ppo`（参考配置见 `configs/grpo_qwen35_4b_alfworld.yaml`）。核心默认设置：`train_batch_size=16`、`rollout.n=8`、`max_prompt_length=4096`、`max_response_length=8192`、`max_model_len=16384`、`lr=5e-7`、`kl_loss_coef=0.01`、`use_fused_kernels=True`（Qwen3.5 248k 词表防 OOM）。

运行时环境变量（在 `alfworld_rl/config.py` 导入时读取）：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MODEL_PATH` | `Qwen/Qwen3.5-4B` | 策略模型路径 |
| `DATA_DIR` | `alfworld/data` | 包含 `alfworld_{train,val}.parquet` 的目录 |
| `ALFWORLD_DATA_ROOT` | `./data/alfworld/json_2.1.1` | ALFWorld `json_2.1.1` 根目录 |
| `ALFWORLD_MAX_STEPS` | `30`（脚本设为 `25`） | 环境步数上限；若配置 `multi_turn.max_assistant_turns` 则后者优先 |
| `ALFWORLD_PER_TURN_MAX_TOKENS` | `96` | 单轮生成 token 上限 |
| `ALFWORLD_SHOW_ADMISSIBLE` | `error`（脚本设为 `first`） | 是否在 observation 中展示合法动作列表（`never`/`error`/`first`/`always`） |
| `ALFWORLD_POOL_THREADS` | `1` | 阻塞式环境调用线程池大小（建议保持 `1`） |
| `ALFWORLD_POOL_MAX_ENVS` / `ALFWORLD_POOL_MAX_IDLE_PER_GAME` | `64` / `16` | 单 worker 缓存环境上限与单游戏最大空闲数 |
| `ALFWORLD_INVALID_ACTION_PENALTY` / `ALFWORLD_TIMEOUT_PENALTY` | `0.0` / `0.0` | 非法动作与超时惩罚系数（默认关闭） |

## 启动训练与测试

```bash
export ALFWORLD_DATA_ROOT=/path/to/alfworld-data/json_2.1.1
export MODEL_PATH=/path/to/Qwen3.5-4B
export CUDA_VISIBLE_DEVICES=0,1,2,3

bash alfworld/scripts/run_grpo.sh
```

运行离线单元测试：

```bash
python alfworld/tests/test_agent_loop.py
```
