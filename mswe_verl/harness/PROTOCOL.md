# 协议规范(冻结,`frozen.yaml` 的文字版)

> 本文件是 `harness/frozen.yaml` 的人类可读对应物。**两者由 `mswe_verl/protocol/constants.py::load_frozen()`**
> 统一加载并校验 SHA256;训练(loop)与评测(mini runner / dev 评测)只允许经此入口读取协议常量。
> 任何协议改动 = 改 `harness/build_frozen.py` 常量表 → 重新生成 → 新 SHA256 入台账。

## 1. 动作语法(方案 A:文本围栏)

- 正则(mini 2.4.6 `LitellmTextbasedModelConfig.action_regex`,**逐字节冻结**):
  ```regex
  ```mswea_bash_command\s*\n(.*?)\n```
  ```
  匹配时带 `re.DOTALL`;每个匹配 `strip()` 后记为一个动作。
- **恰好一个动作**:`findall` 结果 != 1(0 块或 ≥2 块)→ `FormatError`,
  向模型回注 `format_error_template` 渲染的 user 消息(变量:`actions`、`error`、`finish_reason`)。
- 围栏名只认 `mswea_bash_command`(不认 `bash`;D4 数据在重渲染阶段做围栏名映射)。

## 2. 终止协议

mini 语义:**执行后判定**,不是看命令文本:

1. 动作命令在沙箱内执行,得 `{output, returncode, exception_info}`;
2. `output.lstrip().splitlines(keepends=True)` 的**第一行** `.strip()` 后等于
   `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` **且** `returncode == 0` → 视为 submit,
   `submission = "".join(lines[1:])`,轨迹正常终止(`finish_reason=stop`);
3. 其余情况:把观测(经 `observation_template` 渲染)作为 user 消息回注,继续下一步。

## 3. 限制与超限(全部冻结于 frozen.yaml)

| 常量 | 值 | 触发行为 |
|---|---|---|
| `step_limit` | 60 | 第 60 步后终止,`finish_reason=length`,`truncated=true` |
| `wall_time_limit_seconds` | 1800 | 超时终止,`finish_reason=timeout`,`truncated=true` |
| `max_consecutive_format_errors` | 3 | 连续 3 次格式错终止,`finish_reason=format` |
| `per_turn_max_tokens` | 2048 | 每轮生成上限;截断→无围栏→走格式错路径 |
| `obs_truncation.max_obs_chars` | 10000 | 观测 >10000 字符时,head 5000 + tail 5000 + elided 提示(模板内置) |
| `obs_truncation.on_context_overflow` | terminate | `len(full_ids)+2048 > max_model_len` → 终止,`truncated=true` |
| `cost_limit` | 2.0 | 美元计价;本地 vLLM 训练时按 token 价 0 计 → 实际关闭,P1 用 step/context 兜底 |

## 4. 消息结构(与 vanilla mini 逐 message 对齐)

```
[0] system : system_template 渲染(无变量)
[1] user   : instance_template 渲染({task, system, release, version, machine})
[2i] assistant: 模型原文(THOUGHT + 围栏)
[2i+1] user  : observation_template 渲染({output:{output, returncode, exception_info}})
     ...或 format_error_template 渲染的 user 消息(格式错轮)
```

- `instance_template` 的 `{{system}} {{release}} {{version}} {{machine}}` 取**沙箱容器内**的
  `uname -s -r -v -m`(与 LocalEnvironment 的 `platform.uname()` 同义:环境自己报平台)。
- 沙箱执行环境:每条命令在 `cwd=/testbed`、`BASH_ENV=/root/.bashrc`、
  `PAGER/MANPAGER/LESS/PIP_PROGRESS_BAR/TQDM_DISABLE` 冻结值下执行(见 frozen.yaml `exec_env`/`sandbox`)。

## 5. token 记账(delta 法)

- `response_ids` = 首个 assistant token 起 → 最后一个观测 token 止;
- `response_mask`:LLM 生成 token=1,观测/格式错回注 token=0(与 verl tool_agent_loop 同约定);
- 每轮末全量 `apply_chat_template(messages, add_generation_prompt=True)`,与上轮差即 delta;
- `test_token_accounting.py` 断言:delta 拼接 == 整段一次性渲染,逐 token 相等。
