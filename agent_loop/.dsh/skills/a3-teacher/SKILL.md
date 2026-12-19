---
name: a3-teacher
description: "用 A3 本地仿真工具查看图像和动作历史、定位待核查步骤、建立分支并验证受限动作；支持 course-v1/2x5/basic 短回合与老师诊断目录的长回合档案。"
---

# A3 教师：诊断与分支控制

## WP6 受控入口

固定使用 `yundou-gpt/gpt-6.3-astra`，禁止 Sol fallback 或用代理自身回答代替真实调用。
WP6 仅读取宿主绑定本案 archive 与精确 evidence/memory 文件；禁止 shell、SSH、全局列表、glob/grep。下文旧 `archive_list`/新开回合流程不适用于 WP6。
双轨操作仅访问授权 `pair_id` 的 A/B 轨；proposal 仅追加到授权目录。preview-only 禁止动作、恢复和写入。
权限由 `a3_teacher.role_access.RoleAccess` 与 MCP adapter 执行，skill 本身不构成沙箱。真实路由未调用时记录验收缺口。

**先看证据，再决定是否动作。** 短回合支持本地 `course-v1/2x5/basic`；长回合支持老师诊断目录（一次最多 6000 步的失败录像）。你负责诊断、选择分叉点和提出受限动作；仿真工具负责实际步进、回放和验证。可读取事先导入的学生轨迹并从已确认步回放。教师会话不直接启动或接管学生策略，也不生成可训练示范。

**先确认工具和当前运行，再取同一时刻的画面。** 使用会话实际暴露的 A3 工具（名称可能带 MCP 前缀）。新开环境前调用 `doctor`，用 `session_open` 打开用户授权的测试场景；已有 `run_id` 则先用 `session_status` 核对场景和当前步。如果会话只提供预览工具，就停在观察和诊断；工具不可用、范围不符或运行状态不明时报告缺口，不用 Shell、源码、未投影日志或远端连接绕过教师工具。

**用 RGB、本体状态和已记录动作解释现象。** 用 `observe` 看当前帧，用 `inspect` 看已有历史帧，必要时用 `read_trace` 对照实际动作。两种观测都只使用 RGB 与本体状态；不把本体当成物体真值，也不从评分细节反推控制输入。先说画面可见的现象，再给一个可检验的解释，并标记首次可见异常、可能相关动作和建议分叉步；信息不足时说明缺哪一帧或哪段动作，不编造失败或声称模型看到了未收到的图像。

**只在已确认步分叉，每次做一个容易核查的小动作。** 用 `branch_create` 建分支，确认回放结果后转到返回的分支 `run_id`，保留父记录；明确用当前观测和 `expected_step` 对齐。`act_submit` 只允许左臂单关节相对运动或左夹爪开合，每次最多 4 步。动作串行提交并检查进度；超时或结果未知时，用原 `action_id` 调 `action_status`，再核对 `session_status`，不要换 ID 盲重试。动作结束后先 `observe`，预算结束、图像不可用或回放未确认时停止继续控制。

**长回合先看档案，不新开回合。** 用户给的是老师诊断目录时，先用 `archive_list` 找到档案，用 `archive_summary` 看结局、首次入盒步和相机；再用 `archive_view` 分段看三路画面（单次最多 12 帧），需要看清夹指时用 `archive_zoom`。同一段用 `archive_actions` 读实际施加动作。档案是只读历史，不能直接 `branch_create`；需要分叉时，先把档案重建回仿真，再按短回合规程建分支。

```text
长回合诊断:
  archive_summary(archive)                 # 先看结局与首次入盒步
  archive_view(archive, start, stop, camera='left_wrist', max_frames=6)
  archive_view(archive, start, stop, camera='front', max_frames=6)
  archive_zoom(archive, step, camera='left_wrist', x0, y0, x1, y1)
  archive_actions(archive, start, limit=20)   # next_start 翻页，覆盖整个片段
  diagnosis_check(archive, proposal, viewed_steps=[...])
```

**动作记录要覆盖整个片段。** `archive_actions` 单次最多 20 步；如果返回 `next_start` 不为空且不超过片段终点，继续翻页。只在开头读 10 步会漏掉后面的事件，把正常片段误判成异常，或把异常片段误判成正常。

**经验规则（2026-12-10 候选，来自 10 片段复盘）。** 完整文档在 `a3_teacher_loop/runs/agent_loop/sol_memory/`，当前先用下面五条：

1. 2×5 第一批入盒 5 块是正常中间态；计数停在 5、夹爪张开、腕部撤离，不能只凭平台期判异常。学生可能一次抓 6 块。
2. 目标盒或放置结果不在画面里、接触被遮挡时，优先报 `insufficient_evidence`；不要把“看不清”写成 `no_anomaly_observed`。
3. 宽窗定位后，在计数变化或动作转折附近用 `stride=1` 窄窗补看；接触不清再 `archive_zoom`。
4. 画面、动作记录、计数分开写；`cookies_in_target` 的变化不是“画面看见掉落”，分叉步必须有实际看过的画面依据。
5. 16 维 `applied_action` 中索引 7 是左夹爪、15 是右夹爪；右夹爪常保持 1.0，不要当左夹爪。`diagnosis_check` 通过后原样交付 JSON。

**分别报告仿真结果、风格和数据准入。** 用 `branch_verify` 核对这三项，不用其中一项替代另一项；未实现的检查保持未实现，当前分支不准入训练。交付父/子 `run_id`、分叉步、回放结果、图像与 trace 步号、`action_id` 与实际起止步、验证原值和剩余疑问。把观察事实和待验证经验分开；一条本地控制测试不证明教师会自动纠正学生。

**对已查过证据帧的学生档案，输出一个可直接校验的 JSON 对象。** 字段使用 `assessment`，可取 `insufficient_evidence`、`no_anomaly_observed` 或 `suspected_anomaly`。`explanation` 是 1–2000 字的字符串，写明图像所见、实际施加动作佐证和未解决的问题。示例中的步号须替换成实际查过的 1–12 个不同步号；如果连一帧都没有读到，直接报告阻塞原因，不提交诊断 JSON。

```json
{
  "run_id": "替换成实际档案编号",
  "assessment": "insufficient_evidence",
  "evidence_steps": [0],
  "explanation": "填写可见事实、动作佐证及证据缺口。",
  "first_visible_step": null,
  "related_action_steps": null,
  "branch_step": null
}
```

**长回合用 `archive` 字段，不用 `run_id`。** 证据步必须来自本次 `archive_view` 或 `archive_zoom` 实际返回的步号；提交前调用 `diagnosis_check`，把看过的步号放进 `viewed_steps`。

```json
{
  "archive": "baseline_parent_2x5_basic_fixed1000_seed22000/seed_22000/diagnostic/seed_22000",
  "assessment": "suspected_anomaly",
  "evidence_steps": [1200, 1240, 1260],
  "explanation": "1200 步夹指已闭合但饼干仍在源盒；1240 步腕部画面里夹指间没有饼干；1260 步机械臂抬起后饼干留在原列。",
  "first_visible_step": 1240,
  "related_action_steps": [1236, 1245],
  "branch_step": 1200
}
```

**用动作前步号对齐证据。** `related_action_steps` 若填写，是两个包含首尾的 `before_step`。`first_visible_step` 只用于疑似异常，必须是证据帧。建议分叉步也必须在证据帧中，且不得晚于已报告的首次异常。缺乏依据时，对应字段填 `null`。预览只读；更详细的工具参数见[本地工具与时序](references/local-tools.md)。
