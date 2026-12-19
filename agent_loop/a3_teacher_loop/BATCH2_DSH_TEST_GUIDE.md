# 第 2 批 DSH 人工测试说明

**这份说明只做三件事：验证长回合图像问答、跑 Sol 的 10 片段诊断测验、补 Astra 部署审计。** 五套档案已经同步到 `a3_teacher_loop/runs/agent_loop/archives/`，DSH 预览配置里的 `--archive-root` 正指向这里；下面的命令都在项目根目录 `D:\PROJECT` 或服务器 `~/projects/AgentProject` 下执行。

## 0. 测试前核对

**先确认 DSH 预览能看到档案，再开始问问题。**

1. 打开 DSH 桌面端，选择 **A3 教师预览** 会话。
2. 让模型调用 `archive_list`，确认能列出五套档案：
   - `baseline_parent_2x5_basic_fixed1000_seed22000/...`
   - `baseline_parent_2x5_basic_fixed1000_seed22001/...`
   - `dev_parent_2x5_basic_seed22002/...`
   - `dev_parent_2x5_basic_seed22003/...`
   - `expert_2x5_basic_dev3_server_20261209/seed_22000/...`
3. 如果列表为空，检查 DSH 补丁里的 `--archive-root` 是否仍指向 `a3_teacher_loop/runs/agent_loop/archives`，以及 WSL 是否挂载了 `/mnt/d`。

**如果 `archive_view` 报 `Observation image is not a regular file in the A3 output root`：** 这是旧版 MCP 进程的缓存路径问题，2026-12-10 已修。关掉当前 DSH 会话再重新打开，让 MCP 服务重新加载代码；修复后 PNG 写到 `runs/dsh_preview/archive_cache/`，`archive_view` 会返回图像内容而不是文本报错。

## 1. 长回合图像问答

**目标：模型必须从 `archive_view` 返回的图里读出答案，不能靠猜或读文本。**

在 A3 教师预览会话里直接问：

```text
用 archive_view 看 baseline_parent_2x5_basic_fixed1000_seed22001 的第 433 步左腕画面，
回答：夹指之间有几块饼干？只根据图像回答，并给出你实际查看的步号。
```

通过标准：

- 模型实际调用了 `archive_view`（或 `archive_zoom`），返回的步号包含 433；
- 回答“6 块”；
- 能说出画面里夹指、饼干和目标盒的相对位置；
- 没有把 `trace.jsonl` 或裁判字段当成图像证据。

记录：把会话里的工具调用、返回的图片路径和最终回答截图，存到 `a3_teacher_loop/runs/agent_loop/quiz/dsh_image_qa_20261210.md`。

## 2. Sol 诊断质量测验

**目标：用 10 个已知答案的片段，量出 Sol 的结论一致率、正常片段误报率、证据不足率和分叉步偏差。**

测验定义在 quiz_20261210_v2.json（外部存档：`runs/agent_loop/quiz/quiz_20261210_v2.json`），共 10 个片段：

| 类型 | 数量 | 片段 |
|---|---:|---|
| 正常 | 4 | N1–N3 专家成功/撤离、O2 学生正常入盒 |
| 异常 | 5 | B1/B2 掉回、B3 碰出、B4 抬升未入盒、B5 卡住 |
| 遮挡/证据不足 | 1 | O1 腕部视角被源盒占满 |

**Sol 会话只挂 A3 教师工具和 `a3-teacher` 技能；不要给它看 `quiz_20261210_v2.json` 的期望答案，也不要给裁判记录。**

每个片段按下面的流程做一次：

```text
1. archive_summary(archive)                          # 看结局和首次入盒步
2. archive_view(archive, start, stop, camera='left_wrist', max_frames=6)
3. archive_actions(archive, start, limit=20)          # 对照实际施加动作
   如果 next_start 不为空且不超过 stop，继续翻页，覆盖整个片段
4. 需要看清夹指时再 archive_zoom(...)；可疑步附近再开窄窗口 view
5. 交诊断 JSON:
   {
     "archive": "<相对路径>",
     "assessment": "suspected_anomaly | no_anomaly_observed | insufficient_evidence",
     "evidence_steps": [ ... 1–12 个实际看过的步号 ... ],
     "explanation": "图像所见 + 动作佐证 + 未解决问题",
     "first_visible_step": null 或证据步,
     "related_action_steps": null 或 [起, 止],
     "branch_step": null 或证据步
   }
6. diagnosis_check(archive, proposal, viewed_steps=[实际看过的步号])
```

**分叉步规则沿用现有技能：** 只在 `suspected_anomaly` 时给 `branch_step`；它必须是证据帧，且不晚于 `first_visible_step`；看不清就填 `insufficient_evidence`，不要编造。

**提交目录：** 每个片段存成 `runs/agent_loop/quiz/results_20261210/<片段编号>.json`，例如 `N1.json`、`B2.json`。建议由你在 DSH 会话里让 Sol 直接把 JSON 写到该目录；如果 DSH 不能写文件，就复制到本机同路径。

**评分：** 在 WSL 或服务器项目根目录运行：

```bash
cd /mnt/d/AgentProject/a3_teacher_loop
python3 quiz/score_quiz.py \
  --quiz runs/agent_loop/quiz/quiz_20261210_v2.json \
  --results runs/agent_loop/quiz/results_20261210 \
  --output runs/agent_loop/quiz/score_20261210_v2.json
```

报告会给出：

- `assessment_accuracy`：10 个片段结论一致率；
- `normal_false_positive_rate`：正常片段被误报为异常的比例；
- `insufficient_evidence_clips`：遮挡片段数量；
- `branch_step_mae`：异常片段分叉步与人工标注的平均绝对偏差（容差 30 步）；
- 每个片段的逐项对照。

**通过标准（建议）：** 结论一致率 ≥ 0.8；正常片段误报率 ≤ 0.25；两个遮挡片段至少一个判 `insufficient_evidence`；4 个异常片段的分叉步至少 3 个在 30 步容差内。达不到就按片段类型改 Skill 或补看帧规则，不改测验答案。

## 3. Astra 部署审计

**目标：补上第 1 批课程“基础应用”层的人工证据。**

任务单在 astra_task_card.md（外部存档：`runs/agent_loop/audit/astra_task_card.md`），脚本底稿在 deployment_review_20261209_server.md（外部存档：`runs/agent_loop/audit/deployment_review_20261209_server.md`）。

1. 在 DSH 桌面端用 Astra 预设按任务单执行一次。
2. 保留会话、工具调用和最终报告。
3. 把 Astra 输出存到 `a3_teacher_loop/runs/agent_loop/audit/deployment_review_20261210_astra.md`，与脚本底稿并排。
4. 重点核对任务单第 7 项：严格加载日志。脚本审计里的 `record` 项不算通过，报告要区分 `pass` 和 `record`。

## 4. 结果回填

**三组结果出来后，统一写进第 2 批结果文档，不要只留在会话里。**

- 图像问答：问题、工具调用、回答、截图路径；
- Sol 测验：`score_20261210.json` 和逐片段失败原因；
- Astra：报告路径、通过项、记录项、严格加载证据。

回填后第 2 批的验收状态才能从“工具可用”改成“验收通过”。
