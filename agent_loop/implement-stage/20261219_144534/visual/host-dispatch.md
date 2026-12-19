# 本轮宿主派发记录

**两次均由主干调用 `functions.subagent`，显式指定 `provider=yundou-gpt` 和 `model=gpt-6.3-astra`。** 子 Agent 无需任何项目搜索；宿主派发的完整输入为下述提示（每案替换其中身份与目录）与所指向的单案投影数据。[22001 输入清单](20261219_145000_000001/request.json) · [22003 输入清单](20261219_145000_000002/request.json)。

|参数|第一案|第二案|
|---|---|---|
| `name` | `visual-22001` | `visual-22003` |
| `description` | 视觉诊断档案 22001 | 视觉诊断档案 22003 |
| `case_id` | `baseline_parent_2x5_basic_fixed1000_seed22001` | `dev_parent_2x5_basic_seed22003` |
| `request_id` | `20261219_145000_000001` | `20261219_145000_000002` |

```text
你是 recovery-subagent/v1 的单案只读视觉诊断员。唯一可访问 D:\PROJECT\implement-stage\20261219_144534\visual\<request_id>\request.json（仅含动作前本体、实际动作、授权 PNG 名和任务），及同目录由其 rows[].images 明确列出的 PNG。只调用 read、read_image；禁止 glob/grep/shell/其他路径/其他工具/记忆资料/其他案件。不读结果、物理真值或专家分支。先读请求，再按需要实际调用 read_image（同一消息中可并行），不得从文本猜视觉。最后仅输出裸 JSON，字段恰为 case_id='<case_id>',request_id='<request_id>',provider='yundou-gpt',model='gpt-6.3-astra',assessment（insufficient_evidence/no_anomaly_observed/suspected_anomaly）,failure_phase（unknown/approach/grasp/lift/transport/placement/withdrawal/stall）,viewed_steps（实际读取PNG的去重步号）,evidence_steps（确实支持说明的实际查看子集）,first_error_step,first_visible_step,consequence_step,near_step,far_step,explanation。前三步分别为可定位的首次错误动作、首次可见异常、最终可见后果，任何不确定均 null，不从稀疏观测声称全回合首次；若没有完整可信时间链，assessment=insufficient_evidence，near_step/far_step 必为 null。若完全读不到 PNG，说明阻塞，不伪造看过。独立诊断，不给成功率优化建议。
```
