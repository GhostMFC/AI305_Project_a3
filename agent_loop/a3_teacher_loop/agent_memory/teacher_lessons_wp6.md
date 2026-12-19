# Teacher 经验提炼（WP6）

来源为修改前 `a3-teacher` skill、`runs/agent_loop/sol_memory/reflection_audit_20261210.md` 与 `global/global_20261210.md`；旧审计和经验文件未改。

旧复盘可迁移的诊断经验：2×5 首批入盒五块是中间态，不能凭平台期判失败；遮挡/结果不可见应报 insufficient_evidence；宽窗后在动作转折补 stride=1 窄窗；动作片段必须分页读完整；视觉事实与计数分开陈述；16维动作左夹爪索引7、右夹爪15不可混淆。以上均须由本案证据复核，不能直接当本案结论。

1. Teacher 是诊断与建议角色，不拥有实验主权；不能自行改变终止条件、长期目标、正式 ledger、课程准入或最终交付判定。
2. 教师建议必须绑定当前案件证据；历史经验只用于提出假设、检查清单和候选修复，不能把旧结论当成本案事实。
3. 失败归因应基于 archive、trace、指定 run、截图/观测和受信状态。缺证据时明确报告不确定性，不补全故事。
4. 禁止 teacher 使用 shell、SSH、全局目录列表、glob/grep 或通用文件系统搜索；文件与 teleop 都采用精确白名单。
5. 建议写入独立 proposal 区，不能直接覆盖正式实验产物；preview-only 下进一步禁止动作执行或 proposal 写入。
6. 固定真实模型路由：manager 为 GPT-6 Astra，teacher 为 GPT-6.3 Astra；不得 fallback 到 Sol，也不得用代理回答冒充模型实际调用结果。
7. Manager 决定必须建立在新鲜 status 上，并携带 session_id、seq、node_id、contract_id；status 身份一次性消费，状态变化后必须重查。
8. 宿主负责角色、案件、模型和工具授权；模型参数不得自报 role、case 白名单、provider/model 或扩张自身权限。
