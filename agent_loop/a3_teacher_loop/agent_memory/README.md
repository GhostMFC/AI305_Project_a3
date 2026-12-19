# Agent Memory 边界

此目录只保存 WP6 双角色在当前案件中经宿主显式授权的经验文件。

- teacher 仅可读取 `RoleAccess.memory_files` 精确列出的文件，不允许目录枚举或跨案件搜索。
- 不存凭据、不存全局 DSH 配置快照、不复制未授权案件材料。
- manager 不通过本目录绕过账本、node、contract 或 status 身份约束。
- 经验材料只作为建议上下文，不能替代本案证据、正式 ledger 状态或真实工具返回。
