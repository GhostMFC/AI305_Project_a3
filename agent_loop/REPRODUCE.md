# 如何核验这份交付

**先离线核对，不需要登录服务器。** 以本目录为相对路径根。打开 [PPT 报告](AgentLoop项目架构与PPT备稿报告_20261219_170936.md) 的证据表，按以下顺序比对：

1. 比较 84190002 近支 [初版](implement-stage/20261219_000305/final-advanced/jobs/20261219_004531_320412/branch/receipt.json) 和 [修复版](implement-stage/20261219_000305/final-advanced/jobs/20261219_010215_708918/branch/receipt.json)，核对同一接管点与终局。视频编号属于另一个导出任务。
2. 对比 [计划](implement-stage/20261219_000305/all-mixed/plan.json) 和 [实读](implement-stage/20261219_144534/cpu.jsonl)。逐批记录应有 40 条，每条 16 个索引；汇总不算额外批次。旧 533 加纠正 107 等于 640。
3. 打开 [22003 账本](implement-stage/20261219_144534/visual/20261219_145000_000002/events.jsonl)，第三行 `visual_points=false`，第四行只是审计，不是批准。

**本地测试需另备 Python 环境。** 在已安装对应依赖的环境中，从 `a3_teacher_loop` 目录可尝试以下限定测试。此处是复核指引，不是本次重新执行的成绩。

```sh
python -B -m unittest discover -s tests -p test_phase_20261215_2327.py
python -B -m unittest discover -s tests -p test_recovery_data.py
```

**完整复跑需要外部资源。** 参考[开发入口](a3_teacher_loop/README.md)与[最新指南](AgentLoop双分叉纠正模块使用指南_20261219_150300.md)。部分测试依赖 Linux `fcntl`；仿真依赖课程指定版本、MuJoCo 和渲染环境；训练需要匹配的模型、数据、LeRobot 与 PyTorch；真实视觉需要获授权的 DSH 宿主。未附课程仿真仓库、模型、完整数据集、原始会话库、部署包或个人凭据。历史文档中的“外部存档”只保留原引用位置，不保证对应资产可用。向项目维护者按原路径申请访问，不要替换为其他回合。

**这是脱敏阅读副本，不是生产运行目录。** `D:/PROJECT`、`/data/PROJECT`、`/home/USER`、`TEAM`、`HOST` 和 `REF_*` 等是替代值。源码中与部署相关的路径也做了替换，使用前按授权环境重新配置。账本、审计与报告保留统计和事件顺序，不保证原文件长度、身份与路径绑定仍可验证；不能导回生产、恢复作业或用来签发批准。项目 Skill 位于 `.dsh/skills/`，仅供审查，不自动安装。
