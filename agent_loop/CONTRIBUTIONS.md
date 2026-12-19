# 核心贡献与代码地图

**从实验选择到监督动作，核心实现集中在 [a3_teacher](a3_teacher_loop/a3_teacher/)。** 下表按问题定位，不按文件创建时间推断上线状态。测试名相对 [tests](a3_teacher_loop/tests/)。

|问题|实现入口与协作文件|核对依据|
|---|---|---|
|如何恢复一个实验？|[loop.py](a3_teacher_loop/a3_teacher/loop.py)、`contract.py`、`ledger.py`|`test_course_recovery.py`；[合成演练账本](implement-stage/dual_astra_20261213_2022/clean_drill_run_20261213_202543_634395/events.jsonl)|
|主干能选什么？|[course_decision.py](a3_teacher_loop/a3_teacher/course_decision.py)、`course_node.py`、`role_authorization.py`|`test_course_decision.py`、`test_role_authorization.py`|
|谁能读写经验？|[memory_store.py](a3_teacher_loop/a3_teacher/memory_store.py)、`role_host.py`、`role_access.py`、`mcp_server.py`|[经验目录](a3_teacher_loop/agent_memory/)、[宿主接入](a3_teacher_loop/dsh_bundle/)、`test_memory_store.py`|
|如何保持旧能力、重采样关键阶段？|[course_train.py](a3_teacher_loop/a3_teacher/course_train.py)、`replay_sampler.py`、`phase_sampling_20261215_2327.py`、`training_view.py`|[阶段权重](agent_loop_docs/正式训练阶段权重与AgentLoop_20261215_2327.md)、[独立训练核验](training_verified_20261218_005006.json)|
|如何区分结果与可回放轨迹？|[exam.py](a3_teacher_loop/a3_teacher/exam.py)、`student.py`、`archive.py`、`failure_pool.py`|[043691 结果索引](SmolVLA_043691_失败回合地址_20261218_232744.md)|
|如何验证视觉证据？|[recovery_vision](a3_teacher_loop/a3_teacher/recovery_vision/)、`recovery_dsh_receipt.py`、`recovery_archive_vision.py`|`test_recovery_archive_vision.py`、[宿主审计副本](implement-stage/20261219_144534/visual/20261219_145000_000001/host-audit.json)|
|如何真正从偏差状态接手？|[recovery_sim](a3_teacher_loop/a3_teacher/recovery_sim/)、`recovery.py`、`archive_gate.py`|[同点回归](implement-stage/20261219_144534/regress.json)、`test_archive_gate.py`|
|纠正数据何时可用？|[recovery_data](a3_teacher_loop/a3_teacher/recovery_data/)、`recovery_review.py`、`course_manifest.py`|`test_recovery_data.py`、[逐批实读](implement-stage/20261219_144534/cpu.jsonl)|

**历史演进从 [设计档案](agent_loop_docs/) 按编号读。** 19、21、22 是经验分域与早期课程方案；27、28 至 28.4 是双 Astra 角色、恢复和使用手册。12 月 19 日的 DSH 视觉交接是纠正子流程。历史提示词和旧运行命令仅作设计记录。
