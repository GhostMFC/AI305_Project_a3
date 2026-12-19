# A3 教师循环本地开发入口

**本包把仿真执行与 DSH 决策分开。** 服务持有一个活的 `course-v1/2x5/basic` 环境；观察读已确认帧，动作走独立的左臂受限接口。全工具服务经本地标准输入输出工作；DSH 预览配置只开放观测相关能力。

## 复跑 smoke

**在 `D:\PROJECT` 执行下面的命令可逐项验收。** Windows 入口复用本机 WSL `Ubuntu-Recovered` 中课程新版仿真的现有 `.venv`，选择 EGL 并保存产物到 `runs`。Linux 下先激活能导入新版 `a3_dual_arm_sim` 的 Python 环境，并按本机渲染条件设置 `MUJOCO_GL`。

```powershell
python -B a3_teacher_loop/local_smoke.py --stage observe
python -B a3_teacher_loop/local_smoke.py --stage control
python -B a3_teacher_loop/local_smoke.py --stage replay
python -B a3_teacher_loop/local_smoke.py --stage mcp
```

**可以单独检查协议和 DSH SDK。** 在本目录执行 `python -B -m unittest -v test_mcp`；使用已安装 DSH SDK 的复测命令见 [DSH 预览说明](dsh_bundle/README.md)。SDK 探针不安装预设。

## 使用工具与追查产物

**全工具 stdio 入口接收 MCP 请求，不是交互式终端。** 在已经激活课程环境并切到本目录的 Linux shell 中运行 `python -B -m a3_teacher.mcp_server --output-root runs/local_mcp`，或添加 `--preview-only` 仅启用预览。工具参数见 [本地工具参考](../.dsh/skills/a3-teacher/references/local-tools.md)。普通 CLI `python -B -m a3_teacher doctor` 输出完整环境资产记录。

**`state.json` 指向最后确认步，物理和图像记录都按这个步号索引。** `contract.json` 存储完整 reset 合同；`frames/<步号>` 记录图像、动作和本地裁判快照；`actions` 保存请求及结果，`replay.json` 记录分叉误差，`recovery_*.json` 记录恢复。相同目录应只有一个写入服务。

**出现未知尾部时先查询，再恢复。** 使用全工具接口的 `action_status` 查询原 ID，通过 `session_resume` 重放到确认步。执行新动作之前核对步号和本体；旧 ID 不会自动重新执行。分支起点的 `replayed_rgb` 与原归档的 `original_rgb` 分别标明来源。

**当前验证范围是本地短程执行。** 分支结果没有通过风格审核或训练准入。宿主工具隔离、学生接管、训练和配对选模仍待实现或验证，首轮施工背景见 [本地交接](../agent_loop_docs/5_A3教师Agent本地施工与交接_20261207_175500.md)。

## 导入学生轨迹并核查诊断

**开发入口把旧 benchmark 诊断转换成预览可读的学生档案。** 以下命令在本包目录、已激活课程环境的 WSL 中执行。首版支持短程 `course-v1/2x5/basic` SmolVLA 记录，原始动作前缀与新增预算合计最多 128 步。导入按照历史 reset 重放已施加动作，不重新运行模型。验证成功后返回 `run_id`；预览工具只读取该 ID 的投影。

```bash
export MUJOCO_GL=egl
python -B -m a3_teacher import-student \
  --diagnostic ../AI305_Project_a3/a3_dual_arm_sim-main/artifacts/student_20steps_20261207_194528 \
  --seed 13000 --output-root runs/dsh_preview
```

**教师在预览会话中使用 `inspect` 和 `read_trace`，开发入口检查诊断 JSON 的引用。** 输入结构见 [教师技能正文](../.dsh/skills/a3-teacher/SKILL.md)。`assessment` 是分类字段，`explanation` 使用字符串；可以提交引用有效、建议分叉为 `null` 的证据不足诊断。以下示例使用本次开发会话已经保存的诊断，默认只校验引用；显式加 `--create-branch` 可从建议步重建分支。队友控制器尚未提供，分支产物保留 `teammate_controller: unavailable`。

```bash
python -B -m a3_teacher validate-diagnosis --output-root runs/dsh_preview \
  --input runs/dsh_preview/20261207_195614_008403_001/developer_diagnosis_input.json \
  --create-branch
```

## 课程账本状态与恢复

**`loop status` 只读重放课程事件，`loop resume` 只刷新可重建缓存并给出恢复计划。** 两者都不会启动训练、评测或自动推进节点；状态应在 Linux/WSL 的课程环境运行。

```bash
python -B -m a3_teacher loop status runs/course_experiment --contract-id CONTRACT_ID
python -B -m a3_teacher loop resume runs/course_experiment --contract-id CONTRACT_ID
```

**GPU 冒烟和正式课程训练不属于本地 smoke。** 先完成 22 号 WP1/WP2 的 CPU 故障验收，再按 13.1 号服务器接入说明执行一次受控 GPU smoke；禁止在恢复状态未知时重提作业。

## WP3/WP4 课程施工入口

**课程数据按来源保留阶段标签，训练通过作业包装器启动。** `course_manifest.py` 管理数据清单，`course_data.py` 管理回合边界，`replay_sampler.py` 实现每批回放，`course_train.py` 接训练；`training_job.py` 提供提交、查询、恢复与显式停止。原始数据和父统计不在原目录修改。

**课程合同先冻结训练配置，再允许提交。** `contract new --course-config <JSON>` 将节点配置合入旧合同并核验；配置包括 `stage`、`node_id`、`data_manifest`、`training` 和 `budget.wall_hours`。训练配置必须明确 `initial_checkpoint`、`steps`、`decay_steps`、`seed`、`batch_size`、`lr`、`warmup_steps`、`decay_lr` 和 `replay_ratio`。S1-A 旧回放为 0，S1-B/S2/S3 为 0.5 或回滚后的 0.65，S4 为 0.8 或 0.9。

```bash
python -B -m a3_teacher job --help
python -B -m a3_teacher course-train --help
python -B -m a3_teacher contract new --help
python -B -m a3_teacher node --help
```

正式提交由包装器生成训练参数，例如在服务器项目环境中运行：

```bash
python -B -m a3_teacher node register /absolute/node_run --contract /absolute/contract.json
python -B -m a3_teacher job submit /absolute/node_run --contract /absolute/contract.json --node-id NODE --cwd /absolute/a3_teacher_loop --gpu 0
python -B -m a3_teacher job status /absolute/node_run
python -B -m a3_teacher loop status /absolute/node_run
```

上述 GPU 编号只是命令格式示例；实际运行前须现查空闲卡并冻结真实路径。`job stop` 要显式给出 `--job-id`；`job recover` 仅对账，不自动新建训练。

**训练完成只使节点等待评测，不会自动推进课程。** `loop status` 合并作业状态和预算；`recover` 不自动重提未知作业；时长到上限只阻止新的训练区间。考试使用 `--node-id` 保存归属和实际起止时间，暂停不计墙钟，多卡耗时另计 GPU 小时。

**每个节点使用独立实验目录和冻结合同。** `node register <experiment_dir> --contract <path>` 显式创建节点；后续阶段合同包含绝对路径 `parent_experiment` 与 `parent_node_id`，父账本必须已有指向该目录及节点的 `node_advanced` 和经过合同检查的决策证据。注册只核验证据，不替 Astra 作推进决定。同阶段单因素回调仍属 WP2 待补能力，当前明确拒绝。

**数据索引保持回合内时间顺序，回放允许跨批次重新使用旧数据。** 批内不重复索引；分区不足以满足一个批次时明确拒绝，需调整批大小。每个批次按累计 half-up 目标修正旧样本配额，短尾按实际批大小计算；随机种子只控制回合或连续时间段之间的顺序，不重排段内帧。

**正式 GPU 训练尚需空闲资源窗口完成验收。** 2026-12-11 本轮服务器接入核验成功，四张卡现场均明显占用，因此未启动 GPU 训练或仿真。CPU 结构测试通过不代表 100 步训练、检查点重载和统计一致性已在 GPU 上验证。

**当前课程作业仅支持单卡，已完成区间不会自动重训。** 包装器拒绝多卡声明；多卡墙钟和 GPU 小时的聚合口径保留，但训练入口未实现 DDP。完成区间后的优化器/RNG 连续恢复与显式 `continue` 仍待接通，当前阻断重复提交，不能以从初始权重再跑一次冒充继续训练。

**进度判断以代码和本轮证据为准。** 13–20 号保存第一、二批历史：旧 +40k 的旧协议成绩不能与课程协议直接合并，部分交付状态的批式专家接管仍不可靠。21/22 号确定本轮课程路线和施工要求；已批准的正式 220 集按 basic 20、随机 40、扩展 160 接入，pilot/smoke 不自动并入。WP3/WP4 不代表 WP5 双轨遥操、WP6 权限与记忆或 WP7 全闭环已经验收。

**本轮服务器动作仅为只读核验。** 已确认 SSH、虚拟环境、GPU 占用和 LeRobot 0.5.1 API；本地修改尚未作为正式运行版本同步到服务器，也未生成正式课程成绩。

**本轮 CPU 验证结果：77 项定向测试通过。** 在 WSL/Linux 验证课程合同、manifest、回放采样、命令参数、节点注册、账本恢复、考试时间、预算合并及真实轻量 worker 的启动和进程组停止。没有运行完整测试发现集或 GPU 训练；测试中的伪检查点仅用于状态机，不作为模型可加载的证据。

## 第 90 步同起点对照与恢复

**`lift-window` 在开发侧用真实仿真比较原抬升和单一夹爪改动。** 它复用 seed 13000 的 120 步档案，两组从同一第 90 步起点执行原序列至第 120 步。纠正组把左夹爪请求目标设为 `0.0`，并逐步核对其余 15 个实际施加目标与原档案一致。每条分支保存三视角、请求和实际目标，以及仅供开发侧查看的裁判高度。

**从 Windows 工作区根目录运行一条命令即可用真实子进程验证对照和恢复。** 命令使用现有 WSL 环境，生成新的时间目录。第一进程在对照回执落盘后退出 73，第二进程补记对照结果并完成纠正，第三进程核对重复调用的所有产物无变化。

```powershell
python -B a3_teacher_loop/check_lift_recovery.py
```

**在 WSL 中可不注入故障直接运行实验，也可用同一目录恢复。** 在本包目录中激活课程新版环境，再执行下列命令。输出位于 `runs/lift_window`，包括 `contract.json`、`events.jsonl`、`summary.json` 和 `branches`。已有实验恢复时只需传 `--experiment`。命令按实验目录串行持有一个写入锁。

```bash
RUN="runs/lift_window/$(date +%Y%m%d_%H%M%S_%6N)_001"
MUJOCO_GL=egl python -B -m a3_teacher lift-window --experiment "$RUN" \
  --archive-root runs/dsh_preview --archive-id 20261207_203133_859745_001
MUJOCO_GL=egl python -B -m a3_teacher lift-window --experiment "$RUN"
```

**局部随动只用于筛选值得进一步检查的纠正。** 初筛要求同一物体在最后五个确认步的高度均比起点高至少 10 mm。摘要另列官方评测、风格和训练准入。当前入口范围是这一段抬升，训练准入为 `not_admitted`。
