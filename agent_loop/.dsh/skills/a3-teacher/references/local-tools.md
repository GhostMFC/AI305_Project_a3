# A3 本地工具与时序

**步号 `k` 表示已执行 `k` 个控制步，当前帧位于下一步动作之前。** `inspect(step=k)` 读取保存的该时刻观测；要重建同一状态，只回放前 `k` 个已确认控制步，不加上从 `k` 开始的动作。先确认 `run_id` 和步号，再对照图像与 `read_trace` 的动作记录；缺失的历史帧不当成已观测证据。`original_rgb` 是执行当时的存档；`replayed_rgb` 是分支起点重放生成，不是历史原图。

**从可用工具列表查找下列短名。** 工具在 DSH 中可能带 MCP 前缀；表中 `?` 表示可省略，其他参数为必填。

| 工具 | 参数 | 用途 |
| --- | --- | --- |
| `doctor` | 无 | 检查本地环境来源和依赖，不是模型验收。 |
| `session_open` | `seed?:int`, `max_steps?:int`（默认 32） | 打开本地课程测试运行；只支持 `course-v1/2x5/basic`。 |
| `session_status` | `run_id` | 核对运行状态、已确认步与预算。 |
| `session_resume` | `run_id` | 全工具本地服务可回放至最后确认步；不会重试未知动作。 |
| `observe` | `run_id` | 读当前三路 RGB（`front`、`left_wrist`、`right_wrist`）与 16 维本体状态。 |
| `inspect` | `run_id`, `step:int` | 读历史步骤的存档 RGB 与本体状态。 |
| `read_trace` | `run_id`, `start?:int`（默认 0）, `limit?:int`（默认 10） | 分页读已确认控制步的动作记录；先取相关的短区间。 |
| `branch_create` | `run_id`, `step:int` | 从同机、同版本的已确认历史回放并核对分叉状态；不是学生策略接管。 |
| `act_submit` | `run_id`, `action_id`, `expected_step:int`, `steps?:int`（默认 1）；另传 `joint:int` 与 `delta_rad:number`，或传 `gripper` | 执行左臂关节相对动作或夹爪开合，参数组二选一。 |
| `action_status` | `run_id`, `action_id` | 查询同一请求的已有记录，确认执行到了哪一步。 |
| `branch_verify` | `run_id` | 读取官方结果、风格、数据准入三项；未实现的项不算通过。 |
| `archive_list` | 无 | 列出档案根目录下的长回合诊断。 |
| `archive_summary` | `archive` | 读结局、步数、首次入盒步、相机与录像帧数。 |
| `archive_view` | `archive`, `start:int`, `stop?:int`, `camera?`, `max_frames?`(≤12), `stride?` | 解码一段画面；返回步号与 PNG。 |
| `archive_zoom` | `archive`, `step:int`, `camera?`, `x0,y0,x1,y1`(0–1), `scale?` | 裁剪放大一帧。 |
| `archive_actions` | `archive`, `start?`, `limit?`(≤20) | 分页读该段的实际动作与裁判计数。 |
| `diagnosis_check` | `archive`, `proposal`(JSON 字符串), `viewed_steps?` | 校验长回合诊断 JSON 的证据与分叉步。 |

**关节动作的单位是弧度，默认只执行 1 步。** `joint` 取 `0..6`，`abs(delta_rad)` 不超过 `0.03`；夹爪只接受 `open` 或 `close`。`steps` 范围为 1–4，且不得超出剩余预算；右臂保持先前命令。动作不是末端笛卡尔位移；只根据返回的实际动作和后续画面判断效果。

**请求冲突或断线时，先找到最后确认的状态。** 同一运行下同一 `action_id` 和参数复用已有结果，换参数复用 ID 或使用过期 `expected_step` 会被拒绝。无法确认执行结果时先查原 ID 和当前步；不要提交新 ID 来重试未知动作。未知尾部不当成成功或未执行，后续只从确认前缀建立新分支。

## 学生档案诊断

**在预览会话中按用户给出的 `run_id` 查档。** 先调用 `session_status`，再用 `inspect` 对照相关前后帧，用 `read_trace` 核查实际施加动作。`archived_student` 表示学生档案只读。诊断 JSON 的完整格式在 [教师技能正文](../SKILL.md)。只有短前缀时，是否抓取失败要看接触、夹持或抬升证据。

## 长回合档案

**档案来自老师诊断目录，一次 6000 步，只能读、不能推进。** `archive` 是档案根目录下的相对路径；`archive_view` 和 `archive_zoom` 返回的步号就是本次会话可引用的证据帧。单次最多 12 帧，跨度太大时先缩小范围；缺帧会明确报出缺哪些步。录像第 k 帧对应第 k 步动作前，与 `inspect` 的步号口径一致。

**诊断 JSON 用 `archive` 字段。** `evidence_steps` 必须是实际看过的步号；`first_visible_step` 必须在证据里；`branch_step` 必须在证据里且不晚于首次异常。提交前用 `diagnosis_check` 校验，失败时按报错缩小范围或补看，不改小证据。档案本身不能分叉，需要分叉时先重建回仿真。
