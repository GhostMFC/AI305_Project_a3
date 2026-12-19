# A3 教师预览：本机 DSH 安装材料

## WP6 接口与路由

本机 `C:\Users\USER\.dsh\profiles\desktop\cordis.patch.yml` 已核对默认 `yundou-gpt/gpt-6-astra`，同 provider 已声明 `gpt-6.3-astra` 图像输入。未复制凭据、未改全局 profile。当前 shell 未找到 `dsh` 命令或 DSH SDK 环境变量；不能据配置声明声称真实调用通过。

manager 固定 GPT-6 Astra，teacher 固定 GPT-6.3 Astra，无 Sol fallback。
宿主创建 `RoleAccess(role,session_id,provider,model,case_id,experiment_root,...)`，传绑定 archive 字符串、精确 evidence_files/memory_files、proposal_root、teleop_pair_ids；模型不得修改这些参数。
MCP 在发现时用 `tools_for_role()` 过滤，执行前 `authorize_tool(name,args)`。manager status 后调用 `record_status(seq=...,node_id=...,contract_id=...,status=...)`；提交前在账本事务内读取当前状态并 `require_submission(identity,current_status)`，再写入决定。也可用 `dispatch` 包装受信 handlers；status handler 必须登记返回状态。检查和账本写入需由宿主放入同一个锁。
teacher 只读工具为 archive_summary/view/zoom/actions、diagnosis_check、read_file 与授权 teleop 观测；不暴露 archive_list 或 shell。文件使用门控自身 read_file/write_proposal 方法。

保留下面原有预览 patch；它不是 WP6 沙箱。WP6 运行配置见 `roles.json`，只供受信宿主绑定，不直接加载为 DSH preset。真实 DSH 工具隔离/启动接线须由主代理完成；未完成前不能运行正式双角色。
本次未执行真实模型、GUI 或 GPU 验收。

## WP6 可执行宿主

CPU 检查入口：`python a3_teacher_loop/dsh_bundle/launch_role.py --config a3_teacher_loop/dsh_bundle/teacher.preview.json --mode check`。
MCP stdio 入口：同一命令使用 `--mode mcp`；示例使用未绑定档案占位，只能用于握手/发现，不能冒充真实案件。实际运行须由可信操作者填入案件和授权路径。
`--mode dsh` 总是拒绝，直到 DSH 原生工具隔离获得实现级证据；不能通过 JSON 自报一个“已隔离”布尔值绕过。

`role_host.Host` 提供 `access/cases/archive_root/output_root/teleop/handlers/status_provider`。manager handler 自行在 Ledger 锁内校验身份，Adapter 不得先用 dispatch 消费身份。正式 decide 要求 `course_decision.build_panel(root,node_id=...)` 从账本证据重建；submit 要求 training_job 在事务内执行 `role_guard`。依赖缺失时拒绝，不启动训练。
已有 pair 必须由可信配置 `approved_pairs[pair_id]={case_id,authorization_id}` 与账本 `teacher_teleop_authorized` 交叉验证，再通过 `TeleopService.load_pair` 加载；Host 不创建 pair。

独立 OpenAI-compatible 客户端现已实现于 `a3_teacher.role_client`，不加载 DSH 内建工具。仅发布 Adapter `tools/list` 返回的 function 工具，并通过原 Adapter 执行授权检查。固定双 Astra 路由，不重试、不 fallback、不跟随 HTTP 重定向；实际响应模型必须精确匹配。

授权后的运行命令（本次未执行真实 API）：

```powershell
python a3_teacher_loop/dsh_bundle/launch_role.py --mode run --config <可信角色JSON> --prompt "读取本案证据并输出JSON" --session-output <独占会话JSON路径> --max-calls 8 --max-tool-calls 32 --max-seconds 120
```

默认只读本机 `.dsh/profiles/desktop/cordis.patch.yml` 中唯一 provider 配置，优先取 `apiKeyEnv` 指向的环境变量，也支持配置内 apiKey。可用 `--profile` 指定可信配置路径；不输出密钥、不改 profile。需要 PyYAML。配置、凭据或模型声明不全则保存失败会话并停止。
teacher PNG 工具图像转换为带 tool_call_id 标签的多模态用户消息；响应经 `Host.record_model_response` 保存，最终文本与终止原因保存在会话 JSON。会话文件不得放在 teacher proposal 目录，已有文件不覆盖。
调用预算限制 HTTP 次数、总工具数与后续调度时间，每次 HTTP 超时不超过剩余预算；已进入的同步工具不能被安全强制中断，返回后不再调度超时动作。调用失败和预算终止返回非零 CLI 状态；不会自动恢复或重试动作。
原生 `--mode dsh` 仍拒绝。本次仅 mock HTTP/本地 CPU 测试，未执行真实 API 或 GPU。

此配置只面向 Windows DSH Desktop **0.2.2-rc.5** 与本机 WSL `Ubuntu-Recovered`。它不改装 DSH，不在全局 MCP Manager 注册工具，也不连接远端。`--preview-only` 隐藏并拒绝 `act_submit`、`branch_create`、`branch_verify`；`session_open` 仍启动本地回合并写入 `a3_teacher_loop/runs/dsh_preview`，因此不是系统只读模式。A3 工具 scope 与宿主其他全局能力是两回事，当前不能把预设当沙箱或正式盲测环境。

**长回合档案走 `--archive-root`。** 预览配置把它指到 `a3_teacher_loop/runs/agent_loop/archives`；把服务器上的诊断目录按 `<考试名>/seed_<种子>/diagnostic/seed_<种子>/` 结构同步到这里，`archive_list` 才能列出。档案工具只读，不解码视频时不需要 GPU；`archive_view` 需要 WSL 的 pyav。

## 主干调整下一轮训练

主干通过 `status` 获取身份，再调用 `decide(action="continue", ..., training_overrides=...)`。调整对象可以单独给出旧数据比例 `replay_ratio`、完整的 `phase_weights`，也可同时指定。S1-A 仅允许比例 0，S1-B、S2、S3 允许 0.5 或 0.65，S4 允许 0.8 或 0.9。权重必须是六个正有限数。以下示例将默认的 pick 从 3 调到 4，保留其余默认权重。

```json
{"replay_ratio":0.65,"phase_weights":{"normal":1,"pick":4,"lift":2,"transport":2,"place":3,"retreat":1}}
```

获准写提案的诊断专家可将同样格式的对象交给 `write_proposal(name=..., text=..., training_suggestion=...)`，在 text 写证据与风险。宿主绑定案件并生成 JSON 提案。主干通过宿主授权的 `read_file` 查阅，自行决定是否采纳。提案不会改变账本。预览角色仅可在最终回复给建议。

本轮 `submit` 仍使用原冻结合同。主干的调整记在 `loop_decision.evidence.training_overrides`。宿主在该决策仍为最新账本事件时，用同阶段新模板重验并生成草案，再显式冻结。未指定的项沿用模板。以下两个函数只供宿主调用。

```python
from a3_teacher.course_decision import draft_training_contract
from a3_teacher.contract import create_contract

draft = draft_training_contract(root, decision_id=decision_id, template=next_template)
path, frozen = create_contract(contract_dir, draft)
```

冻结只生成合同，节点仍须通过既有父节点和恢复授权检查。同阶段确认回调每次只能实际更改一个允许因素，回滚仍按规定提高回放比例。

## 启动前核对

- `C:\Windows\System32\wsl.exe -l -q` 中有 `Ubuntu-Recovered`。
- 检查 patch 里的项目目录、WSL 解释器、`--output-root` 与技能根；迁移本机路径时改这份**项目中的** patch，不改 profile 或应用归档。
- 建议先在 `a3_teacher_loop` 用 `python -B -m unittest -v test_mcp` 测适配器。单测使用假 Service，不初始化模型、GPU 或 MuJoCo。
- 连接按旧版 MCP 协议协商；DSH 可能先启动短寿命探针再正式启动服务。启动、初始化、工具发现不会初始化 Service；`tools/call` 才按需打开后端。

## 用已安装 DSH 的 SDK 探测，不安装 bundle

在 DSH PowerShell 会话执行下列命令（先切到 `D:\PROJECT`）。脚本从 patch 读取 WSL 配置，探测产物隔离在 `runs/dsh_preview_sdk_probe`，不会修改 DSH。仅需检查握手时给脚本追加 `--list-only`：它不会调用后端或创建回合。

```powershell
$psi = New-Object System.Diagnostics.ProcessStartInfo($env:DSH_NODE_EXECUTABLE)
$psi.Arguments = '"' + (Resolve-Path '.\a3_teacher_loop\dsh_bundle\probe-sdk.cjs').Path + '"'
$psi.EnvironmentVariables['ELECTRON_RUN_AS_NODE'] = '1'
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$proc = [System.Diagnostics.Process]::Start($psi)
$diagnostic = $proc.StandardError.ReadToEndAsync()
$proc.StandardOutput.ReadToEnd()
$proc.WaitForExit()
$diagnostic.Result
if ($proc.ExitCode -ne 0) { throw "MCP SDK probe exit $($proc.ExitCode)" }
```

默认探测完成协商、工具发现、`doctor`、`session_open`、拒绝未暴露的动作以及两次 `observe` 不推进和三张 PNG 的字节校验。它不验证 DSH 的预设工具可见性、附件投影、GUI 或模型理解。

## 仅在获授权后安装并验收

1. 将本目录的绝对路径作为 `plugin_manager(action: install_bundle)` 的 `target`，或通过 **Plugins → Add plugin** 选择此目录；正常安装会变更指定 profile，**本材料没有执行此步骤**。检查预设激活状态与错误诊断。
2. 新开空白会话，选择 **A3 教师预览**。核对可实际调用的工具，确认 A3 没有操控/分支能力，并确认其他宿主工具不会混入正式受控运行；不能使用已有施工上下文冒充盲测。
3. 显式调用 `mcp__a3__doctor`、`mcp__a3__session_open`，记录新 `run_id`；连续调用 `mcp__a3__observe`，核对步号不变与三视角顺序。确认模型能回答只有实际图像里才有的信息；有附件卡片或文本路径不算通过。若返回 `[image unavailable: …]`，核对精确模型路由的图像模态、附件存储和图片编码。当前材料不承诺 GUI 或实际模型端到端已验收。
4. 同时记录服务端事件、连接日志和实际模型路由。取消或超时并不证明仿真未执行；本预览不开放动作，正式版须另外通过动作幂等与恢复测试。
