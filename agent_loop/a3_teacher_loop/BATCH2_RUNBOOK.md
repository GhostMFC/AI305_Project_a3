# 第二批施工运行手册（长回合档案、失败池、专家接管）

**这份手册只覆盖第 2 批已经落地的工具：看长回合、分失败、试接管。** 全部命令在服务器 `~/projects/AgentProject/a3_teacher_loop` 下运行；`PY=~/projects/AgentProject/.venv/bin/python`。不新开长回合，先用 22000–22004 五套现有诊断把链路跑通。

## 0. 目录与前置

```text
~/data/runs/agent_loop/exams/                 现有诊断（每套 trace + result + 三路 MP4）
~/data/runs/agent_loop/failure_pool/          失败池与接管记录
~/data/runs/agent_loop/archive_cache/         看帧生成的 PNG 缓存
```

**档案是只读的。** `archive_view` 的 PNG 写到 `--cache`，不改考试目录。首次 `archive list` 要遍历数据盘，约 30 秒；服务里的列表缓存 5 分钟。

## 1. 列档案与看摘要

```bash
cd ~/projects/AgentProject/a3_teacher_loop
PY=~/projects/AgentProject/.venv/bin/python

$PY -m a3_teacher archive list --root ~/data/runs/agent_loop/exams
$PY -m a3_teacher archive summary \
  --path ~/data/runs/agent_loop/exams/baseline_parent_2x5_basic_fixed1000_seed22001/seed_22001/diagnostic/seed_22001
```

**摘要给的是结局、首次入盒步、最大入盒数、相机帧数和夹爪取值范围。** 它不解析视频，约 10 秒。

## 2. 分段看帧与放大

```bash
$PY -m a3_teacher archive view \
  --path <诊断目录> --start 430 --stop 520 \
  --camera left_wrist --max-frames 6 \
  --cache ~/data/runs/agent_loop/archive_cache

$PY -m a3_teacher archive zoom \
  --path <诊断目录> --step 450 --camera left_wrist \
  --box 0.2 0.2 0.8 0.8 --scale 3 \
  --cache ~/data/runs/agent_loop/archive_cache
```

**单次最多 12 帧；第 k 帧对应第 k 步动作前。** 缺帧会直接报出缺哪些步，不静默返回空列表。

## 3. 失败池

```bash
$PY -m a3_teacher pool build \
  --root ~/data/runs/agent_loop/exams \
  --output ~/data/runs/agent_loop/failure_pool/pool_<日期>.jsonl \
  --per-label 5 --min-steps 1000 \
  --cache ~/data/runs/agent_loop/archive_cache
```

**默认同一种子只留第一次，少于 1000 步的短冒烟不进池。** 当前五套的诊断结论：

| 种子 | 分类 | 证据 |
|---:|---|---|
| 22000 | stuck | 18 次夹爪收拢，从未抬起饼干，末端长时间不动 |
| 22001 | regressed | 第 433 步首次入盒，最高 6 块，末态 1 块 |
| 22002 | source_disturbed | 无入盒，抬起过 1 块，源盒少 3 块 |
| 22003 | regressed | 第 2166 步首次入盒，最高 6 块，末态 3 块 |
| 22004 | stuck | 23 次收拢，从未抬起，末端长时间不动 |
| 24000 | stuck | 新补样本；0/10、6000 步、901 秒，`stuck` 达到 3 个 |

**分类是筛选线，不是正式成绩。** 它只决定先看哪个回合；结论仍由人工或 Sol 看帧给出。

## 4. 选状态与长回放核对

**先用 `candidates` 找“入盒数等于已占槽位数”的中间状态，再做重放和接管。** 返回的 `takeover_step` 已经加 1；`takeover --step` 从该步动作之前开始。

```bash
$PY -m a3_teacher longform candidates \
  --path <诊断目录> --max-count 9
```

**候选只用于挑样本，可不可接由物理回合回答。** 同一入盒数会保留机械臂离目标盒最远的一次，给专家留出重定位空间。

```bash
MUJOCO_GL=egl $PY -m a3_teacher longform replay-check \
  --path <诊断目录> --step 600 --check-every 100
```

**通过标志：`body_max_abs_error=0.0`、`applied_max_abs_error=0.0`。** 实测 600 步约 90 秒；6000 步约 15 分钟。重放只算物理，不开相机。

## 5. 专家接管（第 2 批的关口）

```bash
MUJOCO_GL=egl $PY -m a3_teacher longform takeover \
  --path <诊断目录> --step <步号> --max-steps 900 \
  --ledger-root ~/data/runs/agent_loop/batch2 \
  --takeover-id <档案名>_step<步号> \
  --output ~/data/runs/agent_loop/failure_pool/takeover_<种子>_step<步>_<日期>.json
```

**工具会先按目标盒占用把已有饼干登记为预填槽位，再按“还差几块、每列还差几块”裁剪专家计划。** 如果该状态已经溢列（某列超过 5 块）或满盒，默认拒绝，并提示换状态；`--allow-infeasible` 只用于确认边界。`--ledger-root` 会把结果写成 `takeover_completed` 事件，编号重复会被拒绝。

**2026-12-09 的首个实测（种子 22001，第 1000 步）：**

```text
起始 6 块，槽位 5 个；该步每列 6/4，已经溢列 → feasible=false
强制尝试：专家 225 步完成一批，末态 10 块，但列计数 6/4、exact_2x5_fill=false
结论：运动链路能接管，简单补齐救不了“某列已超 5 块”的状态
```

**下一步应选每列都不超过 5 块的中间状态。** 先用 `archive summary` 和 `archive view` 找到“已交付 2–5 块、没有溢列”的步，再跑接管；如果找不到，说明失败回合的结构本身不适合补齐，需要另设“重排”动作或改用“未交付”状态。

**2026-12-10 五次实测给出了明确边界：**

| 起始状态 | 结果 | 结论 |
|---|---|---|
| 0 块（22000 第 1201 步） | 406 步，10/10，[5,5]，成功 | 未交付状态可接管 |
| 3 块（22003 第 2301 步） | 卡在 `DESCEND_TO_PLACE`，2 块，失败 | 往已占列补放会卡住 |
| 4 块（22003 第 2167 步） | 第一步打翻已有 4 块，0 块，失败 | 已有堆叠被扫过 |
| 5 块（22001 第 2801 步） | `DONE`，11 块，[6,5]，失败 | 空列补满后溢装 |

**结论：批式专家只在“尚未交付”状态接管；部分交付和半满改用 Sol 受限动作或人工接管。** 详细记录见 [18 号文档](../agent_loop_docs/18_第二批接管关口与诊断准备_20261210.md)。

## 6. DSH 侧

预览配置已经加 `--archive-root`，指向 `a3_teacher_loop/runs/agent_loop/archives`。把服务器档案同步到那里后，教师会话可以直接用：

```text
archive_list / archive_summary / archive_view / archive_zoom / archive_actions / diagnosis_check
```

**同步单套档案：**

```bash
rsync -av -e 'ssh -o BatchMode=yes' \
  ai305-group5:~/data/runs/agent_loop/exams/baseline_parent_2x5_basic_fixed1000_seed22001 \
  a3_teacher_loop/runs/agent_loop/archives/
```

## 7. 本次没有做

- 没有新跑 6000 步失败回合：按“失败集少跑一点”的决定，先用现有五套。
- 没有做 Sol 诊断质量测验：需要 DSH 会话和 10 个带标注片段。
- 没有完成三个状态的接管结论：只做了 22001 第 1000 步这一个边界状态。
