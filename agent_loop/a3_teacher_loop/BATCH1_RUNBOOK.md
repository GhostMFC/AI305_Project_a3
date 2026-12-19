# 第一批施工运行手册（服务器版，2026-12-09）

**这份手册把第一批八件事对应的服务器命令固定下来，照着跑就能复现。** 长实验一律在课程服务器 `ai305-group5` 上跑；本机只做代码测试、训练视图和两步试训。所有编号用“日期_时间_序号”，不使用哈希。

## 0. 目录约定

```text
~/projects/AgentProject/                 代码与环境（Home）
  .venv/                                 服务器独立环境
  AI305_Project_a3/a3_dual_arm_sim-main/ 老师仓库
  a3_teacher_loop/                       教师包与新模块
  tools/evaluator/                       老师部署配套评测脚本
~/data/                                  数据盘（/data/PROJECT）
  datasets/                              845 集与 100 集
  checkpoints/                           原始权重、部署副本、依赖
  runs/agent_loop/                       合同、考试、审计、账本
```

登录与检查：

```bash
ssh -o BatchMode=yes ai305-group5
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
```

**每次启动实验前现查 GPU，选“剩余显存够、利用率最低”的一张，用 `CUDA_VISIBLE_DEVICES` 只暴露一张卡。** 不停止其他组的进程。卡号不预先固定，跑哪一个种子就把当时的卡号传给 `--gpu`，并确认它已写进 `per_seed.jsonl`。

**服务器 venv 在项目根目录 `~/projects/AgentProject/.venv`，不在 `a3_teacher_loop/.venv`。** 手册统一用 `PY=~/projects/AgentProject/.venv/bin/python`。

## 1. 合同与种子表

```bash
cd ~/projects/AgentProject/a3_teacher_loop
PY=~/projects/AgentProject/.venv/bin/python

# 固定推理种子 1000（第一批基线口径），每种子重复 2 次
$PY -m a3_teacher contract new \
  --output-root ~/data/runs/agent_loop/contracts \
  --parent ~/data/checkpoints/a3-cookie-multi-left8-40k-v1-deploy \
  --purpose batch1_parent_baseline_fixed1000 \
  --eval-task 2x5 --profile basic --repeats 2 \
  --inference-seed 1000 --inference-seed-policy fixed

$PY -m a3_teacher contract check <合同路径>
```

**`--parent` 始终是等待微调的初始权重；候选权重用 `--examined-model <候选目录>`。** 合同新建的任务参数写 `--eval-task`，不要写 `--task`，否则会覆盖顶层子命令并落到 `doctor()`。

**变更条件就新开合同，旧合同只读保留。** 种子分组重叠、占用最终考试种子 0–9、含训练种子或含 13000、预算不是 2×5=6000/2×10=12000 的合同都会被拒绝；改动合同文件后 `check` 报“已被修改”。

## 2. 账本

```bash
$PY -m a3_teacher ledger ~/data/runs/agent_loop/batch1
$PY -m unittest discover -s tests -p 'test_ledger.py' -v
```

## 3. 部署副本与 20 步接口冒烟

```bash
$PY -m a3_teacher deploy-copy \
  --source ~/data/checkpoints/a3-cookie-multi-left8-40k-v1 \
  --dest ~/data/checkpoints/a3-cookie-multi-left8-40k-v1-deploy \
  --dependency ~/data/checkpoints/dependencies/smolvlm_config

cd ~/projects/AgentProject/tools/evaluator
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl $PY evaluate_teacher.py \
  --model smolvla --checkpoint ~/data/checkpoints/a3-cookie-multi-left8-40k-v1-deploy \
  --device cuda --horizon 50 --flow-steps 25 --inference-seed 1000 \
  --episodes 1 --seed-start 21999 --max-steps 20 \
  --out ~/data/runs/agent_loop/smol_smoke20_<日期>
```

**通过标志：** 输出 `STRICT_WEIGHTS_LOADED: all model parameters matched`，生成 `result.json`，没有 `error.json`。

## 4. 父权重与候选考试

```bash
cd ~/projects/AgentProject/a3_teacher_loop
MUJOCO_GL=egl HF_HUB_OFFLINE=1 $PY -m a3_teacher exam \
  --exam-id <编号> \
  --model ~/data/checkpoints/a3-cookie-multi-left8-40k-v1-deploy \
  --task 2x5 --profile basic --seeds 22000 --repeats 2 \
  --max-steps 6000 \
  --output-root ~/data/runs/agent_loop/exams/<编号> \
  --repo-root ~/projects/AgentProject/AI305_Project_a3/a3_dual_arm_sim-main \
  --dataset-root ~/data/datasets/a3-cookie-multi-tasks \
  --python ~/projects/AgentProject/.venv/bin/python \
  --gpu <nvidia-smi 现查的空闲卡> \
  --contract <合同路径> \
  --inference-seed 1000
```

**正式考试默认先做严格加载预检查。** 缺键或加载失败会直接拒绝开考；`--skip-strict-check` 只用于明确排查。结果写在 `summary.json` 的 `strict_check` 和账本的 `exam_started`。

**每种子重复 2 次，第二次换推理种子。** 固定 1000 → 1001；回合种子 → `种子 + 1000000`。目录是 `seed_22000` 与 `seed_22000_repeat2`，`per_seed.jsonl` 每行带 `repeat`、`gpu`、`render`、`prompt`、`adapter`；已有有效记录按 `(seed, repeat)` 跳过。

**并行技巧：** SmolVLA 在 CLI 内强制 `workers=1`；要并行就按种子拆成多个进程，分卡运行，每个进程一个考试目录。

**规则专家**把 `--model` 设为 `expert`、加 `--policy expert`，不要传 `--device`/`--dataset-root`/部署参数；专家命令不接受这些覆盖项。

**附加检查**加 `--extra-checks`：prefilled 查预填保留，whole-row-lean 查取料列，2×10 查抓取批量，rotated-target 标“未覆盖”。

## 5. 配对判定

```bash
$PY -m a3_teacher judge pair \
  --parent <父考试 per_seed.jsonl 或 summary.json> \
  --child <候选 per_seed.jsonl 或 summary.json> \
  --output ~/data/runs/agent_loop/judgements/<编号>.json \
  --contract <合同路径>
```

**每种子 2 次时按种子级成功率聚合。** 判定先按 `(seed, repeat)` 去重，再算每个种子的成功率；`net_gain` 只累加目标任务的种子级差，四格按运行对展开。只有“该种子没有任何有效记录”才进 `invalid_*`。

**判定门槛：** 目标集至少 10 对有效回合，净增至少 2，回归族成功数不下降；不足 10 对只报“证据不足”。给 `--contract` 时，目标集、门槛和回归族从合同读取。

## 6. 部署审计

```bash
$PY -m a3_teacher deployment-audit \
  --model ~/data/checkpoints/a3-cookie-multi-left8-40k-v1-deploy \
  --dataset ~/data/datasets/a3-cookie-multi-tasks \
  --output ~/data/runs/agent_loop/audit/deployment_review_<日期>_server.md
```

DSH 的 Astra 预设按 `runs/agent_loop/audit/astra_task_card.md` 做一遍对话审计，保留会话与工具日志。

## 7. 训练视图与两步试训（本机已完成一次）

```bash
cd /mnt/d/AgentProject/AI305_Project_a3/a3_dual_arm_sim-main
PY=.venv/bin/python
$PY -m a3_teacher train-view \
  --dataset datasets/a3-cookie-multi-tasks \
  --view outputs/agent_loop/train_view_845_<日期> \
  --checkpoint models/a3-cookie-multi-left8-40k-v1-deploy

MUJOCO_GL=egl $PY -m a3_dual_arm_sim.cli train-smolvla \
  --root outputs/agent_loop/train_view_845_<日期> \
  --model models/a3-cookie-multi-left8-40k-v1-deploy \
  --steps 2 --batch-size 1 --num-workers 0 --save-freq 2 \
  --output outputs/agent_loop/smoke_view_2steps_<日期>
```

**服务器上的 A1 训练要在服务器重建训练视图**，不能沿用本机软链接；A1 的第一个检查点承担同一项统计量核对。

## 8. 测试

```bash
cd ~/projects/AgentProject/a3_teacher_loop
$PY -m unittest discover -s tests -v          # 69 个用例；系统 Python 也能跑
# 2026-12-09 第二批加入档案、失败池与接管测试，从 48 增至 69。
```

**已知与环境相关的失败：** `test_audit_video_frames` 依赖 LeRobot 的 `return_uint8` 参数；`2x10-tilted` 种子 13009 的 `scenario_attempt` 期望依赖随机数实现。两项都与本项目改动无关。
