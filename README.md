# AI305 期末项目 · CNN + FSM（V5）

本分支可直接复测，包含 CNN 权重、标定参数和从专家示范提取的动作及视觉模板。无需下载训练集、SmolVLA 或配置 API Key。仅从可信来源加载本项目的 pickle 模板。

## 助教快速复测

推荐 Linux、Python 3.12。在无显示器的 Ubuntu 机器上先安装系统库 `sudo apt-get install libosmesa6 libgl1 libglib2.0-0`。已下载分支 ZIP 的同学解压并进入含 evaluate.py 的目录，从第三行开始。

```bash
git clone --depth 1 --branch final/cnn-fsm https://github.com/GhostMFC/AI305_Project_a3.git ai305-v5
cd ai305-v5
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/Eter0109/a3_dual_arm_sim.git sim
git -C sim checkout 2c36be484fe4f3eb5abc1c73c03597a887ef68fd
python -m pip install -e ./sim numpy==2.2.6 mujoco==3.17.0 torch==2.10.0
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset BONUS_MODEL
python evaluate.py --quick --output smoke.csv
```

默认样例为 2×5 basic，seed 7990001。参考输出为 `success=1 score=10/10`。每次运行请指定新文件名，避免覆盖旧结果。重新打开终端后需重新激活环境并设置上述环境变量。

## 完整运行与复现统计

```bash
# 标准 course-v1 运行，保留每步渲染和原始步数上限
python evaluate.py --task 2x10 --profile advanced --seed 7990500 --output single.csv
# 按历史快速评测设置重跑 22 组 × 5 个种子
python evaluate.py --all --quick --output replay.csv
# 所有相同种子，全程渲染
python evaluate.py --all --output full.csv
```

`--all` 只读取 [逐回合记录](results/episodes.csv) 的 task、profile、seed 三列来创建仿真环境。单回合可选组合见 [22 组明细](results/summary.csv)。快速模式只渲染首帧，并在连续 60 步 HOLD 后提前结束。历史耗时合计约 3.9 小时，实际速度和物理仿真结果可能随机器而变。

## 结果与局限

以下为本组在 course-v1 上的快速评测，未使用课程隐藏测试集。完整成功要求评测器返回 success 且无安全终止。平均得分比例按每回合 score / max_score 再取平均。

| 独立种子分组 | 完整成功 | 成功率 |
| --- | ---: | ---: |
| 标准 2×5（三档） | 13/15 | 86.67% |
| 标准 2×10（三档） | 13/15 | 86.67% |
| 扩展场景 | 45/60 | 75.00% |
| Bonus | 15/20 | 75.00% |
| 合计 | 86/110 | 78.18% |

平均得分比例为 **89.00%**。例如 prefilled 的 7991801 虽新增得分 5/5，但原有饼干只保留了 4 块，未完整成功。两个 sparse 任务合计 2/10，rotated-target 为 2/5。每组仅 5 次，单组满分不足以证明稳定达到 90%。

[开发集](results/screening_episodes.csv) 上 V3、V4、V5 分别成功 54、53、56 次（各 66 次），据此选择 V5。开发集的 84.85% 不计入上表。

## 代码入口

在仓库根目录使用 `from cnn_fsm import make_policy`，工厂入口为 `cnn_fsm:make_policy`。本分支用于推理复测。

- [final_policy.py](cnn_fsm/final_policy.py) 根据首帧前视和左腕 RGB 判断布局，估计位置、匹配示范模板并修正轨迹。策略不使用测试种子或真实物体坐标。
- [arm.py](cnn_fsm/arm.py) 使用独立机械臂模型计算运动学。[policy.py](cnn_fsm/policy.py) 根据关节状态和动作阶段执行接近、闭合、抬升、搬运、释放及有限重试。右臂保持初始姿态。
- 首帧之后没有持续视觉重定位。初始定位或模板选择偏差可能延续到后续抓取，状态机无法保证每次都能恢复。
