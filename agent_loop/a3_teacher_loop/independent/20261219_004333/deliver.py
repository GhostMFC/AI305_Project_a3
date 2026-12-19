from pathlib import Path
import json,statistics as st
R=Path('/data/PROJECT/runs/independent/20261219_004333')
def read(n):return json.loads((R/n).read_text())
def rows(n):return [json.loads(x) for x in (R/n).read_text().splitlines()]
v=read('verification.json');m=read('manifest.json');a=read('raw_audit.json');tv=read('training_verified.json');assert read('fresh_notice.json')['exit_code']==0 and v['status']==tv['status']=='verified'
roles=['parent','midpoint','final'];data=[];tasks=['2x5','2x10'];ds=['basic','medium','advanced'];names=['父','中','终']
for role in roles:
 z={}
 for x in rows('screen_'+role+'.jsonl'):
  if not x['valid']:continue
  e=json.load(open(x['report']))['episodes'][0];key=(x['task'],x['profile'],x['seed']);assert key not in z and e['cookies_in_target']==x['cookies_in_target'] and e['success']==x['success'] and x['steps']<=1700 and x['inference_seed']==x['seed'];safe=int(x['safety_termination']);z[key]=(int(e['success'] and not safe),e['cookies_in_target'],safe)
 assert set(z)=={(t,d,s) for t in tasks for d in ds for s in range(10)};data.append(z)
L=[]
def add(s):L.append(s+'\n')
def table(s):add('\n|'+s+'|\n|'+'---|'*(s.count('|')+1))
def row(*x):add('|'+'|'.join(map(str,x))+'|')
add('# 独立 SmolVLA 权重继承训练与限定测试 · 20261219_004333\n\n**父模型完整成功 16/60，中点 2/60，终点 12/60。** 终点比父模型少成功 4 回合（−6.67 个百分点，相对减少 25%），两任务各少 2 回合，净差均来自 Basic。2×5 平均入盒从 5.367 升至 5.400，2×10 从 9.267 降至 8.967。中点至终点明显恢复，但终点未超过父模型的完整成功率。每组只有 10 个固定场景，不把差异归因于某个单独改动。\n\n## 同场景横向对比\n\n单元格依次为**完整成功数/回合数（成功率）· 平均入盒 ± 样本标准差 · 入盒比例 · 安全终止数**。官方 success 且未安全终止才算完整成功。按 10 或 20 块计算比例，保留原计数。')
table('任务|难度|父 043691|中 016430|终 032860');pairs=[]
for t,N in zip(tasks,[10,20]):
 for d in ds+['合计']:
  keys=sorted(k for k in data[0] if k[0]==t and d in (k[1],'合计'));n=len(keys);cells=[];G=[]
  for z in data:
   s,b,h=zip(*(z[k] for k in keys));G.append((s,b,h));cells.append(f'{sum(s)}/{n}（{sum(s)/n:.2%}）· {st.mean(b):.3f} ± {st.stdev(b):.3f} · {st.mean(b)/N:.2%} · {sum(h)}')
  row(t,d.title(),*cells)
  for i,j in [(0,1),(0,2),(1,2)]:
   delta=[[b-a for a,b in zip(u,w)] for u,w in zip(G[i],G[j])];s,b,h=delta;up=lambda x:sum(y>0 for y in x);down=lambda x:sum(y<0 for y in x)
   pairs.append([t,d.title(),names[i]+'→'+names[j],f'{up(s)}/{down(s)}',f'{100*st.mean(s):+.2f}',f'{st.mean(b):+.3f}',f'{100*st.mean(b)/N:+.2f}',f'{up(b)}/{down(b)}/{b.count(0)}',f'{sum(h):+d}'])
add('\n## 配对变化\n\n按任务、难度和环境 seed 配对，变化为后者减前者。成功增失和入盒升降分别统计。');table('任务|难度|配对|成功增/失|成功率差（百分点）|平均入盒差|比例差（百分点）|入盒升/降/平|安全终止差');[row(*p) for p in pairs]
add('\n## 离线冻结计划\n\n每模型 10 集各 8 起点，共 240 个预测块，使用原 noise seed 和完整 50×8 动作。以下按集宏平均，关节单位为弧度，夹爪为控制指令。终点 2×5 四项误差均低于父模型，2×10 均较高。\n');add('\n'.join(next(R.glob('RESULT_*.md')).read_text().splitlines()[72:86]).replace('arm_all','关节').replace('gripper','夹爪').replace('parent','父').replace('midpoint','中').replace('final','终'))
add('\n## 训练与双点验收\n\n从 043691 仅继承权重与处理器，AdamW、全跨度调度器、训练随机状态和采样状态从零建立。选集独立使用 123，其余基础种子 1141919，加载器 8141922。冻结 VLM，训练动作专家与投影，155 个张量及两组矩 FP32，Accelerator BF16 autocast、SDPA。三路 256×256、左臂 8D、原指令、连续 50 帧无填充，batch 16，workers 4。学习率 5e-5 → 5e-6。\n\n每集贡献 max(L−49,0)。两任务分别向上取整为 8979、23881 批，尾批 8、16。总计 32860 步，按总步数除以 2、40 向上取整得到中点 16430、预热 822。中点同进程继续，未恢复训练、未丢弃更新。双点均严格加载，处理器统计按位一致，已核验优化器、调度器、随机状态、精度与采样进度。逐批日志联合帧号与合法全集相等。')
for role in roles:add('\n- '+role+'：`'+v['models'][role]+'`')
table('任务|自然起点|实际消费|唯一|重复|遗漏');
for t in tasks:row(t,a['totals'][t],tv['task_samples'][t],a['totals'][t],0,0)
add('\n阶段按原动作夹爪 ≤0.36 闭合 c、≥0.37 释放 r；pick [c−32,c+1)，lift 至 c+21，transport 至 r−32，place 至 r+1，末次释放后 retreat，其余 normal。保留 tail_anchor。按任务、难度、来源、遍次最大余数分配，同余按阶段名字典序；partition_frame 洗牌，按批数均匀交错。');table('阶段|权重|自然|实际|自然占比|实际占比');actual=read('train/checkpoints/032860/sampling_progress.json')['phase_consumed'];assert actual==a['expected']
for k,n in a['natural'].items():
 b=sum(y for x,y in actual.items() if x.endswith('|'+k));assert b==n;row(k,1,n,b,f'{n/525752:.4%}',f'{b/525752:.4%}')
add('\n## 来源与抽样\n\n11 源共 2753 条原始记录，去重目录 2107 条，排除 4 条仅有计划的 2×10，合格 2103 条。依任务、难度依次从按完整路径及整数 ID 排序的优先池、补充池无放回抽取，非空全取也调用 sample。Improved 528，补充 240。384 条 2×10 均为四次各五块：363 条提起区间，21 条逐抓报告。真实混源加载、尾批、中点切片和原始动作复算通过。');E=m['selected_episodes'];table('来源号|完整路径|入选|帧数|合法起点')
def counts(g):return len(g),sum(x['length'] for x in g),sum(x['legal_starts'] for x in g)
for s in m['source_offsets']:
 i=s['source_index'];row(i,s['path'],*counts([x for x in E if x['source_index']==i]))
table('任务|难度|来源|条数|帧数|起点即消费')
for t in tasks:
 for d in ds:
  g=[x for x in E if x['task']==t and x['profile']==d];row(t,d,'合计',*counts(g))
  for i in sorted({x['source_index'] for x in g}):row(t,d,i,*counts([x for x in g if x['source_index']==i]))
add('\n## 协议、异常与资源\n\n老师 course-v1 默认配置，六组各 seed 0–9，推理及外观 seed 等于环境 seed。训练源、历史闭环保留及离线场景已隔离。三模型均本轮重测，单回合上限 1700，执行 50，Flow25，单 worker，最多三路并发，超时 4800 秒，严格 FP32 专家，关闭推理 autocast 与录像。共 184 次尝试、180 个有效、4 个无效、4 个补跑、0 缺失、0 超额。\n\n首次 CPU 准入因来源模块未同步停止，同步后同一选集通过。闭环初检复用环境连续重置，与实际每回合独立环境不同。父模型 2×10 Advanced seed 4 的位置差约 3.88 纳米，临时容差 1e−7 在 seed 9 仍失败。两次停止分别中断 Advanced 3、5 和 Basic 0、1，均仅补跑一次成功。最终按原配置逐场景新建环境，无渲染核实 60 个初态，撤销容差，按精确几何和重置配置复核全部回合。恢复准入时修正 reset_options 取值来源，未增加回合。原退出码 1 的记录保留，最终训练、双点验收、恢复评测、报告及最终监督退出码均为 0。\n\n训练物理卡 1；各阶段实时选显存足够且占用最低的卡，CUDA_VISIBLE_DEVICES 与 EGL 指向物理编号，程序使用 cuda:0。评测按启动顺序：'+ '；'.join(x['stage']+' → '+str(x['gpu']['index']) for x in rows('evaluation_gpu.jsonl') if x['gpu'])+'。')
add(f"\n训练 {v['training_seconds']:.2f} 秒，离线 {v['offline_seconds']:.2f} 秒，闭环 {v['screen_seconds']:.2f} 秒；评测并集 {v['evaluation_seconds']:.2f} 秒。累计 {86400-v['remaining_seconds']:.2f} 秒，剩余 {v['remaining_seconds']:.2f} 秒。资源排队和中断等待不计，评测未选到卡记录 {sum(not x['gpu'] for x in rows('evaluation_gpu.jsonl'))} 次。唯一 DSH 巡检 schedule-REF_1 每 30 分钟投递，末次 10:55:30；已核实进程退出，删除后任务列表为空。")
add('\n## 证据定位\n\n- 远端结果根 `'+str(R)+'`\n- 独立代码 `/home/USER/TEAM/projects/AgentProject/a3_teacher_loop/independent/20261219_004333`\n- 离线 `/data/PROJECT/runs/agent_loop/offline_heldout_20261212_180200/offline_plan_S1-A.json`\n- 结果根下 `manifest.json`、`panel_manifest.json`、`fresh_reset.json`、`freeze_report.json`、`raw_audit.json`、`sampling_check.json`、`train_contract.json`、`train/task_interleaving.jsonl`、`training_verified.json`、`train/training_receipt.json`、`screen/`、`screen_*.jsonl`、`offline_*.jsonl`、`evaluation_resources.jsonl`、`evaluation_gpu.jsonl`、`evaluation_exit_history.jsonl`、`interruption_054416/`、`interruption_060738/`、`fresh_notice.json`、`verification.json`。')
add('\n## 附录：逐场景原始入盒与完整成功（块数/成功标志）');table('任务|难度|seed|父|中|终')
for k in sorted(data[0]):row(*k,*[f'{z[k][1]}/{z[k][0]}' for z in data])
add('\n## 附录：完整训练选集（抽取顺序）');table('任务|难度|源号|数据集ID|来源内ID|联合ID|seed|帧数|起点|证据')
for x in E:row(*(x[k] for k in ('task','profile','source_index','dataset_episode_id','source_local_episode_id','global_episode','seed','length','legal_starts','evidence')))
with (R/'delivery_20261219_004333.md').open('x') as f:f.writelines(L)
print(len(E),len(pairs),len(L))
