"""实验合同：开跑前把“跟谁比、在哪考、怎么判”写死，之后只读。

完整性按你的规则用“文件大小 + 修改时间”登记，不使用哈希。
合同一旦登记，任何字段变化都必须新开编号；旧合同只读保留。
"""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import sys

SCHEMA_VERSION = 1
COURSE_PROTOCOL = 'course-v1'
COURSE_INSTRUCTION = 'Fill the target box.'
F1_TRAINING_KEYS = ('fp32_expert', 'accelerator_mixed_precision', 'save_freq', 'replay_shuffle')

# 训练数据已用过的种子段；合同里的任何评测分组都不能落进来。
# 2026-12-09 按 845 集逐回合附表重核：实际种子比 13 号文档写的宽，
# 50000 段到 50174、70000 段到 70344、80000 段到 80131、300000 段到 309924。
# 这里按整千段保守划界，宁可多保护，不放过潜在重叠。
TRAINING_SEED_RANGES = (
    (50000, 50999),      # 845 集 50000 段（实际 50000–50174）
    (70000, 70999),      # 845 集 70000 段（实际 70000–70344）
    (80000, 80999),      # 845 集 80000 段（实际 80000–80131）
    (300000, 309999),    # 845 集 300000 段（实际 300002–309924）
    (6000, 6199),        # 100 集单任务集（实际 6001–6101）
    (220000, 241999),    # 22 个正式训练源 formal_*（实际 220000–241010）
    (5000000, 7999999),  # formal_standard48 补充训练源（实际 5097402–7823959）
)
# 旧学生档案用过，不能当盲测。
EXCLUDED_SEEDS = (13000,)

# 课程 140 回合计划：标准 2×3 档各 10，12 个扩展各 5，4 个 Bonus 各 5。
FINAL_EXAM_PLAN_ID = 'course-140-v1'
_EXPANDED_TASKS = ('missing-columns', '2x10-missing-columns',
                   'partial-gaps', '2x10-partial-gaps',
                   'cross-column', '2x10-cross-column',
                   'sparse-exact-ten', '2x10-sparse-exact-twenty',
                   'tilted', '2x10-tilted',
                   'whole-row-lean', '2x10-whole-row-lean')
_BONUS_TASKS = ('prefilled', 'two-boxes', 'rotated-target', 'variable-prefill')


def final_exam_schedule():
    """展开 22 个任务与档位组合，合计 140 回合。"""
    rows = [{'id': f'{task}@{profile}', 'task': task, 'profile': profile,
             'group': 'standard', 'episodes': 10}
            for task in ('2x5', '2x10')
            for profile in ('basic', 'medium', 'advanced')]
    rows += [{'id': task, 'task': task, 'profile': 'basic',
              'group': 'expanded', 'episodes': 5} for task in _EXPANDED_TASKS]
    rows += [{'id': task, 'task': task, 'profile': 'basic',
              'group': 'bonus', 'episodes': 5} for task in _BONUS_TASKS]
    return rows


def environment_record():
    """合同里的环境快照：只记日期时间与导入路径，不使用哈希。"""
    return {'registered_at': now_text(), 'python': platform.python_version(),
            'platform': platform.platform(), 'executable': sys.executable,
            'cwd': os.getcwd(), 'render': os.environ.get('MUJOCO_GL', 'default'),
            'note': '实际导入路径与依赖检查在 exam_started 与部署审计里登记'}


DEFAULT_GROUPS = {
    'development': (22000, 22019),
    'confirmation': (22100, 22139),
    'failure_pool': (24000, 24999),
    'stage_b_collection': (40000, 49999),
}
# 课程最终考试默认用 0–9；开发/确认/失败池不能占用，否则最终考试被提前看过。
FINAL_EXAM_SEED_RANGE = (0, 9)
# 正式评测口径：同一环境种子重复 2 次，降低单次运行的偶然性。
DEFAULT_REPEATS = 2


class ContractError(Exception):
    """合同不合法或已被修改。"""


def now_text():
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def _atomic_write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def file_record(path, base):
    """登记一个文件的大小与修改时间；路径相对 base 保存，便于迁移后核对。"""
    path = Path(path)
    stat = path.stat()
    return {'path': str(path.relative_to(base)).replace('\\', '/'),
            'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def model_registry(model_dir):
    """登记权重目录里所有文件，用于开跑前确认“考的就是合同写的那个模型”。"""
    model_dir = Path(model_dir).resolve()
    files = [file_record(path, model_dir)
             for path in sorted(model_dir.rglob('*')) if path.is_file()]
    manifest = model_dir / 'a3_inference_manifest.json'
    version = None
    if manifest.is_file():
        version = json.loads(manifest.read_text(encoding='utf-8')).get('repo_id')
    return {'name': model_dir.name, 'path': str(model_dir), 'version': version,
            'files': files}


def verify_registry(registry):
    """返回不一致项；空列表表示大小和修改时间全部对得上。"""
    base = Path(registry['path'])
    problems = []
    for record in registry['files']:
        path = base / record['path']
        if not path.is_file():
            problems.append(f'缺少文件: {record["path"]}')
            continue
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (record['size'], record['mtime_ns']):
            problems.append(f'文件已变化: {record["path"]}')
    return problems


def _check_groups(groups):
    names = list(groups)
    ranges = {}
    for name in names:
        value = groups[name]
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or not all(isinstance(v, int) for v in value)):
            raise ContractError(f'种子分组 {name} 必须写成 [起, 止] 两个整数')
        start, end = value
        if start > end:
            raise ContractError(f'种子分组 {name} 起点大于终点')
        ranges[name] = (start, end)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            a, b = ranges[left], ranges[right]
            if a[0] <= b[1] and b[0] <= a[1]:
                raise ContractError(f'种子分组重叠: {left} 与 {right}')
    for name, (start, end) in ranges.items():
        for low, high in TRAINING_SEED_RANGES:
            if start <= high and low <= end:
                raise ContractError(f'种子分组 {name} 与训练数据种子重叠')
        for seed in EXCLUDED_SEEDS:
            if start <= seed <= end:
                raise ContractError(f'种子分组 {name} 含已用过种子 {seed}')
        low, high = FINAL_EXAM_SEED_RANGE
        if start <= high and low <= end:
            raise ContractError(f'种子分组 {name} 占用了最终考试种子 0–9')
    return ranges


def validate_contract(contract):
    if contract.get('schema_version') != SCHEMA_VERSION:
        raise ContractError('合同版本不符')
    for key in ('contract_id', 'created_at', 'purpose', 'parent', 'deployment',
                'seeds', 'budget', 'criteria', 'normalization', 'training'):
        if key not in contract:
            raise ContractError(f'合同缺少字段: {key}')
    if contract.get('protocol') != COURSE_PROTOCOL:
        raise ContractError('协议必须是 course-v1')
    if contract.get('instruction') != COURSE_INSTRUCTION:
        raise ContractError(f'指令必须是 {COURSE_INSTRUCTION!r}')
    deployment = contract['deployment']
    for key in ('n_action_steps', 'num_steps'):
        if not isinstance(deployment.get(key), int) or deployment[key] <= 0:
            raise ContractError(f'部署参数 {key} 必须是正整数')
    policy = deployment.get('inference_seed_policy', 'fixed')
    if policy not in ('episode_seed', 'fixed'):
        raise ContractError('推理种子口径只能是 episode_seed 或 fixed')
    if policy == 'fixed' and (not isinstance(deployment.get('inference_seed'), int)
                              or deployment['inference_seed'] <= 0):
        raise ContractError('固定推理种子必须是正整数')
    if deployment['n_action_steps'] != 50 or deployment['num_steps'] != 25:
        # 允许零训练候选改这两个数，但基线合同本身必须从父权重自带值出发。
        if not contract.get('candidate_of'):
            raise ContractError('基线部署参数应为动作步数 50、推理步数 25；'
                                '改参数请用 candidate_of 合同')
    if deployment.get('use_ema') is not False:
        raise ContractError('部署后处理不使用 EMA，合同应登记 use_ema=false')
    _check_groups(contract['seeds']['groups'])
    # 正式预算固定；旧合同如果已经是 6000/12000 仍可读，改成别的数会被拒绝。
    if int(contract['budget'].get('2x5', 0)) != 6000:
        raise ContractError('2×5 正式预算必须是 6000 步')
    if int(contract['budget'].get('2x10', 0)) != 12000:
        raise ContractError('2×10 正式预算必须是 12000 步')
    development_screen = contract['budget'].get('development_screen')
    if development_screen is not None and int(development_screen) != 6000:
        raise ContractError('开发筛查预算必须是 6000 步')
    final_exam = contract['seeds'].get('final_exam') or {}
    schedule = final_exam.get('schedule')
    if schedule is not None:
        episodes = sum(int(row.get('episodes', 0)) for row in schedule)
        if len(schedule) != 22 or episodes != 140:
            raise ContractError(f'最终考试计划必须是 22 个组合、140 回合，实际 '
                                f'{len(schedule)} 个组合、{episodes} 回合')
    evaluation = contract.get('evaluation')
    if evaluation is not None:
        if evaluation.get('task') not in ('2x5', '2x10'):
            raise ContractError('评测任务只能是 2x5 或 2x10')
        if evaluation.get('profile') not in ('basic', 'medium', 'advanced'):
            raise ContractError('评测档位只能是 basic/medium/advanced')
        if int(evaluation.get('repeats', 0)) != DEFAULT_REPEATS:
            raise ContractError(f'正式口径每种子重复 {DEFAULT_REPEATS} 次')
    parent = contract['parent']
    if not Path(parent['path']).is_dir():
        raise ContractError(f'父模型目录不存在: {parent["path"]}')
    examined = contract.get('examined_model')
    if examined is not None:
        if not Path(examined['path']).is_dir():
            raise ContractError(f'被考模型目录不存在: {examined["path"]}')
        if not contract.get('candidate_of'):
            if Path(examined['path']).resolve() != Path(parent['path']).resolve():
                raise ContractError('基线合同的 examined_model 必须等于 parent；'
                                    '候选合同请写 candidate_of')
    if 'stage' in contract:
        validate_course_training(contract)
    return contract


def validate_course_training(contract):
    """课程作业必须冻结数据、回放和训练区间；历史合同仍按原规则读取。"""
    stage = contract.get('stage')
    if stage not in ('S1-A', 'S1-B', 'S2', 'S3', 'S4'):
        raise ContractError('课程阶段必须是 S1-A/S1-B/S2/S3/S4')
    if 'engineering_scope' in contract:
        scope = contract['engineering_scope']
        expected = {'official': False, 'total_updates': 100,
                    'evaluation_episodes': 1, 'evaluation_max_steps': 50}
        if (scope != expected or stage != 'S1-A'
                or contract.get('training', {}).get('steps') != 100
                or contract.get('training', {}).get('interval_steps') != 50):
            raise ContractError('工程冒烟仅允许S1-A总100步、每段50步和单回合50步评测')
    if 'callback_of' in contract:
        if not isinstance(contract.get('callback_of'), str) or contract.get('callback_index') != 1:
            raise ContractError('同阶段回调必须绑定 callback_of 且 callback_index=1')
        if not isinstance(contract.get('changed_factor'), str) or not contract['changed_factor']:
            raise ContractError('同阶段回调必须声明唯一 changed_factor')
    for key in ('node_id', 'data_manifest'):
        if not isinstance(contract.get(key), str) or not contract[key]:
            raise ContractError(f'课程合同缺少 {key}')
    if (Path(contract['node_id']).name != contract['node_id']
            or contract['node_id'] in ('.', '..')
            or any(c in contract['node_id'] for c in '/\\')):
        raise ContractError('node_id 必须是单个目录名')
    training = contract['training']
    if 'phase_weights' in training:
        from .phase_config_20261215_2327 import phase_weights
        try:
            if training['phase_weights'] is None:
                raise ValueError('phase_weights 不可为空')
            phase_weights(training['phase_weights'])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    for key in ('steps', 'batch_size', 'decay_steps'):
        if type(training.get(key)) is not int or training[key] <= 0:
            raise ContractError(f'training.{key} 必须是正整数')
    for key in ('seed', 'warmup_steps'):
        if type(training.get(key)) is not int or training[key] < 0:
            raise ContractError(f'training.{key} 必须是非负整数')
    for key in ('lr', 'decay_lr'):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ContractError(f'training.{key} 必须是有限正数')
    allowed = (0.0,) if stage == 'S1-A' else ((0.8, 0.9) if stage == 'S4' else (0.5, 0.65))
    if training.get('replay_ratio') not in allowed:
        raise ContractError(f'{stage} 回放比例必须是 {allowed}')
    if isinstance(training.get('replay_ratio'), bool):
        raise ContractError('回放比例不能使用布尔值')
    if not isinstance(training.get('initial_checkpoint'), str) or not training['initial_checkpoint']:
        raise ContractError('课程合同必须指定 initial_checkpoint')
    hours = contract['budget'].get('wall_hours')
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0:
        raise ContractError('节点 wall_hours 必须是有限正数')
    if training['warmup_steps'] > training['decay_steps']:
        raise ContractError('预热步数不能超过衰减终点')
    if 'workers' in training and (type(training['workers']) is not int or training['workers'] < 0):
        raise ContractError('数据加载 workers 必须是非负整数')
    if training.get('attention_value', '0') not in ('0', '1'):
        raise ContractError('attention_value 必须是字符串 0 或 1')
    if 'fp32_expert' in training and type(training['fp32_expert']) is not bool:
        raise ContractError('training.fp32_expert 必须是布尔值')
    if ('accelerator_mixed_precision' in training
            and training['accelerator_mixed_precision'] not in ('no', 'bf16')):
        raise ContractError('training.accelerator_mixed_precision 必须为 no 或 bf16')
    if training.get('fp32_expert') and 'accelerator_mixed_precision' not in training:
        raise ContractError('FP32 专家要求显式指定 accelerator_mixed_precision')
    if 'save_freq' in training and (type(training['save_freq']) is not int or training['save_freq'] <= 0):
        raise ContractError('training.save_freq 必须为正整数')
    if 'interval_steps' in training:
        interval = training['interval_steps']
        if (type(interval) is not int or not 0 < interval <= training['steps']
                or interval != training.get('save_freq') or training['steps'] % interval):
            raise ContractError('interval_steps 必须与保存间隔一致且整除总步数')
    if 'replay_shuffle' in training and training['replay_shuffle'] not in ('episode_block', 'partition_frame'):
        raise ContractError('training.replay_shuffle 必须为 episode_block 或 partition_frame')
    record = contract.get('data_manifest_record')
    if record:
        path = Path(contract['data_manifest'])
        if (not path.is_file() or (path.stat().st_size, path.stat().st_mtime_ns)
                != (record['size'], record['mtime_ns'])):
            raise ContractError('数据 manifest 已变化，必须重新冻结合同')
    initial = contract.get('initial_checkpoint_registry')
    if initial and verify_registry(initial):
        raise ContractError('初始检查点已变化，必须重新冻结合同')
    return contract


def build_contract(*, purpose, parent_dir, contract_id=None, groups=None,
                   deployment=None, budget=None, criteria=None, training=None,
                   candidate_of=None, examined_model=None, task='2x5',
                   profile='basic', repeats=DEFAULT_REPEATS):
    """按第一批默认口径生成合同。

    parent 是“等待微调的初始权重”，也是比较基线；examined_model 是本次被考的
    模型，默认为 parent。阶段 A 的训练候选把 examined_model 指向候选检查点，
    parent 仍指向初始权重。
    """
    parent = model_registry(parent_dir)
    examined = model_registry(examined_model) if examined_model else parent
    task_key = f'{task}/{profile}'
    contract = {
        'schema_version': SCHEMA_VERSION,
        'contract_id': contract_id or 'pending',
        'created_at': now_text(),
        'purpose': purpose,
        'code_snapshot': {'registered_at': now_text(),
                          'rule': '按日期时间登记施工快照，不使用哈希'},
        'environment': environment_record(),
        'parent': parent,
        'examined_model': examined,
        'protocol': COURSE_PROTOCOL,
        'instruction': COURSE_INSTRUCTION,
        'evaluation': {'task': task, 'profile': profile, 'repeats': repeats},
        'deployment': {
            'n_action_steps': 50, 'num_steps': 25,
            # 默认按回合种子派生推理种子：可复现，且不同回合看到不同噪声轨迹。
            'inference_seed_policy': 'episode_seed',
            'inference_seed': 20261209, 'device': 'cuda',
            'control_hz': 20, 'use_ema': False,
        },
        'seeds': {
            'groups': {name: list(value)
                       for name, value in (groups or DEFAULT_GROUPS).items()},
            'final_exam': {
                'policy': 'course_default',
                'plan_id': FINAL_EXAM_PLAN_ID,
                'standard_tasks': {'2x5': [0, 9], '2x10': [0, 9]},
                'expanded_tasks': [0, 4],
                'total_episodes': 140,
                'schedule': final_exam_schedule(),
                'guide_final_reserved': [23000, 23019],
                'guide_final_note': '老师指南的最终种子段保留为非课程确认集；'
                                    '当前最终考试用课程默认 0–9',
            },
        },
        'budget': {'2x5': 6000, '2x10': 12000, 'development_screen': 6000},
        'criteria': {
            'min_pairs': 10, 'min_net_gain': 2,
            'target_tasks': [task_key],
            'regression_families': [
                {'name': task_key, 'tasks': [task_key], 'min_pairs': 5},
            ],
        },
        'normalization': {
            'mode': 'parent',
            'source': 'policy_preprocessor_step_5_normalizer_processor.safetensors',
            'note': '所有候选沿用父权重，动作和状态的均值、标准差逐位相同',
        },
        'training': {
            'lr': 5e-5, 'warmup_steps': 500, 'decay_lr': 5e-6,
            'batch_size': 32, 'freeze': '只训动作专家和状态投影',
            'attention_env': 'A3_SMOLVLA_SDPA',
            'attention_value': '0',
        },
        'resources': {'gpu_hours': None, 'sim_steps': None,
                      'model_cost': None, 'disk_bytes': None},
    }
    if deployment:
        contract['deployment'].update(deployment)
    if budget:
        contract['budget'].update(budget)
    if criteria:
        contract['criteria'] = criteria
    if training:
        contract['training'].update(training)
    if candidate_of:
        contract['candidate_of'] = candidate_of
    return validate_contract(contract)


def create_contract(root, contract):
    """生成编号、写盘并登记大小与修改时间；文件随后设为只读。"""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    index = 1
    while True:
        contract_id = f'{stamp}_{index:03d}'
        path = root / f'{contract_id}.json'
        if not path.exists():
            break
        index += 1
    contract = dict(contract)
    contract['contract_id'] = contract_id
    if 'stage' in contract:
        manifest_path = Path(contract['data_manifest']).resolve()
        contract['data_manifest'] = str(manifest_path)
        contract['data_manifest_record'] = file_record(manifest_path, manifest_path.parent)
        initial = Path(contract['training']['initial_checkpoint']).resolve()
        if not initial.is_dir():
            raise ContractError(f'初始检查点目录不存在: {initial}')
        from .phase_config_20261215_2327 import phase_weights
        contract['training'] = dict(contract['training'], initial_checkpoint=str(initial))
        if not (contract.get('rollback_of') or contract.get('callback_of')):
            contract['training'].setdefault('phase_weights', phase_weights())
        contract['initial_checkpoint_registry'] = model_registry(initial)
    validate_contract(contract)
    _atomic_write(path, contract)
    stat = path.stat()
    registration = {'contract_id': contract_id, 'registered_at': now_text(),
                    'path': path.name, 'size': stat.st_size,
                    'mtime_ns': stat.st_mtime_ns}
    _atomic_write(root / f'{contract_id}.registration.json', registration)
    try:
        os.chmod(path, 0o444)
    except OSError:
        pass
    return path, contract


def load_contract(path, *, verify_model=True):
    path = Path(path).resolve()
    registration_path = path.with_name(path.stem + '.registration.json')
    if not registration_path.is_file():
        raise ContractError('合同没有登记文件，不能确认是否被修改')
    registration = json.loads(registration_path.read_text(encoding='utf-8'))
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (registration['size'],
                                            registration['mtime_ns']):
        raise ContractError('合同已被修改；任何条件变化都必须新开编号')
    contract = json.loads(path.read_text(encoding='utf-8'))
    validate_contract(contract)
    if verify_model:
        problems = verify_registry(contract['parent'])
        if problems:
            raise ContractError('父模型与合同登记不一致: ' + '; '.join(problems))
        examined = contract.get('examined_model')
        if examined is not None and Path(examined['path']) != Path(contract['parent']['path']):
            problems = verify_registry(examined)
            if problems:
                raise ContractError('被考模型与合同登记不一致: ' + '; '.join(problems))
    return contract


def seed_list(contract, group):
    start, end = contract['seeds']['groups'][group]
    return list(range(start, end + 1))
