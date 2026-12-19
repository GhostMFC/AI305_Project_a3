"""考试包装：逐个种子调用老师的单项评测命令，支持中断续跑和无效回合补跑。

记录分成两类：
- 有效失败：模型正常跑满预算但没完成，这是成绩。
- 无效回合：加载失败、缺图、进程崩溃，不算失败，按合同补跑。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import judge
from .exam_usage import ExamUsage

COURSE_INSTRUCTION = 'Fill the target box.'


def _now():
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def _append_jsonl(path, row):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f'{path} 第 {number} 行损坏: {error}') from None
    return rows


def strict_check_model(model, policy=None, device='cpu'):
    """用与课程插件相同的结构严格加载一次权重，返回可写进账本的证据。

    这里只检查权重键是否完整，不跑仿真。SmolVLA 以外的策略暂时记为“未检查”，
    不冒充通过；真正的课程评测仍由老师 CLI 执行。
    """
    if policy == 'expert' or str(model) == 'expert':
        return {'checked': False, 'ok': None, 'reason': 'expert 没有权重'}
    model_dir = Path(model)
    config_path = model_dir / 'config.json'
    if not config_path.is_file():
        return {'checked': True, 'ok': False, 'reason': '没有 config.json'}
    try:
        config = json.loads(config_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as error:
        return {'checked': False, 'ok': None, 'reason': f'config.json 损坏: {error}'}
    if config.get('type') != 'smolvla':
        return {'checked': False, 'ok': None,
                'reason': f'暂不检查 {config.get("type")!r} 的严格加载'}
    weights = model_dir / 'model.safetensors'
    if not weights.is_file():
        return {'checked': True, 'ok': False, 'reason': '缺少 model.safetensors'}
    try:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors.torch import load_model
        cfg = PreTrainedConfig.from_pretrained(str(model_dir))
        cfg.use_amp = False
        precision = None
        if _marked_model(model, policy or f'smolvla:{model}'):
            from .training_precision import load_fp32_policy, weight_precision
            net = load_fp32_policy(SmolVLAPolicy, model_dir, config=cfg, device='cpu',
                                   require_fp32=True)
            precision = weight_precision(net)
        else:
            net = SmolVLAPolicy(cfg)
            load_model(net, str(weights), strict=True, device='cpu')
        stat = weights.stat()
        result = {'checked': True, 'ok': True, 'type': 'smolvla',
                  'weights_size': stat.st_size, 'weights_mtime_ns': stat.st_mtime_ns}
        if precision is not None:
            result['weight_precision'] = precision
        return result
    except Exception as error:  # 加载失败必须留下原因，不能静默进入评测
        return {'checked': True, 'ok': False, 'type': 'smolvla',
                'error': f'{type(error).__name__}: {error}'}


@dataclass
class ExamSpec:
    exam_id: str
    model: str
    task: str
    profile: str
    seeds: list[int]
    max_steps: int
    output_root: Path
    repo_root: Path
    python: str
    dataset_root: str
    n_action_steps: int = 50
    num_steps: int = 25
    # 整数表示固定种子；'episode_seed' 表示每个回合用自己的环境种子。
    inference_seed: int | str = 'episode_seed'
    device: str = 'cuda'
    render: str = 'egl'
    gpu: str | None = None
    budget_label: str = 'course-v1'
    retries: int = 1
    repeats: int = 1
    extra_checks: bool = False
    timeout_seconds: int | None = None
    policy: str | None = None  # 规则专家填 expert；默认按 model 走 smolvla
    contract_id: str | None = None
    node_id: str | None = None
    strict_check: bool = False  # 直接调用时默认关闭；CLI 默认打开
    diagnostic_mode: str | None = None  # None 保留旧目录与核验行为
    diagnostic_selection: tuple[tuple[int, int], ...] = ()  # (环境种子, 从 1 起的重复序号)

    @property
    def task_key(self):
        return f'{self.task}/{self.profile}'


def _inference_seed_for(spec: ExamSpec, seed: int, repeat: int):
    """重复运行时换推理种子，环境种子保持不变。"""
    if spec.inference_seed is None:
        return None
    if spec.inference_seed == 'episode_seed':
        return seed + (repeat - 1) * 1000000
    return int(spec.inference_seed) + (repeat - 1)


def _diagnostic_config(spec):
    mode = spec.diagnostic_mode
    if mode not in (None, 'off', 'all', 'selected'):
        raise ValueError('diagnostic_mode 必须为 off、all 或 selected')
    selection = [tuple(pair) for pair in spec.diagnostic_selection]
    allowed = {(seed, repeat) for seed in spec.seeds for repeat in range(1, spec.repeats + 1)}
    if (bool(selection) != (mode == 'selected') or len(selection) != len(set(selection))
            or not set(selection) <= allowed):
        raise ValueError('selected 模式要求唯一且属于本次考试的 (seed, repeat)')
    return {'mode': mode, 'selection': [list(pair) for pair in sorted(selection)]}


def _record_diagnostic(spec, seed, repeat):
    return (spec.diagnostic_mode in (None, 'all') or
            (spec.diagnostic_mode == 'selected' and
             (seed, repeat) in map(tuple, spec.diagnostic_selection)))


def _marked_model(model, policy):
    return (policy == f'smolvla:{model}'
            and (Path(model) / 'a3_training_precision.json').exists())


def build_command(spec: ExamSpec, seed: int, report_path: Path,
                  diagnostic_dir: Path, repeat: int = 1) -> list[str]:
    policy = spec.policy or f'smolvla:{spec.model}'
    command = [spec.python, '-m', 'a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli']
    if _marked_model(spec.model, policy):
        checkpoint = str(Path(spec.model).resolve())
        policy = f'smolvla:{checkpoint}'
        command = [spec.python, '-m', 'a3_teacher.training_precision',
                   '--checkpoint', checkpoint, '--']
    command += [
        '--policy', policy,
        '--task', spec.task, '--profile', spec.profile,
        '--protocol', 'course-v1',
        '--episodes', '1', '--seed-start', str(seed),
        '--max-steps', str(spec.max_steps),
        '--workers', '1',
        '--output', str(report_path),
    ]
    if _record_diagnostic(spec, seed, repeat):
        command += ['--diagnostic-dir', str(diagnostic_dir)]
    # 设备、数据集与部署参数只对学习策略有意义；
    # 老师命令行把任何覆盖项都判为非法，规则专家不能带这些参数。
    if policy.startswith(('smolvla:', 'act:', 'pi05:')):
        command += ['--device', spec.device, '--dataset-root', spec.dataset_root,
                    '--n-action-steps', str(spec.n_action_steps),
                    '--num-steps', str(spec.num_steps)]
        inference_seed = _inference_seed_for(spec, seed, repeat)
        if inference_seed is not None:
            command += ['--inference-seed', str(inference_seed)]
    return command


def _classify(returncode, report_path, seed, log_tail, max_steps):
    """返回 (valid, episode, reason, safety_termination)。"""
    if returncode != 0:
        return False, None, f'进程退出码 {returncode}: {log_tail}', False
    if not report_path.is_file():
        return False, None, '没有生成评测报告', False
    try:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        matching = [row for row in report['episodes'] if row.get('seed') == seed]
        if len(matching) != 1:
            return False, None, '报告里没有唯一对应的种子回合', False
        episode = matching[0]
        steps = episode['steps']
        if (type(steps) is not int or not 0 <= steps <= max_steps
                or type(episode.get('success')) is not bool
                or type(episode.get('cookies_in_target', 0)) is not int):
            raise ValueError('步数、成功或入盒数格式无效')
        wall_seconds = float(episode.get('wall_seconds', 0.0))
        if not 0 <= wall_seconds < float('inf'):
            raise ValueError('耗时无效')
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return False, None, f'评测报告损坏: {error}', False
    safety_termination = bool(episode.get('safety_termination')
                             or episode.get('safety_reason')
                             or episode.get('failure_reason') == 'environment_safety_terminated')
    if safety_termination:
        return True, episode, None, True
    if episode.get('success') and steps <= 0:
        return False, episode, '成功报告步数无效', False
    if episode.get('success'):
        return True, episode, None, False
    if steps >= int(max_steps):
        return True, episode, None, False
    return False, episode, f'异常提前结束（{steps}/{max_steps} 步）', False


def _diagnostic_error(root, seed, episode):
    """检查老师写完的诊断材料，不做整段录像解码。"""
    directory = root / f'seed_{seed}'
    try:
        manifest, result, summary = [json.loads(path.read_text(encoding='utf-8')) for path in (
            root / 'manifest.json', directory / 'result.json',
            directory / 'success_diagnostics.json')]
        if (not isinstance(manifest, dict) or not isinstance(result, dict)
                or not isinstance(summary, dict)
                or any(result.get(key) != episode.get(key)
                       for key in ('seed', 'steps', 'success', 'cookies_in_target'))
                or summary.get('steps') != episode.get('steps')):
            return '诊断结果与评测报告不一致'
        for name in ('trace.jsonl', 'front.mp4', 'left_wrist.mp4', 'right_wrist.mp4'):
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                return f'缺少或为空的诊断文件: {name}'
    except (OSError, ValueError) as error:
        return f'诊断文件不完整: {error}'
    return None


def _attempt_paths(exam_dir, spec, seed, repeat, attempt):
    seed_dir = exam_dir / (f'seed_{seed}' if repeat == 1 else f'seed_{seed}_repeat{repeat}')
    diagnostic = 'diagnostic' if spec.diagnostic_mode is None else f'diagnostic_attempt{attempt}'
    return (seed_dir / f'benchmark_attempt{attempt}.json',
            seed_dir / f'log_attempt{attempt}.txt', seed_dir / diagnostic)


def _next_attempt(exam_dir, spec, seed, repeat, rows):
    attempt = 1 + max((int(row.get('attempt', 1)) for row in rows
                       if _row_key(row) == (seed, repeat)), default=0)
    while any(path.exists() for path in _attempt_paths(exam_dir, spec, seed, repeat, attempt)
              if spec.diagnostic_mode is not None or path.name != 'diagnostic'):
        attempt += 1
    return attempt


def _wait_for_exam(process, timeout, usage, token):
    if usage is None:
        return process.wait(timeout=timeout)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        try:
            return process.wait(timeout=max(0, min(30, remaining)))
        except subprocess.TimeoutExpired:
            if remaining <= 30:
                raise
            # wait 超时证明评测尚在运行，保留此时刻供崩溃恢复使用。
            usage.heartbeat(token, observed_at=_now())


def _run_one(spec: ExamSpec, seed: int, attempt: int, repeat: int = 1, usage=None):
    exam_dir = Path(spec.output_root).resolve()
    # 第一次重复沿用原来的 seed_<种子> 目录，第二次起加后缀，旧产物仍可读。
    report_path, log_path, diagnostic_dir = _attempt_paths(exam_dir, spec, seed, repeat, attempt)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_command(spec, seed, report_path, diagnostic_dir, repeat)

    environment = os.environ.copy()
    if command[2] == 'a3_teacher.training_precision':
        paths = [str(Path(__file__).resolve().parents[1])]
        if environment.get('PYTHONPATH'):
            paths.append(environment['PYTHONPATH'])
        environment['PYTHONPATH'] = os.pathsep.join(paths)
    environment['MUJOCO_GL'] = spec.render
    if spec.gpu:
        environment['CUDA_VISIBLE_DEVICES'] = str(spec.gpu)

    timeout = spec.timeout_seconds or int(spec.max_steps * 2.0 + 1800)
    started = _now()
    with log_path.open('x', encoding='utf-8') as log:
        if report_path.exists() or (spec.diagnostic_mode is not None and diagnostic_dir.exists()):
            raise FileExistsError('已有同次评测产物，拒绝覆盖')
        if spec.diagnostic_mode is None and diagnostic_dir.exists():
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            diagnostic_dir.rename(log_path.parent / f'diagnostic_invalid_{stamp}')
        usage_token = usage.start(seed, repeat, attempt, started_at=started) if usage else None
        log.write(' '.join(command) + '\n\n')
        log.flush()
        process = None
        try:
            process = subprocess.Popen(command, cwd=spec.repo_root, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            if usage:
                usage.bind_process(usage_token, process.pid)
            try:
                returncode = _wait_for_exam(process, timeout, usage, usage_token)
                timed_out = False
            except subprocess.TimeoutExpired:
                returncode, timed_out = None, True
                process.kill()
                process.wait()
        except OSError as error:
            returncode, timed_out = None, False
            log.write(f'\nexam subprocess error: {error!r}\n')
    finished = _now()
    if usage and usage_token:
        usage.finish(usage_token, finished_at=finished,
                     outcome='timeout' if timed_out else ('exit_0' if returncode == 0 else 'exit_nonzero'))
    text = log_path.read_text(encoding='utf-8', errors='replace')
    tail = text[-800:]
    precision = None
    if command[2] == 'a3_teacher.training_precision':
        for line in text.splitlines():
            if line.startswith('{"evaluation_precision":'):
                try:
                    precision = json.loads(line)['evaluation_precision']
                except (ValueError, KeyError):
                    continue
    if timed_out:
        valid, episode, reason, safety_termination = False, None, f'超过 {timeout} 秒未结束', False
    else:
        valid, episode, reason, safety_termination = _classify(
            returncode, report_path, seed, tail, spec.max_steps)

    recording = _record_diagnostic(spec, seed, repeat)
    if valid and command[2] == 'a3_teacher.training_precision' and (
            not isinstance(precision, dict) or precision.get('autocast') != 'no'):
        valid, reason = False, '缺少实际评测精度证据'
    if spec.diagnostic_mode is not None and valid:
        reason = (_diagnostic_error(diagnostic_dir, seed, episode) if recording else
                  '关闭录像却生成诊断目录' if diagnostic_dir.exists() else None)
        valid = reason is None
    record = {
        'seed': seed, 'repeat': repeat, 'attempt': attempt, 'valid': valid,
        'validity_reason': reason, 'safety_termination': safety_termination,
        'task': spec.task, 'profile': spec.profile, 'task_key': spec.task_key,
        'prompt': COURSE_INSTRUCTION,
        'adapter': command[command.index('--policy') + 1] if '--policy' in command else spec.policy,
        'gpu': spec.gpu, 'render': spec.render, 'device': spec.device,
        'n_action_steps': spec.n_action_steps, 'num_steps': spec.num_steps,
        **judge.episode_metrics(spec.task, episode, safety_termination),
        'max_steps': spec.max_steps,
        'checkpoint': spec.model,
        'cookies_in_target': int(episode.get('cookies_in_target', 0)) if episode else None,
        'steps': int(episode.get('steps', 0)) if episode else None,
        'wall_seconds': float(episode.get('wall_seconds', 0.0)) if episode else None,
        'failure_reason': episode.get('failure_reason') if episode else reason,
        'phase': episode.get('phase') if episode else None,
        'inference_seed': _inference_seed_for(spec, seed, repeat),
        'diagnostic_dir': str(diagnostic_dir.relative_to(exam_dir))
        if diagnostic_dir.exists() else None,
        'report': str(report_path.relative_to(exam_dir)) if report_path.exists() else None,
        'log': str(log_path.relative_to(exam_dir)),
        'command': command, 'started_at': started, 'finished_at': finished,
    }
    if spec.diagnostic_mode is not None:
        record.update(diagnostic_recorded=recording, diagnostic_mode=spec.diagnostic_mode)
    if precision is not None:
        record['evaluation_precision'] = precision
    return record


def _row_key(row):
    """有效记录按 (环境种子, 重复序号) 区分；旧记录没有 repeat 时视为第 1 次。"""
    return int(row['seed']), int(row.get('repeat', 1))


def _reconcile_seed_ledger(rows, ledger, exam_id):
    """一致记录不重跑；per-seed 单边完整证据补账，其余不一致阻断复核。"""
    if ledger is None:
        return
    recorded = {(int(row['seed']), int(row.get('repeat', 1)), int(row['attempt'])): row
                for row in rows if row.get('exam_id') == exam_id
                and 'seed' in row and 'attempt' in row}
    events = {(int(row['seed']), int(row.get('repeat', 1)), int(row['attempt'])): row
              for row in ledger.find('seed_completed', exam_id=exam_id)}
    missing_events = recorded.keys() - events.keys()
    missing_records = events.keys() - recorded.keys()
    if missing_records:
        raise RuntimeError('账本存在 per_seed 缺失记录，标记 needs_review 后人工对账')
    if missing_events:
        for key in sorted(missing_events):
            record = recorded[key]
            report = record.get('report')
            report_path = Path(report) if report else None
            if report_path is not None and not report_path.is_absolute():
                report_path = Path(ledger.root) / report_path
            complete = record.get('valid') and report_path and report_path.is_file()
            if not complete and record.get('diagnostic_mode') is not None and not record.get('valid'):
                # 显式模式的无效回合也可在终止后补账。崩溃前留下半截记录则人工复核。
                log = record.get('log')
                usage_path = Path(ledger.root) / 'exam_usage.jsonl'
                token = f'{exam_id}:{key[0]}:{key[1]}:{key[2]}'
                complete = (log and record.get('validity_reason') and
                            (Path(ledger.root) / log).is_file() and any(
                                row.get('kind') == 'finish' and row.get('token') == token
                                for row in _read_jsonl(usage_path)))
            if not complete:
                raise RuntimeError(f'崩溃窗口证据不完整: {key}，标记 needs_review')
            _append_reconciled_seed(ledger, exam_id, record)
        events = {(int(row['seed']), int(row.get('repeat', 1)), int(row.get('attempt', 1))): row
                  for row in ledger.find('seed_completed', exam_id=exam_id)}
    for key, record in recorded.items():
        event = events[key]
        if (bool(record.get('valid')) != bool(event.get('valid'))
                or bool(record.get('success')) != bool(event.get('success'))):
            raise RuntimeError(f'per_seed 与账本结果不一致: {key}，需人工对账')


def _append_reconciled_seed(ledger, exam_id, record):
    """崩溃发生在 per-seed fsync 后时，从完整记录补写唯一账本事件。"""
    ledger.add('seed_completed', exam_id=exam_id, seed=int(record['seed']),
               repeat=int(record.get('repeat', 1)), attempt=int(record['attempt']),
               valid=bool(record.get('valid')), success=bool(record.get('success')),
               steps=record.get('steps'), cookies_in_target=record.get('cookies_in_target'),
               report=record.get('report'), recovered_from_per_seed=True,
               perfect=record.get('perfect', False), quota_checked=record.get('quota_checked', False),
               safety_termination=record.get('safety_termination', False),
               task=record.get('task'), profile=record.get('profile'),
               checkpoint=record.get('checkpoint'), max_steps=record.get('max_steps'),
               node_id=record.get('node_id'), started_at=record.get('started_at'),
               finished_at=record.get('finished_at'), gpu=record.get('gpu'))


def _bind_diagnostic_exam(exam_dir, spec, config, rows, dry_run):
    # 无账本时也须冻结考试身份。旧目录要用新输出路径才能启用显式模式。
    path = exam_dir / 'exam_spec.json'
    if spec.diagnostic_mode is None and not path.exists():
        return
    identity = {**asdict(spec), 'output_root': str(spec.output_root),
                'repo_root': str(spec.repo_root), 'diagnostic_selection': config['selection']}
    identity = json.loads(json.dumps(identity))
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != identity:
            raise RuntimeError('已有考试条件与本次诊断请求不一致，请使用新目录')
    elif rows or (exam_dir / 'summary.json').exists():
        raise RuntimeError('显式诊断模式要求独立考试目录')
    elif not dry_run:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(identity, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())


def _validated_diagnostic_rows(exam_dir, spec, rows):
    seen = set()
    valid = set()
    for row in rows:
        seed, repeat, attempt = (row.get(field) for field in ('seed', 'repeat', 'attempt'))
        key = seed, repeat, attempt
        if (any(type(value) is not int for value in key) or attempt < 1
                or key in seen or (seed, repeat) in valid or seed not in spec.seeds
                or not 1 <= repeat <= spec.repeats or type(row.get('valid')) is not bool
                or row.get('exam_id') != spec.exam_id
                or row.get('contract_id') != (spec.contract_id or spec.exam_id)
                or row.get('inference_seed') != _inference_seed_for(spec, seed, repeat)
                or row.get('node_id') != spec.node_id):
            raise RuntimeError(f'per_seed 记录身份不一致: {key}，需人工对账')
        report, _, diagnostic = _attempt_paths(exam_dir, spec, *key)
        recording = _record_diagnostic(spec, seed, repeat)
        if (row.get('diagnostic_mode') != spec.diagnostic_mode
                or row.get('diagnostic_recorded') is not recording):
            raise RuntimeError(f'per_seed 记录身份不一致: {key}，需人工对账')
        seen.add(key)
        if not row.get('valid'):
            continue
        ok, episode, _, safety = _classify(0, report, seed, '', spec.max_steps)
        if (not ok or safety != row.get('safety_termination')
                or row.get('report') != str(report.relative_to(exam_dir))
                or any(row.get(field) != episode.get(field, 0)
                       for field in ('success', 'steps', 'cookies_in_target'))
                or (recording and (row.get('diagnostic_dir') != str(diagnostic.relative_to(exam_dir))
                                   or _diagnostic_error(diagnostic, seed, episode)))
                or (not recording and (row.get('diagnostic_dir') is not None or diagnostic.exists()))):
            raise RuntimeError(f'有效回合产物缺失或不一致: {key}，需人工对账')
        valid.add((seed, repeat))
    return valid


def run_exam(spec: ExamSpec, ledger=None, *, dry_run=False):
    """按种子和重复序号考试；已有有效记录的组合直接跳过。"""
    if spec.max_steps == 1500 and spec.task == '2x5':
        raise ValueError('1500 步开发预筛只可准备请求，当前考试入口不执行该协议')
    config = _diagnostic_config(spec)
    exam_dir = Path(spec.output_root).resolve()
    if not dry_run:
        exam_dir.mkdir(parents=True, exist_ok=True)
    per_seed = exam_dir / 'per_seed.jsonl'
    rows = _read_jsonl(per_seed)
    _bind_diagnostic_exam(exam_dir, spec, config, rows, dry_run)
    valid_keys = (_validated_diagnostic_rows(exam_dir, spec, rows)
                  if spec.diagnostic_mode is not None else
                  {_row_key(row) for row in rows if row.get('valid')})

    strict_result = {'checked': False, 'ok': None, 'reason': '未要求'}
    if spec.strict_check and not dry_run:
        strict_result = strict_check_model(spec.model, spec.policy, spec.device)
        if not strict_result.get('checked') or not strict_result.get('ok'):
            raise RuntimeError('严格加载失败，拒绝开始考试: '
                               + json.dumps(strict_result, ensure_ascii=False))

    if ledger is not None and not dry_run:
        registrations = ledger.find('experiment_registered')
        requested_contract = spec.contract_id or spec.exam_id
        if registrations and any(row.get('contract') != requested_contract
                                 for row in registrations):
            raise RuntimeError('实验目录已绑定不同合同，拒绝复用')
        if not registrations:
            ledger.add('experiment_registered', purpose='exam', contract=requested_contract)
        if not ledger.find('exam_started', exam_id=spec.exam_id):
            ledger.add('exam_started', exam_id=spec.exam_id, model=spec.model,
                       node_id=spec.node_id, started_at=_now(),
                       task=spec.task, profile=spec.profile,
                       seeds=list(spec.seeds), max_steps=spec.max_steps,
                       repeats=spec.repeats, budget=spec.budget_label,
                       diagnostic_mode=spec.diagnostic_mode,
                       gpu=spec.gpu, render=spec.render, device=spec.device,
                       dataset_root=spec.dataset_root,
                       n_action_steps=spec.n_action_steps, num_steps=spec.num_steps,
                       inference_seed=spec.inference_seed, policy=spec.policy,
                       strict_check=strict_result,
                        contract=spec.contract_id or spec.exam_id)
        else:
            started = ledger.find('exam_started', exam_id=spec.exam_id)[0]
            expected = {
                'node_id': spec.node_id,
                'contract': spec.contract_id or spec.exam_id, 'model': spec.model,
                'task': spec.task, 'profile': spec.profile, 'seeds': list(spec.seeds),
                'max_steps': spec.max_steps, 'repeats': spec.repeats,
                'budget': spec.budget_label, 'gpu': spec.gpu, 'render': spec.render,
                'device': spec.device, 'dataset_root': spec.dataset_root,
                'n_action_steps': spec.n_action_steps, 'num_steps': spec.num_steps,
                'inference_seed': spec.inference_seed, 'policy': spec.policy,
            }
            if any(started.get(key) != value for key, value in expected.items()):
                raise RuntimeError('考试目录绑定的合同或考试条件与本次请求不一致')
        try:
            _reconcile_seed_ledger(rows, ledger, spec.exam_id)
        except RuntimeError as error:
            if spec.node_id and ledger.find('node_created', node_id=spec.node_id):
                ledger.add('node_needs_review', review_id=f'exam_{spec.exam_id}_{len(ledger.rows)}',
                           node_id=spec.node_id, reason=str(error),
                           evidence={'exam_id': spec.exam_id, 'per_seed': str(per_seed)})
            raise
        rows = _read_jsonl(per_seed)

    usage = None if dry_run else ExamUsage(exam_dir, exam_id=spec.exam_id,
                                           node_id=spec.node_id,
                                           physical_gpus=([int(x.strip()) for x in str(spec.gpu).split(',')
                                                           if x.strip().isdigit()] if spec.gpu else None))

    if dry_run:
        plan = []
        for seed in spec.seeds:
            for repeat in range(1, spec.repeats + 1):
                key = (seed, repeat)
                if key in valid_keys:
                    plan.append({'seed': seed, 'repeat': repeat, 'action': 'skip'})
                    continue
                attempt = _next_attempt(exam_dir, spec, seed, repeat, rows)
                report, _, diagnostic = _attempt_paths(exam_dir, spec, seed, repeat, attempt)
                plan.append({'seed': seed, 'repeat': repeat, 'action': 'run',
                             'command': build_command(spec, seed, report, diagnostic, repeat)})
        return {'exam_id': spec.exam_id, 'plan': plan, 'dry_run': True}

    if spec.diagnostic_mode is not None:
        usage_snapshot = usage.snapshot()
        pending = [item['token'] for item in usage_snapshot['wall_intervals']
                   if item['exam_id'] == spec.exam_id and item['state'] != 'confirmed']
        if pending:
            raise RuntimeError(f'此前评测仍在运行或状态未知，须先对账: {pending}')

    for seed in spec.seeds:
        for repeat in range(1, spec.repeats + 1):
            key = (seed, repeat)
            if key in valid_keys:
                continue
            for _ in range(max(1, spec.retries + 1)):
                attempt = _next_attempt(exam_dir, spec, seed, repeat, rows)
                record = _run_one(spec, seed, attempt, repeat, usage=usage)
                record.update(exam_id=spec.exam_id, contract_id=spec.contract_id or spec.exam_id,
                              node_id=spec.node_id, gpu=spec.gpu)
                _append_jsonl(per_seed, record)
                rows.append(record)
                if ledger is not None:
                    ledger.add('seed_completed', exam_id=spec.exam_id, seed=seed,
                               node_id=spec.node_id,
                               started_at=record.get('started_at'), finished_at=record.get('finished_at'),
                               gpu=spec.gpu,
                               repeat=repeat, attempt=attempt, valid=record['valid'],
                               success=record['success'], steps=record['steps'],
                               cookies_in_target=record['cookies_in_target'],
                               perfect=record.get('perfect', False), quota_checked=record.get('quota_checked', False),
                               safety_termination=record.get('safety_termination', False),
                               task=spec.task, profile=spec.profile, checkpoint=spec.model,
                               max_steps=spec.max_steps,
                               report=record['report'])
                if record['valid']:
                    valid_keys.add(key)
                    break

    # 每个 (种子, 重复) 只保留最后一次尝试做汇总。
    latest = {}
    for row in rows:
        latest[_row_key(row)] = row
    final_rows = [latest[key] for key in sorted(latest)]
    extra = {}
    if spec.extra_checks:
        for row in final_rows:
            if not row['valid'] or not row.get('diagnostic_dir'):
                continue
            # 老师的诊断目录会在下面再建 seed_<种子>，这里递归找 trace。
            candidates = list((exam_dir / row['diagnostic_dir']).rglob('trace.jsonl'))
            trace = candidates[0] if candidates else None
            if trace and trace.is_file():
                key = (str(row['seed']) if int(row.get('repeat', 1)) == 1
                       else f'{row["seed"]}#{row["repeat"]}')
                try:
                    extra[key] = judge.extra_checks(spec.task, trace)
                except Exception as error:  # 附加检查失败不能拖垮正式成绩
                    extra[key] = [{'check': 'extra', 'status': 'error',
                                   'reason': str(error)}]
    summary = {
        'exam_id': spec.exam_id,
        'created_at': _now(),
        'strict_check': strict_result,
        'spec': {**asdict(spec), 'output_root': str(spec.output_root),
                 'repo_root': str(spec.repo_root)},
        'summary': judge.summarize_rows(final_rows),
        'rows': final_rows,
        'extra_checks': extra,
        'usage': usage.snapshot() if usage else None,
    }
    summary_path = exam_dir / 'summary.json'
    with summary_path.open('w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if (ledger is not None and not ledger.find('exam_completed', exam_id=spec.exam_id)
            and (spec.diagnostic_mode is None or len(valid_keys) == len(spec.seeds) * spec.repeats)):
        ledger.add('exam_completed', exam_id=spec.exam_id, summary='summary.json',
                   node_id=spec.node_id, finished_at=_now(),
                   successes=summary['summary']['successes'],
                   valid=summary['summary']['valid'])
    return summary


def main(argv=None):
    """最小命令行：不依赖 __main__ 的惰性导入，便于在 WSL 里直接运行。"""
    import argparse

    parser = argparse.ArgumentParser(description='逐种子考试包装')
    parser.add_argument('--node-id')
    parser.add_argument('--exam-id', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--policy', default=None,
                        help='默认 smolvla:<model>；规则专家填 expert')
    parser.add_argument('--task', default='2x5')
    parser.add_argument('--profile', default='basic')
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--repeats', type=int, default=2,
                        help='同一环境种子的有效重复次数（正式口径 2）')
    parser.add_argument('--max-steps', type=int, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--n-action-steps', type=int, default=50)
    parser.add_argument('--num-steps', type=int, default=25)
    parser.add_argument('--inference-seed', default='episode_seed',
                        help='整数或 episode_seed（默认，每回合用自己的环境种子）')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--gpu', default=None)
    parser.add_argument('--extra-checks', action='store_true')
    parser.add_argument('--diagnostic-mode', choices=('off', 'all', 'selected'))
    parser.add_argument('--diagnostic-selection', nargs=2, type=int, action='append',
                        metavar=('SEED', 'REPEAT'), default=[],
                        help='selected 模式下指定一项，可重复传入，REPEAT 从 1 开始')
    parser.add_argument('--contract', type=Path,
                        help='合同路径；给出时先核对被考模型、部署参数与预算')
    parser.add_argument('--skip-strict-check', action='store_false', dest='strict_check',
                        help='跳过严格加载预检查（只用于明确排查）')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    contract_id = None
    if args.contract is not None:
        from .contract import load_contract
        contract = load_contract(args.contract)
        if contract.get('node_id'):
            if args.node_id and args.node_id != contract['node_id']:
                parser.error('考试节点与冻结合同不一致')
            args.node_id = contract['node_id']
        examined = contract.get('examined_model') or contract['parent']
        if Path(args.model).resolve() != Path(examined['path']).resolve():
            parser.error('考试模型与合同登记的被考模型不一致')
        deployment = contract['deployment']
        requested = (int(args.inference_seed) if str(args.inference_seed).isdigit()
                     else args.inference_seed)
        if (args.n_action_steps, args.num_steps) != (
                deployment['n_action_steps'], deployment['num_steps']):
            parser.error('部署参数与合同不一致')
        policy = deployment.get('inference_seed_policy', 'fixed')
        if policy == 'fixed' and requested != deployment['inference_seed']:
            parser.error('推理种子与合同不一致')
        if policy == 'episode_seed' and requested != 'episode_seed':
            parser.error('合同要求按回合种子派生推理种子')
        expected_steps = contract['budget'].get(args.task)
        if expected_steps is not None and int(args.max_steps) != int(expected_steps):
            parser.error(f'{args.task} 的步数上限与合同不一致')
        evaluation = contract.get('evaluation')
        if evaluation is not None:
            if args.task != evaluation.get('task') or args.profile != evaluation.get('profile'):
                parser.error('任务或档位与合同不一致')
            if int(args.repeats) != int(evaluation.get('repeats', args.repeats)):
                parser.error('重复次数与合同不一致')
        contract_id = contract['contract_id']
    spec = ExamSpec(
        exam_id=args.exam_id, model=args.model, task=args.task, profile=args.profile,
        seeds=args.seeds, max_steps=args.max_steps, output_root=args.output_root,
        repo_root=args.repo_root, python=args.python, dataset_root=args.dataset_root,
        n_action_steps=args.n_action_steps, num_steps=args.num_steps,
        inference_seed=args.inference_seed, device=args.device, gpu=args.gpu,
        repeats=args.repeats, extra_checks=args.extra_checks, policy=args.policy,
        contract_id=contract_id, node_id=args.node_id, strict_check=args.strict_check,
        diagnostic_mode=args.diagnostic_mode, diagnostic_selection=args.diagnostic_selection)
    try:
        _diagnostic_config(spec)
        if spec.max_steps == 1500 and spec.task == '2x5':
            raise ValueError('1500 步开发预筛只可准备请求')
    except ValueError as error:
        parser.error(str(error))
    with_ledger = None
    if not args.dry_run:
        from .ledger import Ledger
        with_ledger = Ledger(args.output_root)
    try:
        result = run_exam(spec, with_ledger, dry_run=args.dry_run)
    finally:
        if with_ledger is not None:
            with_ledger.close()
    print(json.dumps(result.get('summary', result), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
