"""WP4：受合同、节点和预算约束的本地训练作业包装。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .contract import F1_TRAINING_KEYS, ContractError, load_contract
from .course_manifest import ManifestError, load_manifest, validate_course_sources, verify_manifest_metadata
from .ledger import Ledger, read_ledger
from .loop import build_status


class JobError(RuntimeError):
    """作业提交、查询、停止或恢复无法安全完成。"""


def _now():
    return datetime.now(timezone.utc).timestamp()


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec='seconds')


@contextmanager
def _job_lock(root, *, wait=False):
    """跨进程互斥，避免两个 CLI 同时提交同一节点。"""
    lock = root / '.training-job.lock'
    stream = lock.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            if stream.read(1) == b'':
                stream.seek(0)
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            except OSError:
                raise JobError('训练作业正在被另一调用修改') from None
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise JobError('训练作业正在被另一调用修改') from None
    except BaseException:
        stream.close()
        raise
    try:
        yield
    finally:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.job.', suffix='.tmp', delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def _read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise JobError(f'作业记录无法读取: {error}') from error


def _records(root):
    folder = root / 'jobs'
    return sorted(folder.glob('*.json')) if folder.is_dir() else []


def _contract_node(root, contract_path, node_id):
    contract_path = Path(contract_path).resolve()
    try:
        contract = load_contract(contract_path)
    except (ContractError, OSError, ValueError) as error:
        raise JobError(f'合同核验失败: {error}') from error
    rows, ledger_status = read_ledger(root)
    if ledger_status.get('tail_partial'):
        raise JobError('账本尾行未提交，拒绝训练作业操作')
    registrations = [r for r in rows if r.get('event') == 'experiment_registered']
    if len(registrations) != 1 or registrations[0].get('contract') != contract['contract_id']:
        raise JobError('实验登记必须唯一且与合同编号一致')
    if registrations[0].get('contract_path'):
        registered = Path(registrations[0]['contract_path'])
        if not registered.is_absolute():
            registered = root / registered
        if registered.resolve() != contract_path:
            raise JobError('登记合同路径与本次合同不一致')
    nodes = [r for r in rows if r.get('event') == 'node_created'
             and r.get('node_id') == node_id]
    if len(nodes) != 1:
        raise JobError(f'节点 {node_id} 必须恰有一个 node_created')
    node = nodes[0]
    if node.get('contract_id') != contract['contract_id']:
        raise JobError('节点合同编号与作业合同不一致')
    node_contract = Path(node.get('contract', ''))
    if not node_contract.is_absolute():
        node_contract = root / node_contract
    if node_contract.resolve() != contract_path:
        raise JobError('节点合同路径与作业合同不一致')
    if contract.get('stage') is None:
        raise JobError('该合同未冻结课程训练字段，不能提交 WP4 作业')
    if (node.get('stage') != contract['stage'] or contract.get('node_id') != node_id
            or contract.get('contract_id') != node.get('contract_id')):
        raise JobError('合同阶段与节点阶段不一致')
    manifest_path = Path(node['data_manifest'])
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    try:
        if manifest_path.resolve() != (root / contract['data_manifest']).resolve():
            raise ManifestError('节点数据清单路径与合同不一致')
        manifest = load_manifest(manifest_path)
        validate_course_sources(manifest, node['stage'])
        if any(not row.get('metadata_snapshot') for row in manifest['episodes']):
            raise ManifestError('正式训练数据源缺少元数据快照')
        problems = verify_manifest_metadata(manifest)
        if problems:
            raise ManifestError('数据源元数据已变化: ' + '；'.join(problems))
    except (ManifestError, OSError, ValueError, KeyError) as error:
        raise JobError(f'节点数据 manifest 无效: {error}') from error
    try:
        status = build_status(root, contract_id=contract['contract_id'])
    except Exception as error:
        raise JobError(f'节点状态无法核验: {error}') from error
    node_state = next((n for n in status['nodes'] if n['node_id'] == node_id), None)
    if node_state is None or node_state['status'] not in ('created', 'running', 'stopped_unknown', 'waiting_evaluation'):
        raise JobError(f'节点状态不允许提交: {node_state and node_state["status"]}')
    if (node_id not in status.get('frontier', [])
            and node_state.get('status') not in ('running', 'waiting_evaluation', 'stopped_unknown')):
        raise JobError('节点不在 loop frontier，拒绝提交')
    return contract, node, node_state


def _proc_stat(pid):
    raw = Path(f'/proc/{pid}/stat').read_text(encoding='ascii', errors='replace')
    fields = raw[raw.rfind(')') + 1:].split()
    return fields[0], int(fields[3]), fields[19]


def _boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def _pid_identity(pid):
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
            try:
                if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                             ctypes.byref(kernel_time), ctypes.byref(user_time)):
                    return None
                return f'{creation.dwHighDateTime}:{creation.dwLowDateTime}'
            finally:
                kernel.CloseHandle(handle)
        state, _, identity = _proc_stat(pid)
        return None if state == 'Z' else identity
    except (OSError, IndexError):
        return None


def _alive(record):
    pid = record.get('pid')
    expected = record.get('pid_identity')
    if pid is None:
        pid = record.get('supervisor_pid')
        expected = record.get('supervisor_identity')
    if not isinstance(pid, int) or not isinstance(expected, str) or not expected:
        return False
    actual = _pid_identity(pid)
    return actual is not None and actual == expected


def _session_members(record):
    session = record.get('session_id')
    if session is None:
        return None
    if record.get('boot_id') != _boot_id():
        return {}
    members = {}
    for path in Path('/proc').iterdir():
        if path.name.isdecimal():
            pid = int(path.name)
            try:
                state, sid, identity = _proc_stat(pid)
            except (OSError, ValueError, IndexError):
                continue
            if state != 'Z' and sid == session:
                members[pid] = identity
    return members


def _managed_alive(record):
    members = _session_members(record)
    if members is None:
        return _alive(record)
    return any(members.get(record.get(pid)) == record.get(identity) is not None
               for pid, identity in (('pid', 'pid_identity'),
                                     ('training_pid', 'training_pid_identity')))


def _mark_unknown(job, now):
    if job.get('status') != 'stopped_unknown':
        job.update(status='stopped_unknown', unknown_at=_iso(now), observed_missing_at=now)
    job['budget_uncertain'] = True
    return job


def _checkpoint_complete(record):
    required = record.get('checkpoint_required')
    return _checkpoint_status(record['checkpoint_dir'], required)[0]


def _interval_union(intervals):
    spans = sorted((float(a), float(b)) for a, b in intervals if b > a)
    total = 0.0
    end = None
    for start, stop in spans:
        if end is None or start > end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(end or stop, stop)
    return total


def _budget_details(root, node_id, now=None):
    from .exam_usage import read_node_exam_usage
    now = _now() if now is None else now
    confirmed, active, uncertain = [], [], []
    gpu_hours, gpu_estimated, gpu_uncertain = 0.0, 0.0, 0.0
    for path in _records(root):
        job = _read(path)
        if job.get('node_id') != node_id:
            continue
        confirmed.extend(job.get('wall_intervals', []))
        current = job.get('running_since')
        if current is not None and job.get('status') in ('running', 'submitting', 'submitted', 'stopped_unknown', 'discarded'):
            end = job.get('last_seen_at', current)
            confirmed.append([current, end])
            cards = int(job.get('gpu_count') or 0)
            gpu_hours += max(0, end - current) * cards / 3600
            if _managed_alive(job):
                active.append([end, now])
                gpu_estimated += max(0, now - end) * cards / 3600
            else:
                bound = job.get('observed_missing_at', now)
                uncertain.append([end, bound])
                gpu_uncertain += max(0, bound - end) * cards / 3600
        gpu_hours += float(job.get('gpu_hours', 0.0))
    exam = read_node_exam_usage(root, node_id, now=now, legacy_exam_root=root)
    for interval in exam['wall_intervals']:
        if interval['state'] == 'active_estimated':
            active.append([interval['start'], interval['end']])
        else:
            confirmed.append([interval['start'], interval['end']])
    gpu_hours += ((exam['gpu_seconds_confirmed'] or 0) + (exam['gpu_seconds_uncertain'] or 0)) / 3600
    gpu_estimated += (exam['gpu_seconds_active_estimated'] or 0) / 3600
    used = _interval_union(confirmed + active) / 3600
    return {'wall_hours': used, 'gpu_hours': gpu_hours + gpu_estimated,
            'wall_hours_confirmed': _interval_union(confirmed) / 3600,
            'gpu_hours_confirmed': gpu_hours,
            'wall_hours_uncertain_window': _interval_union(confirmed + active + uncertain) / 3600 - used,
            'gpu_hours_uncertain_window': gpu_uncertain,
            'uncertain': bool(uncertain or exam['uncertain']),
            'active': bool(active), 'exam_unresolved': exam['unresolved']}


def _budget(root, node_id, now=None):
    budget = _budget_details(root, node_id, now)
    return budget['wall_hours'], budget['gpu_hours']


def _job_conflict(root, job, rows):
    if not job.get('contract_path'):
        return '作业缺少冻结合同路径'
    try:
        contract = load_contract(job['contract_path'])
        if (contract['contract_id'], contract.get('node_id')) != (job['contract_id'], job['node_id']):
            return '作业与冻结合同身份不一致'
        manifest = load_manifest(root / contract['data_manifest'])
        if verify_manifest_metadata(manifest):
            return '数据清单所引用的元数据已变化'
    except (ContractError, OSError, ValueError, KeyError) as error:
        return f'无法核验作业合同或数据: {error}'
    submitted = [row for row in rows if row.get('job_id') == job['job_id']
                 and row['event'] == 'course_training_submitted']
    started = [row for row in rows if row.get('job_id') == job['job_id']
               and row['event'] == 'node_started']
    completed = [row for row in rows if row.get('job_id') == job['job_id']
                 and row['event'] == 'course_training_completed']
    if job['status'] in ('running', 'completed', 'stopped'):
        if len(submitted) != 1 or len(started) != 1 or any(
                row['node_id'] != job['node_id'] or row.get('command') != job['argv']
                or row.get('pid') != job['pid'] for row in submitted + started):
            return '作业文件与提交或启动事件不一致'
    if job['status'] == 'completed':
        if (len(completed) != 1 or completed[0]['node_id'] != job['node_id']
                or (root / completed[0]['checkpoint']).resolve() != Path(job['checkpoint_dir']).resolve()
                or completed[0]['completed_at'] != job.get('ended_at')):
            return '作业文件与完成事件不一致'
        if not _checkpoint_complete(job):
            return '完成回执或检查点不完整'
    elif completed:
        return '账本已记完成，作业文件仍需对账'
    return None


def _missing_job_records(root, rows, node_id=None):
    missing = {}
    for row in rows:
        if row['event'] not in ('course_training_submitted', 'node_started', 'course_training_completed'):
            continue
        job_id = row.get('job_id')
        if not job_id or (node_id is not None and row['node_id'] != node_id):
            continue
        if (root / 'jobs' / f'{job_id}.json').is_file():
            continue
        entry = missing.setdefault(job_id, {'job_id': job_id, 'node_id': row['node_id'],
                                            'status': 'needs_review',
                                            'review_required': '账本存在作业事件，但作业记录不存在'})
        entry.setdefault('ledger_event_seqs', []).append(row['seq'])
    return list(missing.values())


def read_node_jobs(root, node_id):
    root = Path(root).resolve()
    rows, ledger_status = read_ledger(root)
    jobs = _missing_job_records(root, rows, node_id)
    for path in _records(root):
        job = _read(path)
        if job.get('node_id') == node_id:
            conflict = ('账本尾行未提交' if ledger_status['tail_partial'] else _job_conflict(root, job, rows))
            if conflict:
                job = dict(job, review_required=conflict, process_alive=_managed_alive(job))
            if job.get('status') in ('running', 'submitting', 'submitted') and not _managed_alive(job):
                job = _mark_unknown(dict(job), _now())
            elif job.get('status') == 'stopped_unknown':
                job = dict(job, budget_uncertain=True)
            jobs.append(job)
    jobs.sort(key=lambda job: job.get('started_at', ''))
    budget = _budget_details(root, node_id)
    budget['uncertain'] |= any(bool(job.get('budget_uncertain')) for job in jobs)
    return {'jobs': jobs, 'budget_used': budget}


def _validate_argv(argv):
    if argv is not None:
        raise JobError('训练命令只能由冻结合同生成')


def _training_argv(contract, *, manifest, checkpoint, output, resume_step=0):
    training = contract['training']
    # 旧合同按段计步；新合同显式区分累计上限和每次作业的步数。
    steps = training['steps']
    if 'interval_steps' in training:
        interval = training['interval_steps']
        if (type(resume_step) is not int or not 0 <= resume_step < steps
                or resume_step % interval or resume_step + interval > steps):
            raise JobError('续训步数偏离冻结区间或已达累计上限')
        steps = interval
    args = [sys.executable, '-m', 'a3_teacher.course_train',
            '--manifest', str(manifest), '--stage', contract['stage'],
            '--initial-checkpoint', str(checkpoint), '--output', str(output),
            '--steps', str(steps), '--batch-size', str(training['batch_size']),
            '--lr', str(training['lr']), '--warmup-steps', str(training['warmup_steps']),
            '--decay-steps', str(training['decay_steps']), '--decay-lr', str(training['decay_lr']),
            '--seed', str(training['seed']),
            '--workers', str(training.get('workers', 2)), '--replay-ratio', str(training['replay_ratio']),
            '--job-record', str(output.parents[2] / 'jobs' / f'{output.name}.json')]
    if training.get('fp32_expert'):
        args.append('--fp32-expert')
    for name in ('accelerator_mixed_precision', 'save_freq', 'replay_shuffle'):
        if name in training:
            args.extend(['--' + name.replace('_', '-'), str(training[name])])
    if resume_step:
        args.extend(['--resume-step', str(resume_step)])
    return args


def _gpu_inventory(query=None):
    executable = shutil.which('nvidia-smi')
    if not executable:
        raise JobError('找不到 nvidia-smi，拒绝猜测 GPU 空闲状态')
    try:
        result = (query or subprocess.run)(
            [executable, '--query-gpu=index,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'], check=True, capture_output=True,
            text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise JobError(f'nvidia-smi 查询失败: {error}') from error
    rows = []
    for line in result.stdout.splitlines():
        parts = [item.strip() for item in line.split(',')]
        if len(parts) != 4:
            raise JobError(f'nvidia-smi 输出无效: {line}')
        index, used, total, util = map(int, parts)
        rows.append({'index': index, 'memory_used': used, 'memory_total': total,
                     'utilization': util})
    return rows


def _require_free_gpus(selected, inventory, *, smoke_share=False):
    by_id = {row['index']: row for row in inventory}
    for gpu in selected:
        if gpu not in by_id:
            raise JobError(f'GPU {gpu} 不在 nvidia-smi 查询结果中')
        row = by_id[gpu]
        if smoke_share:
            least = min(inventory, key=lambda item: (item['memory_used'], item['utilization'], item['index']))
            if row != least or row['memory_total'] - row['memory_used'] < 20 * 1024:
                raise JobError('共享卡冒烟需要当前显存占用最低且至少剩余 20 GiB 的 GPU')
        elif row['memory_used'] > 512 or row['utilization'] > 5:
            raise JobError(f'GPU {gpu} 忙碌（显存 {row["memory_used"]} MiB，利用率 {row["utilization"]}%）')


def _checkpoint_status(directory, required=None):
    required = required or []
    missing = [item for item in required
               if not ((Path(directory) / item).is_file()
                       or (Path(directory) / item).is_dir())]
    receipt_path = Path(directory) / 'training_receipt.json'
    receipt = None
    if receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            missing.append('training_receipt.json (invalid JSON)')
    checkpoints = sorted((Path(directory) / 'checkpoints').glob('*/pretrained_model'))
    if not checkpoints:
        missing.append('checkpoints/<step>/pretrained_model')
    elif not any((checkpoint / 'config.json').is_file()
                 and any(checkpoint.glob('*.safetensors')) for checkpoint in checkpoints):
        missing.append('checkpoint config.json and safetensors weights')
    if not isinstance(receipt, dict) or receipt.get('status') != 'complete':
        missing.append('training_receipt.status=complete')
    if not isinstance(receipt, dict) or receipt.get('stats_verified') is not True:
        missing.append('training_receipt.stats_verified=true')
    if not isinstance(receipt, dict) or receipt.get('strict_checkpoint_load') is not True:
        missing.append('training_receipt.strict_checkpoint_load=true')
    if checkpoints and (not isinstance(receipt, dict)
                        or Path(receipt.get('checkpoint') or '.').resolve() != checkpoints[-1].resolve()
                        or not (checkpoints[-1] / 'config.json').is_file()
                        or not (checkpoints[-1] / 'model.safetensors').is_file()):
        missing.append('回执必须指向最新完整检查点')
    return not missing, missing


def _continuation(root, job, decision_id, *, current_job_id=None):
    rows, _ = read_ledger(root)
    if decision_id and any(row['event'] == 'course_training_submitted'
                           and row.get('decision_id') == decision_id
                           and row['job_id'] != current_job_id for row in rows):
        raise JobError('该继续决策已登记作业，需要新的显式决策')
    receipt = _read(Path(job['checkpoint_dir']) / 'training_receipt.json')
    checkpoint = Path(receipt['checkpoint']).resolve()
    if job.get('contract_path'):
        training = load_contract(job['contract_path'])['training']
        if 'phase_weights' in training:
            from .phase_config_20261215_2327 import WINDOW
            previous = receipt.get('training_recipe') or {}
            if (previous.get('phase_weights') != training['phase_weights']
                    or previous.get('phase_window') != WINDOW):
                raise JobError('阶段权重或窗口与上一段不符')
        if any(key in training for key in F1_TRAINING_KEYS):
            from .training_precision import precision_marker
            recipe = receipt.get('training_recipe') or {}
            expected_schedule = {'policy': 'full_horizon', 'warmup_steps': training['warmup_steps'],
                                 'decay_steps': training['decay_steps']}
            mode = training.get('accelerator_mixed_precision')
            if (recipe.get('scheduler') != expected_schedule
                    or recipe.get('save_freq') != training.get('save_freq', 1000)
                    or recipe.get('replay_shuffle') != training.get('replay_shuffle', 'episode_block')
                    or recipe.get('sdpa_installed') != (training.get('attention_value') == '1')
                    or (recipe.get('accelerator') or {}).get('actual') != mode
                    or recipe.get('fp32_expert') != training.get('fp32_expert', False)):
                raise JobError('上一段回执的训练配方与当前合同不一致')
            if training.get('fp32_expert'):
                try:
                    marker = precision_marker(checkpoint)
                except (OSError, ValueError) as error:
                    raise JobError(f'FP32 续训检查点的精度标记无法读取: {error}') from error
                if marker is None:
                    raise JobError('FP32 续训检查点缺少精度标记')
    state = checkpoint.parent / 'training_state'
    step = _read(state / 'training_step.json').get('step')
    required = ('optimizer_param_groups.json', 'optimizer_state.safetensors',
                'scheduler_state.json', 'rng_state.safetensors')
    if type(step) is not int or step <= 0 or checkpoint.parent.name != f'{step:06d}' or any(
            not (state / name).is_file() for name in required) or not (checkpoint / 'train_config.json').is_file():
        raise JobError('检查点缺少可续训的步数、优化器、调度器或随机状态')
    evaluations = [row for row in rows if row['event'] == 'node_evaluated'
                   and row['node_id'] == job['node_id'] and row.get('attempt') == job.get('attempt')
                   and row.get('valid') is True and row.get('step') == step
                   and (root / row['checkpoint']).resolve() == checkpoint]
    decision = next((row for row in rows if row['event'] == 'loop_decision'
                     and row.get('decision_id') == decision_id), None)
    if not (decision and decision['node_id'] == job['node_id'] and decision['action'] == 'continue'
            and decision['contract_check'] is True and isinstance(decision['evidence'], dict)
            and decision['evidence'].get('job_id') == job['job_id']
            and any(row['seq'] == decision['evidence'].get('evaluation_seq') < decision['seq']
                    for row in evaluations)):
        raise JobError('续训需要关联上一作业和有效评测的显式 continue 决策')
    if any(row['seq'] > decision['evidence']['evaluation_seq'] for row in evaluations):
        raise JobError('已有更新的有效评测，须根据最新证据重新作出继续决策')
    if job.get('contract_path'):
        contract = load_contract(job['contract_path'])
        scope = contract.get('engineering_scope')
        if scope is not None:
            if (step != 50 or contract['training']['steps'] != 100
                    or contract['training'].get('interval_steps') != 50
                    or decision['evidence'].get('engineering_only') is not True
                    or decision['evidence'].get('maximum_next_updates') != 50
                    or not any(row.get('panel') == 'engineering_checkpoint_integrity'
                               and row['seq'] == decision['evidence']['evaluation_seq'] for row in evaluations)):
                raise JobError('工程恢复必须是独立完整性面板支持的50到100步，禁止正式成绩旁路')
    return checkpoint, step


def submit(root, *, contract_path, node_id, command=None, argv=None, cwd, physical_gpus=(), wall_hours=None,
           decision_id=None,
           gpu_count=None, checkpoint_required=None, popen=subprocess.Popen, clock=_now,
           gpu_query=None, checkpoint_inspector=None, role_guard=None):
    root = Path(root).resolve()
    _validate_argv(argv)
    if command is not None:
        raise JobError('训练命令只能由冻结合同生成')
    cwd = Path(cwd).resolve()
    if not cwd.is_dir():
        raise JobError('训练工作目录不存在')
    if any(not isinstance(g, (int, str)) or not str(g).isdigit() for g in physical_gpus):
        raise JobError('物理 GPU 编号必须为非负整数')
    if not physical_gpus:
        raise JobError('必须显式选择至少一张可用物理 GPU')
    if len(physical_gpus) != 1 or gpu_count not in (None, 1):
        raise JobError('当前 course_train 未实现多卡并行，WP4 只允许一张物理 GPU')
    with _job_lock(root):
        contract, node, node_state = _contract_node(root, contract_path, node_id)
        if wall_hours is not None and float(wall_hours) != float(contract['budget']['wall_hours']):
            raise JobError('wall_hours 必须采用冻结合同值，不能覆盖')
        active = []
        unknown = []
        for path in _records(root):
            old = _read(path)
            if old.get('node_id') == node_id and old.get('status') in ('submitted', 'submitting', 'running'):
                if _managed_alive(old):
                    active.append(old)
                else:
                    _mark_unknown(old, clock())
                    _save(path, old)
                    unknown.append(old)
        if active:
            return status(root, active[0]['job_id'], clock=clock)
        if unknown or any(job.get('status') == 'stopped_unknown'
                          for job in read_node_jobs(root, node_id)['jobs']):
            raise JobError('节点有 stopped_unknown 作业，必须先人工恢复处理，禁止重提')
        previous = [job for job in read_node_jobs(root, node_id)['jobs'] if job['status'] == 'completed']
        if previous and not decision_id:
            raise JobError('节点已有完成区间，续训需要显式 continue 决策')
        if decision_id and not previous:
            raise JobError('continue 决策缺少可续训的上一段作业')
        continuation = _continuation(root, previous[-1], decision_id) if previous else None
        node_state = next((row for row in build_status(root, contract_id=contract['contract_id'])['nodes']
                           if row['node_id'] == node_id), node_state)
        if node_state['status'] == 'running' and node_state.get('training_jobs'):
            raise JobError('节点已有训练尝试，必须由 loop 明确恢复或决策后再提交')
        budget = _budget_details(root, node_id, now=clock())
        if budget['exam_unresolved'] or budget['active']:
            raise JobError('评测仍在运行或用量待对账，禁止提交训练区间')
        used = budget['wall_hours']
        limit = float(contract['budget']['wall_hours'])
        if limit <= 0:
            raise JobError('wall_hours 必须大于零')
        if used >= limit:
            raise JobError(f'节点墙钟已达上限 {limit} 小时，禁止新训练区间')
        inventory = _gpu_inventory(gpu_query)
        smoke_share = (contract['training'].get('smoke_share_gpu') is True
                       and contract['stage'] == 'S1-A' and contract['training']['steps'] == 100
                       and contract['training']['batch_size'] == 1 and len(previous) <= 1)
        policy_path = root / 'config' / 'shared_resource_policy.json'
        resource_policy = None
        if policy_path.is_file():
            resource_policy = _read(policy_path)
            min_free = resource_policy.get('minimum_free_mib') if isinstance(resource_policy, dict) else None
            if (not isinstance(resource_policy, dict)
                    or resource_policy.get('experiment_dir') != str(root)
                    or resource_policy.get('contract_id') != contract['contract_id']
                    or resource_policy.get('mode') != 'least_memory_with_headroom'
                    or type(min_free) is not int or min_free < 20 * 1024):
                raise JobError('共享服务器资源策略无效或未绑定当前实验合同')
            least = min(inventory, key=lambda item: (item['memory_used'], item['utilization'], item['index']))
            if ([int(gpu) for gpu in physical_gpus] != [least['index']]
                    or least['memory_total'] - least['memory_used'] < min_free):
                raise JobError(f'共享训练要求最少显存占用卡且至少剩余 {min_free} MiB')
        else:
            _require_free_gpus([int(gpu) for gpu in physical_gpus], inventory, smoke_share=smoke_share)
        stamp = datetime.fromtimestamp(clock()).astimezone().strftime('%Y%m%d_%H%M%S')
        folder = root / 'jobs'
        folder.mkdir(exist_ok=True)
        n = 1
        while (folder / f'{stamp}_{n:03d}.json').exists():
            n += 1
        job_id = f'{stamp}_{n:03d}'
        output_dir = root / 'checkpoints' / node_id / job_id
        manifest = Path(contract['data_manifest'])
        if not manifest.is_absolute():
            manifest = root / manifest
        checkpoint = Path(contract['training']['initial_checkpoint'])
        if not checkpoint.is_absolute():
            checkpoint = root / checkpoint
        resume_step = 0
        if continuation:
            checkpoint, resume_step = continuation
        args = _training_argv(contract, manifest=manifest, checkpoint=checkpoint,
                              output=output_dir, resume_step=resume_step)
        log_path = root / 'logs' / f'{job_id}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # 启动记录先落盘；崩溃窗口中的半提交只能标记 unknown，永不盲目重提。
        record = {'schema_version': 1, 'job_id': job_id, 'node_id': node_id,
                  'contract_id': contract['contract_id'], 'contract_path': str(Path(contract_path).resolve()),
                  'stage': node['stage'], 'status': 'submitting', 'argv': args,
                  'command': args, 'cwd': str(cwd), 'physical_gpus': list(physical_gpus),
                  'pid': None, 'pid_identity': None, 'started_at': _iso(clock()),
                  'running_since': None, 'wall_intervals': [], 'gpu_count': gpu_count or len(physical_gpus),
                  'gpu_hours': 0.0, 'wall_hours_limit': limit, 'log': str(log_path),
                  'checkpoint_dir': str(output_dir),
                  'checkpoint_required': checkpoint_required or [
                      'checkpoints', 'training_receipt.json'],
                  'checkpoint_inspector': checkpoint_inspector,
                  'decision_id': decision_id, 'resume_step': resume_step,
                  'resume_job_id': previous[-1]['job_id'] if previous else None,
                  'gpu_inventory_at_submit': inventory, 'smoke_share_gpu': smoke_share,
                  'shared_resource_policy': resource_policy,
                  'checkpoint_complete': False, 'exit_code': None}
        path = folder / f'{job_id}.json'
        _save(path, record)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, physical_gpus))
        worker_args = [sys.executable, '-m', 'a3_teacher.job_worker', str(path)]
        with log_path.open('ab') as log:
            try:
                child = popen(worker_args, cwd=str(cwd), env=env, stdout=log,
                              stderr=subprocess.STDOUT, shell=False, start_new_session=(os.name != 'nt'))
            except BaseException:
                record['status'] = 'stopped_unknown'
                _save(path, record)
                raise
        started = clock()
        record.update(status='running', supervisor_pid=child.pid,
                       supervisor_identity=_pid_identity(child.pid),
                       pid=child.pid, pid_identity=_pid_identity(child.pid),
                       running_since=started, last_seen_at=started, started_at=_iso(started))
        try:
            with Ledger(root) as ledger:
                # worker 尚被作业锁阻塞；身份拒绝时不会进入实际训练。
                if role_guard is not None:
                    role_guard()
                starts = [row for row in ledger.rows if row.get('event') == 'node_started'
                          and row.get('node_id') == node_id]
                attempt = max((row.get('attempt', 0) for row in starts), default=0) + 1
                ledger.add('course_training_submitted', job_id=job_id, node_id=node_id,
                           contract_id=contract['contract_id'], command=args, pid=child.pid,
                           physical_gpus=list(physical_gpus), started_at=record['started_at'],
                           checkpoint_dir=str(output_dir), decision_id=decision_id,
                            resume_step=resume_step, resume_job_id=record['resume_job_id'])
                ledger.add('node_started', node_id=node_id, attempt=attempt,
                           command=args, gpu=','.join(map(str, physical_gpus)),
                           render=os.environ.get('MUJOCO_GL', 'default'),
                           started_at=record['started_at'], pid=child.pid, job_id=job_id,
                           pid_identity=record['pid_identity'])
                record['attempt'] = attempt
        except Exception as error:
            # worker 持锁后会核验状态及两条事件，半提交不会启动训练。
            _mark_unknown(record, clock())
            record['failure'] = f'账本提交事件失败: {error}'
            _save(path, record)
            raise JobError(record['failure']) from error
        # worker 等待同一把作业锁；释放前完整写入身份和 running 状态。
        _save(path, record)
        return record


def status(root, job_id=None, *, clock=_now):
    root = Path(root).resolve()
    results = []
    for path in _records(root):
        job = _read(path)
        if job_id and job['job_id'] != job_id:
            continue
        if job.get('status') in ('running', 'submitting', 'submitted') and _managed_alive(job):
            job = dict(job, status='running')
        elif job.get('status') in ('running', 'submitting', 'submitted'):
            job = _mark_unknown(dict(job), clock())
            job['checkpoint_complete'] = _checkpoint_complete(job)
        budget = _budget_details(root, job['node_id'], now=clock())
        used = budget['wall_hours']
        limit = float(job['wall_hours_limit'])
        job.update(wall_hours_used=used, wall_hours_left=max(0.0, limit - used),
                   gpu_hours_used=budget['gpu_hours'], time_limit_reached=used >= limit,
                   budget_uncertain=budget['uncertain'] or job['status'] == 'stopped_unknown',
                   budget=budget)
        results.append(job)
    if job_id and not results:
        raise JobError(f'未知 job_id: {job_id}')
    return results[0] if job_id else {'jobs': results}


def _stop_session(job):
    members = _session_members(job)
    if not members or not any(
            members.get(job.get(pid)) == job.get(identity) is not None
            for pid, identity in (('pid', 'pid_identity'), ('training_pid', 'training_pid_identity'))):
        return False
    # 用 pidfd 绑定具体进程。读 stat 后 PID 即使被复用，也不会发信号给替代进程。
    handles = {}
    try:
        for pid, identity in members.items():
            try:
                handle = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            if _pid_identity(pid) != identity:
                os.close(handle)
                continue
            handles[pid] = handle
        for sig, grace in ((signal.SIGTERM, 1), (signal.SIGKILL, 5)):
            for handle in handles.values():
                try:
                    signal.pidfd_send_signal(handle, sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                remaining = _session_members(job)
                if not remaining:
                    child = job.get('training_pid')
                    identity = job.get('training_pid_identity')
                    return not (identity and _pid_identity(child) == identity)
                if set(remaining) - handles.keys():
                    return False  # 有未固定身份的新进程，保留现场待复核。
                time.sleep(.02)
        return False
    finally:
        for handle in handles.values():
            os.close(handle)


def stop(root, job_id, *, terminate=None, clock=_now):
    root = Path(root).resolve()
    path = root / 'jobs' / f'{job_id}.json'
    with _job_lock(root):
        job = _read(path)
        if job.get('status') in ('completed', 'stopped', 'discarded'):
            return job
        target_pid = job.get('pid') or job.get('supervisor_pid')
        confirmed = False
        if terminate is not None and _alive(job):
            terminate(target_pid)
            deadline = time.monotonic() + 5
            while _alive(job) and time.monotonic() < deadline:
                time.sleep(.02)
            confirmed = not _alive(job)
        elif sys.platform.startswith('linux') and hasattr(os, 'pidfd_open'):
            confirmed = _stop_session(job)
        if not confirmed:
            _mark_unknown(job, clock())
        else:
            end = clock()
            start = job.get('running_since')
            if start is not None:
                job.setdefault('wall_intervals', []).append([start, end])
                job['gpu_hours'] = float(job.get('gpu_hours', 0.0)) + max(0, end - start) * int(job.get('gpu_count', 1)) / 3600
            job.update(status='stopped', running_since=None, stopped_at=_iso(end),
                       stop_reason='explicit', checkpoint_complete=_checkpoint_complete(job))
        _save(path, job)
        return job


def recover(root, *, clock=_now):
    """扫描作业记录；活进程接回，死进程一律 unknown，不自动重提。"""
    root = Path(root).resolve()
    with _job_lock(root):
        rows, ledger_status = read_ledger(root)
        recovered = _missing_job_records(root, rows)
        for path in _records(root):
            job = _read(path)
            conflict = ('账本尾行未提交' if ledger_status['tail_partial'] else _job_conflict(root, job, rows))
            if conflict:
                recovered.append(dict(job, review_required=conflict, process_alive=_managed_alive(job)))
                continue
            if job.get('status') not in ('running', 'submitting', 'submitted'):
                continue
            if _managed_alive(job):
                job['status'] = 'running'
                job['last_seen_at'] = clock()
            else:
                _mark_unknown(job, clock())
                job['checkpoint_complete'] = _checkpoint_complete(job)
                try:
                    with Ledger(root) as ledger:
                        if not ledger.find('course_training_unknown', job_id=job['job_id']):
                            ledger.add('course_training_unknown', job_id=job['job_id'],
                                       node_id=job['node_id'], reason='恢复时进程已退出或身份不符',
                                       checkpoint_complete=job['checkpoint_complete'])
                except Exception as error:
                    job['ledger_error'] = repr(error)
            job['recovered_at'] = _iso(clock())
            _save(path, job)
            recovered.append(job)
    return {'jobs': recovered, 'resubmitted': False}


def resolve_unknown(root, job_id, *, evidence, clock=_now):
    """操作者确认放弃未知区间；保留已观测量和未确定的时间窗。"""
    root = Path(root).resolve()
    if not evidence or not evidence.strip() or Path(job_id).name != job_id:
        raise JobError('需要有效 job_id 和人工复核证据')
    path = root / 'jobs' / f'{job_id}.json'
    with _job_lock(root):
        job = _read(path)
        rows, state = read_ledger(root)
        if (state['tail_partial'] or job['status'] != 'stopped_unknown'
                or _job_conflict(root, job, rows) or _managed_alive(job)
                or _session_members(job) != {}):
            raise JobError('只能解除已核验合同、无完成冲突且已确认会话退出的未知作业')
        with Ledger(root) as ledger:
            decision_id = f'{job_id}_discard'
            if not ledger.find('loop_decision', decision_id=decision_id):
                ledger.add('loop_decision', decision_id=decision_id, node_id=job['node_id'],
                           action='discard_unknown_job', contract_check=True,
                           evidence={'job_id': job_id, 'operator_evidence': evidence.strip()})
        job.update(status='discarded', resolved_at=_iso(clock()), resolution_decision=decision_id)
        _save(path, job)
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description='课程训练作业包装器')
    parser.add_argument('action', choices=('submit', 'status', 'stop', 'recover', 'resolve-unknown'))
    parser.add_argument('experiment_dir')
    parser.add_argument('--job-id')
    parser.add_argument('--decision-id')
    parser.add_argument('--evidence')
    parser.add_argument('--contract', dest='contract_path')
    parser.add_argument('--node-id')
    parser.add_argument('--cwd')
    parser.add_argument('--gpu', action='append', type=int, default=[])
    args = parser.parse_args(argv)
    if args.action == 'submit':
        if not all((args.contract_path, args.node_id, args.cwd)):
            parser.error('submit 需要 --contract、--node-id、--cwd')
        result = submit(args.experiment_dir, contract_path=args.contract_path,
                        node_id=args.node_id, cwd=args.cwd, physical_gpus=args.gpu,
                        wall_hours=None, decision_id=args.decision_id)
    elif args.action == 'status':
        result = status(args.experiment_dir, args.job_id)
    elif args.action == 'stop':
        if not args.job_id:
            parser.error('stop 需要 --job-id')
        result = stop(args.experiment_dir, args.job_id)
    elif args.action == 'resolve-unknown':
        if not args.job_id or not args.evidence:
            parser.error('resolve-unknown 需要 --job-id 和 --evidence')
        result = resolve_unknown(args.experiment_dir, args.job_id, evidence=args.evidence)
    else:
        result = recover(args.experiment_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
