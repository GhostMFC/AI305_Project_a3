"""本地开发对照：复用学生档案的一段抬升动作。"""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re

from .service import Service, get, put

START = 90
END = 120
GRIPPER = 7
ROLES = ('control', 'correction')


class Ledger:
    def __init__(self, folder):
        self.folder = folder
        self.path = folder / 'events.jsonl'
        self.rows = []
        if self.path.exists():
            with self.path.open('rb') as stream:
                while line := stream.readline():
                    if not line.endswith(b'\n'):
                        # 保留未提交的尾行，再恢复到最后一个完整事件。
                        tail = folder / f'events_partial_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
                        tail.write_bytes(line)
                        with self.path.open('r+b') as repair:
                            repair.truncate(stream.tell() - len(line))
                            os.fsync(repair.fileno())
                        break
                    row = json.loads(line)
                    if (row['schema_version'], row['seq'], row['experiment_id']) != (
                            1, len(self.rows) + 1, folder.name):
                        raise ValueError('实验事件版本、序号或标识不一致')
                    self.rows.append(row)

    def find(self, event, **fields):
        return [row for row in self.rows if row['event'] == event
                and all(row.get(key) == value for key, value in fields.items())]

    def add(self, event, **fields):
        row = {'schema_version': 1, 'seq': len(self.rows) + 1,
               'time': datetime.now().astimezone().isoformat(timespec='microseconds'),
               'experiment_id': self.folder.name, 'event': event, **fields}
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.rows.append(row)
        return row


def initialize(ledger, args):
    path = ledger.folder / 'contract.json'
    if path.exists():
        contract = get(path)
        for key, value in [('archive_root', args.archive_root), ('archive_id', args.archive_id)]:
            if value is not None and (str(Path(value).resolve()) if key == 'archive_root' else value) != contract[key]:
                raise ValueError('不能更改已登记的档案')
    else:
        if ledger.rows or not args.archive_root or not args.archive_id:
            raise ValueError('新实验需要 archive-root 和 archive-id')
        archive = Service(Path(args.archive_root).resolve())
        source = archive._folder(args.archive_id)
        state = archive._state(source)
        source_contract = get(source / 'contract.json')
        if (state['status'], state['step'], state['parent']) != ('archived_student', END, None):
            raise ValueError('需要已确认的 120 步学生档案')
        if tuple(source_contract[key] for key in ('protocol', 'task', 'profile', 'seed')) != (
                'course-v1', '2x5', 'basic', 13000):
            raise ValueError('档案与该对照的场景合同不符')
        contract = {'schema_version': 1, 'archive_root': str(archive.root), 'archive_id': source.name,
                    'start_step': START, 'end_step': END, 'purpose': 'local_lift_diagnostic',
                    'control': 'archived_applied_action',
                    'correction': {'field': 'left_gripper_target', 'index': GRIPPER, 'value': 0.0},
                    'criterion': {'last_steps': 5, 'minimum_rise_mm': 10.0}}
        put(path, contract)
    if not ledger.find('experiment_registered'):
        ledger.add('experiment_registered', contract='contract.json', archive_id=contract['archive_id'])
    return contract


def run(args):
    folder = Path(args.experiment).resolve()
    if not re.fullmatch(r'\d{8}_\d{6}_\d{6}_\d{3,}', folder.name):
        raise ValueError('实验目录名使用 YYYYMMDD_HHMMSS_ffffff_序号')
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(folder)
        contract = initialize(ledger, args)
        if args.init_only:
            return {'experiment': str(folder), 'events': len(ledger.rows)}
        return execute(ledger, contract, args.interrupt_after_control)


def execute(ledger, contract, interrupt):
    summary_path = ledger.folder / 'summary.json'
    results = [run_branch(ledger, contract, role, interrupt) for role in ROLES]
    control, correction = results
    if not control['window_complete'] or not correction['window_complete']:
        decision = 'comparison_incomplete'
    elif correction['local_lift_screen'] and not control['local_lift_screen']:
        decision = 'correction_passed_local_lift_screen'
    elif correction['local_lift_screen']:
        decision = 'both_passed_local_lift_screen'
    else:
        decision = 'correction_did_not_pass_local_lift_screen'
    outcome = {'archive_id': contract['archive_id'], 'start_step': START, 'end_step': END,
               'control': control, 'correction': correction, 'decision': decision,
               'delta_peak_cookie_rise_mm': correction['peak_cookie_rise_mm'] - control['peak_cookie_rise_mm'],
               'delta_final_cookie_rise_mm': correction['final_max_cookie_rise_mm'] - control['final_max_cookie_rise_mm'],
               'data_admission': 'not_admitted'}
    if not ledger.find('comparison_completed'):
        ledger.add('comparison_completed', decision=decision, summary='summary.json')
    if not summary_path.exists():
        put(summary_path, outcome)
    elif get(summary_path) != outcome:
        raise ValueError('现有对照摘要与账本不一致')
    return outcome


def run_branch(ledger, contract, role, interrupt):
    from .lift_sim import LiftRun

    binding = ledger.find('branch_bound', role=role)
    if not binding:
        # 先登记固定目录，再创建分支。进程重启会找到同一个目录。
        branch_id = f'{datetime.now():%Y%m%d_%H%M%S_%f}_{ROLES.index(role) + 1:03d}'
        binding = [ledger.add('branch_bound', role=role, run_id=branch_id,
                              parent_run_id=contract['archive_id'], branch_step=START)]
    branch_id = binding[0]['run_id']
    done = ledger.find('branch_result', role=role)
    if done:
        result = get(ledger.folder / done[0]['receipt'])
        if (result['run_id'], result['confirmed_step']) != (branch_id, done[0]['confirmed_step']):
            raise ValueError('分支回执与账本不一致')
        return result

    simulation = LiftRun(ledger.folder / 'branches', contract, branch_id, role)
    try:
        receipt = simulation.folder / 'lift_result.json'
        recovered = receipt.exists()
        if recovered:
            result = get(receipt)
            simulation.check_result(result)
        else:
            result = simulation.run(ledger)
            if interrupt and role == 'control':
                # 真实结束当前进程，保留已落盘执行回执给下一次启动。
                os._exit(73)
        ledger.add('branch_result', role=role, run_id=branch_id,
                   receipt=str(receipt.relative_to(ledger.folder)), recovered_from_receipt=recovered,
                   confirmed_step=result['confirmed_step'])
        return result
    finally:
        simulation.service.close()
