"""用真实子进程验证第 90 步对照的中断恢复。"""
from datetime import datetime
import json
from pathlib import Path
import subprocess

from local_smoke import ROOT, worker_command

ARCHIVE_ID = '20261207_203133_859745_001'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def events(folder):
    return [json.loads(line) for line in (folder / 'events.jsonl').read_text(encoding='utf-8').splitlines()]


def records(folder):
    # 保存文件内容和修改时间，识别结果被重写或新增动作记录。
    return {path.relative_to(folder).as_posix(): (path.stat().st_mtime_ns, path.read_bytes())
            for path in folder.rglob('*') if path.is_file() and path.name != '.writer.lock'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    experiment = Path('runs', 'lift_window', f'{datetime.now():%Y%m%d_%H%M%S_%f}_001')
    folder = ROOT / experiment
    command = worker_command('-m', 'a3_teacher', 'lift-window', '--experiment', experiment.as_posix())
    print(f'实验目录 {folder}', flush=True)
    interrupted = subprocess.run(command + ['--archive-root', 'runs/dsh_preview', '--archive-id', ARCHIVE_ID,
                                            '--interrupt-after-control'], cwd=ROOT)
    require(interrupted.returncode == 73, f'预期中断码 73，实际为 {interrupted.returncode}')
    before_events = events(folder)
    require([row['event'] for row in before_events] == ['experiment_registered', 'branch_bound', 'attempt_started'],
            '中断点应位于动作落盘后、实验结果入账前')
    control = folder / 'branches' / before_events[1]['run_id']
    before = records(control)
    action_id = before_events[2]['action_id']
    receipt = read_json(control / 'lift_result.json')
    status = read_json(control / 'actions' / f'{action_id}.json')
    require((status['result'], receipt['confirmed_step'], receipt['executed_steps']) == ('completed', 120, 30),
            '中断前对照动作回执必须已经完成')
    require(not (folder / 'summary.json').exists(), '中断前不应有实验摘要')

    resumed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    if resumed.returncode:
        raise RuntimeError(resumed.stderr)
    require(records(control) == before, '恢复改写了对照分支或增加了动作记录')
    after_events = events(folder)
    require(after_events[:len(before_events)] == before_events, '恢复改写了原实验事件')
    for role in ('control', 'correction'):
        for event in ('branch_bound', 'attempt_started', 'branch_result'):
            count = sum(row['event'] == event and row.get('role') == role for row in after_events)
            require(count == 1, f'{role} 的 {event} 应只出现一次')
    control_results = [row for row in after_events if row['event'] == 'branch_result' and row['role'] == 'control']
    require(control_results[0]['recovered_from_receipt'], '恢复没有使用已落盘对照回执')
    summary = read_json(folder / 'summary.json')
    require(all(summary[role]['window_complete'] and summary[role]['executed_steps'] == 30
                for role in ('control', 'correction')), '两条真实分支都应走完 30 步')
    control_summary, correction = summary['control'], summary['correction']
    require(all(value == 0 for value in control_summary['checks'].values()), '对照未逐步精确复现原档案')
    require(all(value == 0 for value in correction['checks'].values()), '纠正改变了非夹爪目标')
    require(correction['requested_left_gripper_range'] == [0.0, 0.0]
            and correction['applied_left_gripper_range'] != control_summary['applied_left_gripper_range'],
            '纠正没有实际改变夹爪施加目标')
    correction_folder = folder / 'branches' / correction['run_id']
    require(read_json(control / 'frames/0090/judge.json') ==
            read_json(correction_folder / 'frames/0090/judge.json'), '两个分支的第 90 步状态不相同')
    expected = records(folder)
    repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    if repeated.returncode:
        raise RuntimeError(repeated.stderr)
    require(records(folder) == expected, '再次调用产生了新动作、事件或结果写入')
    report = {'interrupted_exit_code': interrupted.returncode, 'resumed_exit_code': resumed.returncode,
              'repeat_exit_code': repeated.returncode, 'control_run_id': control.name,
              'control_action_id': action_id, 'control_confirmed_step_before_and_after': 120,
              'control_files_verified_unchanged': len(before), 'events_before': len(before_events),
              'events_after': len(after_events), 'control_execution_attempts': 1,
              'control_result_recovered_from_receipt': True, 'repeat_changed_files': 0}
    (folder / 'recovery_check.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
