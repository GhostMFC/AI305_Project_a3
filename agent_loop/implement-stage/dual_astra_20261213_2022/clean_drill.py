"""当前正式面板 schema 的 CPU 演练；全部成绩/作业为 synthetic，无模型或 GPU。"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'a3_teacher_loop'))
spec = importlib.util.spec_from_file_location(
    'previous_clean_drill', HERE.parent / 'dual_astra_20261213_1830' / 'clean_drill.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

from a3_teacher.contract import build_contract, create_contract
from a3_teacher.course_decision import build_panel
from a3_teacher.ledger import Ledger, read_ledger
from a3_teacher.loop import build_status, resume
from a3_teacher.role_host import Host


def setup(root):
    model = root / 'synthetic_model'
    model.mkdir()
    previous._write_json(model / 'config.json', {})
    previous._write_json(model / 'a3_inference_manifest.json',
                         {'repo_id': 'synthetic/wp7-current-schema'})
    dataset = root / 'synthetic_dataset'
    info = dataset / 'meta' / 'info.json'
    previous._write_json(info, {})
    stat = info.stat()
    manifest = root / 'manifest.json'
    previous._write_json(manifest, {
        'schema_version': 1, 'manifest_id': 'wp7-current-schema',
        'episodes': [{'stage': 'S1-A', 'source': 'synthetic', 'path': str(dataset),
                      'episode_count': 1, 'frame_count': 1,
                      'metadata_snapshot': {'meta/info.json': {
                          'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}}}]})
    contract = build_contract(
        purpose='WP7 synthetic current formal schema drill', parent_dir=model,
        budget={'wall_hours': 8},
        training={'steps': 100, 'seed': 7, 'batch_size': 1, 'lr': 5e-5,
                  'warmup_steps': 0, 'decay_steps': 100, 'decay_lr': 5e-6,
                  'replay_ratio': 0.0, 'initial_checkpoint': str(model)})
    contract.update(stage='S1-A', node_id='n1', data_manifest=str(manifest),
                    formal_panel={
                        'schema_version': 1, 'reserved_next_segment': 1,
                        'reserved_evaluation': .5,
                        'groups': {task: {'tasks': [task], 'profile': 'basic',
                                          'seeds': [22000], 'repeats': 2, 'kind': 'new'}
                                   for task in ('2x5', '2x10')}})
    path, contract = create_contract(root / 'contracts', contract)
    with Ledger(root) as ledger:
        ledger.add('experiment_registered', purpose=contract['purpose'],
                   contract=contract['contract_id'], contract_path=str(path), node_id='n1')
        ledger.add('node_created', node_id='n1', stage='S1-A',
                   contract_id=contract['contract_id'], parent_node_id=None,
                   contract=str(path), data_manifest=str(manifest), initial_checkpoint=str(model),
                   budget={'wall_hours': 8}, best_checkpoint=None, metrics={},
                   old_group_metrics={}, budget_used={})
    return path, contract


def evaluation(root, contract, checkpoint):
    indices, reports = {}, []
    with Ledger(root) as ledger:
        for task, group in contract['formal_panel']['groups'].items():
            exam_id = f'wp7-synthetic-round1-{task}'
            indices[task] = [exam_id]
            max_steps = 12000 if task == '2x10' else 6000
            ledger.add('exam_started', exam_id=exam_id, node_id='n1',
                       contract=contract['contract_id'], model=str(checkpoint),
                       checkpoint=str(checkpoint), task=task, profile='basic', seeds=group['seeds'],
                       repeats=2, max_steps=max_steps, panel='formal', diagnostic_mode='off',
                       synthetic=True)
            for repeat in (1, 2):
                # 落盘标准 benchmark 容器，明确模拟数据；不注入 build_panel 返回值。
                passed = task == '2x5' and repeat == 1
                report = root / 'benchmark_reports' / f'{exam_id}-22000-{repeat}.json'
                previous._write_json(report, {'synthetic': True, 'episodes': [{
                    'seed': 22000, 'success': passed, 'steps': 1 if passed else max_steps,
                    'cookies_in_target': 10 if passed else 0, 'synthetic': True}]})
                reports.append(str(report))
                ledger.add('seed_completed', exam_id=exam_id, node_id='n1', seed=22000,
                           repeat=repeat, attempt=1, valid=True, success=passed,
                           steps=1 if passed else max_steps, task=task, profile='basic',
                           max_steps=max_steps, checkpoint=str(checkpoint), report=str(report),
                           started_at=f'2026-12-13T12:0{repeat}:00+00:00',
                           finished_at=f'2026-12-13T12:0{repeat}:10+00:00',
                           gpu='cpu-synthetic', synthetic=True)
            exam_summary = root / 'benchmark_reports' / f'{exam_id}-summary.json'
            previous._write_json(exam_summary, {'synthetic': True, 'exam_id': exam_id})
            ledger.add('exam_completed', exam_id=exam_id, summary=str(exam_summary))
        event = ledger.add('node_evaluated', node_id='n1', contract_id=contract['contract_id'],
                          round_id=1, exam_ids=indices, step=100, checkpoint=str(checkpoint),
                          panel='formal', attempt=1, valid=True, synthetic=True,
                          metrics={}, old_group_metrics={})
    return event, reports


def business_snapshot(root):
    # 从首次 resume 之前起比较账本和 job 原始字节，缓存不计入业务产物。
    return {str(p.relative_to(root)): p.read_bytes()
            for p in [root / 'events.jsonl', *sorted((root / 'jobs').glob('*.json'))]}


def run():
    import fcntl
    import a3_teacher.ledger as ledger_module
    if ledger_module.fcntl is not fcntl:
        raise RuntimeError('必须使用 Linux 真实 fcntl 锁')
    root = HERE / f'clean_drill_run_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    root.mkdir(parents=True, exist_ok=False)
    items = {}
    summary = {'schema_version': 1, 'kind': 'wp7_current_formal_schema_drill',
               'synthetic_only': True, 'gpu_used': False, 'real_model_called': False,
               'training_started': False, 'lock_backend': 'fcntl.flock (unpatched)',
               'platform': sys.platform, 'run_dir': str(root),
               'started_at': datetime.now(timezone.utc).isoformat(), 'items': items}
    try:
        path, contract = setup(root)
        items['contract_registered'] = {'status': 'passed', 'path': str(path),
                                        'formal_panel': contract['formal_panel']}
        job_id, checkpoint = previous._add_completed_job(root, contract)
        status = build_status(root, contract_id=contract['contract_id'])
        assert status['nodes'][0]['status'] == 'waiting_evaluation', status
        event, reports = evaluation(root, contract, checkpoint)
        panel = build_panel(root, node_id='n1')
        assert panel['groups']['2x5']['perfect_rate'] == .5, panel
        assert panel['groups']['2x10']['perfect_rate'] == 0, panel
        assert panel['latest_job_id'] == job_id and panel['evaluation_seq'] == event['seq']
        assert panel['latest_checkpoint'] == str(checkpoint)
        previous._write_json(root / 'recomputed_panel.json', panel)
        items['current_schema_recomputed'] = {
            'status': 'passed', 'round_id': event['round_id'], 'exam_ids': event['exam_ids'],
            'evaluation_seq': event['seq'], 'benchmark_reports': reports,
            'training_receipt': str(checkpoint.parents[2] / 'training_receipt.json'),
            'panel': panel, 'note': '实际读取临时 benchmark JSON；内容为 synthetic，不是模型成绩。'}
        host = Host(previous._manager_config(root, contract))
        status = host.status()
        decision = host.decide(session_id=status['session_id'], seq=status['status_seq'],
                               node_id='n1', contract_id=contract['contract_id'],
                               action='stop_training', decision_id='wp7-current-schema-stop')
        assert decision['action'] == 'stop_training' and decision['contract_check'] is True
        items['legal_stop_training'] = {'status': 'passed', 'decision': decision}
        previous._unknown_interruption(root, contract, items)
        before = business_snapshot(root)
        first = resume(root)
        after_first = business_snapshot(root)
        second = resume(root)
        after_second = business_snapshot(root)
        assert before == after_first == after_second, 'resume 改动账本或 job'
        assert first == second, '两次 resume 恢复计划不一致'
        items['two_resumes_no_business_changes'] = {
            'status': 'passed', 'ledger_rows': len(read_ledger(root)[0]),
            'job_records': len(list((root / 'jobs').glob('*.json'))),
            'compared': 'before first resume / after first / after second: exact bytes',
            'first_plan': first, 'second_plan': second}
        items['existing_duplicate_regressions'] = {
            'status': 'not_run_here', 'reason': '按任务要求不重复费用/动作已有测试',
            'references': ['a3_teacher_loop/tests/test_teleop.py',
                           'a3_teacher_loop/tests/test_teacher_case.py']}
        summary['overall'] = 'passed' if all(
            item['status'] in ('passed', 'not_run_here') for item in items.values()) else 'failed'
    except Exception as error:
        summary.update(overall='failed', error=repr(error), traceback=traceback.format_exc())
    summary['finished_at'] = datetime.now(timezone.utc).isoformat()
    summary['ledger_snapshot'] = previous._snapshot(root)
    output = root / 'summary.json'
    previous._write_json(output, summary)
    print(json.dumps({'summary': str(output), 'overall': summary['overall']}, ensure_ascii=False))
    return 0 if summary['overall'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(run())
