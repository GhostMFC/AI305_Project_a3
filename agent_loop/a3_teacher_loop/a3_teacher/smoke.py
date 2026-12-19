"""真实环境的短回归，不运行学生策略或训练。"""
from datetime import datetime
from pathlib import Path

from .backend import CAMERAS
from .service import Service, put


def check_replay(svc, call, folder, parent, details):
    branch = call('branch_create', run_id=parent, step=2)
    child = branch['run_id']
    assert branch['parent'] == {'run_id': parent, 'step': 2}
    assert call('observe', run_id=child)['archive'] == 'replayed_rgb'
    assert max(v for k, v in branch['replay'].items() if k.endswith('error')) <= 1e-9
    rejected(lambda: call('act_submit', run_id=parent, action_id='inactive', expected_step=3,
                          gripper='open'), '不可执行')
    result = call('act_submit', run_id=child, action_id='child_move', expected_step=2,
                  joint=2, delta_rad=-0.01)
    assert result['end_step'] == 3 and call('observe', run_id=parent)['step'] == 3
    assert call('branch_verify', run_id=child)['data_admission'] == 'not_admitted'

    # 在物理步已执行后注入落盘异常，确认重启不会把未确认动作当作成功。
    store_frame = svc._store_frame

    def crash(*args):
        raise RuntimeError('smoke：步后归档异常')

    svc._store_frame = crash
    pending = dict(run_id=child, action_id='unknown', expected_step=3, gripper='close')
    try:
        call('act_submit', **pending)
    except RuntimeError as exc:
        assert '步后归档异常' in str(exc)
    else:
        raise AssertionError('故障注入没有生效')
    finally:
        svc._store_frame = store_frame
    assert call('session_status', run_id=child)['status'] == 'unknown_tail'
    assert call('action_status', run_id=child, action_id='unknown')['end_step'] == 3
    with_service = Service(folder)
    try:
        resumed, _ = with_service.call('session_resume', {'run_id': child})
        assert resumed['step'] == 3 and resumed['live'] and resumed['status'] == 'paused'
        retry, _ = with_service.call('act_submit', pending)
        assert retry['executed_steps'] == 0 and retry['result'] == 'unknown_tail'
        final, _ = with_service.call('act_submit', {**pending, 'action_id': 'new_attempt'})
        assert final['end_step'] == 4
        state, _ = with_service.call('session_status', {'run_id': child})
        assert state['status'] == 'budget_exhausted'
        details['replay'] = {'branch': branch, 'resumed': resumed, 'old_action': retry,
                             'new_attempt': final, 'state': state,
                             'judge': with_service.call('branch_verify', {'run_id': child})[0]}
    finally:
        with_service.close()


def rejected(fn, fragment):
    try:
        fn()
    except ValueError as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError('本应拒绝请求')


def run(stage):
    from PIL import Image

    folder = Path('runs') / ('smoke_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    svc = Service(folder)
    call = lambda name, **kw: svc.call(name, kw)[0]
    details = {}
    try:
        run_id = call('session_open', max_steps=4)['run_id']
        meta, images = svc.call('observe', {'run_id': run_id})
        assert meta['step'] == 0 and len(meta['body']) == 16 and len(images) == len(CAMERAS)
        for path in images:
            with Image.open(path) as image:
                assert image.format == 'PNG' and image.mode == 'RGB' and image.size == (256, 256)
                image.load()
        details['observe'] = meta
        if stage in ('control', 'replay'):
            command = dict(run_id=run_id, action_id='joint_1', expected_step=0, joint=1, delta_rad=0.02, steps=2)
            first = call('act_submit', **command)
            assert first['result'] == 'completed' and first['end_step'] == 2
            assert call('act_submit', **command) == first
            assert call('action_status', run_id=run_id, action_id='joint_1') == first
            rejected(lambda: call('act_submit', **{**command, 'steps': 1}), '不同参数')
            rejected(lambda: call('act_submit', **{**command, 'action_id': 'stale'}), '步号冲突')
            rejected(lambda: call('act_submit', **{**command, 'action_id': 'budget', 'expected_step': 2, 'steps': 3}), '预算')
            rejected(lambda: call('act_submit', **{**command, 'action_id': 'unsafe', 'delta_rad': 0.04}), '0.03')
            assert call('inspect', run_id=run_id, step=0) == meta
            assert call('observe', run_id=run_id)['step'] == 2
            trace = call('read_trace', run_id=run_id)['rows']
            assert [row['before_step'] for row in trace] == [0, 1]
            assert trace[0]['body'] != meta['body'] and trace[0]['applied_action'] != trace[1]['applied_action']
            assert trace[0]['applied_action'][8:] == trace[1]['applied_action'][8:]
            second = call('act_submit', run_id=run_id, action_id='grip', expected_step=2, gripper='close')
            assert second['end_step'] == 3
            grip = call('read_trace', run_id=run_id, start=2)['rows'][0]
            assert grip['applied_action'][7] < trace[-1]['applied_action'][7]
            details['control'] = {'joint': first, 'gripper': second, 'trace': trace + [grip]}
        if stage == 'replay':
            check_replay(svc, call, folder, run_id, details)
        put(folder / 'summary.json', details)
        print(folder / 'summary.json')
    finally:
        svc.close()
