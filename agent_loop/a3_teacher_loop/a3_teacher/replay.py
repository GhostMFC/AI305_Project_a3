"""从确认过的动作前缀重建实际环境。"""
from datetime import datetime
import json
import math


def rebuild(service, folder, step):
    import numpy as np
    from .backend import Course
    from .service import get, json_default

    # 沿父链收集确认记录，再从同一初态开始重放。
    cursor = service._state(folder)
    segments = []
    end, source = step, folder
    while True:
        parent = cursor['parent']
        start = parent['step'] if parent else 0
        segments.append((source, start, end))
        if parent is None:
            break
        end = start
        source = service._folder(parent['run_id'])
        cursor = service._state(source)
    contract = get(folder / 'contract.json')
    course = Course(contract['seed'], reset_options=contract['reset_options'],
                    task=contract['task'], profile=contract['profile'],
                    max_steps=contract.get('max_steps'), construction=contract.get('construction'))
    try:
        normalized = json.loads(json.dumps(course.contract, default=json_default, allow_nan=False))
        if normalized != contract:
            raise ValueError('环境或 reset 合同不一致，拒绝回放')
        error = {'max_applied_abs_error': 0.0, 'qpos_max_abs_error': 0.0,
                 'qvel_max_abs_error': 0.0, 'hold_equal': True}
        for origin, start, end in reversed(segments):
            for k in range(start + 1, end + 1):
                row = service._record(origin, k)
                if course.ended:
                    raise ValueError('回放在预期步之前结束')
                expected = np.asarray(row['applied_action'])
                diff = float(np.max(np.abs(course.step(expected) - expected)))
                error['max_applied_abs_error'] = max(error['max_applied_abs_error'], diff)
                if not math.isfinite(diff) or diff > 1e-10:
                    raise ValueError(f'第 {k} 步施加动作无法复现')
        expected = service._record(folder, step, 'judge.json')
        actual = course.snapshot()
        for key in ('qpos', 'qvel'):
            diff = float(np.max(np.abs(np.asarray(actual[key]) - np.asarray(expected[key]))))
            error[f'{key}_max_abs_error'] = diff
            if not math.isfinite(diff) or diff > 1e-9:
                raise ValueError(f'分叉点 {key} 不一致')
        for key in ('hold', 'success', 'target_count', 'target_columns', 'safety_reason', 'ended'):
            if actual[key] != expected[key]:
                raise ValueError(f'分叉点 {key} 不一致')
        if 'cookie_positions' in expected:
            diff = float(np.max(np.abs(np.asarray(actual['cookie_positions']) - expected['cookie_positions'])))
            if not math.isfinite(diff) or diff > 1e-9:
                raise ValueError(f'分叉点物体位置偏差 {diff:g}')
        return course, error
    except BaseException:
        course.close()
        raise


class ReplayOperations:
    def op_branch_create(self, run_id, step):
        from .service import bounded_int, put

        folder = self._folder(run_id)
        state = self._state(folder)
        first = state['parent']['step'] if state['parent'] else 0
        bounded_int(step, first, state['step'])
        if step >= state['max_steps']:
            raise ValueError('分叉点没有剩余控制预算')
        course, error = rebuild(self, folder, step)
        try:
            if course.ended:
                raise ValueError('不能从已终止环境分叉')
            target = self._new_dir()
            put(target / 'replay.json', error)
            max_steps = state['max_steps']
            if state['status'] == 'archived_student':
                max_steps = step + (max_steps - state['step'])
            branch = self._start(target, course, max_steps, {'run_id': run_id, 'step': step})
        except BaseException:
            course.close()
            raise
        return {**branch, 'replay': error}

    def op_branch_verify(self, run_id):
        folder = self._folder(run_id)
        state = self._state(folder)
        if state['parent'] is None:
            raise ValueError('该回合不是分支')
        judge = self._record(folder, state['step'], 'judge.json')
        # 不公开真值位置；本地短预算未成功不是正式课程失败。
        official = ('safety_stop' if judge['safety_reason'] else
                    'success' if judge['success'] else 'not_evaluated_full_budget')
        return {'run_id': run_id, 'step': state['step'], 'official': official,
                'style': 'not_evaluated', 'data_admission': 'not_admitted'}

    def op_session_resume(self, run_id):
        from .service import get, put

        folder = self._folder(run_id)
        if self.active == folder:
            return self.op_session_status(run_id)
        state = self._state(folder)
        if state['status'] == 'archived_student':
            raise ValueError('学生档案只读；请从确认步创建分支')
        course, error = rebuild(self, folder, state['step'])
        try:
            for path in (folder / 'actions').glob('*.json'):
                action = get(path)
                if action['result'] == 'pending':
                    put(path, {**action, 'result': 'unknown_tail'})
            status = ('ended' if course.ended else 'budget_exhausted' if state['step'] >= state['max_steps']
                      else 'paused')
            put(folder / ('recovery_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'),
                {'run_id': run_id, 'step': state['step'], 'from_status': state['status'],
                 'to_status': status, 'replay': error})
            put(folder / 'state.json', {**state, 'status': status})
            self.close()
            self.course, self.active = course, folder
        except BaseException:
            course.close()
            raise
        return {**self.op_session_status(run_id), 'replay': error}
