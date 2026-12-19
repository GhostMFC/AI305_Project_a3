"""单进程仿真服务：读缓存，写操作按控制步确认。"""
from datetime import datetime
from pathlib import Path
from inspect import signature
import json
import math
import re
from threading import RLock

from .backend import CAMERAS, Course, doctor
from .replay import ReplayOperations


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    return value.tolist()


def put(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                              default=json_default), encoding='utf-8')
    tmp.replace(path)


def get(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bounded_int(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'整数必须在 {low} 到 {high} 之间')
    return value


class Service(ReplayOperations):
    def __init__(self, output_root):
        self.root = Path(output_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.course = self.active = None
        self.sequence = 0

    def close(self):
        if self.course is not None:
            self.course.close()
        self.course = self.active = None

    def call(self, name, arguments):
        # 适配层只调用这里；锁内执行完整调用，不让两个请求改同一环境。
        with self.lock:
            target = getattr(self, f'op_{name}', None)
            if target is None:
                raise ValueError('未知 A3 操作')
            try:
                signature(target).bind(**arguments)
            except TypeError as exc:
                raise ValueError('参数缺失或不支持') from exc
            result = target(**arguments)
            return result if isinstance(result, tuple) else (result, [])

    def op_doctor(self):
        environment = doctor()
        files = environment.pop('asset_versions')
        return {'environment': environment, 'tracked_asset_files': len(files),
                'task': '2x5', 'profile': 'basic', 'protocol': 'course-v1',
                'transport_scope': 'local', 'model_training': False}

    def _new_dir(self):
        self.sequence += 1
        folder = self.root / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_{self.sequence:03d}')
        folder.mkdir()
        return folder

    def _folder(self, run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r'\d{8}_\d{6}_\d{6}_\d{3,}', run_id):
            raise ValueError('无效 run_id')
        folder = self.root / run_id
        if not (folder / 'state.json').is_file():
            raise ValueError('找不到 run_id')
        return folder

    def _record(self, folder, step, file='record.json'):
        return get(folder / 'frames' / f'{step:04d}' / file)

    def _store_frame(self, folder, step, course, row):
        frame = folder / 'frames' / f'{step:04d}'
        course.save_frames(frame)
        put(frame / 'record.json', {'step': step, 'body': course.body(), **row})
        put(frame / 'judge.json', course.snapshot())

    def _start(self, folder, course, max_steps, parent=None):
        step = 0 if parent is None else parent['step']
        state = {'run_id': folder.name, 'step': step, 'max_steps': max_steps,
                 'status': 'paused', 'parent': parent}
        put(folder / 'contract.json', course.contract)
        self._store_frame(folder, step, course, {'archive': 'replayed_rgb'} if parent else {})
        put(folder / 'state.json', state)
        self.close()
        self.course, self.active = course, folder
        return state

    def op_session_open(self, seed=13000, max_steps=32, task='2x5', profile='basic',
                        reset_options=None, construction=None):
        bounded_int(seed, 0, 2**32 - 1)
        bounded_int(max_steps, 1, 12000 if task.startswith('2x10') else 6000)
        course = Course(seed, task=task, profile=profile, reset_options=reset_options,
                        construction=construction)
        try:
            return self._start(self._new_dir(), course, max_steps)
        except BaseException:
            course.close()
            raise

    def _state(self, folder):
        return get(folder / 'state.json')

    def op_session_status(self, run_id):
        folder = self._folder(run_id)
        state = self._state(folder)
        live = self.active == folder
        return {**state, 'live': live, 'control': 'local_teacher' if live else 'none'}

    def _frame(self, folder, step):
        state = self._state(folder)
        bounded_int(step, 0 if state['parent'] is None else state['parent']['step'], state['step'])
        folder = folder / 'frames' / f'{step:04d}'
        record = get(folder / 'record.json')
        return ({'run_id': state['run_id'], 'step': step, 'timing': 'before_next_action',
                 'body': record['body'], 'cameras': list(CAMERAS),
                 'archive': record.get('archive', 'original_rgb')},
                [folder / f'{camera}.png' for camera in CAMERAS])

    def op_observe(self, run_id):
        folder = self._folder(run_id)
        return self._frame(folder, self._state(folder)['step'])

    def op_inspect(self, run_id, step):
        return self._frame(self._folder(run_id), step)

    def op_read_trace(self, run_id, start=0, limit=10):
        folder = self._folder(run_id)
        state = self._state(folder)
        first = state['parent']['step'] if state['parent'] else 0
        bounded_int(start, 0, state['step'])
        bounded_int(limit, 1, 20)
        actual = max(start, first)
        end = min(state['step'], actual + limit)
        # frame k 存的是到达 k 的动作；对外以动作前步号搜索。
        rows = [self._record(folder, k + 1) for k in range(actual, end)]
        return {'run_id': run_id, 'first_step': first, 'confirmed_step': state['step'],
                'next_start': end if end < state['step'] else None, 'rows': rows}

    def _action_path(self, folder, action_id):
        if not isinstance(action_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', action_id):
            raise ValueError('无效 action_id')
        return folder / 'actions' / (action_id + '.json')

    def _action_status(self, folder, action_id, path):
        action = get(path)
        state = self._state(folder)
        start = action['request']['expected_step']
        end = start
        for k in range(start + 1, min(state['step'], start + action['request']['steps']) + 1):
            if self._record(folder, k).get('action_id') != action_id:
                break
            end = k
        result = action['result']
        if result == 'pending' and (self.active != folder or state['status'] == 'unknown_tail'):
            result = 'unknown_tail'
        return {'run_id': folder.name, 'action_id': action_id, 'start_step': start,
                'end_step': end, 'executed_steps': end - start, 'result': result}

    def op_action_status(self, run_id, action_id):
        folder = self._folder(run_id)
        path = self._action_path(folder, action_id)
        if not path.is_file():
            raise ValueError('找不到 action_id')
        return self._action_status(folder, action_id, path)

    def op_act_submit(self, run_id, action_id, expected_step, steps=1, joint=None, delta_rad=None,
                      gripper=None, translation_mm=None, hold=False):
        folder = self._folder(run_id)
        bounded_int(expected_step, 0, self._state(folder)['max_steps'])
        bounded_int(steps, 1, 4)
        if translation_mm is not None:
            if (not isinstance(translation_mm, list) or len(translation_mm) != 3
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in translation_mm)
                    or not 0 < sum(v*v for v in translation_mm) <= 25
                    or gripper is not None or joint is not None or delta_rad is not None or hold):
                raise ValueError('平移必须是有限三维毫米向量，长度不超过5毫米，且不可混用动作')
        elif hold:
            if hold is not True or any(v is not None for v in (gripper, joint, delta_rad)):
                raise ValueError('保持动作不可混用')
        elif gripper is None:
            bounded_int(joint, 0, 6)
            if type(delta_rad) not in (float, int) or not math.isfinite(delta_rad) or not 0 < abs(delta_rad) <= 0.03:
                raise ValueError('delta_rad 的绝对值必须大于 0 且不超过 0.03')
        elif gripper not in ('open', 'close') or joint is not None or delta_rad is not None:
            raise ValueError('夹爪和关节动作二选一')
        request = dict(expected_step=expected_step, steps=steps, joint=joint, delta_rad=delta_rad, gripper=gripper)
        if translation_mm is not None or hold:
            request.update(translation_mm=translation_mm, hold=hold)
        path = self._action_path(folder, action_id)
        if path.exists():
            if get(path)['request'] != request:
                raise ValueError('该 action_id 已关联不同参数')
            return self.op_action_status(run_id, action_id)
        state = self._state(folder)
        if self.active != folder or state['status'] != 'paused':
            raise ValueError('当前回合不可执行；请先查看状态')
        if expected_step != state['step']:
            raise ValueError('步号冲突；请重新观察')
        if expected_step + steps > state['max_steps']:
            raise ValueError('超出回合控制步预算')
        path.parent.mkdir(exist_ok=True)
        put(path, {'request': request, 'result': 'pending'})
        try:
            for _ in range(steps):
                command = self.course.command()
                if translation_mm is not None:
                    command = self.course.relative_command([v / steps for v in translation_mm])
                elif hold:
                    pass
                elif gripper is None:
                    command[joint] += delta_rad
                else:
                    command[7] = float(gripper == 'open')
                applied = self.course.step(command)
                k = state['step'] + 1
                self._store_frame(folder, k, self.course,
                                  dict(action_id=action_id, source='local_teacher', before_step=k - 1,
                                       requested_action=command.tolist(), applied_action=applied.tolist()))
                state['step'] = k
                if self.course.ended or k == state['max_steps']:
                    state['status'] = 'ended' if self.course.ended else 'budget_exhausted'
                put(folder / 'state.json', state)
                if state['status'] != 'paused':
                    break
            put(path, {'request': request, 'result': 'completed'})
        except BaseException:
            # 不再操作可能已经走过未落盘动作的环境。
            self.close()
            confirmed = self._state(folder)
            put(folder / 'state.json', {**confirmed, 'status': 'unknown_tail'})
            raise
        return self.op_action_status(run_id, action_id)
