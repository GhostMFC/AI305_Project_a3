"""绕过模型调用，用已归档目标运行一次本地仿真对照。"""
import numpy as np

from .lift_window import END, GRIPPER, START
from .replay import rebuild
from .service import Service, get, put
from .student import compare


class BranchService(Service):
    def __init__(self, root, archive, parent_id):
        super().__init__(root)
        self.archive = archive
        self.parent_id = parent_id

    def _folder(self, run_id):
        # 父档案留在原目录，实验输出只引用它。
        if run_id == self.parent_id:
            return self.archive._folder(run_id)
        return super()._folder(run_id)


class LiftRun:
    def __init__(self, root, contract, run_id, role):
        self.archive = Service(contract['archive_root'])
        self.parent = self.archive._folder(contract['archive_id'])
        self.service = BranchService(root, self.archive, self.parent.name)
        self.folder = root / run_id
        self.role = role
        self.contract = contract

    def measurements(self, step, course):
        frame = self.folder / 'frames' / f'{step:04d}'
        frame.mkdir(parents=True, exist_ok=True)
        put(frame / 'lift_judge.json', {
            'left_eef_z_m': float(course.env.data.site_xpos[course.env._eef_sites[0], 2]),
            'cookie_z_m': course.env.cookie_positions[:, 2].tolist(),
        })

    def start(self):
        course, error = rebuild(self.archive, self.parent, START)
        try:
            self.folder.mkdir(exist_ok=True)
            self.measurements(START, course)
            put(self.folder / 'replay.json', error)
            parent = {'run_id': self.parent.name, 'step': START}
            return self.service._start(self.folder, course, END, parent)
        except BaseException:
            course.close()
            raise

    def validate_step(self, step, command, applied, snapshot):
        original = self.archive._record(self.parent, step)['applied_action']
        indices = [index for index in range(len(original)) if index != GRIPPER]
        request_error = compare(command[indices], np.asarray(original)[indices], '非夹爪请求目标', 0.0)
        applied_error = compare(applied[indices], np.asarray(original)[indices], '非夹爪施加目标', 1e-10)
        checks = {'non_gripper_requested_max_abs_error': request_error,
                  'non_gripper_applied_max_abs_error': applied_error}
        if self.role == 'control':
            expected = self.archive._record(self.parent, step, 'judge.json')
            checks.update(applied_max_abs_error=compare(applied, original, '原动作目标', 1e-10),
                          qpos_max_abs_error=compare(snapshot['qpos'], expected['qpos'], '对照 qpos', 1e-9),
                          qvel_max_abs_error=compare(snapshot['qvel'], expected['qvel'], '对照 qvel', 1e-9))
            for key in ('hold', 'success', 'safety_reason', 'target_count'):
                if snapshot[key] != expected[key]:
                    raise ValueError(f'原动作对照第 {step} 步的 {key} 不一致')
        return checks

    def run(self, ledger):
        service, folder = self.service, self.folder
        state = service._state(folder) if (folder / 'state.json').exists() else self.start()
        if state['status'] == 'paused' and state['step'] < END:
            if service.active != folder:
                state = service.op_session_resume(folder.name)
            self.advance(ledger, state)
        result = self.summarize()
        # 如果最后一帧先于动作回执落盘，按已确认的终点补回执。
        last_id = result['action_ids'][-1]
        action_file = service._action_path(folder, last_id)
        action = get(action_file)
        if action['result'] == 'pending':
            put(action_file, {**action, 'result': 'completed'})
            ledger.add('action_receipt_recovered', role=self.role, run_id=folder.name,
                       action_id=last_id, confirmed_step=result['confirmed_step'])
        put(folder / 'lift_result.json', result)
        return result

    def advance(self, ledger, state):
        service, folder = self.service, self.folder
        previous = ledger.find('attempt_started', role=self.role)
        first = state['step']
        action_id = f'{self.role}_{len(previous) + 1:03d}'
        ledger.add('attempt_started', role=self.role, run_id=folder.name, action_id=action_id,
                   start_step=first, maximum_end_step=END)
        action_file = service._action_path(folder, action_id)
        action_file.parent.mkdir(exist_ok=True)
        request = {'expected_step': first, 'steps': END - first, 'source': 'archived_lift_sequence',
                   'left_gripper_target': self.contract['correction']['value'] if self.role == 'correction' else None}
        put(action_file, {'request': request, 'result': 'pending'})

        for before in range(first, END):
            step = before + 1
            original = self.archive._record(self.parent, step)['applied_action']
            command = np.array(original, dtype=float)
            if self.role == 'correction':
                command[GRIPPER] = request['left_gripper_target']
            course = service.course
            applied = course.step(command)
            checks = self.validate_step(step, command, applied, course.snapshot())
            service._store_frame(folder, step, course, {
                'action_id': action_id, 'source': f'local_lift_{self.role}', 'before_step': before,
                'requested_action': command.tolist(), 'applied_action': applied.tolist(), 'checks': checks,
            })
            self.measurements(step, course)
            state['step'] = step
            if course.ended or step == END:
                state['status'] = 'ended' if course.ended else 'budget_exhausted'
            put(folder / 'state.json', state)
            if state['status'] != 'paused':
                break
        put(action_file, {'request': request, 'result': 'completed'})

    def check_result(self, result):
        if result != self.summarize():
            raise ValueError('已保存回执与确认的动作或观测记录不一致')

    def summarize(self):
        service, folder = self.service, self.folder
        state = service._state(folder)
        if state['step'] <= START or state['status'] not in ('ended', 'budget_exhausted'):
            raise ValueError('分支仍未到达终止边界')
        if state['parent'] != {'run_id': self.parent.name, 'step': START} or state['max_steps'] != END:
            raise ValueError('分支父档案或预算不符')
        measurements = [service._record(folder, step, 'lift_judge.json')
                        for step in range(START, state['step'] + 1)]
        records = [service._record(folder, step) for step in range(START + 1, state['step'] + 1)]
        if [row['before_step'] for row in records] != list(range(START, state['step'])):
            raise ValueError('分支动作前步号不连续')
        judge = service._record(folder, state['step'], 'judge.json')
        heights = np.array([row['cookie_z_m'] for row in measurements])
        rises = (heights[1:] - heights[0]) * 1000
        peak_step, peak_cookie = np.unravel_index(np.argmax(rises), rises.shape)
        rule = self.contract['criterion']
        complete = state['step'] == END and not judge['safety_reason']
        qualifying = (np.flatnonzero(np.all(rises[-rule['last_steps']:] >= rule['minimum_rise_mm'], axis=0))
                      if complete else np.array([], dtype=int))
        verification = service.op_branch_verify(folder.name)
        return {'run_id': folder.name, 'role': self.role, 'start_step': START,
                'confirmed_step': state['step'], 'executed_steps': len(records),
                'action_ids': list(dict.fromkeys(row['action_id'] for row in records)),
                'window_complete': complete, 'replay': get(folder / 'replay.json'),
                'checks': {key: max(row['checks'][key] for row in records) for key in records[0]['checks']},
                'requested_left_gripper_range': self.gripper_range(records, 'requested_action'),
                'applied_left_gripper_range': self.gripper_range(records, 'applied_action'),
                'final_left_eef_rise_mm': (measurements[-1]['left_eef_z_m'] - measurements[0]['left_eef_z_m']) * 1000,
                'peak_cookie_rise_mm': float(rises[peak_step, peak_cookie]),
                'peak_cookie_id': int(peak_cookie), 'peak_cookie_step': START + 1 + int(peak_step),
                'peak_cookie_final_rise_mm': float(rises[-1, peak_cookie]),
                'final_max_cookie_rise_mm': float(np.max(rises[-1])),
                'local_lift_screen': bool(qualifying.size), 'qualifying_cookie_ids': qualifying.tolist(),
                'target_count': judge['target_count'], 'safety_reason': judge['safety_reason'],
                'official': verification['official'], 'style': verification['style'],
                'data_admission': verification['data_admission']}

    @staticmethod
    def gripper_range(records, field):
        values = [row[field][GRIPPER] for row in records]
        return [min(values), max(values)]
