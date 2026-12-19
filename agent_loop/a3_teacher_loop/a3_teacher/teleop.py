"""受控教师遥操：从正式失败档案独立重建两条短轨迹，并做离线程序审计。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
import json
import math
import re

from .archive import Archive
from .backend import CAMERAS, Course
from .service import bounded_int, json_default, put


MAX_REWIND = 150
MAX_TELEOP_STEPS = 12000


def _load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _finite_vector(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(type(item) in (int, float) and math.isfinite(item) for item in value))


def _same_vector(left, right, tolerance=1e-9):
    if (not isinstance(left, list) or not isinstance(right, list) or not left or not right
            or not _finite_vector(left, len(left)) or not _finite_vector(right, len(right))):
        return False
    return len(left) == len(right) and max(abs(float(a) - float(b)) for a, b in zip(left, right)) <= tolerance


def _task_profile(archive, task, profile):
    result = archive.result
    randomization = result.get('randomization') or {}
    task = task or result.get('task') or randomization.get('task')
    profile = profile or result.get('profile') or randomization.get('profile') or randomization.get('randomization_profile')
    if not isinstance(task, str) or not task:
        raise ValueError('档案缺少 task，必须由受信宿主显式绑定')
    if not isinstance(profile, str) or not profile:
        raise ValueError('档案缺少 profile，必须由受信宿主显式绑定')
    return task, profile


def _replay_archive(archive, step, *, task, profile, render_cameras=True):
    """从完整 reset 合同重放到动作前 step，不调用模型。"""
    result = archive.result
    randomization = result.get('randomization') or {}
    reset_options = randomization.get('reset_options')
    if not isinstance(reset_options, dict):
        raise ValueError('档案缺少完整 reset_options，拒绝猜测重建')
    seed = result.get('seed', archive.seed)
    manifests = [path for path in (archive.directory / 'manifest.json', archive.directory.parent / 'manifest.json')
                 if path.is_file()]
    manifest = _load(manifests[0]) if manifests else {}
    for key, expected in (('task', task), ('profile', profile)):
        for metadata in (result, manifest):
            if metadata.get(key) is not None and metadata[key] != expected:
                raise ValueError(f'受信场景与档案不一致: {key}')
    if manifest.get('protocol', 'course-v1') != 'course-v1':
        raise ValueError('仅允许重建 course-v1 档案')
    budget = result.get('max_steps', manifest.get('max_steps'))
    bounded_int(budget, 1, MAX_TELEOP_STEPS)
    construction = dict(result.get('construction') or {})
    for key in ('first_grasp', 'tilt_level', 'box_quota', 'success_hold_steps',
                'wall_contact_tolerance_m', 'slot_tolerance_m', 'config_path'):
        if manifest.get(key) is not None:
            construction.setdefault(key, manifest[key])
    course = Course(int(seed), reset_options=reset_options, render_cameras=render_cameras,
                    task=task, profile=profile, max_steps=budget,
                    construction=construction)
    metrics = {'body_max_abs_error': 0.0, 'applied_max_abs_error': 0.0,
               'checked_steps': step}
    try:
        import numpy as np

        # 初态布局与每步物体/裁判均须对原始档案，不能只比较末端或 seed。
        for key in ('cookie_positions', 'cookie_quaternions', 'target_bin_position', 'source_bin_position'):
            if key in randomization:
                actual = np.asarray(course.contract['layout'].get(key), dtype=float)
                expected = np.asarray(randomization[key], dtype=float)
                if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=1e-8, rtol=0):
                    raise ValueError(f'初态布局不一致: {key}')

        for index in range(step):
            row = archive.row(index)
            expected_body = np.asarray(row['observation_before']['observation.state'], dtype=float)
            actual_body = np.asarray(course.body(), dtype=float)
            if expected_body.shape != actual_body.shape:
                raise ValueError(f'第 {index} 步本体维度不一致')
            body_error = float(np.max(np.abs(actual_body - expected_body)))
            metrics['body_max_abs_error'] = max(metrics['body_max_abs_error'], body_error)
            if not math.isfinite(body_error) or body_error > 1e-6:
                raise ValueError(f'第 {index} 步本体重放偏差 {body_error:g}')
            if course.ended:
                raise ValueError(f'重放在第 {index} 步提前结束')
            expected_action = np.asarray(row['applied_action'], dtype=float)
            applied = np.asarray(course.step(expected_action), dtype=float)
            action_error = float(np.max(np.abs(applied - expected_action)))
            metrics['applied_max_abs_error'] = max(metrics['applied_max_abs_error'], action_error)
            if not math.isfinite(action_error) or action_error > 1e-10:
                raise ValueError(f'第 {index} 步施加动作无法复现')
            after = row['after']
            for key in ('success', 'cookies_in_target', 'cookies_in_source', 'safety_reason', 'success_hold_count'):
                if key in after and course.info.get(key) != after[key]:
                    raise ValueError(f'第 {index} 步裁判不一致: {key}')
            if 'cookie_positions' not in after:
                raise ValueError('档案缺少逐步物体位置，无法核验实际重建')
            positions = np.asarray(course.snapshot()['cookie_positions'], dtype=float)
            expected_positions = np.asarray(after['cookie_positions'], dtype=float)
            if positions.shape != expected_positions.shape or not np.allclose(positions, expected_positions, atol=1e-9, rtol=0):
                raise ValueError(f'第 {index} 步物体位置不一致')
        if step <= archive.last_step:
            expected_body = archive.row(step)['observation_before']['observation.state']
            actual_body = course.body()
            body_error = float(np.max(np.abs(np.asarray(actual_body) - np.asarray(expected_body))))
            metrics['body_max_abs_error'] = max(metrics['body_max_abs_error'], body_error)
            if not math.isfinite(body_error) or body_error > 1e-6:
                raise ValueError(f'分叉点本体重放偏差 {body_error:g}')
        return course, metrics
    except BaseException:
        course.close()
        raise


@dataclass
class _Track:
    pair_id: str
    name: str
    run_id: str
    folder: Path
    archive: Archive
    start_step: int
    failure_step: int
    max_steps: int
    task: str
    profile: str
    case: dict
    course: Course | None = None


class TeleopService:
    """一对 A/B 轨迹共享案件身份，但物理环境必须分别独立重建。"""

    def __init__(self, archive_root, output_root, *, cases=None):
        self.archive_root = Path(archive_root).resolve()
        self.output_root = Path(output_root).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.cases = dict(cases or {})
        self._pairs = {}
        self._sequence = 0
        self.lock = RLock()

    def _archive(self, archive_id):
        path = (self.archive_root / archive_id).resolve()
        try:
            path.relative_to(self.archive_root)
        except ValueError:
            raise ValueError('archive_id 越出受信档案根目录') from None
        archive = Archive(path)
        case = dict(archive.case)
        relative = path.relative_to(self.archive_root).as_posix()
        for key, value in self.cases.get(relative, {}).items():
            if key not in case:
                raise ValueError(f'非法案件绑定字段: {key}')
            if case[key] is not None and case[key] != value:
                raise ValueError(f'案件绑定与档案冲突: {key}')
            case[key] = value
        return archive, case

    def _new_pair_id(self):
        from datetime import datetime

        self._sequence += 1
        return datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_{self._sequence:03d}'

    def _save_start_frame(self, track):
        frame = track.folder / 'frames' / f'{track.start_step:06d}'
        track.course.save_frames(frame)
        put(frame / 'record.json', {
            'before_step': track.start_step,
            'state': track.course.body(),
            'source': 'archive_replay',
        })
        put(frame / 'judge.json', track.course.snapshot())

    def _trajectory_path(self, track):
        return track.folder / 'trajectory.json'

    def _trajectory(self, track):
        return _load(self._trajectory_path(track))

    def _write_trajectory(self, track, value):
        put(self._trajectory_path(track), value)
        # 候选导出只包含动作前三相机索引、左臂8维与实际动作；不是正式训练准入。
        put(track.folder / 'left8.json', {
            'pair_id': track.pair_id, 'track': track.name,
            'instruction': value.get('instruction', 'Fill the target box.'),
            'task': track.task, 'profile': track.profile,
            'seed': track.case.get('seed'), 'branch_step': track.start_step,
            'records': [{'step': row['before_step'], 'state': row['left8_state'],
                         'action': row['left8_action'],
                         'images': {camera: str(Path(row['frame_dir']) / f'{camera}.png')
                                    for camera in CAMERAS}}
                        for row in value['records']],
            'admission': 'candidate_only',
        })

    def create_pair(self, archive_id, failure_step, task=None, profile=None, seed=None,
                    max_steps=None):
        archive, case = self._archive(archive_id)
        bounded_int(failure_step, 0, archive.last_step)
        if max_steps is not None:
            bounded_int(max_steps, 1, MAX_TELEOP_STEPS)
        task, profile = _task_profile(archive, task, profile)
        if seed is not None and int(seed) != int(archive.seed):
            raise ValueError('请求 seed 与档案不一致')

        pair_id = self._new_pair_id()
        root = self.output_root / pair_id
        root.mkdir(parents=True)
        starts = {'A': int(failure_step), 'B': max(0, int(failure_step) - MAX_REWIND)}
        tracks = {}
        pending_course = None
        try:
            for name in ('A', 'B'):
                folder = root / name
                folder.mkdir()
                course, replay = _replay_archive(archive, starts[name], task=task, profile=profile)
                pending_course = course
                remaining = course.contract['max_steps'] - starts[name]
                budget = remaining if max_steps is None else min(max_steps, remaining)
                bounded_int(budget, 1, MAX_TELEOP_STEPS)
                run_id = f'{pair_id}_{name}'
                track = _Track(pair_id, name, run_id, folder, archive, starts[name],
                               int(failure_step), budget, task, profile, case, course)
                self._save_start_frame(track)
                source_state = archive.row(starts[name])['observation_before']['observation.state']
                trajectory = {
                    'schema_version': 1,
                    'pair_id': pair_id,
                    'track': name,
                    'run_id': run_id,
                    'case': case,
                    'archive_dir': str(archive.directory),
                    'task': task,
                    'profile': profile,
                    'seed': int(archive.seed),
                    'instruction': 'Fill the target box.',
                    'contract': course.contract,
                    'failure_step': int(failure_step),
                    'start_step': starts[name],
                    'max_teleop_steps': budget,
                    'replay': replay,
                    'source_state': list(source_state),
                    'right_arm_reference': archive.row(0)['applied_action'][8:],
                    'actions': [],
                    'records': [],
                }
                self._write_trajectory(track, trajectory)
                tracks[name] = track
                pending_course = None
        except BaseException:
            if pending_course is not None:
                pending_course.close()
            for track in tracks.values():
                if track.course is not None:
                    track.course.close()
            raise
        self._pairs[pair_id] = tracks
        return {
            'pair_id': pair_id,
            'case': case,
            'tracks': {name: {'run_id': track.run_id, 'start_step': track.start_step}
                       for name, track in tracks.items()},
            'remaining_steps': {name: track.max_steps for name, track in tracks.items()},
        }

    def _track(self, pair_id, track):
        if not isinstance(pair_id, str) or not re.fullmatch(r'\d{8}_\d{6}_\d{6}_\d{3,}', pair_id) or track not in ('A', 'B'):
            raise ValueError('未知 pair_id 或 track')
        if pair_id not in self._pairs:
            tracks = {}
            for name in ('A', 'B'):
                folder = self.output_root / pair_id / name
                data = _load(folder / 'trajectory.json')
                archive_path = Path(data['archive_dir']).resolve()
                relative = archive_path.relative_to(self.archive_root).as_posix()
                archive, case = self._archive(relative)
                if data['case'] != case or data['pair_id'] != pair_id or data['track'] != name:
                    raise ValueError('重启后的案件绑定发生变化')
                tracks[name] = _Track(pair_id, name, data['run_id'], folder, archive,
                                      data['start_step'], data['failure_step'], data['max_teleop_steps'],
                                      data['task'], data['profile'], case)
            self._pairs[pair_id] = tracks
        return self._pairs[pair_id][track]

    def _resume(self, track):
        trajectory = self._trajectory(track)
        if any(row.get('result') != 'completed' for row in trajectory['actions']):
            raise ValueError('存在 pending/unknown 尾部，禁止盲目恢复或推进；须新建授权尝试')
        if track.course is not None:
            return
        course, _ = _replay_archive(track.archive, track.start_step,
                                    task=track.task, profile=track.profile)
        try:
            for row in trajectory['records']:
                if course.ended:
                    raise ValueError('恢复遥操轨迹时环境提前结束')
                if not _same_vector(course.body(), row['before_state'], 1e-6):
                    raise ValueError('恢复遥操轨迹时本体不一致')
                applied = course.step(row['applied_action'])
                if not _same_vector(applied.tolist(), row['applied_action'], 1e-10):
                    raise ValueError('恢复遥操轨迹时实际动作不一致')
                snapshot = json.loads(json.dumps(course.snapshot(), default=json_default))
                if snapshot != row['judge']:
                    raise ValueError('恢复遥操轨迹时物体或裁判不一致')
            track.course = course
        except BaseException:
            course.close()
            raise

    def load_pair(self, pair_id):
        """仅加载磁盘身份，不创建环境；恢复推进仍显式拒绝未知尾部。"""
        self._track(pair_id, 'A')
        tracks = self._pairs[pair_id]
        return {'pair_id': pair_id, 'case': tracks['A'].case,
                'tracks': {name: {'run_id': item.run_id, 'start_step': item.start_step,
                                  'step': item.start_step + len(self._trajectory(item)['records'])}
                           for name, item in tracks.items()}}

    def select_track(self, pair_id, track):
        item = self._track(pair_id, track)
        self._resume(item)
        trajectory = self._trajectory(item)
        return {'pair_id': pair_id, 'track': track, 'run_id': item.run_id,
                'step': item.start_step + len(trajectory['records']),
                'remaining_steps': item.max_steps - len(trajectory['records'])}

    def observe(self, pair_id, track, cameras=None):
        item = self._track(pair_id, track)
        self._resume(item)
        requested = list(CAMERAS if cameras is None else cameras)
        if not requested or any(camera not in CAMERAS for camera in requested):
            raise ValueError('cameras 只能从三路课程相机中选择')
        trajectory = self._trajectory(item)
        step = item.start_step + len(trajectory['records'])
        frame = item.folder / 'live' / f'{step:06d}'
        item.course.save_frames(frame)
        return ({'pair_id': pair_id, 'track': track, 'run_id': item.run_id,
                 'step': step, 'timing': 'before_next_action', 'body': item.course.body(),
                 'cameras': requested}, [frame / f'{camera}.png' for camera in requested])

    def _action(self, item, request):
        course = item.course
        command = course.command()
        translation = request.get('translation_mm')
        if translation is not None:
            command = course.relative_command([float(value) / request['steps'] for value in translation])
        elif request.get('hold'):
            pass
        elif request.get('gripper') is None:
            command[request['joint']] += request['delta_rad']
        else:
            command[7] = float(request['gripper'] == 'open')
        return command

    def act_submit(self, pair_id, track, action_id, expected_step, steps=1, joint=None,
                   delta_rad=None, gripper=None, translation_mm=None, hold=False):
        item = self._track(pair_id, track)
        if not isinstance(action_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', action_id):
            raise ValueError('无效 action_id')
        bounded_int(steps, 1, 4)
        bounded_int(expected_step, item.start_step, item.start_step + item.max_steps)
        if type(hold) is not bool:
            raise ValueError('hold 必须为布尔值')
        trajectory = self._trajectory(item)
        current = item.start_step + len(trajectory['records'])
        request = {'expected_step': int(expected_step), 'steps': int(steps), 'joint': joint,
                   'delta_rad': delta_rad, 'gripper': gripper,
                   'translation_mm': translation_mm, 'hold': bool(hold)}
        existing = next((row for row in trajectory['actions'] if row['action_id'] == action_id), None)
        if existing is not None:
            if existing['request'] != request:
                raise ValueError('该 action_id 已绑定不同参数')
            return self.action_status(pair_id, track, action_id)
        if int(expected_step) != current:
            raise ValueError('步号冲突，请重新观察')
        self._resume(item)
        if item.course.ended:
            raise ValueError('环境已结束，禁止继续动作')
        if len(trajectory['records']) + int(steps) > item.max_steps:
            raise ValueError('超出双轨短动作预算')

        if translation_mm is not None:
            if (not _finite_vector(translation_mm, 3)
                    or not 0 < sum(float(v) ** 2 for v in translation_mm) <= 25
                    or any(value is not None for value in (joint, delta_rad, gripper)) or hold):
                raise ValueError('平移必须是有限三维毫米向量，范数不超过5毫米且不可混用')
        elif hold:
            if any(value is not None for value in (joint, delta_rad, gripper)):
                raise ValueError('保持动作不可混用')
        elif gripper is None:
            bounded_int(joint, 0, 6)
            if (type(delta_rad) not in (int, float) or not math.isfinite(delta_rad)
                    or not 0 < abs(float(delta_rad)) <= 0.03):
                raise ValueError('delta_rad 绝对值必须大于0且不超过0.03')
        elif gripper not in ('open', 'close') or joint is not None or delta_rad is not None:
            raise ValueError('夹爪和关节动作二选一')

        action_row = {'action_id': action_id, 'request': request,
                      'start_record': len(trajectory['records']), 'result': 'pending'}
        trajectory['actions'].append(action_row)
        self._write_trajectory(item, trajectory)
        try:
            for _ in range(int(steps)):
                before = item.start_step + len(trajectory['records'])
                before_state = item.course.body()
                frame = item.folder / 'frames' / f'{before:06d}'
                item.course.save_frames(frame)
                command = self._action(item, request)
                applied = item.course.step(command)
                judge = item.course.snapshot()
                record = {
                    'action_id': action_id,
                    'before_step': before,
                    'before_state': before_state,
                    'frame_dir': str(frame.resolve()),
                    'requested_action': command.tolist(),
                    'applied_action': applied.tolist(),
                    'left8_state': before_state[:8],
                    'left8_action': applied.tolist()[:8],
                    'judge': judge,
                }
                trajectory['records'].append(record)
                self._write_trajectory(item, trajectory)
                if item.course.ended:
                    break
            action_row['result'] = 'completed'
            action_row['end_record'] = len(trajectory['records'])
            self._write_trajectory(item, trajectory)
        except BaseException:
            action_row['result'] = 'unknown_tail'
            self._write_trajectory(item, trajectory)
            item.course.close()
            item.course = None
            raise
        return self.action_status(pair_id, track, action_id)

    def action_status(self, pair_id, track, action_id):
        item = self._track(pair_id, track)
        trajectory = self._trajectory(item)
        action = next((row for row in trajectory['actions'] if row['action_id'] == action_id), None)
        if action is None:
            raise ValueError('找不到 action_id')
        executed = sum(row['action_id'] == action_id for row in trajectory['records'])
        return {'pair_id': pair_id, 'track': track, 'run_id': item.run_id,
                'action_id': action_id, 'result': ('unknown_tail' if action['result'] == 'pending' and item.course is None else action['result']),
                'start_step': action['request']['expected_step'],
                'end_step': action['request']['expected_step'] + executed,
                'executed_steps': executed}

    def session_resume(self, pair_id, track):
        item = self._track(pair_id, track)
        self._resume(item)
        trajectory = self._trajectory(item)
        return {'pair_id': pair_id, 'track': track, 'run_id': item.run_id,
                'step': item.start_step + len(trajectory['records']),
                'remaining_steps': item.max_steps - len(trajectory['records']),
                'state': 'ended' if item.course.ended else 'paused'}

    # MCP 前缀入口，避免和原 Service 同名工具冲突。
    def op_teleop_select_track(self, **kwargs):
        return self.select_track(**kwargs)

    def op_teleop_observe(self, **kwargs):
        return self.observe(**kwargs)

    def op_teleop_act_submit(self, **kwargs):
        return self.act_submit(**kwargs)

    def op_teleop_action_status(self, **kwargs):
        return self.action_status(**kwargs)

    def op_teleop_resume(self, **kwargs):
        return self.session_resume(**kwargs)

    def audit_pair(self, pair_id, teacher_review=None):
        self._track(pair_id, 'A')
        tracks = self._pairs[pair_id]
        result = audit_saved_pair(self._trajectory_path(tracks['A']),
                                  self._trajectory_path(tracks['B']))
        audit_path = self.output_root / pair_id / 'program_audit.json'
        put(audit_path, result)
        result['program_audit'] = str(audit_path.resolve())
        result['teacher_review'] = teacher_review
        result['dataset_path'] = str((self.output_root / pair_id).resolve())
        return result

    def export_pair(self, pair_id, dataset_path):
        self._track(pair_id, 'A')
        tracks = self._pairs[pair_id]
        return export_pair(self._trajectory_path(tracks['A']), self._trajectory_path(tracks['B']), dataset_path)

    def call(self, name, arguments):
        with self.lock:
            target = getattr(self, 'op_' + name, None)
            if target is None:
                raise ValueError('未知 teleop 工具')
            value = target(**arguments)
            return value if isinstance(value, tuple) else (value, [])

    def close(self):
        for tracks in self._pairs.values():
            for item in tracks.values():
                if item.course is not None:
                    item.course.close()
                    item.course = None


def _audit_track(path):
    path = Path(path).resolve()
    reasons = []
    try:
        data = _load(path)
    except (OSError, json.JSONDecodeError) as error:
        return {'ok': False, 'path': str(path), 'reasons': [f'无法读取轨迹: {error}']}

    required = ('pair_id', 'track', 'archive_dir', 'start_step', 'failure_step',
                'source_state', 'right_arm_reference', 'actions', 'records', 'case')
    if any(key not in data for key in required):
        return {'ok': False, 'path': str(path), 'reasons': ['轨迹元数据字段不完整']}
    try:
        archive = Archive(data['archive_dir'])
        source = archive.row(int(data['start_step']))['observation_before']['observation.state']
    except Exception as error:
        return {'ok': False, 'path': str(path), 'reasons': [f'无法复核源档案: {error}']}

    checks = {}
    checks['start_alignment'] = _same_vector(list(source), data['source_state'], 1e-6)
    if not checks['start_alignment']:
        reasons.append('轨迹起点与源档案动作前本体不一致')

    actions = data['actions'] if isinstance(data['actions'], list) else []
    action_ids = [row.get('action_id') for row in actions if isinstance(row, dict)]
    checks['action_idempotency'] = (len(actions) == len(action_ids)
                                    and len(action_ids) == len(set(action_ids))
                                    and all(row.get('result') == 'completed' for row in actions))
    if not checks['action_idempotency']:
        reasons.append('action id 重复或存在未确认尾部')

    records = data['records'] if isinstance(data['records'], list) else []
    expected_steps = list(range(int(data['start_step']), int(data['start_step']) + len(records)))
    checks['trace_alignment'] = ([row.get('before_step') for row in records] == expected_steps
                                 and len(records) <= int(data.get('max_teleop_steps', 0))
                                 and all(row.get('action_id') in action_ids for row in records))
    for action in actions:
        matched = [row for row in records if row.get('action_id') == action.get('action_id')]
        request = action.get('request', {})
        start = request.get('expected_step')
        count = request.get('steps')
        if (type(start) is not int or type(count) is not int or not 1 <= count <= 4
                or not matched or len(matched) > count
                or [row.get('before_step') for row in matched] != list(range(start, start + len(matched)))):
            checks['trace_alignment'] = False
    if not checks['trace_alignment']:
        reasons.append('动作前步号不连续或错位')

    frame_ok = True
    for row in records:
        frame_dir = Path(row.get('frame_dir', ''))
        if not frame_dir.is_dir():
            frame_ok = False
            break
        for camera in CAMERAS:
            image = frame_dir / f'{camera}.png'
            if not image.is_file() or image.stat().st_size <= 0:
                frame_ok = False
                break
            try:
                from PIL import Image

                with Image.open(image) as decoded:
                    decoded.verify()
            except Exception:
                frame_ok = False
    checks['frame_integrity'] = frame_ok and bool(records)
    if not checks['frame_integrity']:
        reasons.append('三路动作前画面缺失、为空或轨迹无动作')

    right = data['right_arm_reference']
    left8_ok = True
    for row in records:
        state = row.get('before_state')
        applied = row.get('applied_action')
        if (not _finite_vector(state, 16) or not _finite_vector(applied, 16)
                or row.get('left8_state') != state[:8]
                or row.get('left8_action') != applied[:8]
                or not _same_vector(applied[8:], right, 1e-9)):
            left8_ok = False
            break
    checks['left8_constant_right_arm'] = left8_ok and bool(records)
    if not checks['left8_constant_right_arm']:
        reasons.append('left8 导出或右臂恒定约束不成立')

    checks['safety_clear'] = bool(records) and all(row.get('judge', {}).get('safety_reason') is None
                                                   for row in records)
    if not checks['safety_clear']:
        reasons.append('轨迹出现 safety stop')
    # 搬运中的饼干允许离盒，完成后的活动饼干必须全部留在容器内。
    checks['outside_clear'] = bool(records) and int(records[-1].get('judge', {}).get('outside_count', 1)) == 0
    if not checks['outside_clear']:
        reasons.append('轨迹存在盒外活动物体')

    final = records[-1].get('judge', {}) if records else {}
    target_counts = final.get('target_counts')
    target_quotas = final.get('target_quotas')
    quota_ok = (isinstance(target_counts, list) and isinstance(target_quotas, list)
                and len(target_counts) == len(target_quotas)
                and all(int(actual) == int(required)
                        for actual, required in zip(target_counts, target_quotas)))
    checks['release_stable'] = bool(records) and quota_ok and final.get('released') is True \
        and final.get('success') is True \
        and int(final.get('hold', 0)) >= int(final.get('required_hold', 1))
    if not checks['release_stable']:
        reasons.append('末态未达到配额、释放且稳定保持')

    # 独立重放实际动作、状态和三路像素，拒绝伪造裁判 JSON 或错位/复用画面。
    try:
        _verify_physics(data, records)
        checks['physics_replay'] = True
    except Exception as error:
        checks['physics_replay'] = False
        reasons.append(f'实际物理/画面重审失败: {error}')

    return {'ok': all(checks.values()), 'path': str(path), 'pair_id': data.get('pair_id'),
            'track': data.get('track'), 'case': data.get('case'), 'checks': checks,
            'reasons': reasons, 'records': len(records), 'start_step': data.get('start_step'),
            'failure_step': data.get('failure_step')}


def _verify_physics(data, records):
    import numpy as np
    from PIL import Image

    archive = Archive(data['archive_dir'])
    course, _ = _replay_archive(archive, data['start_step'], task=data['task'], profile=data['profile'])
    try:
        if data.get('instruction') != 'Fill the target box.':
            raise ValueError('课程指令不一致')
        if data.get('seed') != archive.seed or data.get('case', {}).get('archive_id') != str(archive.directory):
            raise ValueError('种子或源档案身份不一致')
        normalized_contract = json.loads(json.dumps(course.contract, default=json_default))
        if normalized_contract != data.get('contract'):
            raise ValueError('任务/profile/reset/布局合同不一致')
        if 0 <= int(data['seed']) <= 9:
            raise ValueError('最终考试种子禁止遥操准入')
        if not _same_vector(course.command()[8:].tolist(), data['right_arm_reference']):
            raise ValueError('右臂参考不等于真实起点命令')
        for row in records:
            if course.ended or not _same_vector(course.body(), row['before_state'], 1e-6):
                raise ValueError('动作前状态错位或终止后仍有动作')
            for camera in CAMERAS:
                with Image.open(Path(row['frame_dir']) / f'{camera}.png') as image:
                    actual = np.asarray(image)
                    expected = np.asarray(course.observation[f'observation.images.{camera}'])
                    if actual.shape != expected.shape or not np.array_equal(actual, expected):
                        raise ValueError(f'动作前三路像素错位: {camera}')
            applied = course.step(np.asarray(row['applied_action']))
            if not _same_vector(applied.tolist(), row['applied_action'], 1e-10):
                raise ValueError('施加动作不能复现')
            snapshot = json.loads(json.dumps(course.snapshot(), default=json_default))
            if snapshot != row['judge']:
                raise ValueError('实际裁判/物体与落盘记录不一致')
    finally:
        course.close()


def audit_saved_pair(trajectory_a, trajectory_b):
    """对实际落盘双轨重新审计；不读取任何调用方 passed/approved 布尔。"""
    def checked(path):
        try:
            return _audit_track(path)
        except Exception as error:
            return {'ok': False, 'reasons': [f'轨迹格式无效: {error}']}

    a = checked(trajectory_a)
    b = checked(trajectory_b)
    reasons = list(a.get('reasons', ())) + list(b.get('reasons', ()))
    distinct = Path(trajectory_a).resolve() != Path(trajectory_b).resolve()
    same_pair = a.get('pair_id') and a.get('pair_id') == b.get('pair_id')
    tracks_ok = {a.get('track'), b.get('track')} == {'A', 'B'}
    same_case = a.get('case') == b.get('case') and a.get('case') is not None
    rewind_ok = (a.get('start_step') == a.get('failure_step')
                 and b.get('start_step') == max(0, int(b.get('failure_step') or 0) - MAX_REWIND)
                 and a.get('failure_step') == b.get('failure_step'))
    duplicate = False
    try:
        left, right = _load(trajectory_a), _load(trajectory_b)
        duplicate = ([{'state': r['before_state'], 'action': r['applied_action']} for r in left['records']]
                     == [{'state': r['before_state'], 'action': r['applied_action']} for r in right['records']])
    except Exception:
        duplicate = True
    if not distinct:
        reasons.append('A/B 必须是独立轨迹文件')
    if not same_pair:
        reasons.append('A/B pair_id 不一致')
    if not tracks_ok:
        reasons.append('A/B 轨迹标签不完整')
    if not same_case:
        reasons.append('A/B 案件绑定不一致')
    if not rewind_ok:
        reasons.append('A/B 起点不满足失败前与提前150步合同')
    if duplicate:
        reasons.append('两条轨迹的实际状态动作完全重复')
    ok = bool(a.get('ok') and b.get('ok') and distinct and same_pair and tracks_ok
              and same_case and rewind_ok and not duplicate)
    return {'ok': ok, 'passed': ok, 'trajectory_count': 2,
            'trajectories': [str(Path(trajectory_a).resolve()), str(Path(trajectory_b).resolve())],
            'pair_id': a.get('pair_id') if same_pair else None,
            'case': a.get('case') if same_case else None,
            'trajectory_a': str(Path(trajectory_a).resolve()),
            'trajectory_b': str(Path(trajectory_b).resolve()),
            'program_audit': {'A': a, 'B': b, 'independent_tracks': distinct,
                              'same_case': same_case, 'rewind_contract': rewind_ok,
                              'duplicate_trajectories': duplicate},
            'reasons': reasons}


def export_pair(trajectory_a, trajectory_b, dataset_path, **kwargs):
    from .teleop_export import export_pair as write_export

    return write_export(trajectory_a, trajectory_b, dataset_path, **kwargs)


def validate_saved_export(trajectory_a, trajectory_b, dataset_path):
    from .teleop_export import validate_saved_export as validate

    return validate(trajectory_a, trajectory_b, dataset_path)
