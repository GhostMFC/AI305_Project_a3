"""从旧课程诊断记录重放学生动作，并生成可供教师读取的档案。"""
import json
from pathlib import Path

from .backend import Course
from .service import Service, bounded_int, get, json_default, put


def compare(actual, expected, label, tolerance):
    import numpy as np

    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'{label} 的形状或数值无效')
    diff = float(np.max(np.abs(a - b)))
    if diff > tolerance:
        raise ValueError(f'{label} 回放误差 {diff:g} 超出 {tolerance:g}')
    return diff


def import_student(service, diagnostic, seed, extra_steps):
    bounded_int(seed, 0, 2**32 - 1)
    bounded_int(extra_steps, 1, 128)
    source = Path(diagnostic).resolve()
    manifest = get(source / 'manifest.json')
    episode = source / f'seed_{seed}'
    result = get(episode / 'result.json')
    if ((manifest['protocol'], manifest['task'], manifest['profile']) != ('course-v1', '2x5', 'basic')
            or not manifest['policy'].startswith('smolvla:') or manifest.get('pi05_scene') is not None):
        raise ValueError('导入仅支持标准 2x5/basic SmolVLA 记录')
    if result['seed'] != seed:
        raise ValueError('结果的场景种子与请求不一致')
    count = bounded_int(result['steps'], 1, 128 - extra_steps)
    with (episode / 'trace.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for _, line in zip(range(count + 1), stream)]
    if len(rows) != count or [row['step'] for row in rows] != list(range(count)):
        raise ValueError('轨迹缺失或步号不连续')
    if bool(rows[-1]['after']['success']) != result['success']:
        raise ValueError('结果与轨迹末步成功标记不一致')
    course = Course(seed, reset_options=result['randomization']['reset_options'])
    folder = service._new_dir()
    try:
        config = json.loads(json.dumps(course.contract['config'], default=json_default))
        if config != manifest['config']:
            raise ValueError('本地环境配置与历史运行不一致')
        for name, value in [('success_hold_steps', 'success_hold_steps'),
                            ('wall_contact_tolerance_m', 'wall_contact_tolerance')]:
            if course.contract['task_config'][name] != manifest[value]:
                raise ValueError(f'评分合同不一致：{name}')
        metrics = dict(body=0.0, applied=0.0, object_position=0.0, object_quaternion=0.0)
        frame = {'archive': 'replayed_rgb'}
        for key in ('cookie_positions', 'cookie_quaternions', 'target_bin_position', 'source_bin_position'):
            compare(course.contract['layout'][key], result['randomization'][key], f'初态 {key}', 1e-8)
        for k, row in enumerate(rows):
            metrics['body'] = max(metrics['body'], compare(course.body(), row['observation_before']['observation.state'], f'第 {k} 步本体', 1e-6))
            service._store_frame(folder, k, course, frame)
            if course.ended:
                raise ValueError('回放提前结束')
            applied = course.step(row['applied_action'])
            metrics['applied'] = max(metrics['applied'], compare(applied, row['applied_action'], f'第 {k} 步施加动作', 1e-10))
            after = row['after']
            metrics['object_position'] = max(metrics['object_position'], compare(course.info['cookie_positions'], after['cookie_positions'], f'第 {k} 步物体位置', 1e-9))
            quaternions = course.env.data.xquat[list(course.env._cookie_bodies)]
            metrics['object_quaternion'] = max(metrics['object_quaternion'], compare(quaternions, after['cookie_quaternions'], f'第 {k} 步物体姿态', 1e-9))
            for key in ('success', 'success_hold_count', 'cookies_in_target', 'cookies_in_source', 'safety_reason'):
                if course.info[key] != after[key]:
                    raise ValueError(f'第 {k} 步裁判字段 {key} 不一致')
            frame = {'archive': 'replayed_rgb', 'before_step': k, 'source': 'smolvla',
                     'requested_action': row['processed_action'], 'applied_action': applied.tolist()}
        service._store_frame(folder, count, course, frame)
        details = {'source': str(source), 'result_status': result['failure_reason'] if not result['success'] else 'success',
                   'original_budget': manifest['max_steps'], 'original_steps': count, 'replay_max_abs_error': metrics,
                   'images': 'replayed_rgb', 'original_full_state_available': False,
                   'policy': manifest['policy'], 'inference_seed': manifest['inference_seed'],
                   'n_action_steps': manifest['n_action_steps'], 'num_steps': manifest['num_steps']}
        put(folder / 'contract.json', course.contract)
        put(folder / 'student_import.json', details)
        state = {'run_id': folder.name, 'step': count, 'max_steps': count + extra_steps,
                 'status': 'archived_student', 'parent': None}
        put(folder / 'state.json', state)
        return {**state, **details}
    finally:
        course.close()


def import_from_cli(diagnostic, seed, extra_steps, root):
    return import_student(Service(root), diagnostic, seed, extra_steps)
