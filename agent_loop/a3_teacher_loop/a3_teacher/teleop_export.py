"""复用 LeRobot v3 writer 导出遥操候选，并逐条核对数据与视频。"""

from pathlib import Path
import json
import math

from .backend import CAMERAS
from .service import get, put


INSTRUCTION = 'Fill the target box.'


def _dependencies():
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        import pyarrow.parquet
        import cv2
        import numpy
        from PIL import Image
    except ImportError as error:
        raise RuntimeError('缺少 LeRobot v3/pyarrow/视频导出依赖，拒绝创建候选数据集') from error
    return LeRobotDataset


def _sources(a, b):
    from .teleop import audit_saved_pair

    audited = audit_saved_pair(a, b)
    if not audited.get('ok'):
        raise ValueError(f'双轨程序重审未通过: {audited.get("reasons")}')
    tracks = [get(Path(a)), get(Path(b))]
    if [track['track'] for track in tracks] != ['A', 'B']:
        raise ValueError('导出必须按 A、B 顺序绑定 episode 0、1')
    return tracks


def export_pair(trajectory_a, trajectory_b, dataset_path, *, repo_id='local/a3-teleop', fps=20):
    """宿主专用：不覆盖目录，不替代教师审查或 ledger 准入。"""
    import numpy as np
    from PIL import Image

    dataset_type = _dependencies()
    if type(fps) is not int or fps != 20:
        raise ValueError('课程导出固定使用 20 Hz')
    root = Path(dataset_path).resolve()
    if root.exists():
        raise FileExistsError('拒绝覆盖已有导出目录')
    tracks = _sources(trajectory_a, trajectory_b)
    first = Path(tracks[0]['records'][0]['frame_dir']) / f'{CAMERAS[0]}.png'
    with Image.open(first) as image:
        width, height = image.size
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (8,),
                              'names': [f'L_state_{i}' for i in range(8)]},
        'action': {'dtype': 'float32', 'shape': (8,),
                   'names': [f'L_action_{i}' for i in range(8)]},
    }
    for camera in CAMERAS:
        features[f'observation.images.{camera}'] = {
            'dtype': 'video', 'shape': (height, width, 3),
            'names': ['height', 'width', 'channels'],
        }
    # 使用项目 recording.py 同一 writer，不补造不存在的速度、力或末端姿态。
    dataset = dataset_type.create(repo_id=repo_id, root=root, fps=fps,
                                  robot_type='A3_dual_arm', features=features,
                                  use_videos=True, image_writer_threads=3)
    try:
        for track in tracks:
            for row in track['records']:
                frame = {'observation.state': np.asarray(row['left8_state'], dtype=np.float32),
                         'action': np.asarray(row['left8_action'], dtype=np.float32),
                         'task': INSTRUCTION}
                for camera in CAMERAS:
                    with Image.open(Path(row['frame_dir']) / f'{camera}.png') as image:
                        pixels = np.asarray(image.convert('RGB')).copy()
                    if pixels.shape != (height, width, 3):
                        raise ValueError('三路画面尺寸不一致')
                    frame[f'observation.images.{camera}'] = pixels
                dataset.add_frame(frame)
            dataset.save_episode()
        dataset.finalize()
    except BaseException:
        # 失败产物保留供排查，绝不标记为完整或覆盖后重试。
        put(root / 'teleop_export_failed.json', {'reason': 'writer 未完整结束', 'admission': 'rejected'})
        raise
    put(root / 'teleop_export.json', {
        'schema_version': 1, 'pair_id': tracks[0]['pair_id'],
        'trajectories': [str(Path(p).resolve()) for p in (trajectory_a, trajectory_b)],
        'instruction': INSTRUCTION, 'fps': fps, 'admission': 'candidate_only',
        'episodes': [{'episode_index': i, 'track': track['track'],
                      'frames': len(track['records']), 'case': track['case'],
                      'task': track['task'], 'profile': track['profile'],
                      'seed': track['seed'], 'branch_step': track['start_step']}
                     for i, track in enumerate(tracks)],
    })
    put(root / 'collection_summary.json', {
        'task': 'cookie_transfer', 'protocol': 'course-v1', 'training_arm_mode': 'left',
        'training_joint_order': 'L_q1..L_q7,L_gripper', 'environment_action_dim': 16,
        'instruction': INSTRUCTION, 'source': 'teacher_teleop', 'episodes': 2,
        'admission': 'candidate_only',
    })
    result = validate_saved_export(trajectory_a, trajectory_b, root)
    put(root / 'teleop_export_validation.json', result)
    if not result['ok']:
        raise ValueError(f'候选导出未通过落盘核验: {result["reasons"]}')
    return {**result, 'dataset_path': str(root)}


def _parquet_rows(directory):
    import pyarrow.parquet as pq

    paths = sorted(directory.rglob('*.parquet'))
    if not paths:
        raise ValueError(f'缺少 parquet: {directory}')
    return [row for path in paths for row in pq.read_table(path).to_pylist()]


def _video_frames(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'视频无法解码: {path}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'视频无有效帧或帧率: {path}')
    return fps, frames


def _validate(trajectory_a, trajectory_b, dataset_path):
    import numpy as np
    from PIL import Image

    root = Path(dataset_path).resolve()
    tracks = _sources(trajectory_a, trajectory_b)
    binding = get(root / 'teleop_export.json')
    if binding.get('trajectories') != [str(Path(p).resolve()) for p in (trajectory_a, trajectory_b)]:
        raise ValueError('导出未绑定当前两条轨迹')
    if binding.get('instruction') != INSTRUCTION or binding.get('fps') != 20:
        raise ValueError('导出指令或帧率不符')
    if binding.get('pair_id') != tracks[0]['pair_id']:
        raise ValueError('导出 pair_id 不一致')
    if (root / 'teleop_export_failed.json').exists():
        raise ValueError('导出带有失败标记')
    info = get(root / 'meta' / 'info.json')
    if not str(info.get('codebase_version', '')).startswith('v3'):
        raise ValueError('仅接收 LeRobot v3')
    counts = [len(track['records']) for track in tracks]
    if info.get('total_episodes') != 2 or info.get('total_frames') != sum(counts) or info.get('fps') != 20:
        raise ValueError('回合数、总帧数或帧率不一致')
    for key in ('observation.state', 'action'):
        if info['features'][key]['shape'] != [8]:
            raise ValueError('训练 state/action 必须为 left8')
    for camera in CAMERAS:
        if info['features'][f'observation.images.{camera}']['dtype'] != 'video':
            raise ValueError('三路相机必须实际存储为视频')
    get(root / 'meta' / 'stats.json')
    tasks = _parquet_rows(root / 'meta' / 'tasks') if (root / 'meta' / 'tasks').is_dir() else None
    if tasks is None:
        import pyarrow.parquet as pq
        tasks = pq.read_table(root / 'meta' / 'tasks.parquet').to_pylist()
    # LeRobot 的 pandas task 索引在不同 v3 小版本中保留为索引列。
    task_indices = {row['task_index'] for row in tasks
                    if row.get('task', row.get('__index_level_0__')) == INSTRUCTION}
    if not task_indices:
        raise ValueError('缺少课程指令 task 映射')
    rows = _parquet_rows(root / 'data')
    if len(rows) != sum(counts):
        raise ValueError('parquet 总行数与两轨不一致')
    rows.sort(key=lambda row: row['index'])
    metadata = _parquet_rows(root / 'meta' / 'episodes')
    if len(metadata) != 2 or {row['episode_index'] for row in metadata} != {0, 1}:
        raise ValueError('回合元数据重复或缺失')
    metadata = {row['episode_index']: row for row in metadata}
    binding_episodes = binding.get('episodes', [])
    cache, used, errors = {}, {}, []
    offset = 0
    for episode, track in enumerate(tracks):
        expected_binding = {'episode_index': episode, 'track': track['track'], 'frames': counts[episode],
                            'case': track['case'], 'task': track['task'], 'profile': track['profile'],
                            'seed': track['seed'], 'branch_step': track['start_step']}
        if len(binding_episodes) != 2 or binding_episodes[episode] != expected_binding:
            raise ValueError('逐回合来源/场景/种子/分叉步绑定不一致')
        meta = metadata[episode]
        if meta.get('length') != counts[episode]:
            raise ValueError('回合元数据 length 不一致')
        for frame_index, original in enumerate(track['records']):
            row = rows[offset + frame_index]
            if (row['index'] != offset + frame_index or row['episode_index'] != episode
                    or row['frame_index'] != frame_index or row['task_index'] not in task_indices
                    or abs(float(row['timestamp']) - frame_index / 20) > 1e-6):
                raise ValueError('parquet 帧序/回合/指令/时间戳错位或重复')
            for key, source in (('observation.state', 'left8_state'), ('action', 'left8_action')):
                actual = np.asarray(row[key], dtype=np.float32)
                expected = np.asarray(original[source], dtype=np.float32)
                if actual.shape != (8,) or not np.isfinite(actual).all() or not np.array_equal(actual, expected):
                    raise ValueError(f'parquet {key} 与实际 left8 不一致')
            for camera in CAMERAS:
                key = f'observation.images.{camera}'
                prefix = f'videos/{key}/'
                chunk, file = meta[prefix + 'chunk_index'], meta[prefix + 'file_index']
                relative = info['video_path'].format(video_key=key, chunk_index=int(chunk), file_index=int(file))
                path = (root / relative).resolve()
                path.relative_to(root)
                if path not in cache:
                    cache[path] = _video_frames(path)
                fps, decoded = cache[path]
                if abs(fps - 20) > 1e-3:
                    raise ValueError('实际视频帧率不一致')
                start = float(meta[prefix + 'from_timestamp'])
                end = float(meta[prefix + 'to_timestamp'])
                if (not math.isfinite(start) or not math.isfinite(end) or start < 0
                        or abs((end - start) - counts[episode] / 20) > 1e-5):
                    raise ValueError('视频回合时间边界不一致')
                position = start * fps + frame_index
                number = round(position)
                if abs(position - number) > 1e-4 or not 0 <= number < len(decoded):
                    raise ValueError('视频时间索引缺帧或错位')
                if number in used.setdefault(path, set()):
                    raise ValueError('不同训练行复用同一视频帧')
                used[path].add(number)
                with Image.open(Path(original['frame_dir']) / f'{camera}.png') as image:
                    expected = np.asarray(image.convert('RGB'), dtype=np.int16)
                actual = decoded[number].astype(np.int16)
                if actual.shape != expected.shape:
                    raise ValueError('视频帧与动作前 PNG 尺寸不一致')
                diff = np.abs(actual - expected)
                # 默认 writer 使用有损视频，固定小误差限，不允许调用方放宽。
                mae = float(diff.mean())
                if mae > 4.0 or float(np.quantile(diff, 0.99)) > 20:
                    raise ValueError(f'三路视频与动作前 PNG 不对应: {camera}/{episode}/{frame_index}')
                errors.append(mae)
        offset += counts[episode]
    actual_videos = {path.resolve() for path in (root / 'videos').rglob('*.mp4')}
    if actual_videos != set(cache):
        raise ValueError('存在未绑定或缺失的视频文件')
    if any(len(used[path]) != len(cache[path][1]) for path in cache):
        raise ValueError('视频包含未绑定帧或重复尾帧')
    return {'ok': True, 'dataset_path': str(root), 'episodes': 2, 'frames': sum(counts),
            'video_frames_checked': sum(counts) * 3, 'max_video_mae': max(errors), 'reasons': []}


def validate_saved_export(trajectory_a, trajectory_b, dataset_path):
    """正式入口重新读 parquet/视频，不相信导出回执中的 passed 或计数。"""
    try:
        return _validate(trajectory_a, trajectory_b, dataset_path)
    except Exception as error:
        return {'ok': False, 'dataset_path': str(Path(dataset_path).resolve()),
                'reasons': [f'{type(error).__name__}: {error}']}
