"""保留集离线开发：定义固定观测起点，汇总反归一化动作误差；不产生课程成绩。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path

from .course_manifest import load_manifest, verify_manifest_metadata

CAMERAS = tuple('observation.images.' + name for name in ('front', 'left_wrist', 'right_wrist'))
GROUPS = {'arm_all': tuple(range(7)), 'shoulder_elbow': (0, 1, 2, 3),
          'wrist': (4, 5, 6), 'gripper': (7,)}
HORIZONS = {'first': (0, 1), 'steps_1_10': (0, 10), 'steps_11_25': (10, 25),
            'steps_26_50': (25, 50), 'all': (0, 50)}


def _seeds(root):
    rows = [json.loads(line) for line in (root / 'a3_episode_metadata.jsonl').read_text(
        encoding='utf-8').splitlines() if line.strip()]
    seeds = [row['seed'] for row in rows]
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f'回合场景种子缺失、重复或非法: {root}')
    return rows, set(seeds)


def _stat(path):
    st = path.stat()
    return {'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}


def _snapshot(root, files):
    return {path.relative_to(root).as_posix(): _stat(path) for path in sorted(set(files))}


def prepare_plan(manifest_path, roots, *, starts_per_episode=5, noise_seed=1000):
    """只读元数据，不加载策略、视频解码器或 CUDA。"""
    import pyarrow.parquet as pq

    if type(starts_per_episode) is not int or starts_per_episode < 1:
        raise ValueError('每条回合的起点数必须为正整数')
    if type(noise_seed) is not int or not 0 <= noise_seed < 2**31:
        raise ValueError('noise_seed 必须是非负 31 位整数')
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = load_manifest(manifest_path)
    if verify_manifest_metadata(manifest):
        raise ValueError('训练清单的元数据已变更')
    occupied = set()
    train_roots = set()
    train_sidecars = {}
    for source in manifest['episodes']:
        root = Path(source['path']).resolve(strict=True)
        train_roots.add(root)
        rows, seeds = _seeds(root)
        if len(rows) != source['episode_count'] or occupied & seeds:
            raise ValueError(f'训练来源回合数不一致或场景种子重复: {root}')
        occupied.update(seeds)
        sidecar = root / 'a3_episode_metadata.jsonl'
        train_sidecars[str(sidecar)] = _stat(sidecar)
    sources, sample_id = [], 0
    for raw_root in roots:
        root = Path(raw_root).resolve(strict=True)
        if root in train_roots or any(str(root) == source['path'] for source in sources):
            raise ValueError(f'保留集与训练来源或另一个保留来源重复: {root}')
        rows, seeds = _seeds(root)
        from .contract import EXCLUDED_SEEDS, TRAINING_SEED_RANGES
        if occupied & seeds or any(seed < 10 or seed in EXCLUDED_SEEDS or 22000 <= seed <= 24999
                                  or any(lo <= seed <= hi for lo, hi in TRAINING_SEED_RANGES)
                                  for seed in seeds):
            raise ValueError(f'保留集包含训练、其他保留来源或保护的评测种子: {root}')
        occupied.update(seeds)
        info_path = root / 'meta/info.json'
        info = json.loads(info_path.read_text(encoding='utf-8'))
        features = info['features']
        if (info.get('fps') != 20 or tuple(features['action']['shape']) != (8,)
                or tuple(features['observation.state']['shape']) != (8,)
                or any(features.get(camera, {}).get('dtype') != 'video' for camera in CAMERAS)):
            raise ValueError(f'保留集必须为 20 Hz、8D 状态/动作及三路视频: {root}')
        files = sorted((root / 'meta/episodes').glob('chunk-*/file-*.parquet'))
        episodes = [row for path in files for row in pq.read_table(path, columns=[
            'episode_index', 'dataset_from_index', 'dataset_to_index']).to_pylist()]
        episodes.sort(key=lambda row: row['episode_index'])
        by_episode = {row['episode_index']: row for row in rows}
        if (len(by_episode) != len(rows) or len(episodes) != len(rows)
                or info['total_episodes'] != len(episodes)
                or set(by_episode) != set(range(len(episodes)))):
            raise ValueError(f'独立保留集 sidecar 和回合表需用一致、唯一的全局回合编号: {root}')
        starts, skipped, previous_stop = [], 0, 0
        for index, episode in enumerate(episodes):
            begin, stop = episode['dataset_from_index'], episode['dataset_to_index']
            last = stop - 50
            if episode['episode_index'] != index or begin != previous_stop or stop <= begin:
                raise ValueError(f'保留集回合边界不连续: {root}')
            previous_stop = stop
            if last < begin:
                skipped += 1
                continue
            count = min(starts_per_episode, last - begin + 1)
            for offset in range(count):
                start = begin + (offset * (last - begin) // (count - 1) if count > 1 else (last - begin) // 2)
                starts.append({'sample_id': sample_id, 'episode': index, 'index': start,
                               'environment_seed': by_episode[index]['seed'],
                               'noise_seed': noise_seed + sample_id})
                sample_id += 1
        if previous_stop != info['total_frames'] or not starts:
            raise ValueError(f'保留集总帧数不一致或没有合法的 50 步窗口: {root}')
        files += [info_path, root / 'meta/tasks.parquet', root / 'a3_episode_metadata.jsonl']
        files += list((root / 'data').rglob('*.parquet')) + list((root / 'videos').rglob('*.mp4'))
        sources.append({'path': str(root), 'repo_id': f'local/{root.name}', 'starts': starts,
                        'files': _snapshot(root, files), 'short_episodes_skipped': skipped})
    if not sources:
        raise ValueError('至少指定一个独立保留来源')
    return {'schema_version': 1, 'kind': 'offline_development_plan', 'chunk_size': 50,
            'task_text': 'dataset_original', 'created_at': datetime.now().astimezone().isoformat(),
            'training_manifest': str(manifest_path), 'training_manifest_snapshot': _stat(manifest_path),
            'training_sidecars': train_sidecars, 'sources': sources}


def _expected(plan):
    if (plan.get('schema_version'), plan.get('kind'), plan.get('task_text'), plan.get('chunk_size')) != (
            1, 'offline_development_plan', 'dataset_original', 50):
        raise ValueError('离线计划格式错误')
    rows = [(source['path'], row) for source in plan['sources'] for row in source['starts']]
    expected = {row['sample_id']: (source, row) for source, row in rows}
    if not expected or len(expected) != len(rows):
        raise ValueError('离线计划没有起点或样本编号重复')
    return expected


def _verify_snapshot(plan):
    manifest = Path(plan['training_manifest'])
    if (_stat(manifest) != plan['training_manifest_snapshot'] or verify_manifest_metadata(load_manifest(manifest))
            or any(_stat(Path(path)) != recorded for path, recorded in plan['training_sidecars'].items())):
        raise ValueError('训练清单或回合清单已变更，请重新冻结保留计划')
    for source in plan['sources']:
        root = Path(source['path'])
        if any(_stat(root / path) != recorded for path, recorded in source['files'].items()):
            raise ValueError(f'保留集文件已变更: {root}')


def iter_observations(plan, config):
    """供未来受控策略入口使用；用 LeRobot 对齐视频、状态与 50 步监督。"""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    _expected(plan)
    _verify_snapshot(plan)
    if list(config.action_delta_indices) != list(range(50)):
        raise ValueError('保留计划只接受 50 步动作块')
    for source in plan['sources']:
        root, repo = Path(source['path']), source['repo_id']
        meta = LeRobotDatasetMetadata(repo, root=root)
        dataset = LeRobotDataset(repo, root=root, video_backend='pyav',
                                  delta_timestamps=resolve_delta_timestamps(config, meta))
        for start in source['starts']:
            sample = dataset[start['index']]
            if (int(sample['episode_index']) != start['episode'] or tuple(sample['action'].shape) != (50, 8)
                    or any(sample['action_is_pad']) or not all(camera in sample for camera in CAMERAS)):
                raise ValueError(f'保留集样本与动作窗/相机契约不一致: {start}')
            # 单帧配置会额外返回一个时间维，只去掉这一维，拒绝误用多帧观测。
            state = sample['observation.state']
            if tuple(state.shape) == (1, 8):
                sample = {**sample, 'observation.state': state[0]}
            elif tuple(state.shape) != (8,):
                raise ValueError(f'离线观测必须是单帧左臂状态，实际为 {tuple(state.shape)}')
            yield start, sample


def _load_native_safetensors(policy_cls, checkpoint, *, config, device):
    """按磁盘 safetensors 原始 dtype 严格加载未标记检查点，避免默认 FP32 隐式改精度。"""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_model

    weights = Path(checkpoint) / 'model.safetensors'
    old_load = config.load_vlm_weights
    config.load_vlm_weights = False
    try:
        policy = policy_cls(config)
    finally:
        config.load_vlm_weights = old_load
    state = policy.state_dict(keep_vars=True)
    dtype_map = {'F32': torch.float32, 'BF16': torch.bfloat16,
                 'F16': torch.float16, 'F64': torch.float64}
    with safe_open(str(weights), framework='pt', device='cpu') as source:
        keys = set(source.keys())
        aliases = source.metadata() or {}
        for name, tensor in state.items():
            source_name = name if name in keys else aliases.get(name)
            if source_name is None or source_name not in keys or not tensor.is_floating_point():
                continue
            dtype_name = source.get_slice(source_name).get_dtype()
            dtype = dtype_map.get(dtype_name)
            if dtype is None:
                raise ValueError(f'检查点权重 {name} 的 dtype 不受支持: {dtype_name}')
            tensor.data = tensor.data.to(dtype=dtype)
    load_model(policy, str(weights), strict=True, device='cpu')
    return policy.to(device).eval()


def load_offline_policy(checkpoint, *, dataset_root=None, device='cuda', num_steps=None):
    """严格加载离线评测策略与处理器，关闭失控 autocast 并返回精度证据。"""
    from a3_dual_arm_sim.learning.checkpoint_bundle import load_processors
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from .training_precision import (_dtype_counts, _target_modules, load_fp32_policy,
                                     precision_marker, weight_precision)

    checkpoint = Path(checkpoint).resolve(strict=True)
    if not (checkpoint / 'config.json').is_file() or not (checkpoint / 'model.safetensors').is_file():
        raise FileNotFoundError(f'缺少 SmolVLA config.json 或 model.safetensors: {checkpoint}')
    if num_steps is not None and (type(num_steps) is not int or num_steps < 1):
        raise ValueError('num_steps 必须为正整数')
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    if getattr(config, 'type', None) != 'smolvla':
        raise ValueError(f'离线保留集评测仅支持 smolvla，实际为 {getattr(config, "type", None)!r}')
    config.pretrained_path = checkpoint
    config.device = str(device)
    config.use_amp = False
    if num_steps is not None and hasattr(config, 'num_steps'):
        config.num_steps = num_steps
    marker = precision_marker(checkpoint)
    if marker is not None:
        policy = load_fp32_policy(SmolVLAPolicy, checkpoint, config=config,
                                  device=device, require_fp32=True)
        precision = {'mode': 'fp32_expert', 'marked': True, **weight_precision(policy),
                     'autocast': 'no'}
    else:
        policy = _load_native_safetensors(SmolVLAPolicy, checkpoint, config=config, device=device)
        target = [p for module in _target_modules(policy) for p in module.parameters()]
        target_ids = {id(p) for p in target}
        precision = {
            'mode': 'native_safetensors',
            'marked': False,
            'fp32_expert': bool(target) and set(_dtype_counts(target)) == {'torch.float32'},
            'expert_projection_dtypes': _dtype_counts(target),
            'backbone_dtypes': _dtype_counts(
                p for p in policy.parameters() if id(p) not in target_ids),
            'autocast': 'no',
        }
    if num_steps is not None and hasattr(policy.config, 'num_steps'):
        policy.config.num_steps = num_steps
    resolved_ds = Path(dataset_root).resolve(strict=True) if dataset_root is not None else None
    preprocessor, postprocessor = load_processors(config, checkpoint, resolved_ds, str(device))
    weights_stat = _stat(checkpoint / 'model.safetensors')
    return policy, preprocessor, postprocessor, {
        'checkpoint': str(checkpoint),
        'device': str(device),
        'num_steps': getattr(policy.config, 'num_steps', None),
        'weights_snapshot': weights_stat,
        'precision': precision,
    }


def predict_records(plan, policy, preprocessor, postprocessor):
    """对冻结保留计划逐起点推理 50×8 反归一化动作块。"""
    import torch

    device = next(policy.parameters()).device
    for start, sample in iter_observations(plan, policy.config):
        if not isinstance(sample.get('task'), str) or not sample['task'].strip():
            raise ValueError('保留样本缺原始任务文本')
        obs = {key: sample[key].unsqueeze(0) for key in (*CAMERAS, 'observation.state')}
        obs['task'] = [sample['task']]
        # 同时固定全局与独立 CPU 生成器种子，保证单样本噪声与算子路径可复现。
        torch.manual_seed(start['noise_seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(start['noise_seed'])
        generator = torch.Generator(device='cpu').manual_seed(start['noise_seed'])
        noise = torch.randn((1, 50, policy.config.max_action_dim), generator=generator,
                            dtype=torch.float32).to(device)
        policy.reset()
        with torch.inference_mode():
            if not getattr(policy.config, 'use_amp', False) and torch.is_autocast_enabled(device.type):
                raise RuntimeError('离线评测禁止未声明的 autocast 上下文')
            chunk = policy.predict_action_chunk(preprocessor(obs), noise=noise)
            if tuple(chunk.shape) != (1, 50, 8):
                raise ValueError('动作预测契约不是 1×50×8')
            prediction = postprocessor(chunk[0]).detach().float().cpu().tolist()
        yield {**start, 'prediction': prediction, 'target': sample['action'].float().cpu().tolist()}


def run_predictions(plan_path, checkpoint, output_path, *, dataset_root=None, device='cuda',
                    num_steps=None, sdpa=False, meta_output=None):
    """执行冻结保留计划推理并写出 JSONL 预测与精度元数据。"""
    from contextlib import nullcontext
    from .training_precision import install_requested_sdpa

    plan_path = Path(plan_path).resolve(strict=True)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f'预测输出已存在，拒绝覆盖: {output_path}')
    if meta_output is not None and Path(meta_output).exists():
        raise FileExistsError(f'预测元数据输出已存在，拒绝覆盖: {meta_output}')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    _expected(plan)
    _verify_snapshot(plan)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = install_requested_sdpa() if sdpa else nullcontext()
    started_at = datetime.now().astimezone().isoformat(timespec='seconds')
    with ctx:
        policy, preprocessor, postprocessor, info = load_offline_policy(
            checkpoint, dataset_root=dataset_root, device=device, num_steps=num_steps)
        count = 0
        temp_path = output_path.with_suffix(output_path.suffix + '.tmp')
        with temp_path.open('w', encoding='utf-8') as stream:
            for record in predict_records(plan, policy, preprocessor, postprocessor):
                json.dump(record, stream, ensure_ascii=False, allow_nan=False)
                stream.write('\n')
                count += 1
        temp_path.replace(output_path)
    receipt = {
        'kind': 'offline_development_predictions',
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'started_at': started_at,
        'plan': str(plan_path),
        'plan_snapshot': _stat(plan_path),
        'predictions': str(output_path.resolve()),
        'sample_count': count,
        'sdpa': bool(sdpa),
        **info,
    }
    target_meta = Path(meta_output) if meta_output is not None else output_path.with_suffix(output_path.suffix + '.meta.json')
    target_meta.parent.mkdir(parents=True, exist_ok=True)
    with target_meta.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return receipt


def summarize(plan, records, *, grip_delta=0.05, grip_window=10):
    """输入是同一冻结计划的预测/目标，单位为 rad 与 0–1 夹爪目标。"""
    if type(grip_window) is not int or grip_window < 0 or not math.isfinite(grip_delta) or grip_delta <= 0:
        raise ValueError('夹爪变化阈值与窗口非法')
    expected = _expected(plan)
    seen = set()
    by_ep = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    for record in records:
        key = record['sample_id']
        if type(key) is not int or key not in expected or key in seen:
            raise ValueError(f'额外或重复的样本: {key}')
        source, start = expected[key]
        if any(record.get(field) != start[field] for field in ('episode', 'index', 'noise_seed')):
            raise ValueError(f'样本来源或噪声不匹配: {key}')
        pred, target = record['prediction'], record['target']
        if any(len(chunk) != 50 or any(len(step) != 8 or not all(map(math.isfinite, step)) for step in chunk)
               for chunk in (pred, target)):
            raise ValueError('预测和目标必须都是有限 50×8 数组')
        seen.add(key)
        groups = by_ep[(source, start['episode'])]
        for name, (lo, hi) in HORIZONS.items():
            for group, dims in GROUPS.items():
                value = groups[(name, group)]
                for step in range(lo, hi):
                    for dim in dims:
                        err = pred[step][dim] - target[step][dim]
                        value[0] += abs(err)
                        value[1] += err * err
                        value[2] += 1
        steps = {k for t in range(1, 50) if abs(target[t][7] - target[t - 1][7]) >= grip_delta
                 for k in range(max(0, t - grip_window), min(50, t + grip_window + 1))}
        for t in steps:
            err = pred[t][7] - target[t][7]
            value = groups[('transition_window', 'gripper')]
            value[0] += abs(err)
            value[1] += err * err
            value[2] += 1
    if seen != expected.keys():
        raise ValueError(f'保留集预测不全: {len(seen)}/{len(expected)}')
    metrics = defaultdict(dict)
    for name, group in sorted(set().union(*(values.keys() for values in by_ep.values()))):
        values = [v[(name, group)] for v in by_ep.values() if (name, group) in v]
        metrics[name][group] = {'mae': sum(a / n for a, _, n in values) / len(values),
                                'rmse': math.sqrt(sum(s / n for _, s, n in values) / len(values)),
                                'episode_count': len(values), 'scalar_count': sum(n for _, _, n in values),
                                'unit': 'gripper_command' if group == 'gripper' else 'rad'}
    return {'kind': 'offline_development_metrics', 'sample_count': len(seen), 'episode_count': len(by_ep),
            'metric_scope': 'teacher_forced_episode_macro', 'grip_delta': grip_delta,
            'grip_window': grip_window, 'metrics': dict(metrics)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    prepare = subs.add_parser('prepare')
    prepare.add_argument('--training-manifest', required=True, type=Path)
    prepare.add_argument('--held-out', required=True, nargs='+', type=Path)
    prepare.add_argument('--starts-per-episode', type=int, default=5)
    prepare.add_argument('--noise-seed', type=int, default=1000)
    predict = subs.add_parser('predict')
    predict.add_argument('--plan', required=True, type=Path)
    predict.add_argument('--checkpoint', required=True, type=Path)
    predict.add_argument('--dataset-root', type=Path, default=None)
    predict.add_argument('--device', default='cuda')
    predict.add_argument('--num-steps', type=int, default=None)
    predict.add_argument('--sdpa', action='store_true')
    predict.add_argument('--meta-output', type=Path, default=None)
    summary = subs.add_parser('summarize')
    summary.add_argument('--plan', required=True, type=Path)
    summary.add_argument('--predictions', required=True, type=Path, help='受控策略适配器导出的 JSONL')
    for sub in (prepare, predict, summary):
        sub.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        value = prepare_plan(args.training_manifest, args.held_out, starts_per_episode=args.starts_per_episode,
                             noise_seed=args.noise_seed)
    elif args.command == 'predict':
        receipt = run_predictions(
            args.plan, args.checkpoint, args.output, dataset_root=args.dataset_root,
            device=args.device, num_steps=args.num_steps, sdpa=args.sdpa,
            meta_output=args.meta_output)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return
    else:
        plan = json.loads(args.plan.read_text(encoding='utf-8'))
        _verify_snapshot(plan)
        with args.predictions.open(encoding='utf-8') as stream:
            value = summarize(plan, (json.loads(line) for line in stream if line.strip()))
        value.update(plan=str(args.plan.resolve()), predictions=str(args.predictions.resolve()))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
