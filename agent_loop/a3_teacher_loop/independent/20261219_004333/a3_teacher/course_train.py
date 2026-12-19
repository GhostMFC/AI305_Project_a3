"""WP3 课程累计数据的 LeRobot 0.5.1 真实训练入口。"""

from __future__ import annotations

import argparse
import bisect
import copy
import math
import json
import sys
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .course_manifest import (
    _scan_dataset_counts, load_manifest, validate_course_sources,
    verify_manifest_metadata,
)
from .replay_sampler import ReplayBatchSampler, ratio_for_stage
from .interleaved_sampler import InterleavedBatchSampler
from .training_view import build_training_view, parent_stats_from_checkpoint, verify_view


class _FlatteningSampler:
    """把 replay 的 batch 配额展开为官方 DataLoader sampler。"""
    def __init__(self, sampler, on_batch=None, *, resume_step=0):
        self.sampler = sampler
        self.on_batch = on_batch
        self.skip_batches = 0
        if resume_step:
            epoch, self.skip_batches = divmod(resume_step, len(sampler))
            sampler.set_epoch(epoch)

    def __iter__(self):
        epoch = self.sampler.epoch
        skip, self.skip_batches = self.skip_batches, 0
        for number, batch in enumerate(self.sampler):
            if number < skip:
                continue
            if self.on_batch is not None:
                self.on_batch(epoch, self.sampler.quotas[-1])
            yield from batch

    def __len__(self):
        total = len(self.sampler.old) + len(self.sampler.new)
        if self.sampler.drop_last:
            total = len(self.sampler) * self.sampler.batch_size
        return total - self.skip_batches * self.sampler.batch_size


class _TaskInterleavingLog:
    """区分 DataLoader 预取/取出与 optimizer.step 真正完成的更新。"""
    def __init__(self, path, sampler):
        self.path = path
        self.sampler = sampler
        self.loaded = deque()

    def enqueue(self, batch):
        """batch 已交给训练循环，但尚未证明对应参数更新完成。"""
        self.loaded.append(len(batch['action']))

    def consume(self):
        """仅由成功返回的 optimizer.step 调用，推进可持久化训练进度。"""
        if not self.loaded:
            raise RuntimeError('optimizer.step 完成但没有对应已加载 batch')
        actual_size = self.loaded.popleft()
        meta = self.sampler.consume(actual_size)
        row = {**meta, **self.summary()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as out:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
        return meta

    @property
    def batches(self):
        return self.sampler.consumed_step - self.sampler.start_step

    def summary(self):
        state = self.sampler.checkpoint_state()
        return {'batches': self.batches, 'task_batches': state['task_batches'],
                'task_samples': state['task_samples'], 'pass_batches': state['pass_batches'],
                'pass_samples': state['pass_samples'], 'consumed_step': state['consumed_step'],
                'source_samples': state['source_samples'],
                'source_task_pass_samples': state['source_task_pass_samples'],
                'source_task_profile_pass_samples': state['source_task_profile_pass_samples'],
                'loaded_not_updated_batches': len(self.loaded)}


class _ReplayLog:
    """将 sampler 预取的配额与训练迭代器实际取出的批次配对。"""
    def __init__(self, path, *, batch_size, old_ratio):
        self.path = path
        self.batch_size = batch_size
        self.old_ratio = old_ratio
        self.pending = deque()
        self.batches = self.old_samples = self.new_samples = 0

    def enqueue(self, epoch, quota):
        self.pending.append((epoch, quota))

    def consume(self, batch):
        if not self.pending:
            raise RuntimeError('训练取得批次但 sampler 没有对应配额')
        epoch, quota = self.pending.popleft()
        size = len(batch['action'])
        if size != quota.old + quota.new:
            raise RuntimeError('训练批次大小与 sampler 配额不一致')
        self.batches += 1
        self.old_samples += quota.old
        self.new_samples += quota.new
        row = {**self.summary(), 'epoch': epoch, 'batch': quota.batch,
               'old': quota.old, 'new': quota.new, 'size': size,
               'short_batch': size < self.batch_size, 'fallback': quota.fallback}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as out:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')

    def summary(self):
        total = self.old_samples + self.new_samples
        return {'batches': self.batches, 'target_old_ratio': self.old_ratio,
                'old_samples': self.old_samples, 'new_samples': self.new_samples,
                'actual_old_ratio': self.old_samples / total if total else None}


def _action_tail_frames(policy):
    offsets = policy.action_delta_indices
    if not offsets or min(offsets) != 0:
        raise ValueError('课程训练需要从当前帧开始的 SmolVLA 动作时间索引')
    configured = getattr(policy, 'drop_n_last_frames', None)
    if configured is not None and (type(configured) is not int or configured < 0):
        raise ValueError('drop_n_last_frames 必须为非负整数')
    return max(max(offsets), configured or 0)


class _CumulativeDataset:
    """多个同构 LeRobotDataset 的只读拼接视图。"""
    def __init__(self, datasets, stages, parent_stats, *, required_features=None):
        self.datasets = tuple(datasets)
        if not self.datasets:
            raise ValueError('累计数据源不能为空')
        def feature_sig(value):
            shape = tuple(value['shape'])
            names = value.get('names') if value['dtype'] == 'video' or len(shape) > 1 else None
            return (value['dtype'], shape, names)
        required = set(required_features or ())
        first = self.datasets[0].meta
        if len(self.datasets) == 1 and not required and not hasattr(first, 'features'):
            self.disabled_features = frozenset()
        else:
            all_keys = set().union(*(ds.meta.features.keys() for ds in self.datasets))
            common_keys = set(first.features.keys())
            for ds in self.datasets[1:]:
                common_keys &= set(ds.meta.features.keys())
            if not common_keys:
                raise ValueError('累计数据源没有公共训练特征')
            if not required <= common_keys:
                missing = sorted(required - common_keys)
                raise ValueError(f'累计数据源缺少策略所需训练张量: {missing}')
            first_schema = {k: feature_sig(first.features[k]) for k in common_keys}
            for dataset in self.datasets[1:]:
                other_schema = {k: feature_sig(dataset.meta.features[k]) for k in common_keys}
                if dataset.meta.fps != first.fps or other_schema != first_schema:
                    raise ValueError('累计数据源训练张量或帧率不兼容')
            self.disabled_features = frozenset(all_keys - common_keys)
        self._offsets, self._lengths = [], []
        starts, ends, labels = [], [], []
        offset = 0
        for dataset, stage in zip(self.datasets, stages):
            self._offsets.append(offset)
            self._lengths.append(len(dataset))
            episodes = dataset.meta.episodes
            local_starts = list(episodes['dataset_from_index'])
            local_ends = list(episodes['dataset_to_index'])
            if (not local_starts or len(local_starts) != len(local_ends)
                    or local_starts != [0, *local_ends[:-1]] or local_ends[-1] != len(dataset)
                    or any(start >= end for start, end in zip(local_starts, local_ends))):
                raise ValueError(f'数据源 episode 边界不连续或越界: {dataset.root}')
            starts.extend(offset + int(value) for value in local_starts)
            ends.extend(offset + int(value) for value in local_ends)
            labels.extend([stage] * len(local_starts))
            offset += len(dataset)
        if not self.datasets:
            raise ValueError('累计数据源不能为空')
        self.meta = copy.copy(self.datasets[0].meta)
        if self.disabled_features:
            filtered = {k: v for k, v in self.meta.features.items()
                        if k not in self.disabled_features}
            if hasattr(self.meta, 'info') and isinstance(self.meta.info, dict) and 'features' in self.meta.info:
                self.meta.info = copy.deepcopy(self.meta.info)
                self.meta.info['features'] = filtered
            else:
                self.meta.features = filtered
        self.meta.stats = copy.deepcopy(self.meta.stats)
        for feature, values in parent_stats.items():
            if feature not in self.meta.stats:
                raise KeyError(f'父 stats 特征不存在: {feature}')
            for key in ('mean', 'std'):
                self.meta.stats[feature][key] = list(values[key])
        self.meta.episodes = {
            'dataset_from_index': starts, 'dataset_to_index': ends,
            'episode_index': list(range(len(starts))), 'dataset_index': [0] * len(starts),
            'length': [end - start for start, end in zip(starts, ends)],
            'course_stage': labels,
        }
        self.num_frames, self.num_episodes = offset, len(starts)
        self.episodes = None
        self.repo_id, self.root = self.datasets[0].repo_id, self.datasets[0].root

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        if index < 0:
            index += self.num_frames
        for offset, length, dataset in zip(self._offsets, self._lengths, self.datasets):
            if offset <= index < offset + length:
                item = dataset[index - offset]
                if self.disabled_features and isinstance(item, dict):
                    for key in self.disabled_features:
                        item.pop(key, None)
                        item.pop(key + '_is_pad', None)
                item['_train_index'] = index
                return item
        raise IndexError(index)

    def __getattr__(self, name):
        if name not in {'datasets', 'meta'} and self.datasets:
            return getattr(self.datasets[0], name)
        raise AttributeError(name)


def _validate_manifest(manifest):
    problems = verify_manifest_metadata(manifest)
    if problems:
        raise ValueError('manifest 元数据大小/mtime 已变化: ' + '; '.join(problems))
    for row in manifest['episodes']:
        if not row.get('metadata_snapshot'):
            raise ValueError(f"正式训练 manifest 缺少元数据快照: {row['source']}")
        actual = _scan_dataset_counts(Path(row['path']).resolve())
        expected = (row['episode_count'], row['frame_count'])
        if actual != expected:
            raise ValueError(f"manifest 统计过期: {row['source']} {expected} != {actual}")


def _write_receipt(output, manifest, *, stats_verified, strict_loaded, replay_log, training_recipe=None):
    checkpoints = sorted((Path(output) / 'checkpoints').glob('*/pretrained_model'))
    valid = [path for path in checkpoints if (path / 'config.json').is_file()
             and any(path.glob('*.safetensors'))]
    if checkpoints and (not valid or valid[-1] != checkpoints[-1]):
        valid = []
    receipt = {'status': 'complete' if valid and stats_verified and strict_loaded else 'incomplete',
               'manifest': str(Path(manifest).resolve()), 'stats_verified': stats_verified,
               'strict_checkpoint_load': strict_loaded,
               'checkpoint': str(valid[-1]) if valid else None,
               'source_count': len(load_manifest(manifest)['episodes']),
               'replay': {**replay_log.summary(), 'quota_log': str(replay_log.path)}}
    if training_recipe is not None:
        receipt['training_recipe'] = training_recipe
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / 'training_receipt.json').write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return receipt


def _strict_checkpoint_load(output, *, fp32_expert=False):
    """以模型结构严格核对最终权重，文件可读本身不算通过。"""
    try:
        from safetensors.torch import load_model
        checkpoints = sorted((Path(output) / 'checkpoints').glob('*/pretrained_model'))
        candidate = next((p for p in reversed(checkpoints) if (p / 'config.json').is_file()), None)
        if candidate is None:
            return False
        weights = sorted(candidate.glob('*.safetensors'))
        if not weights:
            return False
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        config = PreTrainedConfig.from_pretrained(candidate)
        config.device = 'cpu'
        if fp32_expert:
            from .training_precision import load_fp32_policy, precision_marker
            if precision_marker(candidate) is None:
                return False
            load_fp32_policy(SmolVLAPolicy, candidate, config=config, device='cpu', require_fp32=True)
        else:
            config.load_vlm_weights = False
            policy = SmolVLAPolicy(config)
            load_model(policy, str(candidate / 'model.safetensors'), strict=True, device='cpu')
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def _full_horizon_optimizer(factory, cfg, policy, decay_steps, *, warmup_steps, decay_lr, lr):
    # 官方 scheduler 根据 cfg.steps 压缩曲线；仅向工厂提供完整衰减终点。
    from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
    scheduler = cfg.scheduler
    if (type(scheduler) is not CosineDecayWithWarmupSchedulerConfig
            or (scheduler.num_decay_steps, scheduler.num_warmup_steps, scheduler.decay_lr,
                scheduler.peak_lr, cfg.optimizer.lr) != (decay_steps, warmup_steps, decay_lr, lr, lr)):
        raise ValueError('LeRobot scheduler 与冻结合同不一致')
    scheduler_cfg = copy.copy(cfg)
    scheduler_cfg.steps = max(cfg.steps, decay_steps)
    return factory(scheduler_cfg, policy)


def run_training(manifest_path, *, current_stage, parent_checkpoint, model, output_dir,
                 batch_size=32, seed=1000, workers=2, steps=10000, old_ratio=None,
                 dry_run=False, extra_args=(), view_root=None, lr=None,
                 warmup_steps=None, decay_steps=None, decay_lr=None, job_record=None, resume_step=0,
                 fp32_expert=False, accelerator_mixed_precision=None, save_freq=None,
                 replay_shuffle=None):
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    full_horizon = bool(fp32_expert or accelerator_mixed_precision is not None
                        or save_freq is not None or replay_shuffle is not None)
    attention = '1'
    if not dry_run:
        from .train_contract import R, P, M, T, MANIFEST, OPTIONS, read
        expected_model = (R/'train/checkpoints'/f'{M:06d}'/'pretrained_model') if resume_step else P
        actual = locals().copy()
        if (manifest_path != MANIFEST or Path(model) != expected_model or resume_step not in (0,M)
                or steps + resume_step != T or job_record != read(R/'train_contract.json')
                or output_dir != R/('train_resume' if resume_step else 'train')
                or any(actual[k] != v for k,v in OPTIONS.items())):
            raise ValueError('frozen contract mismatch')
    save_freq = 1000 if save_freq is None else save_freq
    replay_shuffle = replay_shuffle or 'episode_block'
    if fp32_expert and accelerator_mixed_precision is None:
        raise ValueError('FP32 专家要求显式指定 accelerator_mixed_precision')
    recipe = {'save_freq': save_freq, 'replay_shuffle': replay_shuffle,
              'sdpa_installed': False, 'fp32_expert': fp32_expert} if full_horizon else None
    manifest = load_manifest(manifest_path)
    if not dry_run and manifest != read(R/'train_manifest.json'):
        raise ValueError('manifest changed after admission')
    validate_course_sources(manifest, current_stage)
    _validate_manifest(manifest)
    if extra_args or Path(model).resolve() != Path(parent_checkpoint).resolve():
        raise ValueError('不能覆盖冻结的训练参数或初始检查点')
    if current_stage == 'S1-A':
        old_ratio = 0.0
    elif old_ratio is None:
        old_ratio = ratio_for_stage(current_stage)
    parent_stats = parent_stats_from_checkpoint(parent_checkpoint)
    view_root = Path(view_root or manifest_path.parent / 'views').resolve()

    import lerobot.scripts.lerobot_train as trainer
    original_make_dataset, original_sampler = trainer.make_dataset, trainer.EpisodeAwareSampler
    original_cycle = trainer.cycle
    interleave = manifest.get('task_interleaving') if manifest.get('selected_episode_indices') else None
    if interleave:
        selected = list(manifest['selected_episode_indices'])
        tasks = interleave.get('tasks') or {}
        if manifest.get('independent_selection') != 'mixed768_20261219_004333':
            raise ValueError('本轮必须使用已核验多源联合 episode ID')
        if set(tasks) != {'2x5', '2x10'}:
            raise ValueError('task_interleaving.tasks 必须包含 2x5 和 2x10')
        flattened = [episode for task in ('2x5', '2x10') for episode in tasks[task]]
        if len(flattened) != len(set(flattened)) or set(flattened) != set(selected):
            raise ValueError('selected_episode_indices 与 task_interleaving.tasks 不一致')
        sampling_seed = interleave['seed']
        if sampling_seed != 1141919 or seed != 1141919:
            raise ValueError('invalid sampling or training seed')
        passes = interleave.get('passes') or {}
        if passes != {'2x5': 1, '2x10': 1}:
            raise ValueError("task_interleaving.passes 必须为 {'2x5':1,'2x10':1}")
        total_steps = int(interleave.get('total_steps', -1))
        if total_steps != steps + resume_step:
            raise ValueError('task_interleaving.total_steps 与累计训练步数不一致')
        if batch_size != 16:
            raise ValueError('task_interleaving 固定 batch_size=16')
        midpoint = math.ceil(total_steps / 2)
        if interleave.get('save_steps') != [midpoint, total_steps] or save_freq != midpoint:
            raise ValueError('task_interleaving 保存点必须为 [ceil(T/2),T]，save_freq 必须等于中点')
        if resume_step:
            progress_path = Path(model).parent / 'sampling_progress.json'
            saved_progress = json.loads(progress_path.read_text(encoding='utf-8'))
            if (saved_progress.get('consumed_step'), saved_progress.get('seed'),
                    saved_progress.get('passes'), saved_progress.get('total_steps'),
                    saved_progress.get('batch_size')) != (
                    resume_step, sampling_seed, passes, total_steps, batch_size):
                raise ValueError('checkpoint 采样进度与 resume 配置不一致')
    replay_log = _ReplayLog(output_dir / 'replay_quotas.jsonl', batch_size=batch_size,
                            old_ratio=old_ratio)
    state = {'interleave': interleave, 'replay_log': replay_log}

    def make_dataset(cfg):
        if accelerator_mixed_precision is not None and not dry_run:
            cfg.policy.use_amp = False  # 让实际 autocast 只有 Accelerator 一处控制。
        # LeRobot reads this value when constructing the sampler, after make_dataset returns.
        cfg.policy.drop_n_last_frames = _action_tail_frames(cfg.policy)
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
        from lerobot.datasets.factory import resolve_delta_timestamps
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.transforms import ImageTransforms
        image_transforms = (ImageTransforms(cfg.dataset.image_transforms)
                            if cfg.dataset.image_transforms.enable else None)
        datasets, stages = [], []
        for row in manifest['episodes']:
            view = view_root / row['source'].replace('/', '__')
            if not view.exists():
                build_training_view(row['path'], view, parent_stats)
            for name in ('data', 'videos'):
                source_path = Path(row['path']) / name
                if source_path.exists() and (view / name).resolve() != source_path.resolve():
                    raise ValueError(f'训练视图指向不同数据源: {view / name}')
            report = verify_view(view, parent_stats)
            if not report['bitwise']:
                raise ValueError(f'父 stats 训练视图校验失败: {view}')
            metadata = LeRobotDatasetMetadata(row['source'], root=view,
                                               revision=cfg.dataset.revision)
            datasets.append(LeRobotDataset(
                row['source'], root=view,
                delta_timestamps=resolve_delta_timestamps(cfg.policy, metadata),
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                tolerance_s=cfg.tolerance_s))
            stages.append(row['stage'])
        required = set(getattr(cfg.policy, 'input_features', None) or ()) | set(
            getattr(cfg.policy, 'output_features', None) or ())
        state['dataset'] = _CumulativeDataset(datasets, stages, parent_stats,
                                              required_features=required)
        expected_offsets = [r['frame_offset'] for r in manifest['source_offsets']]
        if state['dataset']._offsets != expected_offsets:
            raise ValueError('实际 Dataset frame offsets 与元数据核验不一致')
        actual_episode_offsets = [sum(ds.num_episodes for ds in datasets[:i]) for i in range(len(datasets))]
        if actual_episode_offsets != [r['episode_offset'] for r in manifest['source_offsets']]:
            raise ValueError('实际 Dataset episode offsets 与元数据核验不一致')
        return state['dataset']

    def replay_sampler(from_indices, to_indices, episode_indices_to_use=None,
                       drop_n_first_frames=0, drop_n_last_frames=0, shuffle=False):
        # 交错清单按任务分别取得合法起点，再直接作为 batch_sampler 保留边界。
        if interleave:
            task_indices = {}
            for task, episodes in interleave['tasks'].items():
                teacher = original_sampler(
                    from_indices, to_indices, episode_indices_to_use=episodes,
                    drop_n_first_frames=drop_n_first_frames,
                    drop_n_last_frames=drop_n_last_frames, shuffle=False)
                task_indices[task] = list(teacher.indices)
            sampler = InterleavedBatchSampler(
                task_indices, batch_size=batch_size, seed=sampling_seed,
                total_steps=interleave['total_steps'], start_step=resume_step,
                passes=interleave['passes'], source_ranges=manifest['source_offsets'], episode_ranges=manifest['selected_episodes'])
            state['interleave_sampler'] = sampler
            state['replay_log'] = _TaskInterleavingLog(
                output_dir / 'task_interleaving.jsonl', sampler)
            # DataLoader 包装器会改用 batch_sampler；这里只给官方分支一个合法 sampler。
            return original_sampler(
                from_indices, to_indices, episode_indices_to_use=selected,
                drop_n_first_frames=drop_n_first_frames,
                drop_n_last_frames=drop_n_last_frames, shuffle=False)

        # 官方 sampler 返回拼接视图中的帧索引，且 episode 终点为开区间。
        teacher = original_sampler(from_indices, to_indices,
                                   episode_indices_to_use=episode_indices_to_use,
                                   drop_n_first_frames=drop_n_first_frames,
                                   drop_n_last_frames=drop_n_last_frames, shuffle=False)
        labels = state['dataset'].meta.episodes['course_stage']
        new, old = [], []
        for index in teacher.indices:
            episode = bisect.bisect_right(to_indices, index)
            (new if labels[episode] == current_stage else old).append(index)
        if not new or (old_ratio > 0 and not old):
            raise ValueError('课程分区在丢弃尾帧后没有足够的有效样本')
        return _FlatteningSampler(ReplayBatchSampler(old, new, batch_size=batch_size,
                                                      old_ratio=old_ratio, seed=seed,
                                                      drop_last=False, episode_boundaries=from_indices,
                                                       replay_shuffle=replay_shuffle),
                                 on_batch=None if dry_run else replay_log.enqueue,
                                  resume_step=resume_step)

    def audited_cycle(dataloader):
        for batch in original_cycle(dataloader):
            if interleave:
                # DataLoader 已把 batch 交给训练循环，但此时还没有完成参数更新。
                sampler = state['interleave_sampler']
                task, planned = sampler.planned_batch(sampler.consumed_step)
                if batch.pop('_train_index').tolist() != list(planned):
                    raise RuntimeError('observed batch indices differ from plan')
                size = len(planned)
                if (tuple(batch['action'].shape) != (size,50,8) or tuple(batch['observation.state'].shape) != (size,1,8)
                    or batch['action_is_pad'].any().item() or any(tuple(batch['observation.images.'+k].shape) != (size,3,256,256) for k in ('front','left_wrist','right_wrist'))
                    or len(batch['task']) != size or not all(batch['task'])):
                    raise RuntimeError('invalid action, state, camera or original instruction')
                state['replay_log'].enqueue(batch)
            else:
                state['replay_log'].consume(batch)
            yield batch

    original_dataloader = None
    interleaved_dataloader = None
    if interleave:
        import torch
        original_dataloader = torch.utils.data.DataLoader

        class InterleavedDataLoader(original_dataloader):
            def __init__(self, dataset, *args, **kwargs):
                sampler = state.get('interleave_sampler')
                if sampler is None:
                    raise RuntimeError('task_interleaving 未建立 batch sampler')
                kwargs.pop('batch_size', None)
                kwargs.pop('shuffle', None)
                kwargs.pop('sampler', None)
                kwargs.pop('drop_last', None)
                kwargs['batch_sampler'] = sampler
                # Worker base-seed generation must never advance the policy RNG on resume.
                kwargs['generator'] = torch.Generator().manual_seed(sampling_seed + 7000003)
                super().__init__(dataset, *args, **kwargs)

        interleaved_dataloader = InterleavedDataLoader

    argv = ['lerobot_train', f'--dataset.repo_id={manifest["episodes"][0]["source"]}',
            f'--dataset.root={manifest["episodes"][0]["path"]}',
            f'--policy.path={Path(model).resolve()}', f'--output_dir={output_dir}',
            f'--batch_size={batch_size}', f'--seed={seed}', f'--num_workers={workers}',
            f'--steps={steps}', '--dataset.video_backend=pyav', '--wandb.enable=false']
    # 让官方 trainer 必然构造 EpisodeAwareSampler，而非走普通 shuffle 分支。
    argv.extend(['--policy.push_to_hub=false', '--eval_freq=0', f'--save_freq={save_freq}',
                 '--policy.train_expert_only=true', '--policy.freeze_vision_encoder=true',
                 '--policy.train_state_proj=true'])
    for key, value in (('--policy.optimizer_lr', lr), ('--policy.scheduler_warmup_steps', warmup_steps),
                       ('--policy.scheduler_decay_steps', decay_steps), ('--policy.scheduler_decay_lr', decay_lr)):
        if value is not None:
            argv.append(f'{key}={value}')
    if resume_step:
        if dry_run:
            raise ValueError('续训只能经作业包装器执行')
        # LeRobot 从上次配置与训练状态恢复，步数参数表示累计目标。
        argv = ['lerobot_train', f'--config_path={Path(model) / "train_config.json"}',
                '--resume=true', f'--output_dir={output_dir}', f'--steps={resume_step + steps}']
        if full_horizon:
            argv.append(f'--save_freq={save_freq}')
    old_argv = sys.argv
    try:
        if dry_run:
            from lerobot.configs.policies import PreTrainedConfig
            policy_config = PreTrainedConfig.from_pretrained(model)
            dataset = make_dataset(type('Cfg', (), {
                'dataset': type('D', (), {'image_transforms': type('I', (), {'enable': False})(),
                                          'revision': None, 'video_backend': 'pyav'})(),
                'policy': policy_config,
                'tolerance_s': 1e-4})())
            sampler = replay_sampler(dataset.meta.episodes['dataset_from_index'],
                                     dataset.meta.episodes['dataset_to_index'],
                                     episode_indices_to_use=dataset.episodes,
                                     drop_n_last_frames=policy_config.drop_n_last_frames)
            if interleave:
                task, planned = state['interleave_sampler'].planned_batch(resume_step)
                batch = list(planned)
                sampled_quota = {'task': task, 'size': len(batch)}
            else:
                batch = next(iter(sampler.sampler))
                sampled_quota = sampler.sampler.summary()['batches'][0]
            first = batch[0]
            expected_actions = len(policy_config.action_delta_indices)
            sample = dataset[first]
            # 在同一批次对拍首尾样本，混合节点同时读取旧、新两个分区。
            for row in (sample, dataset[batch[-1]]):
                if 'action' not in row or tuple(row['action'].shape)[0] != expected_actions:
                    raise ValueError('动作块形状与父策略时间索引不一致')
                if 'action_is_pad' in row and any(row['action_is_pad']):
                    raise ValueError('训练视图抽样动作块含 episode 尾帧 padding')
            return {'status': 'validated', 'command': argv + list(extra_args),
                    'sample_index': first, 'sample_keys': sorted(sample),
                    'action_shape': list(sample['action'].shape),
                    'sampled_batch_indices': batch,
                    'sampled_batch_quota': sampled_quota,
                    'drop_n_last_frames': policy_config.drop_n_last_frames,
                    'sources': len(manifest['episodes'])}
        from .training_precision import (
            explicit_accelerator, install_requested_sdpa, optimizer_precision, precision_marker,
            scoped_fp32_loader, weight_precision, write_precision_marker,
        )

        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', argv))
            stack.enter_context(patch.multiple(trainer, make_dataset=make_dataset,
                                               EpisodeAwareSampler=replay_sampler, cycle=audited_cycle))
            if interleave:
                import torch
                stack.enter_context(patch.object(torch.utils.data, 'DataLoader', interleaved_dataloader))
                original_update_policy = trainer.update_policy
                def audited_update_policy(*args, **kwargs):
                    opt = args[3]
                    scheduler = kwargs['lr_scheduler']
                    expected = state['interleave_sampler'].consumed_step + 1
                    if scheduler.state_dict()['last_epoch'] != expected - 1:
                        raise RuntimeError('scheduler step mismatch before update')
                    if expected == resume_step + 1:
                        if not isinstance(getattr(opt, 'optimizer', opt), torch.optim.AdamW):
                            raise RuntimeError('expected AdamW')
                        if not resume_step and opt.state:
                            raise RuntimeError('unexpected previous optimizer state')
                        if resume_step and sum(int(v['step'].item()) == resume_step for v in opt.state.values() if v) != 155:
                            raise RuntimeError('incomplete optimizer restore')
                    result = original_update_policy(*args, **kwargs)
                    if (getattr(opt,'step_was_skipped',False) or kwargs['accelerator'].optimizer_step_was_skipped
                            or scheduler.state_dict()['last_epoch'] != expected
                            or int(next(v for v in opt.state.values() if v)['step'].item()) != expected
                            or recipe.get('bf16_forwards',0) != expected - resume_step):
                        raise RuntimeError('AdamW/scheduler/autocast did not advance together')
                    state['replay_log'].consume()
                    return result
                stack.enter_context(patch.object(trainer, 'update_policy', audited_update_policy))
            if attention == '1':
                stack.enter_context(install_requested_sdpa())
                if recipe is not None:
                    recipe['sdpa_installed'] = True
            if full_horizon:
                make_optimizer = trainer.make_optimizer_and_scheduler
                def full_horizon_optimizer(cfg, policy):
                    result = _full_horizon_optimizer(make_optimizer, cfg, policy, decay_steps,
                                                     warmup_steps=warmup_steps, decay_lr=decay_lr, lr=lr)
                    recipe['scheduler'] = {'warmup_steps': warmup_steps, 'decay_steps': decay_steps,
                                           'policy': 'full_horizon'}
                    return result
                stack.enter_context(patch.object(trainer, 'make_optimizer_and_scheduler', full_horizon_optimizer))
            if accelerator_mixed_precision is not None:
                accelerator_factory = trainer.Accelerator
                def make_accelerator(**kwargs):
                    accelerator, evidence = explicit_accelerator(accelerator_factory,
                                                                 accelerator_mixed_precision, **kwargs)
                    recipe['accelerator'] = evidence
                    print(json.dumps({'training_accelerator': evidence}), flush=True)
                    return accelerator
                stack.enter_context(patch.object(trainer, 'Accelerator', make_accelerator))
            save_checkpoint = trainer.save_checkpoint
            def save_audited_checkpoint(**kwargs):
                if kwargs['step'] not in interleave['save_steps']:
                    raise RuntimeError('unexpected checkpoint')
                recipe.update(contract=job_record, resume_step=resume_step)
                evidence = None
                if fp32_expert:
                    evidence = weight_precision(kwargs['policy'])
                    evidence['adamw_moments'] = optimizer_precision(kwargs['optimizer'])
                    recipe['adamw_moments'] = evidence['adamw_moments']
                save_checkpoint(**kwargs)
                if evidence is not None:
                    write_precision_marker(kwargs['checkpoint_dir'] / 'pretrained_model', evidence)
                if interleave:
                    state['interleave_sampler'].write_checkpoint_state(
                        kwargs['checkpoint_dir'], expected_step=kwargs['step'])
                    from .train_contract import write as _save
                    folder = kwargs['checkpoint_dir']
                    _save(folder / 'runtime_recipe.json', recipe)
                    files = {str(p.relative_to(folder)): {'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in folder.rglob('*') if p.is_file() and p.name != 'checkpoint_complete.json'}
                    _save(folder / 'checkpoint_complete.json', {'step':kwargs['step'],'files':files,'status':'complete'})
            stack.enter_context(patch.object(trainer, 'save_checkpoint', save_audited_checkpoint))
            if fp32_expert:
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
                def on_load(evidence):
                    if any(evidence[k] != {'torch.float32':155} for k in ('expert_projection_dtypes','trainable_dtypes')):
                        raise RuntimeError('unexpected expert or trainable tensor count')
                    recipe['weights'] = evidence
                    print(json.dumps({'training_weights': evidence}), flush=True)
                marker = precision_marker(model)
                if resume_step and marker is None:
                    raise ValueError('FP32 续训必须从已经验证的 FP32 训练检查点继续')
                stack.enter_context(scoped_fp32_loader(SmolVLAPolicy, model, mode='train', on_load=on_load,
                                                       require_fp32=bool(resume_step or marker)))
                original_forward = SmolVLAPolicy.forward
                def audited_forward(self, *args, **kwargs):
                    if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') != torch.bfloat16:
                        raise RuntimeError('BF16 autocast missing during policy forward')
                    result = original_forward(self, *args, **kwargs)
                    recipe['bf16_forwards'] = recipe.get('bf16_forwards', 0) + 1
                    return result
                stack.enter_context(patch.object(SmolVLAPolicy, 'forward', audited_forward))
            trainer.train()
            if full_horizon and 'scheduler' not in recipe:
                raise RuntimeError('训练缺少完整衰减调度证据')
            if accelerator_mixed_precision is not None and 'accelerator' not in recipe:
                raise RuntimeError('训练缺少实际 Accelerator 精度证据')
            if fp32_expert and 'weights' not in recipe:
                raise RuntimeError('训练未走 FP32 专家检查点加载路径')
    finally:
        sys.argv = old_argv
    actual_log = state['replay_log']
    if actual_log.batches != steps:
        raise RuntimeError(f'训练读取批次数与合同步数不一致: {actual_log.batches} != {steps}')
    if interleave:
        progress = state['interleave_sampler'].checkpoint_state(
            expected_step=resume_step + steps)
        expected_samples = {task: len(state['interleave_sampler'].queues[task])
                            for task in ('2x5', '2x10')}
        if progress['task_samples'] != expected_samples:
            raise RuntimeError(f'交错任务样本消费不完整: {progress["task_samples"]} != {expected_samples}')
    from .training_view import checkpoint_stats
    checkpoints = sorted(output_dir.glob('checkpoints/*/pretrained_model'))
    stats_match = bool(checkpoints) and checkpoint_stats(checkpoints[-1]) == parent_stats
    strict_loaded = (_strict_checkpoint_load(output_dir, fp32_expert=True) if fp32_expert
                     else _strict_checkpoint_load(output_dir))
    return _write_receipt(output_dir, manifest_path, stats_verified=stats_match,
                          strict_loaded=strict_loaded, replay_log=actual_log, training_recipe=recipe)

