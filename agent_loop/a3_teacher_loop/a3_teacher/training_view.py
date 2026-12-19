"""训练视图：让微调沿用父权重的换算参数。

LeRobot 0.5.1 训练时会用数据集 meta/stats.json 覆盖父权重的归一化参数。
训练视图把原数据集全部链接过来，只重写 stats.json 里的动作和状态均值、标准差。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FEATURES = ('action', 'observation.state')
STAT_KEYS = ('mean', 'std')


def _load_safetensors(path):
    from safetensors.numpy import load_file
    return load_file(str(path))


def _processor_files(model_dir):
    files = sorted(model_dir.glob('policy_postprocessor_step_*_unnormalizer*.safetensors'))
    if not files:
        files = sorted(model_dir.glob('policy_preprocessor_step_*_normalizer*.safetensors'))
    return files


def parent_stats_from_checkpoint(model_dir):
    """从父权重的反归一化处理器读取动作与状态统计量。

    训练输出是 ``checkpoints/000002/pretrained_model/`` 两层，直接传 ``000002``
    也能读：这里在没有处理器文件时自动下探一层。
    """
    model_dir = Path(model_dir)
    files = _processor_files(model_dir)
    if not files and (model_dir / 'pretrained_model').is_dir():
        model_dir = model_dir / 'pretrained_model'
        files = _processor_files(model_dir)
    if not files:
        raise FileNotFoundError(f'没有找到处理器统计文件: {model_dir}（检查是否少写了 pretrained_model 一层）')
    tensors = _load_safetensors(files[0])
    stats = {}
    for feature in FEATURES:
        entry = {}
        for key in STAT_KEYS:
            name = f'{feature}.{key}'
            if name not in tensors:
                raise KeyError(f'处理器缺少 {name}')
            entry[key] = [float(value) for value in tensors[name].reshape(-1)]
        stats[feature] = entry
    return stats


def checkpoint_stats(checkpoint_dir):
    """读取训练产出的检查点处理器统计量，供训练后逐位核对。"""
    return parent_stats_from_checkpoint(checkpoint_dir)


def _link(source, target):
    """优先相对软链接；失败时退回复制（只用于小文件）。"""
    try:
        os.symlink(os.path.relpath(source, target.parent), target,
                   target_is_directory=source.is_dir())
    except (OSError, NotImplementedError):
        if source.is_dir():
            raise
        target.write_bytes(source.read_bytes())


def build_training_view(dataset_root, view_root, parent_stats):
    """建立视图并返回核对结果；视图里除 stats.json 外都指向原数据集。"""
    dataset_root = Path(dataset_root).resolve()
    view_root = Path(view_root).resolve()
    if view_root.exists() and any(view_root.iterdir()):
        raise FileExistsError(f'训练视图目录已存在且非空: {view_root}')
    view_root.mkdir(parents=True, exist_ok=True)
    for entry in sorted(dataset_root.iterdir()):
        if entry.name == 'meta':
            continue
        _link(entry, view_root / entry.name)
    meta_out = view_root / 'meta'
    meta_out.mkdir()
    for entry in sorted((dataset_root / 'meta').iterdir()):
        if entry.name == 'stats.json':
            continue
        _link(entry, meta_out / entry.name)

    stats = json.loads((dataset_root / 'meta' / 'stats.json').read_text(encoding='utf-8'))
    for feature, values in parent_stats.items():
        if feature not in stats:
            raise KeyError(f'数据集统计里没有 {feature}')
        for key in STAT_KEYS:
            stats[feature][key] = list(values[key])
    with (meta_out / 'stats.json').open('w', encoding='utf-8') as stream:
        json.dump(stats, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    return verify_view(view_root, parent_stats)


def verify_view(view_root, parent_stats):
    """逐位比较视图统计与父权重；bitwise 为真才算通过。"""
    view_root = Path(view_root).resolve()
    stats = json.loads((view_root / 'meta' / 'stats.json').read_text(encoding='utf-8'))
    report = {'bitwise': True, 'features': {}}
    for feature, values in parent_stats.items():
        current = {'mean': stats[feature]['mean'], 'std': stats[feature]['std']}
        exact = {key: list(current[key]) == list(values[key]) for key in STAT_KEYS}
        report['features'][feature] = exact
        report['bitwise'] = report['bitwise'] and all(exact.values())
    return report


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='建立沿用父权重归一化的训练视图')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--view', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='父权重目录或训练产出的检查点目录')
    args = parser.parse_args(argv)
    stats = parent_stats_from_checkpoint(args.checkpoint)
    report = build_training_view(args.dataset, args.view, stats)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
