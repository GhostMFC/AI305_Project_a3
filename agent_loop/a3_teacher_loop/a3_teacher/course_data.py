"""课程累计数据的只读索引视图。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .course_manifest import validate_manifest


@dataclass(frozen=True)
class FrameRecord:
    """一个训练帧的全局索引和阶段标签；不持有帧内容。"""

    index: int
    stage: str
    episode: int


def _episode_lengths(dataset) -> list[int]:
    """从 LeRobot metadata 读取每回合长度，兼容 dict 与 numpy 数组。"""
    episodes = getattr(getattr(dataset, 'meta', dataset), 'episodes', None)
    if episodes is None:
        episodes = dataset['episodes'] if isinstance(dataset, dict) else None
    if episodes is None:
        raise ValueError('数据集缺少 meta.episodes 回合边界')
    lengths = episodes.get('length') if hasattr(episodes, 'get') else episodes['length']
    return [int(value) for value in lengths]


def build_frame_index(manifest, dataset_by_source, *, drop_n_last_frames=0) -> tuple[FrameRecord, ...]:
    """建立累计全局索引；仅保存索引，不复制或修改底层数据。"""
    validate_manifest(manifest, check_paths=False)
    if drop_n_last_frames < 0:
        raise ValueError('drop_n_last_frames 不能为负数')
    records = []
    offset = 0
    episode_base = 0
    for row in manifest['episodes']:
        dataset = dataset_by_source[row['source']]
        lengths = _episode_lengths(dataset)
        if any(length <= 0 for length in lengths):
            raise ValueError('回合长度必须大于零')
        if len(lengths) != row['episode_count']:
            raise ValueError(f"{row['source']} episode_count 与 metadata 不一致")
        if sum(lengths) != row['frame_count']:
            raise ValueError(f"{row['source']} frame_count 与 metadata 不一致")
        episode_offset = offset
        for episode, length in enumerate(lengths):
            usable = max(0, length - drop_n_last_frames)
            records.extend(FrameRecord(episode_offset + i,
                                       row['stage'], episode_base + episode) for i in range(usable))
            episode_offset += length
        offset += row['frame_count']
        episode_base += len(lengths)
    return tuple(records)


def partition_indices(records: Iterable[FrameRecord], current_stage: str):
    """返回旧/新帧索引，顺序与底层 episode 内顺序一致。"""
    stages = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')
    if current_stage not in stages:
        raise ValueError('当前课程阶段不合法')
    old, new = [], []
    for record in records:
        if record.stage not in stages or stages.index(record.stage) > stages.index(current_stage):
            raise ValueError('累计数据包含未来阶段，不能作为旧数据回放')
        (new if record.stage == current_stage else old).append(record.index)
    return tuple(old), tuple(new)
