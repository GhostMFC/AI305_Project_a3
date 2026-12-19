"""按 batch 混合累计旧数据与当前阶段数据的 sampler。"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import random
import bisect
from typing import Iterable


def half_up(value: float) -> int:
    """十进制 half-up；比例只允许非负有限值。"""
    value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError('舍入值不能为负数')
    return int(value.quantize(Decimal('1'), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class BatchQuota:
    batch: int
    old: int
    new: int
    fallback: str | None = None
    phase_counts: dict | None = None


class ReplayBatchSampler:
    """混合已过滤的动作窗起点，保留旧/新配额及窗口内部的时间顺序。"""

    def __init__(self, old_indices: Iterable[int], new_indices: Iterable[int], *,
                 batch_size: int, old_ratio: float, seed: int = 0,
                 drop_last: bool = True, episode_boundaries=(), replay_shuffle='episode_block',
                 phase_tags=None, phase_weights=None):
        self.phase_tags = phase_tags or {}
        self.phase_weights = phase_weights
        if type(batch_size) is not int or batch_size <= 0 or not 0 <= old_ratio <= 1:
            raise ValueError('batch_size 必须为正，old_ratio 必须在 0..1')
        self.old = tuple(old_indices)
        self.new = tuple(new_indices)
        if (len(set(self.old + self.new)) != len(self.old) + len(self.new)
                or any(type(index) is not int or index < 0 for index in self.old + self.new)):
            raise ValueError('索引必须是互不重复的非负整数')
        self.batch_size, self.old_ratio = batch_size, old_ratio
        if replay_shuffle not in ('episode_block', 'partition_frame'):
            raise ValueError('replay_shuffle 必须是 episode_block 或 partition_frame')
        self.seed, self.drop_last = seed, drop_last
        self.replay_shuffle = replay_shuffle
        self.quotas: list[BatchQuota] = []
        self.epoch = 0
        self.episode_boundaries = frozenset(int(value) for value in episode_boundaries)

    def _quota(self, samples: int, old_used: int) -> int:
        target = half_up(Decimal(samples) * Decimal(str(self.old_ratio)))
        return max(0, min(self.batch_size, target - old_used))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _ordered(self, indices, rng):
        # 只随机交换连续时间段，不改变段内动作的时间顺序。
        blocks = []
        boundaries = sorted(self.episode_boundaries)
        previous_episode = None
        for index in indices:
            episode = bisect.bisect_right(boundaries, index) if boundaries else None
            if (not blocks or (boundaries and episode != previous_episode)
                    or (not boundaries and index != blocks[-1][-1] + 1)):
                blocks.append([])
            blocks[-1].append(index)
            previous_episode = episode
        rng.shuffle(blocks)
        return [index for block in blocks for index in block]

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        if self.replay_shuffle == 'partition_frame':
            # 只在各自分区内打乱有效起点，动作窗口仍由数据集按时间读取。
            old, new = list(self.old), list(self.new)
            rng.shuffle(old)
            rng.shuffle(new)
        else:
            old = self._ordered(self.old, rng)
            new = self._ordered(self.new, rng)
        if self.phase_weights is not None:
            from .phase_sampling_20261215_2327 import reweight
            old = reweight(old, self.phase_tags, self.phase_weights, rng)
            new = reweight(new, self.phase_tags, self.phase_weights, rng)
        self.epoch += 1
        if not old and not new:
            self.quotas = []
            return
        epoch_size = len(old) + len(new)
        old_used = new_used = batch_no = 0
        pos_old = pos_new = 0
        self.quotas = []
        while True:
            emitted = old_used + new_used
            if emitted >= epoch_size:
                break
            remaining = epoch_size - emitted
            if remaining < self.batch_size and self.drop_last:
                break
            size = min(self.batch_size, remaining)
            want_old = self._quota(emitted + size, old_used)
            want_old = min(want_old, size)
            want_new = size - want_old
            fallback = None
            if not old and want_old:
                want_new, want_old, fallback = size, 0, 'old_empty'
            elif not new and want_new:
                want_old, want_new, fallback = size, 0, 'new_empty'
            if want_old > len(old) or want_new > len(new):
                raise ValueError('分区不足以构成无重复 batch；请减小 batch_size')
            batch = []
            for pool, count, position in ((old, want_old, pos_old),
                                          (new, want_new, pos_new)):
                if count:
                    chosen = [pool[(position + i) % len(pool)] for i in range(count)]
                    batch.extend(chosen)
            pos_old = (pos_old + want_old) % len(old) if old else 0
            pos_new = (pos_new + want_new) % len(new) if new else 0
            old_used += want_old
            new_used += want_new
            phase_counts = None
            if self.phase_weights is not None:
                from collections import Counter
                phase_counts = dict(Counter(self.phase_tags[i][1] if i in self.phase_tags else 'unweighted' for i in batch))
            self.quotas.append(BatchQuota(batch_no, want_old, want_new, fallback, phase_counts))
            batch_no += 1
            yield batch

    def __len__(self):
        total = len(self.old) + len(self.new)
        return total // self.batch_size if self.drop_last else (total + self.batch_size - 1) // self.batch_size

    def summary(self):
        return {'batch_size': self.batch_size, 'old_ratio': self.old_ratio,
                'batches': [quota.__dict__.copy() for quota in self.quotas],
                'old_samples': sum(q.old for q in self.quotas),
                'new_samples': sum(q.new for q in self.quotas)}


def ratio_for_stage(stage: str, *, rollback: bool = False) -> float:
    """返回合同规定的旧数据比例。"""
    if stage == 'S1-A':
        return 0.0
    if stage == 'S4':
        return .90 if rollback else .80
    if stage in ('S1-B', 'S2', 'S3'):
        return .65 if rollback else .50
    raise ValueError(f'不支持的 replay 阶段: {stage}')
