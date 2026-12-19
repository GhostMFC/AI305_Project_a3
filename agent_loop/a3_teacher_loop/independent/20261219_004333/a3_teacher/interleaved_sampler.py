"""S1-A 双任务多遍确定性交错 batch sampler。"""

from __future__ import annotations

import json
import math
import random
import bisect
from collections import deque
from pathlib import Path


class InterleavedBatchSampler:
    """按任务总批数均匀交错；每个 task/pass 独立洗牌并保留自己的尾批。"""

    def __init__(self, task_indices, *, batch_size, seed, total_steps=None, start_step=0,
                 passes=None, short_task="2x5", long_task="2x10", source_ranges=None, episode_ranges=None):
        if batch_size <= 0:
            raise ValueError("batch_size 必须为正")
        if set(task_indices) != {short_task, long_task}:
            raise ValueError("交错采样仅接受 2x5 与 2x10 两个任务")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.short_task = short_task
        self.long_task = long_task
        self.passes = dict(passes or {short_task: 1, long_task: 1})
        if set(self.passes) != {short_task, long_task} or any(
            type(value) is not int or value <= 0 for value in self.passes.values()
        ):
            raise ValueError("passes 必须为 2x5/2x10 的正整数遍数")

        self.pending = deque()
        self.queues = {task: [] for task in task_indices}
        self.pass_queues = {task: [] for task in task_indices}
        self.pass_batch_counts = {task: [] for task in task_indices}
        self.batch_counts = {task: 0 for task in task_indices}
        task_order = (short_task, long_task)
        from sampler355 import build_task_indices, pools, WEIGHTS, SEED
        assert seed==SEED and self.passes=={'2x5':1,'2x10':1}
        rows=sorted(episode_ranges,key=lambda r:r['concatenated_frame_start'])
        self.stage_quotas={}
        self.phase_samples={}
        self.phase_by_index={}
        self.weights=WEIGHTS
        for (task,level,source,phase),pool in pools(rows).items():
            for index in pool:self.phase_by_index[index]=(task,level,source,phase)
        for task in task_order:
            values = list(task_indices[task])
            assert len(values)==len(set(values)) and set(values)=={i for i,v in self.phase_by_index.items() if v[0]==task}
            for pass_index in range(self.passes[task]):
                # 同一加权队列用于预检、训练和恢复。
                queue, quotas=build_task_indices(rows,pass_index,task)
                assert len(queue)==len(values)
                self.stage_quotas.update(quotas)
                self.pass_queues[task].append(queue)
                self.queues[task].extend(queue)
                batches = math.ceil(len(queue) / self.batch_size)
                self.pass_batch_counts[task].append(batches)
                self.batch_counts[task] += batches

        computed_steps = sum(self.batch_counts.values())
        if total_steps is None:
            total_steps = computed_steps
        self.total_steps = int(total_steps)
        if self.total_steps != computed_steps:
            raise ValueError(
                f"任务批次数与 total_steps 不一致: {computed_steps} != {self.total_steps}"
            )
        self.start_step = int(start_step)
        if not 0 <= self.start_step <= self.total_steps:
            raise ValueError("start_step 越界")

        self.schedule = tuple(self._task_for_step(i) for i in range(self.total_steps))
        expected = {task: self.schedule.count(task) for task in task_indices}
        if expected != self.batch_counts:
            raise ValueError(f"交错公式批次数不一致: {expected} != {self.batch_counts}")
        self._batches = self._build_batches()

        self.consumed_step = self.start_step
        self.consumed_batches = {short_task: 0, long_task: 0}
        self.consumed_samples = {short_task: 0, long_task: 0}
        self.pass_consumed_batches = {
            task: [0] * self.passes[task] for task in task_indices
        }
        self.pass_consumed_samples = {
            task: [0] * self.passes[task] for task in task_indices
        }
        self.source_ranges = list(source_ranges or [])
        self.episode_ranges = sorted(episode_ranges or [], key=lambda r:r["concatenated_frame_start"])
        self.episode_starts = [r["concatenated_frame_start"] for r in self.episode_ranges]
        self.profile_samples = {}
        self.source_samples = {str(r['source_index']): 0 for r in self.source_ranges}
        self.source_pass_samples = {str(r['source_index']): {t:[0]*self.passes[t] for t in self.passes} for r in self.source_ranges}
        self._init_consumed_prefix()
        for task, pass_index, batch in self._batches[:self.start_step]:
            self._count_sources(task, pass_index, batch)

    def _count_sources(self, task, pass_index, batch):
        counts = {str(r['source_index']):0 for r in self.source_ranges}
        for index in batch:
            if self.episode_ranges:
                r=self.episode_ranges[bisect.bisect_right(self.episode_starts,index)-1]
                if not (r['concatenated_frame_start']<=index and index+50<=r['concatenated_frame_end'] and r['task']==task):
                    raise ValueError('source/task/profile/action boundary mismatch')
                key=f"{r['source_index']}|{task}|{r['profile']}|{pass_index+1}"
                t,d,src,phase=self.phase_by_index[index]
                assert (t,d,src)==(task,r['profile'],r['source_index'])
                phase_key=key+'|'+phase
                self.phase_samples[phase_key]=self.phase_samples.get(phase_key,0)+1
                self.profile_samples[key]=self.profile_samples.get(key,0)+1
            matches = [str(r['source_index']) for r in self.source_ranges if r['frame_offset'] <= index < r['frame_offset']+r['frames']]
            if self.source_ranges and len(matches) != 1:
                raise ValueError('sample source mapping invalid')
            if matches: counts[matches[0]] += 1
        for source,n in counts.items():
            self.source_samples[source] += n
            self.source_pass_samples[source][task][pass_index] += n
        return counts

    def _task_for_step(self, step):
        short_batches = self.batch_counts[self.short_task]
        if ((step + 1) * short_batches // self.total_steps
                > step * short_batches // self.total_steps):
            return self.short_task
        return self.long_task

    def _build_task_batches(self, task):
        batches = []
        for pass_index, queue in enumerate(self.pass_queues[task]):
            for start in range(0, len(queue), self.batch_size):
                batch = queue[start:start + self.batch_size]
                if not batch:
                    raise RuntimeError("内部错误：生成了空 batch")
                batches.append((pass_index, batch))
        if len(batches) != self.batch_counts[task]:
            raise RuntimeError(f"{task} pass batch 数构造错误")
        return batches

    def _build_batches(self):
        task_batches = {task: self._build_task_batches(task) for task in self.queues}
        offsets = {task: 0 for task in self.queues}
        batches = []
        for step, task in enumerate(self.schedule):
            offset = offsets[task]
            if offset >= len(task_batches[task]):
                raise ValueError(f"{task} 队列提前耗尽: step={step}")
            pass_index, batch = task_batches[task][offset]
            offsets[task] += 1
            batches.append((task, pass_index, batch))
        if any(offsets[t] != len(task_batches[t]) for t in offsets):
            raise ValueError("交错结束后仍有未消费 batch")
        return tuple(batches)

    def _apply_completed(self, task, pass_index, size):
        self.consumed_batches[task] += 1
        self.consumed_samples[task] += size
        self.pass_consumed_batches[task][pass_index] += 1
        self.pass_consumed_samples[task][pass_index] += size

    def _init_consumed_prefix(self):
        for task, pass_index, batch in self._batches[:self.start_step]:
            self._apply_completed(task, pass_index, len(batch))

    def __iter__(self):
        for step in range(self.start_step, self.total_steps):
            task, pass_index, batch = self._batches[step]
            meta = {
                "step": step + 1,
                "task": task,
                "pass": pass_index + 1,
                "size": len(batch),
                "short_batch": len(batch) < self.batch_size,
                # 更新提交后逐批保留联合帧号，供终点逐起点验收。
                "start_indices": list(batch),
            }
            self.pending.append(meta)
            yield list(batch)

    def __len__(self):
        return self.total_steps - self.start_step

    def consume(self, actual_size):
        """仅在训练真正完成该 batch 对应更新后推进；DataLoader 预取只留在 pending。"""
        if not self.pending:
            raise RuntimeError("训练完成更新但交错 sampler 没有待完成记录")
        meta = self.pending.popleft()
        if int(actual_size) != meta["size"]:
            raise RuntimeError(
                f"实际 batch 大小与交错计划不一致: {actual_size} != {meta['size']}"
            )
        if meta["step"] != self.consumed_step + 1:
            raise RuntimeError("交错采样完成步号不连续")
        self.consumed_step = meta["step"]
        self._apply_completed(meta["task"], meta["pass"] - 1, meta["size"])
        meta['batch_source_samples'] = self._count_sources(meta['task'],meta['pass']-1,self._batches[meta['step']-1][2])
        return meta

    def checkpoint_state(self, *, expected_step=None):
        if expected_step is not None and self.consumed_step != int(expected_step):
            raise RuntimeError(
                f"checkpoint 步号与实际完成更新不一致: {self.consumed_step} != {expected_step}"
            )
        return {
            "source_samples": dict(self.source_samples),
            "source_task_profile_pass_samples": dict(self.profile_samples),
            "phase_consumed":dict(self.phase_samples),"phase_weights":self.weights,
            "source_task_pass_samples": self.source_pass_samples,
            "prefetch_policy": "uncommitted prefetch discarded; deterministic slice from consumed_step",
            "seed": self.seed,
            "batch_size": self.batch_size,
            "passes": dict(self.passes),
            "total_steps": self.total_steps,
            "consumed_step": self.consumed_step,
            "task_batches": dict(self.consumed_batches),
            "task_samples": dict(self.consumed_samples),
            "pass_batches": {
                task: list(values) for task, values in self.pass_consumed_batches.items()
            },
            "pass_samples": {
                task: list(values) for task, values in self.pass_consumed_samples.items()
            },
            "pending_prefetched_batches": len(self.pending),
        }

    def write_checkpoint_state(self, checkpoint_dir, *, expected_step=None):
        state = self.checkpoint_state(expected_step=expected_step)
        path = Path(checkpoint_dir) / "sampling_progress.json"
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def planned_batch(self, step):
        task, pass_index, batch = self._batches[step]
        return task, tuple(batch)

    def planned_batch_with_pass(self, step):
        task, pass_index, batch = self._batches[step]
        return task, pass_index + 1, tuple(batch)
