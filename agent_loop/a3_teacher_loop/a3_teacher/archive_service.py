"""MCP 侧的只读档案服务：列目录、摘要、看帧、放大、动作分页、诊断校验。

它和仿真 Service 分开：档案操作不推进物理，也不会碰正在跑的回合。
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from .archive import ArchiveError, discover, find_one
from .longform import check_diagnosis


class ArchiveService:
    def __init__(self, root, cache_root, *, cases=None, defer_delivery=False):
        if root is None:
            raise ArchiveError('没有配置 --archive-root，档案工具不可用')
        self.root = Path(root).resolve()
        self.cache_root = Path(cache_root).resolve()
        self._list_cache = None
        self._list_time = 0.0
        self._archives = {}
        self._cases = deepcopy(cases or {})
        self._evidence = {}
        self._pending = {}
        self._receipt = 0
        self.defer_delivery = defer_delivery

    def call(self, name, arguments):
        target = getattr(self, f'op_{name}', None)
        if target is None:
            raise ValueError('未知档案操作')
        return target(**arguments)

    def _archive(self, archive_id):
        # 缓存目录必须跟 MCP 的 --output-root 一致，图像才能通过投递校验。
        path = (self.root / archive_id).resolve()
        if path not in self._archives:
            self._archives[path] = find_one(self.root, archive_id, cache_root=self.cache_root)
        return self._archives[path]

    def _case(self, archive):
        case = archive.case
        key = archive.directory.relative_to(self.root).as_posix()
        for field, value in self._cases.get(key, {}).items():
            if field not in case or field == 'archive_id':
                raise ArchiveError(f'非法案件绑定字段: {field}')
            if case[field] is not None and case[field] != value:
                raise ArchiveError(f'案件绑定与档案冲突: {field}')
            case[field] = value
        return case

    def _returned(self, archive, result, images, frames=None, actions=None):
        case = self._case(archive)
        result['case'] = case
        self._receipt += 1
        receipt = str(self._receipt)
        result['delivery_receipt'] = receipt
        self._pending[receipt] = (case, frames or [], actions or [])
        if not self.defer_delivery:
            self.confirm_delivery(result)
        return result, images

    def confirm_delivery(self, payload):
        """MCP 完成全部图像编码后确认，失败响应不能充当已看证据。"""
        pending = self._pending.pop(payload.get('delivery_receipt'), None)
        if pending is None:
            return
        case, frames, actions = pending
        record = self._evidence.setdefault(case['archive_id'],
                                           {'case': case, 'frames': [], 'action_steps': [],
                                            'action_intervals': []})
        record['frames'].extend(frames)
        record['action_steps'].extend(actions)
        if actions:
            record['action_intervals'].append([actions[0], actions[-1]])

    def op_archive_list(self, refresh=False):
        # 数据盘是机械盘，遍历一次要半分钟；列表缓存 5 分钟，避免每次看帧都重扫。
        import time
        now = time.time()
        if refresh or self._list_cache is None or now - self._list_time > 300:
            rows = []
            for archive in discover(self.root, cache_root=self.cache_root):
                rows.append({'archive': archive.directory.relative_to(self.root).as_posix(),
                              'seed': archive.seed, 'steps': archive.declared_steps,
                              'case': self._case(archive),
                             'success': bool(archive.result.get('success')),
                             'failure_reason': archive.result.get('failure_reason')})
            self._list_cache, self._list_time = rows, now
        return {'archives': self._list_cache, 'cached': self._list_cache is not None}, []

    def op_archive_summary(self, archive):
        item = self._archive(archive)
        result = item.summary()
        result['case'] = self._case(item)
        return result, []

    def op_archive_view(self, archive, start=0, stop=None, camera='left_wrist',
                        max_frames=12, stride=None):
        item = self._archive(archive)
        result = item.view(start=start, stop=stop, camera=camera,
                                             max_frames=max_frames, stride=stride)
        images = result.pop('images')
        frames = [{'camera': result['camera'], 'step': step} for step in result['steps']]
        return self._returned(item, result, images, frames=frames)

    def op_archive_zoom(self, archive, step, camera='left_wrist',
                        x0=0.25, y0=0.25, x1=0.75, y1=0.75, scale=3):
        item = self._archive(archive)
        result = item.zoom(step=step, camera=camera,
                                             box=(x0, y0, x1, y1), scale=scale)
        image = result.pop('image')
        return self._returned(item, result, [image],
                              frames=[{'camera': result['camera'], 'step': result['step']}])

    def op_archive_actions(self, archive, start=0, limit=10):
        item = self._archive(archive)
        result = item.actions(start=start, limit=limit)
        return self._returned(item, result, [], actions=[row['step'] for row in result['rows']])

    def op_diagnosis_check(self, archive, proposal, viewed_steps=None):
        if isinstance(proposal, str):
            try:
                proposal = json.loads(proposal)
            except json.JSONDecodeError as error:
                raise ArchiveError(f'proposal 不是合法 JSON: {error}') from None
        if viewed_steps is not None and not isinstance(viewed_steps, list):
            raise ArchiveError('viewed_steps 必须是步号列表')
        item = self._archive(archive)
        case = self._case(item)
        record = self._evidence.get(case['archive_id'],
                                    {'case': case, 'frames': [], 'action_steps': []})
        # viewed_steps 仅兼容旧调用形状，不作为证据来源。
        return check_diagnosis(item, proposal, observed=deepcopy(record), case=case), []
