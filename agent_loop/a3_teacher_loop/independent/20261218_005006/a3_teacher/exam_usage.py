"""评测实际运行区间的持久化记账（不把进程退出后的等待算作运行）。"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time


def _seconds(value):
    if isinstance(value, str):
        return datetime.fromisoformat(value).timestamp()
    return float(value)


def _pid_identity(pid):
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                return None
            creation, exit_time, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
            try:
                if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                              ctypes.byref(kernel_time), ctypes.byref(user_time)):
                    return None
                return f'{creation.dwHighDateTime}:{creation.dwLowDateTime}'
            finally:
                kernel.CloseHandle(handle)
        raw = Path(f'/proc/{pid}/stat').read_text(encoding='ascii')
        fields = raw[raw.rfind(')') + 1:].split()
        if fields[0] == 'Z':
            return None
        return fields[19]
    except (OSError, IndexError):
        return None


def _alive(pid, identity):
    actual = _pid_identity(pid)
    return actual is not None and actual == identity


def _locked_append(path, row):
    """以小锁串行追加；每行 fsync，重复键由 replay 拒绝。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + '.lock')
    with lock_path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            if lock.read(1) == b'':
                lock.seek(0); lock.write(b'0'); lock.flush()
            lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
        finally:
            if os.name == 'nt':
                lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class ExamUsage:
    """每个 exam 目录一个 journal；token 由 (exam, seed, repeat, attempt) 稳定生成。"""
    def __init__(self, exam_dir, *, exam_id, node_id=None, physical_gpus=None):
        self.root = Path(exam_dir).resolve()
        self.path = self.root / 'exam_usage.jsonl'
        self.exam_id, self.node_id = str(exam_id), node_id
        self.gpus = sorted({int(g) for g in physical_gpus}) if physical_gpus else None

    def _rows(self):
        if not self.path.exists():
            return []
        rows = []
        for n, line in enumerate(self.path.read_text(encoding='utf-8').splitlines(), 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise RuntimeError(f'exam_usage 第 {n} 行损坏，必须先对账') from error
        return rows

    def start(self, seed, repeat, attempt, *, started_at=None, pid=None):
        token = f'{self.exam_id}:{int(seed)}:{int(repeat)}:{int(attempt)}'
        rows = self._rows()
        existing = [r for r in rows if r.get('token') == token and r.get('kind') == 'start']
        if existing:
            finishes = [r for r in rows if r.get('token') == token and r.get('kind') == 'finish']
            processes = [r for r in rows if r.get('token') == token and r.get('kind') == 'process']
            last = processes[-1] if processes else existing[-1]
            if finishes:
                raise RuntimeError(f'该评测 attempt 已结束，不得复用预算 token: {token}')
            pid0, ident0 = last.get('pid'), last.get('pid_identity')
            if pid0 and ident0 and _alive(pid0, ident0):
                raise RuntimeError(f'该评测 attempt 仍在运行，不得重复启动: {token}')
            raise RuntimeError(f'该评测 attempt 状态未知，须先对账后使用新 attempt: {token}')
        row = {'kind': 'start', 'token': token, 'exam_id': self.exam_id,
               'node_id': self.node_id, 'seed': int(seed), 'repeat': int(repeat),
               'attempt': int(attempt), 'started_at': _seconds(started_at) if started_at is not None else time.time(),
               'pid': pid, 'pid_identity': _pid_identity(pid) if pid else None,
               'physical_gpus': self.gpus, 'observed_at': time.time()}
        _locked_append(self.path, row)
        return token

    def bind_process(self, token, pid):
        rows = self._rows()
        start = next((r for r in rows if r.get('kind') == 'start' and r.get('token') == token), None)
        if start is None:
            raise RuntimeError(f'预算区间不存在: {token}')
        if start.get('pid') == pid and start.get('pid_identity') == _pid_identity(pid):
            return
        observed = time.time()
        _locked_append(self.path, {'kind': 'process', 'token': token, 'pid': pid,
                                   'pid_identity': _pid_identity(pid),
                                   'observed_at': observed})

    def heartbeat(self, token, *, observed_at=None):
        rows = self._rows()
        if not any(r.get('kind') == 'start' and r.get('token') == token for r in rows):
            raise RuntimeError(f'预算区间不存在: {token}')
        _locked_append(self.path, {'kind': 'heartbeat', 'token': token,
                                   'observed_at': _seconds(observed_at) if observed_at is not None else time.time()})

    def finish(self, token, *, finished_at=None, outcome='unknown'):
        rows = self._rows()
        if not any(r.get('kind') == 'start' and r.get('token') == token for r in rows):
            raise RuntimeError(f'预算区间不存在: {token}')
        if any(r.get('kind') == 'finish' and r.get('token') == token for r in rows):
            return False
        _locked_append(self.path, {'kind': 'finish', 'token': token,
                                   'finished_at': _seconds(finished_at) if finished_at is not None else time.time(),
                                   'outcome': outcome})
        return True

    def snapshot(self, *, now=None, recovered_at=None):
        return read_node_exam_usage(self.root, self.node_id, now=now, recovered_at=recovered_at,
                                    legacy_exam_root=self.root, _legacy_exam_id=self.exam_id)


def read_node_exam_usage(node_root, node_id, *, now=None, recovered_at=None,
                         process_alive=None, legacy_exam_root=None, _legacy_exam_id=None):
    """聚合节点所有考试。给出原始区间；未闭合区间仅按活子进程估算或按最后观测截断。"""
    root = Path(node_root).resolve()
    now = time.time() if now is None else _seconds(now)
    process_alive = process_alive or _alive
    paths = list(root.rglob('exam_usage.jsonl')) if root.exists() else []
    intervals, gpu_intervals, unresolved = [], [], []
    seen = set()
    for path in paths:
        rows = []
        for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as error: raise RuntimeError(f'{path}:{n} 损坏，需人工对账') from error
        starts = {}
        processes, beats, finishes = {}, {}, {}
        for row in rows:
            token = row.get('token')
            if row.get('kind') == 'start': starts[token] = row
            elif row.get('kind') == 'process': processes[token] = row
            elif row.get('kind') == 'heartbeat': beats[token] = row
            elif row.get('kind') == 'finish':
                if token in finishes and finishes[token] != row.get('finished_at'):
                    raise RuntimeError(f'{path}:重复finish冲突 {token}')
                finishes[token] = row.get('finished_at')
        for token, start in starts.items():
            if start.get('node_id') != node_id or token in seen: continue
            seen.add(token)
            begin = _seconds(start['started_at'])
            finish = finishes.get(token)
            proc = processes.get(token, start)
            pid, ident = proc.get('pid'), proc.get('pid_identity')
            if finish is not None:
                end, state = _seconds(finish), 'confirmed'
            elif pid and ident and process_alive(pid, ident):
                end, state = now, 'active_estimated'
            else:
                observations = [_seconds(start['observed_at'])]
                if token in processes:
                    observations.append(_seconds(processes[token].get('observed_at', start['observed_at'])))
                if token in beats:
                    observations.append(_seconds(beats[token]['observed_at']))
                end = max(observations)
                if recovered_at is not None: end = min(end, _seconds(recovered_at))
                state = 'uncertain'
                unresolved.append(token)
            if end < begin: end = begin
            interval = {'start': begin, 'end': end, 'seconds': end - begin,
                        'state': state, 'token': token, 'exam_id': start.get('exam_id')}
            intervals.append(interval)
            gpus = start.get('physical_gpus')
            if gpus is not None and len(gpus) > 0:
                gpu_intervals.append({**interval, 'gpu_count': len(set(gpus)),
                                      'gpu_seconds': interval['seconds'] * len(set(gpus)),
                                      'physical_gpus': gpus})
            elif interval['seconds'] and state == 'confirmed':
                unresolved.append(token + ':physical_gpu_missing')
    # 老账本回退：只接受完整 seed_completed 区间，不将 exam_started 推成活跃耗时；
    # 即使新 journal 存在也合并历史，并按唯一业务键去重。
    if legacy_exam_root is not None and Path(legacy_exam_root, 'events.jsonl').is_file():
        from .ledger import read_ledger
        rows, state = read_ledger(legacy_exam_root)
        if state.get('tail_partial'): raise RuntimeError('旧考试账本尾行不完整，预算需先对账')
        exam_nodes = {r.get('exam_id'): r.get('node_id') for r in rows
                      if r.get('event') == 'exam_started'
                      and (r.get('node_id') == node_id or r.get('node_id') is None)}
        for row in rows:
            if row.get('event') != 'seed_completed': continue
            exam_id = row.get('exam_id')
            linked_node = row.get('node_id') or exam_nodes.get(exam_id)
            if linked_node != node_id or row.get('started_at') is None or row.get('finished_at') is None:
                continue
            token = f"legacy:{exam_id}:{row.get('seed')}:{row.get('repeat',1)}:{row.get('attempt',1)}"
            if token.removeprefix('legacy:') in seen or token in seen:
                continue
            begin, end = _seconds(row['started_at']), _seconds(row['finished_at'])
            if end < begin: end = begin
            intervals.append({'start': begin, 'end': end, 'seconds': end - begin,
                              'state': 'confirmed', 'token': token, 'exam_id': exam_id, 'legacy': True})
            seen.add(token)
            g = row.get('gpu')
            if g is not None and str(g).strip():
                cards = sorted({x.strip() for x in str(g).split(',') if x.strip()})
                gpu_intervals.append({'start': begin, 'end': end, 'seconds': end - begin,
                                      'state':'confirmed','token':token,'exam_id':exam_id,
                                      'gpu_count':len(cards),'gpu_seconds':(end-begin)*len(cards),
                                      'physical_gpus':cards,'legacy':True})
    def total(state): return sum(x['seconds'] for x in intervals if x['state'] == state)
    def gpu_total(state): return sum(x['gpu_seconds'] for x in gpu_intervals if x['state'] == state)
    return {'node_id': node_id, 'wall_intervals': intervals, 'gpu_intervals': gpu_intervals,
            'wall_seconds_confirmed': total('confirmed'),
            'wall_seconds_active_estimated': total('active_estimated'),
            'wall_seconds_uncertain': total('uncertain'),
            'gpu_seconds_confirmed': gpu_total('confirmed') if gpu_intervals else None,
            'gpu_seconds_active_estimated': gpu_total('active_estimated') if gpu_intervals else None,
            'gpu_seconds_uncertain': gpu_total('uncertain') if gpu_intervals else None,
            'unresolved': sorted(set(unresolved)), 'uncertain': bool(unresolved or any(x['state']=='uncertain' for x in intervals))}
