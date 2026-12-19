"""作业子进程：先登记真实训练进程身份，再执行结构化 argv。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

from .training_job import _alive, _job_lock, _now, _read, _save
from .ledger import Ledger, read_ledger


def main(argv=None):
    path = Path((argv or sys.argv[1:])[0]).resolve()
    root = path.parent.parent
    # 父进程完整登记后才放锁；父进程崩溃也会释放锁。
    with _job_lock(root, wait=True):
        job = _read(path)
        rows, state = read_ledger(root)
        submitted = [row for row in rows if row['event'] == 'course_training_submitted'
                     and row['job_id'] == job['job_id'] and row['node_id'] == job['node_id']]
        started = [row for row in rows if row['event'] == 'node_started'
                   and row.get('job_id') == job['job_id']]
        if (state['tail_partial'] or job.get('status') != 'running'
                or job.get('pid') != os.getpid() or not _alive(job)
                or len(submitted) != 1 or len(started) != 1):
            raise RuntimeError('提交记录未完整落盘，拒绝启动训练')
        from .training_job import _boot_id, _pid_identity
        if sys.platform.startswith('linux'):
            job.update(session_id=os.getsid(0), boot_id=_boot_id())
        job.update(pid=os.getpid(), pid_identity=_pid_identity(os.getpid()),
                   worker_pid=os.getpid(), status='running', last_seen_at=_now(),
                   supervisor_pid=None, supervisor_identity=None)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, job['physical_gpus']))
        process = None
        try:
            process = subprocess.Popen(job['argv'], cwd=job['cwd'], env=env, shell=False)
        except OSError as error:
            print(f'course_train worker error: {error!r}', file=sys.stderr, flush=True)
        if process is not None:
            job.update(training_pid=process.pid, training_pid_identity=_pid_identity(process.pid))
        _save(path, job)
    code = 127
    if process is not None:
        while True:
            try:
                code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                with _job_lock(root, wait=True):
                    current = _read(path)
                    if current.get('status') == 'running' and _alive(current):
                        current['last_seen_at'] = _now()
                        _save(path, current)
    end = _now()
    from .training_job import _checkpoint_status
    complete, missing = _checkpoint_status(job['checkpoint_dir'], job['checkpoint_required'])
    with _job_lock(root, wait=True):
        job = _read(path)
        if job.get('status') != 'running':
            return code or 1
        start = job.get('running_since', end)
        job.setdefault('wall_intervals', []).append([start, end])
        job['gpu_hours'] = float(job.get('gpu_hours', 0)) + max(0, end - start) * int(job.get('gpu_count', 1)) / 3600
        job.update(status='completed' if code == 0 and complete else 'stopped_unknown',
                   exit_code=code, running_since=None, ended_at=end,
                   checkpoint_complete=complete, checkpoint_missing=missing)
        try:
            with Ledger(root) as ledger:
                if code == 0 and complete:
                    ledger.add('course_training_completed', job_id=job['job_id'], node_id=job['node_id'],
                               checkpoint=job['checkpoint_dir'], completed_at=end,
                               wall_seconds=max(0, end - start), gpu_hours=job['gpu_hours'])
                else:
                    ledger.add('course_training_unknown', job_id=job['job_id'], node_id=job['node_id'],
                               reason='训练退出或 checkpoint 不完整', checkpoint_complete=complete)
        except Exception as error:
            job['ledger_error'] = repr(error)
            job['status'] = 'stopped_unknown'
        _save(path, job)
    return code if code else (0 if complete else 1)


if __name__ == '__main__':
    raise SystemExit(main())
