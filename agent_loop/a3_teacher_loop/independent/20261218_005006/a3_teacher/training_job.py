import shutil
import subprocess,os,json,time
from pathlib import Path
def _boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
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
        state, _, identity = _proc_stat(pid)
        return None if state == 'Z' else identity
    except (OSError, IndexError):
        return None
def _gpu_inventory(query=None):
    executable = shutil.which('nvidia-smi')
    if not executable:
        raise JobError('找不到 nvidia-smi，拒绝猜测 GPU 空闲状态')
    try:
        result = (query or subprocess.run)(
            [executable, '--query-gpu=index,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'], check=True, capture_output=True,
            text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise JobError(f'nvidia-smi 查询失败: {error}') from error
    rows = []
    for line in result.stdout.splitlines():
        parts = [item.strip() for item in line.split(',')]
        if len(parts) != 4:
            raise JobError(f'nvidia-smi 输出无效: {line}')
        index, used, total, util = map(int, parts)
        rows.append({'index': index, 'memory_used': used, 'memory_total': total,
                     'utilization': util})
    return rows
