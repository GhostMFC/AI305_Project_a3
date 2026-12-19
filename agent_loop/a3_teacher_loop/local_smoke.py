"""从 Windows 或已激活的 Linux 环境运行本地验收。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def worker_command(*args):
    if os.name == 'nt':
        drive = ROOT.drive[0].lower()
        root = f"/mnt/{drive}/" + '/'.join(ROOT.parts[1:])
        python = (root + '/../AI305_Project_a3/a3_dual_arm_sim-main/.venv/bin/python')
        return ['wsl.exe', '-d', 'Ubuntu-Recovered', '--cd', root, '--',
                'env', 'MUJOCO_GL=egl', python, '-B', *args]
    return [sys.executable, '-B', *args]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='observe', choices=['observe', 'control', 'replay', 'mcp'])
    args = parser.parse_args()
    if args.stage == 'mcp':
        from smoke_mcp import run
        run(ROOT, worker_command)
    else:
        subprocess.run(worker_command('-m', 'a3_teacher', 'smoke', args.stage), cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
