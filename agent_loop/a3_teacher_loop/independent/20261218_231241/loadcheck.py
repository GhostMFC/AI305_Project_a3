"""Read-only NPY input; create a fresh LeRobot view under BRANCH/load*/ and probe 005006."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                  HF_DATASETS_DISABLE_PROGRESS_BARS='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
BASE = Path(__file__).resolve().parents[1] / '20261218_005006'
CAMS = ('front', 'left_wrist', 'right_wrist')
INSTRUCTION = 'Fill the target box.'
FPS = 20


def require(test, message):
    if not test:
        raise ValueError(message)


def check(report):
    require(len(sys.argv) == 2, 'usage: python loadcheck.py BRANCH')
    branch = Path(sys.argv[1]).resolve(strict=True)
    tasks = [t for t in ('2x5', '2x10') if t in branch.name.lower()]
    require(len(tasks) == 1, 'branch name must identify 2x5 or 2x10')
    task = tasks[0]
    import numpy as np
    raw = {k: np.load(branch / (k + '.npy'), mmap_mode='r', allow_pickle=False)
           for k in ('state', 'action', *CAMS)}
    n = len(raw['state'])
    require(n >= 50, 'need at least 50 frames')
    probes = sorted({0, (n - 50) // 2, n - 50})
    report.update(length=n, indices=probes, task=task, profile='basic', instruction=INSTRUCTION,
                  fps=FPS, legal_starts=n-49, source=str(BASE), codec='h264', device='cpu')
    for key, a in raw.items():
        if key in CAMS:
            require(a.shape == (n, 256, 256, 3) and a.dtype == np.uint8, f'{key}: expected uint8 Lx256x256x3')
        else:
            require(a.shape == (n, 16) and a.dtype.kind in 'iuf' and np.isfinite(a).all(),
                    f'{key}: expected finite numeric Lx16')
            raw[key] = a[:, :8].astype(np.float32, copy=True)
            require(np.isfinite(raw[key]).all(), f'{key}: float32 overflow')

    work = Path(tempfile.mkdtemp(prefix='load_', dir=branch))
    root = work / 'loadview'
    report['view'] = str(root)
    # 数据缓存仍然隔离在分支下；多进程句柄用系统短临时目录，避免 UNIX socket 超长。
    os.environ.update(HF_DATASETS_CACHE=str(work / 'loadcache'))
    sys.path.insert(0, str(BASE))
    from check355 import _loader, make_sampler
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import torch
    import av
    features = {k: dict(dtype='float32', shape=(8,), names=[f'joint_{i}' for i in range(8)])
                for k in ('observation.state', 'action')}
    features.update({'observation.images.' + c: dict(dtype='video', shape=(256, 256, 3),
                     names=['height', 'width', 'channels']) for c in CAMS})
    writer = LeRobotDataset.create(root.name, root=root, fps=FPS, features=features,
                                   vcodec='h264', encoder_threads=2, video_backend='pyav')
    for i in range(n):
        frame = {'observation.state': raw['state'][i], 'action': raw['action'][i], 'task': INSTRUCTION}
        frame.update({'observation.images.' + c: raw[c][i].copy() for c in CAMS})
        writer.add_frame(frame)
    writer.save_episode(parallel_encoding=False)
    writer.finalize()

    sources = [dict(path=str(root), frames=n, source_index=0, frame_offset=0, episode_offset=0)]
    row = dict(task=task, level='basic', profile='basic', source_index=0, global_start=0,
               concatenated_frame_start=0, concatenated_frame_end=n)
    # Unlabelled branch: a single neutral pool. Check the entire legal permutation,
    # then constrain the same sampler to three probe starts, retaining its shuffle.
    full = [dict(row, windows=[dict(stage='normal', legal_starts=[0, n-49])])]
    schedule = make_sampler(full, sources, full)
    require(sorted(schedule.queues[task]) == list(range(n-49)), 'legal queue coverage')
    rows = [dict(row, windows=[dict(stage='normal', legal_starts=[i, i+1]) for i in probes])]
    sampler = make_sampler(rows, sources, rows)
    loader = _loader(sources, rows, sampler, workers=1)
    batches = list(loader)
    require(len(batches) == 1, 'expected one probe batch')
    batch = batches[0]
    order = batch['_train_index'].tolist()
    require(sorted(order) == probes and tuple(order) == sampler.planned_batch(0)[1], 'batch order')
    require(batch['frame_index'].tolist() == order and batch['index'].tolist() == order, 'frame alignment')
    require(batch['task'] == [INSTRUCTION] * len(order), 'instruction mismatch')
    require(all(v.device.type == 'cpu' for v in batch.values() if torch.is_tensor(v)), 'not CPU')
    masks = {k: v for k, v in batch.items() if k.endswith('_is_pad')}
    require(tuple(masks['action_is_pad'].shape) == (len(order), 50) and not any(v.any() for v in masks.values()), 'padding')
    expected = {'action': (50, 8), 'observation.state': (1, 8),
                **{'observation.images.' + c: (3, 256, 256) for c in CAMS}}
    for k, shape in expected.items():
        a = batch[k]
        require(tuple(a.shape) == (len(order), *shape) and a.dtype == torch.float32 and a.isfinite().all(), f'bad tensor: {k}')
    for j, i in enumerate(order):
        require(np.array_equal(batch['action'][j].numpy(), raw['action'][i:i+50]), f'action mismatch {i}')
        require(np.array_equal(batch['observation.state'][j, 0].numpy(), raw['state'][i]), f'state mismatch {i}')
    errors = {}
    for c in CAMS:
        key = 'observation.images.' + c
        path = root / loader.dataset.datasets[0].meta.get_video_file_path(0, key)
        errors[c] = {}
        with av.open(str(path)) as stream:
            for i, frame in enumerate(stream.decode(video=0)):
                if i not in probes:
                    continue
                rgb = frame.to_ndarray(format='rgb24')
                tensor = batch[key][order.index(i)].permute(1, 2, 0).numpy()
                require(np.array_equal(rgb.astype(np.float32) / 255, tensor), f'{c} decode mismatch {i}')
                errors[c][i] = float(np.abs(rgb.astype(np.float32) - raw[c][i]).mean())
                if i == probes[-1]:
                    break
        require(sorted(errors[c]) == probes, f'missing decoded frames: {c}')
    sampler.consume(len(order))
    report.update(ok=True, sampler_order=order, stage_pool='normal', padding=False,
                  shapes={k: list(batch[k].shape) for k in expected},
                  dtypes={k: str(batch[k].dtype) for k in expected},
                  rgb_mae_uint8=errors, loader='005006/check355._loader', sampler='005006/sampler355.make_sampler')


if __name__ == '__main__':
    result = {'ok': False}
    try:
        with contextlib.redirect_stdout(sys.stderr):
            check(result)
    except Exception as exc:
        result.update(ok=False, error=f'{type(exc).__name__}: {exc}')
    print(json.dumps(result, allow_nan=False))
    sys.exit(0 if result['ok'] else 1)
