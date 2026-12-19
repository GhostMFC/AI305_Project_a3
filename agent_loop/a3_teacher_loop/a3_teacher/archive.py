"""长回合诊断档案：按步号读取老师诊断目录的动作记录与三路录像。

老师一次 6000 步诊断的 trace.jsonl 约有 480 MB，不能整份读进内存。
这里只建「步号 → 文件偏移」的小索引，按需解析单步；录像按步号解码成 PNG 缓存，
重复查看不再解码。所有图像工具都限制单次返回的帧数，缺帧时明确报出缺哪些步。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import json
import re
import tempfile

CAMERAS = ('front', 'left_wrist', 'right_wrist')
MAX_FRAMES = 12          # 单次看图最多返回的帧数
MAX_ACTIONS = 20         # 单次动作分页上限
FRAME_CACHE_LIMIT = 400  # 每个档案最多保留的缓存帧，超出后按时间清理


class ArchiveError(ValueError):
    """档案内容或请求不合法。"""


def _safe_name(text):
    return re.sub(r'[^0-9A-Za-z._-]+', '_', text)[:80] or 'archive'


@dataclass
class Archive:
    """一个诊断回合：trace.jsonl + result.json + 三路 MP4。"""

    directory: Path
    cache_root: Path | None = None
    name: str | None = None

    def __post_init__(self):
        self.directory = Path(self.directory).resolve()
        self.trace_path = self._find('trace.jsonl')
        self.result_path = self._find('result.json', required=False)
        self._offsets = None
        self._steps = None
        self._result = None
        if self.cache_root is None:
            # 默认缓存放用户目录，不往考试目录里写 PNG。
            self.cache_root = Path.home() / '.cache' / 'a3-teacher-archives'
        self.cache_root = Path(self.cache_root).resolve()
        self.name = self.name or _safe_name(self.directory.name)
        self._cache_path = None

    @property
    def case(self):
        """旧档案缺失的身份字段保留为空，不凭目录猜检查点。"""
        result = self.result
        task = result.get('task_key')
        if task is None and result.get('task') and result.get('profile'):
            task = f"{result['task']}/{result['profile']}"
        return {'archive_id': str(self.directory),
                'checkpoint': result.get('checkpoint') or result.get('adapter'),
                'task': task, 'seed': self.seed,
                'repeat': result.get('repeat'), 'attempt': result.get('attempt')}

    # ---------- 基础读取 ----------

    def _find(self, filename, required=True, levels_up=0):
        """在目录内（或上一级）找唯一文件；多处出现时拒绝猜测。"""
        matches = [p for p in self.directory.rglob(filename) if p.is_file()]
        if not matches and levels_up:
            matches = [p for p in self.directory.parent.rglob(filename) if p.is_file()]
        if not matches:
            if required:
                raise ArchiveError(f'档案缺少 {filename}: {self.directory}')
            return None
        exact = [p for p in matches if p.parent == self.directory]
        pool = exact or matches
        if len(pool) != 1:
            raise ArchiveError(f'{filename} 出现多处，无法确定用哪一份')
        return pool[0]

    def _build_index(self):
        """扫描一遍文件，只记录每行的字节偏移和步号。"""
        offsets, steps = [], []
        with self.trace_path.open('rb') as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    step = json.loads(line).get('step')
                except json.JSONDecodeError as error:
                    raise ArchiveError(f'trace 第 {len(offsets) + 1} 行损坏: {error}') from None
                if step != len(offsets):
                    raise ArchiveError(f'步号不连续：期望 {len(offsets)}，实际 {step}')
                offsets.append((offset, len(line)))
                steps.append(step)
        if not offsets:
            raise ArchiveError('trace.jsonl 为空')
        self._offsets, self._steps = offsets, steps

    @property
    def steps(self):
        if self._steps is None:
            self._build_index()
        return len(self._steps)

    @property
    def last_step(self):
        return self.steps - 1

    @property
    def declared_steps(self):
        """结果文件登记的步数；列目录时用它，避免为每个档案扫一遍 480 MB。"""
        return int(self.result.get('steps') or 0)

    def row(self, step):
        step = int(step)
        if not 0 <= step < self.steps:
            raise ArchiveError(f'步号 {step} 超出 0–{self.last_step}')
        offset, size = self._offsets[step]
        with self.trace_path.open('rb') as stream:
            stream.seek(offset)
            return json.loads(stream.read(size))

    def iter_rows(self):
        """顺序读整回合；扫描类操作走这里，避免 6000 次开文件。"""
        with self.trace_path.open('rb') as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    @property
    def result(self):
        if self._result is None:
            self._result = (json.loads(self.result_path.read_text(encoding='utf-8'))
                            if self.result_path else {})
        return self._result

    @property
    def seed(self):
        if self.result.get('seed') is not None:
            return int(self.result['seed'])
        match = re.search(r'seed[_-]?(\d+)', self.directory.name)
        return int(match.group(1)) if match else -1

    def _cameras(self):
        found = {path.stem: path for path in self.directory.glob('*.mp4')}
        missing = [name for name in CAMERAS if name not in found]
        return found, missing

    def summary(self):
        """只流式统计聚合量，不保留每步行。"""
        final = None
        first_target, max_target = None, 0
        closes = 0
        count = 0
        previous_gripper = None
        for step, row in enumerate(self.iter_rows()):
            count = step + 1
            after = row['after']
            final = after
            target = int(after.get('cookies_in_target') or 0)
            if target > 0 and first_target is None:
                first_target = step
            max_target = max(max_target, target)
            gripper = row['applied_action'][7]
            if previous_gripper is not None and gripper < 0.2 <= previous_gripper:
                closes += 1
            previous_gripper = gripper
        cameras, missing_cameras = self._cameras()
        return {
            'archive': str(self.directory),
            'case': self.case,
            'seed': self.result.get('seed'),
            'protocol': (self.result.get('randomization') or {}).get('protocol'),
            'instruction': (self.result.get('randomization') or {}).get('task_instruction'),
            'steps': count,
            'success': bool(final.get('success')),
            'failure_reason': self.result.get('failure_reason'),
            'cookies_in_target_final': int(final.get('cookies_in_target') or 0),
            'cookies_in_target_max': max_target,
            'cookies_in_source_final': int(final.get('cookies_in_source') or 0),
            'first_target_step': first_target,
            'gripper_closes': closes,
            'safety_reason': final.get('safety_reason'),
            'cameras': sorted(cameras),
            'missing_cameras': missing_cameras,
            'camera_frames': {name: self.frame_count(name) for name in cameras},
        }

    # ---------- 动作记录 ----------

    def actions(self, start=0, limit=MAX_ACTIONS):
        start, limit = int(start), int(limit)
        if not 0 <= limit <= MAX_ACTIONS:
            raise ArchiveError(f'单次最多读 {MAX_ACTIONS} 步动作')
        if not 0 <= start < self.steps:
            raise ArchiveError(f'起始步 {start} 超出 0–{self.last_step}')
        rows = []
        for step in range(start, min(self.steps, start + limit)):
            raw = self.row(step)
            after = raw['after']
            rows.append({
                'step': step,
                'state': raw['observation_before']['observation.state'],
                'raw_action': raw.get('raw_action'),
                'processed_action': raw.get('processed_action'),
                'applied_action': raw.get('applied_action'),
                'cookies_in_target': after.get('cookies_in_target'),
                'cookies_in_source': after.get('cookies_in_source'),
                'success': after.get('success'),
                'safety_reason': after.get('safety_reason'),
                'unmet': after.get('unmet_success_conditions'),
            })
        return {'archive': str(self.directory), 'start': start,
                'next_start': start + len(rows) if start + len(rows) < self.steps else None,
                'rows': rows}

    # ---------- 录像 ----------

    def frame_count(self, camera):
        if camera not in CAMERAS:
            raise ArchiveError(f'未知相机 {camera}')
        path = self.directory / f'{camera}.mp4'
        if not path.is_file():
            return None
        try:
            import av
        except ImportError:
            return None
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.frames:
                return int(stream.frames)
            return sum(1 for _ in container.decode(stream))

    def _frame_index(self, stream, frame):
        """把解码帧换算成步号；时间基不稳定时返回 None。"""
        if frame.pts is None or not stream.average_rate:
            return None
        return int(round(float(frame.pts * stream.time_base * stream.average_rate)))

    def _decode(self, camera, steps):
        """按步号解码；返回 {step: PIL.Image}，缺帧时列出缺哪些步。"""
        path = self.directory / f'{camera}.mp4'
        if not path.is_file():
            raise ArchiveError(f'档案没有 {camera} 录像')
        try:
            import av
        except ImportError as error:
            raise ArchiveError('当前环境没有 pyav，无法解码录像；请在服务器 venv 运行') from None
        wanted = sorted(set(int(step) for step in steps))
        for step in wanted:
            if not 0 <= step < self.steps:
                raise ArchiveError(f'步号 {step} 超出 0–{self.last_step}')
        found = {}
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            total = int(stream.frames or 0)
            too_late = [step for step in wanted if total and step >= total]
            if too_late:
                raise ArchiveError(f'{camera} 只有 {total} 帧，缺步 {too_late[:8]}')
            # 从最小目标帧之前的关键帧开始解码，避免每次从头读 6000 帧。
            if stream.average_rate and wanted[0] > 0:
                rate = float(stream.average_rate)
                target = wanted[0] / rate / float(stream.time_base)
                container.seek(int(target), stream=stream, backward=True, any_frame=False)
            cursor = 0
            for frame in container.decode(stream):
                index = self._frame_index(stream, frame)
                if index is None:
                    index = cursor
                cursor = index + 1
                if index in wanted and index not in found:
                    found[index] = frame.to_image()
                if len(found) == len(wanted):
                    break
                if index > wanted[-1] + 2:
                    break
        missing = [step for step in wanted if step not in found]
        if missing:
            raise ArchiveError(f'{camera} 解码缺步 {missing[:8]}；请缩小范围或检查录像')
        return found

    def _cache_dir(self, camera):
        if self._cache_path is None:
            if self.cache_root.is_relative_to(self.directory):
                raise ArchiveError('缓存不能写入只读档案目录')
            self.cache_root.mkdir(parents=True, exist_ok=True)
            # 独立日期时间目录避免同 seed、截断名称和并发请求串图。
            prefix = datetime.now().strftime('%Y%m%d_%H%M%S_%f_')
            self._cache_path = Path(tempfile.mkdtemp(prefix=prefix, dir=self.cache_root))
        path = self._cache_path / camera
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _cached(self, camera, step):
        path = self._cache_dir(camera) / f'{int(step):06d}.png'
        return path if path.is_file() else None

    def _store(self, camera, step, image, suffix=''):
        path = self._cache_dir(camera) / f'{int(step):06d}{suffix}.png'
        image.save(path)
        return path

    def _trim_cache(self):
        files = sorted(self._cache_path.rglob('*.png'), key=lambda p: p.stat().st_mtime)
        for path in files[:-FRAME_CACHE_LIMIT]:
            path.unlink(missing_ok=True)

    def view(self, start=0, stop=None, camera='left_wrist', max_frames=MAX_FRAMES,
             stride=None):
        """看一段：返回等间隔的若干帧路径；超过上限要求缩小范围。"""
        start = int(start)
        stop = self.last_step if stop is None else int(stop)
        if camera not in CAMERAS:
            raise ArchiveError(f'未知相机 {camera}')
        if not 0 <= start <= stop <= self.last_step:
            raise ArchiveError(f'范围 {start}–{stop} 超出 0–{self.last_step}')
        if not 1 <= int(max_frames) <= MAX_FRAMES:
            raise ArchiveError(f'单次最多 {MAX_FRAMES} 帧')
        span = stop - start
        if stride is not None:
            stride = int(stride)
            if stride < 1:
                raise ArchiveError('间隔必须为正整数')
        else:
            stride = max(1, (span + 1 + max_frames - 1) // max_frames)
        steps = list(range(start, stop + 1, stride))
        if steps[-1] != stop:
            steps.append(stop)
        if len(steps) > max_frames:
            # 等间隔抽到上限，保留首尾；只剩一帧时直接取起点。
            if max_frames == 1:
                steps = [start]
            else:
                keep = [steps[round(i * (len(steps) - 1) / (max_frames - 1))]
                        for i in range(max_frames)]
                steps = sorted(set(keep))
        images = {}
        need = [step for step in steps if self._cached(camera, step) is None]
        if need:
            decoded = self._decode(camera, need)
            for step, image in decoded.items():
                self._store(camera, step, image)
            images.update({step: self._cached(camera, step) for step in decoded})
        images.update({step: self._cached(camera, step) for step in steps if step not in images})
        self._trim_cache()
        return {'archive': str(self.directory), 'camera': camera,
                'range': [start, stop], 'stride': stride,
                'steps': steps, 'images': [str(images[step]) for step in steps],
                'frame_count': self.frame_count(camera),
                'note': '第 k 帧对应第 k 步动作前'}

    def zoom(self, step, camera='left_wrist', box=(0.25, 0.25, 0.75, 0.75), scale=3):
        """裁剪放大一帧；box 用 0–1 的归一化坐标。"""
        step = int(step)
        if camera not in CAMERAS:
            raise ArchiveError(f'未知相机 {camera}')
        x0, y0, x1, y1 = (float(v) for v in box)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ArchiveError('裁剪框必须是 0–1 内的 (x0, y0, x1, y1)')
        if not 1 <= int(scale) <= 8:
            raise ArchiveError('放大倍数必须在 1–8')
        suffix = f'_crop_{x0:.2f}_{y0:.2f}_{x1:.2f}_{y1:.2f}_x{int(scale)}'
        cached = self._cache_dir(camera) / f'{step:06d}{suffix}.png'
        if cached.is_file():
            return {'archive': str(self.directory), 'step': step, 'camera': camera,
                    'box': [x0, y0, x1, y1], 'image': str(cached)}
        image = self._decode(camera, [step])[step]
        width, height = image.size
        crop = image.crop((int(x0 * width), int(y0 * height),
                           int(x1 * width), int(y1 * height)))
        crop = crop.resize((crop.width * int(scale), crop.height * int(scale)))
        path = self._store(camera, step, crop, suffix=suffix)
        return {'archive': str(self.directory), 'step': step, 'camera': camera,
                'box': [x0, y0, x1, y1], 'image': str(path),
                'source_pixels': [int(x0 * width), int(y0 * height),
                                  int(x1 * width), int(y1 * height)],
                'scale': int(scale), 'original_size': [width, height]}


def discover(root, cache_root=None):
    """列出根目录下所有含 trace.jsonl 的诊断目录，按相对路径命名。"""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ArchiveError(f'档案根目录不存在: {root}')
    archives = []
    for trace in sorted(root.rglob('trace.jsonl')):
        directory = trace.parent
        relative = directory.relative_to(root).as_posix()
        try:
            archives.append(Archive(directory, cache_root=cache_root, name=_safe_name(relative)))
        except ArchiveError:
            continue
    return archives


def find_one(root, archive_id, cache_root=None):
    """按相对路径取一个档案，拒绝越界访问。

    必须把调用方的 cache_root 传进来；否则看图会落到用户主目录，
    MCP 侧的图像校验会以“不在 A3 输出根目录”为由拒绝投递。
    """
    root = Path(root).resolve()
    target = (root / archive_id).resolve()
    if not target.is_relative_to(root):
        raise ArchiveError('archive_id 越界')
    if not target.is_dir():
        raise ArchiveError(f'找不到档案: {archive_id}')
    return Archive(target, cache_root=cache_root)
