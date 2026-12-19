"""课程数据清单的轻量 schema 与目录核验。"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime


COURSE_STAGES = ('S1-A', 'S1-B', 'S2', 'S3', 'S4')

# 已核验的 21 号总案 §3.4 清单，数字为每个来源的原始帧数。
_FORMAL_FRAMES = {
    'S1-B': {
        'formal_2x5_basic': 4239,
        'formal_2x10_basic': 9918,
    },
    'S2': {
        'formal_2x5_medium': 4238,
        'formal_2x5_advanced': 4202,
        'formal_2x10_medium': 9887,
        'formal_2x10_advanced': 9915,
    },
    'S3': {
        'formal_missing-columns_basic': 4324,
        'formal_2x10-missing-columns_basic': 10477,
        'formal_partial-gaps_basic': 4641,
        'formal_2x10-partial-gaps_basic': 10546,
        'formal_cross-column_basic': 4400,
        'formal_2x10-cross-column_basic': 10460,
        'formal_sparse-exact-ten_basic': 51095,
        'formal_2x10-sparse-exact-twenty_basic': 10640,
        'formal_tilted_basic': 4307,
        'formal_2x10-tilted_basic': 10394,
        'formal_whole-row-lean_basic': 4292,
        'formal_2x10-whole-row-lean_basic': 10408,
        'formal_prefilled_basic': 1935,
        'formal_two-boxes_basic': 4246,
        'formal_rotated-target_basic': 4989,
        'formal_variable-prefill_basic': 2752,
    },
}
_OLD_SOURCE_NAMES = {'845', 'a3-cookie-multi-tasks', 'Eter0109/a3-cookie-multi-tasks'}

# 经全量解码与全局种子扫描核验的标准场景补充包（按阶段拆分，不混入 S1-A/S3/S4）。
_SUPPLEMENT_PACKS = {
    'formal_standard48_v1': {
        'S1-B': {
            'formal_std48_2x5_basic': (8, 3381),
            'formal_std48_2x10_basic': (8, 8367),
        },
        'S2': {
            'formal_std48_2x5_medium': (8, 3401),
            'formal_std48_2x5_advanced': (8, 3397),
            'formal_std48_2x10_medium': (8, 8336),
            'formal_std48_2x10_advanced': (8, 7809),
        },
    },
}


class ManifestError(ValueError):
    """课程数据清单不完整或与磁盘不符。"""


def validate_manifest(manifest, *, check_paths=True):
    """检查课程阶段、数据来源与回合/帧计数，不读取大体量数据内容。"""
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1:
        raise ManifestError('manifest schema_version 必须为 1')
    if not isinstance(manifest.get('manifest_id'), str) or not manifest['manifest_id']:
        raise ManifestError('manifest_id 不能为空')
    episodes = manifest.get('episodes')
    if not isinstance(episodes, list) or not episodes:
        raise ManifestError('episodes 必须是非空列表')
    packs = manifest.get('supplement_packs')
    if packs is not None:
        if (not isinstance(packs, list)
                or any(not isinstance(name, str) or name not in _SUPPLEMENT_PACKS for name in packs)
                or len(set(packs)) != len(packs)):
            raise ManifestError('supplement_packs 必须是已登记且不重复的补充包名称列表')
    seen = set()
    seen_paths = set()
    for index, row in enumerate(episodes):
        for key in ('stage', 'source', 'path', 'episode_count', 'frame_count'):
            if key not in row:
                raise ManifestError(f'episodes[{index}] 缺少 {key}')
        if row['stage'] not in COURSE_STAGES:
            raise ManifestError(f'episodes[{index}] stage 不合法')
        if not isinstance(row['source'], str) or not row['source'].strip():
            raise ManifestError(f'episodes[{index}].source 必须是非空字符串')
        if row['source'] in seen:
            raise ManifestError(f'数据 source 重复: {row["source"]}')
        seen.add(row['source'])
        for key in ('episode_count', 'frame_count'):
            if not isinstance(row[key], int) or isinstance(row[key], bool) or row[key] < 0:
                raise ManifestError(f'episodes[{index}].{key} 必须是非负整数')
        if row['episode_count'] <= 0 or row['frame_count'] <= 0:
            raise ManifestError(f'episodes[{index}] 回合数和帧数必须大于零')
        if check_paths:
            path = Path(row['path'])
            if not path.exists():
                raise ManifestError(f'数据路径不存在: {path}')
            if path.resolve() in seen_paths:
                raise ManifestError(f'同一数据目录被重复计入: {path}')
            seen_paths.add(path.resolve())
    return manifest


def load_manifest(path, *, check_paths=True):
    """读取并核验 JSON manifest。"""
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f'无法读取 manifest {path}: {error}') from error
    return validate_manifest(value, check_paths=check_paths)


def validate_course_sources(manifest, current_stage):
    """检查正式训练使用的累计课程组合。"""
    if current_stage not in COURSE_STAGES:
        raise ManifestError(f'未知课程阶段: {current_stage}')
    building = (manifest.get('manifest_id') == '20261218_005006'
                and 'independent_selection' not in manifest and 'selected_episodes' not in manifest)
    if building or manifest.get('independent_selection') == 'mixed940_20261218_005006':
        expected = [('/data/PROJECT/datasets/a3-cookie-multi-tasks', 845, 459177), ('/data/PROJECT/datasets/a3_course_v1/formal_all_600_each_with_100_1', 600, 422311), ('/data/PROJECT/datasets/a3_course_v1/formal_standard48_left8', 48, 34691), ('/data/PROJECT/datasets/a3_course_v1/formal_2x5_basic_left8', 10, 4239), ('/data/PROJECT/datasets/a3_course_v1/formal_2x5_medium_left8', 10, 4238), ('/data/PROJECT/datasets/a3_course_v1/formal_2x5_advanced_left8', 10, 4202), ('/data/PROJECT/datasets/a3_course_v1/formal_2x10_basic_left8', 10, 9918), ('/data/PROJECT/datasets/a3_course_v1/formal_2x10_medium_left8', 10, 9887), ('/data/PROJECT/datasets/a3_course_v1/formal_2x10_advanced_left8', 10, 9915)]
        expected.extend([('/data/PROJECT/datasets/a3_course_v1/formal_all_600_each_with_100_home_fixed5_v1',600,439102),
                         ('/data/PROJECT/datasets/a3_course_v1/course_v1_standard600_home_improved_fixed5_left8',600,377876)])
        actual = [(str(Path(r['path']).resolve()),r['episode_count'],r['frame_count']) for r in manifest['episodes']]
        if current_stage != 'S1-A' or actual != expected or any(r['stage'] != 'S1-A' for r in manifest['episodes']):
            raise ManifestError('独立900来源或顺序不匹配')
        if building and 'source_offsets' not in manifest:
            return
        offsets = manifest.get('source_offsets', [])
        if len(offsets) != len(expected):
            raise ManifestError('expected eleven source offsets')
        frame = episode = 0
        for i, (path, count, length) in enumerate(expected):
            row = offsets[i]
            if (row.get('source_index'), row.get('path'), row.get('episode_offset'),
                    row.get('frame_offset'), row.get('frames')) != (i, path, episode, frame, length):
                raise ManifestError(f'invalid source identity or offset at {i}')
            frame += length
            episode += count
        return
    stages = COURSE_STAGES[:COURSE_STAGES.index(current_stage) + 1]
    by_stage = {stage: {} for stage in stages}
    for row in manifest['episodes']:
        stage, source = row['stage'], row['source']
        if stage not in by_stage:
            raise ManifestError(f'{current_stage} 清单包含未来阶段 {stage}: {source}')
        by_stage[stage][source] = row

    def check_row(row, counts, path_name=None):
        actual = (row['episode_count'], row['frame_count'])
        if actual != counts:
            raise ManifestError(f'{row["source"]} 课程统计应为 {counts}，实际为 {actual}')
        if path_name is not None and Path(row['path']).resolve().name != path_name:
            raise ManifestError(f'{row["source"]} 的正式训练目录应为 {path_name}')

    old = by_stage['S1-A']
    if len(old) != 1 or not old.keys() <= _OLD_SOURCE_NAMES:
        raise ManifestError('S1-A 需要且仅允许已批准的 845 集来源')
    check_row(next(iter(old.values())), (845, 459177), 'a3-cookie-multi-tasks')
    packs = manifest.get('supplement_packs') or []
    if (not isinstance(packs, list)
            or any(not isinstance(name, str) or name not in _SUPPLEMENT_PACKS for name in packs)
            or len(set(packs)) != len(packs)):
        raise ManifestError('supplement_packs 必须是已登记且不重复的补充包名称列表')
    for pack in packs:
        if not any(stage in _SUPPLEMENT_PACKS[pack] for stage in stages):
            raise ManifestError(f'{current_stage} 未使用已声明的补充包: {pack}')
    for stage in stages:
        base = _FORMAL_FRAMES.get(stage)
        if base is None:
            continue
        expected = {source: (10, frames) for source, frames in base.items()}
        for pack in packs:
            for source, counts in _SUPPLEMENT_PACKS[pack].get(stage, {}).items():
                if source in expected:
                    raise ManifestError(f'{stage} 补充来源与已有来源重名: {source}')
                expected[source] = counts
        observed = by_stage[stage]
        if observed.keys() != expected.keys():
            missing = sorted(expected.keys() - observed.keys())
            extra = sorted(observed.keys() - expected.keys())
            raise ManifestError(f'{stage} 正式来源组合不匹配，缺少 {missing}，额外 {extra}')
        for source, counts in expected.items():
            check_row(observed[source], counts, f'{source}_left8')
    if current_stage == 'S4':
        corrections = by_stage['S4']
        if not corrections:
            raise ManifestError('S4 缺少本阶段纠正数据来源')
        for source, row in corrections.items():
            path_name = Path(row['path']).resolve().name
            names = (source.rsplit('/', 1)[-1].lower(), path_name.lower())
            if any(name in _OLD_SOURCE_NAMES or name.startswith(('formal_', 'pilot_', 'smoke_'))
                   for name in names):
                raise ManifestError(f'S4 纠正来源包含已有正式来源或 pilot/smoke 数据: {source}')


def build_manifest(manifest_id, sources, *, stage=None, supplement_packs=None):
    """从各来源的 LeRobot 元数据生成可追溯清单，不复制数据。"""
    rows = []
    for source in sources:
        root = Path(source['path']).resolve()
        try:
            info = json.loads((root / 'meta' / 'info.json').read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as error:
            raise ManifestError(f'无法读取数据元信息 {root}: {error}') from error
        episode_count, frame_count = _scan_dataset_counts(root)
        source_stage = source.get('stage', stage)
        if source_stage is None:
            raise ManifestError(f'数据源缺少 stage: {root}')
        metadata = {}
        paths = [root / 'meta/info.json', root / 'meta/stats.json']
        paths.extend(sorted((root / 'meta/episodes').glob('chunk-*/file-*.parquet')))
        paths.extend(sorted((root / 'data').glob('chunk-*/file-*.parquet')))
        for path in paths:
            relative = path.relative_to(root).as_posix()
            if path.is_file():
                stat = path.stat()
                metadata[relative] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        rows.append({**source, 'path': str(root), 'stage': source_stage,
                     'metadata_snapshot': metadata,
                     'episode_count': episode_count, 'frame_count': frame_count})
    manifest = {'schema_version': 1, 'manifest_id': manifest_id,
                'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
                'episodes': rows}
    if supplement_packs is not None:
        manifest['supplement_packs'] = list(supplement_packs)
    return validate_manifest(manifest)


def _scan_dataset_counts(root):
    """以 parquet 行数和 episode 边界校验目录，避免只信 info.json。"""
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise ManifestError('统计 LeRobot 目录需要 pyarrow') from error
    data_rows = 0
    for path in sorted((root / 'data').glob('chunk-*/file-*.parquet')):
        data_rows += parquet.ParquetFile(path).metadata.num_rows
    episode_rows = []
    for path in sorted((root / 'meta' / 'episodes').glob('chunk-*/file-*.parquet')):
        episode_rows.extend(parquet.read_table(path, columns=['length']).to_pylist())
    if not episode_rows or data_rows <= 0:
        raise ManifestError(f'LeRobot 目录缺少有效 data/episodes parquet: {root}')
    lengths = [int(row['length']) for row in episode_rows]
    if sum(lengths) != data_rows:
        raise ManifestError(f'目录帧数不一致 {root}: episodes={sum(lengths)} data={data_rows}')
    return len(lengths), data_rows


def verify_manifest_metadata(manifest):
    """验证冻结的元数据大小和修改时间，不使用哈希。"""
    problems = []
    for row in manifest['episodes']:
        root = Path(row['path'])
        for relative, expected in row.get('metadata_snapshot', {}).items():
            path = root / relative
            if not path.is_file():
                problems.append(f"{row['source']}: 缺少 {relative}")
                continue
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (expected['size'], expected['mtime_ns']):
                problems.append(f"{row['source']}: 已变化 {relative}")
    return problems


def save_manifest(manifest, path):
    """原子性写出清单，避免半写文件被训练端读入。"""
    validate_manifest(manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)
