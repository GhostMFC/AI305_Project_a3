"""从长回合诊断档案粗分失败模式，生成失败池。

分类只用环境写进 trace 的裁判字段（入盒数、源盒数、末端位置、夹爪动作、安全终止），
不读画面。它负责把「值得让教师看的回合」挑出来，结论本身不是正式成绩。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json

from .archive import Archive, ArchiveError, discover

LABELS = ('success', 'safety_stop', 'regressed', 'misplace_or_incomplete',
          'source_disturbed', 'slip_after_grasp', 'held_not_placed',
          'no_grasp_attempt', 'stuck', 'other')


@dataclass
class EpisodeAnalysis:
    archive: str
    seed: int
    steps: int
    label: str
    confidence: str
    evidence: dict
    metrics: dict
    case: dict

    def as_dict(self):
        return {'archive': self.archive, 'seed': self.seed, 'steps': self.steps,
                'label': self.label, 'confidence': self.confidence,
                'evidence': self.evidence, 'metrics': self.metrics, 'case': self.case}


def _mask_indices(mask):
    if not mask:
        return set()
    return {index for index, value in enumerate(mask) if value}


def analyze(archive: Archive, sample_every=1):
    """流式读整回合，返回分类与证据步。"""
    sample_every = max(1, int(sample_every))
    initial_source = table_z = None
    max_cookie_z = []
    ever_target = set()

    max_target, min_source = 0, 0
    first_target = first_target_step = None
    max_target_step = None
    last_drop_step = None
    previous_target = 0
    first_safety = None
    closes = 0
    count = 0
    previous_gripper = None
    gripper_min, gripper_max = 1.0, 0.0
    first_lift = {}
    eef_track = []
    final = {}

    for step, row in enumerate(archive.iter_rows()):
        count = step + 1
        after = row['after']
        final = after
        if step == 0:
            initial_source = int(after.get('cookies_in_source') or 0)
            min_source = initial_source
            table_z = min(position[2] for position in after['cookie_positions'])
            max_cookie_z = [0.0] * len(after['cookie_positions'])
        target = int(after.get('cookies_in_target') or 0)
        source = int(after.get('cookies_in_source') or 0)
        if target > 0 and first_target is None:
            first_target = step
        if target > max_target:
            max_target, max_target_step = target, step
        if target < previous_target:
            last_drop_step = step
        previous_target = target
        min_source = min(min_source, source)
        ever_target |= _mask_indices(after.get('cookies_in_target_mask'))
        safety = after.get('safety_reason')
        if safety and first_safety is None:
            first_safety = step
        gripper = float(row['applied_action'][7])
        gripper_min, gripper_max = min(gripper_min, gripper), max(gripper_max, gripper)
        # 学生的夹爪是连续目标，不一定在 0/1 之间跳；从张开位明显收拢才算一次闭合。
        if previous_gripper is not None and gripper < previous_gripper - 0.05:
            closes += 1
        previous_gripper = gripper
        if step % sample_every == 0:
            positions = after.get('cookie_positions') or []
            for index, position in enumerate(positions):
                if position[2] > max_cookie_z[index]:
                    max_cookie_z[index] = position[2]
                    if position[2] > table_z + 0.03 and index not in first_lift:
                        first_lift[index] = step
            eefs = after.get('eef_positions') or []
            if eefs:
                eef_track.append((step, float(eefs[0][0]), float(eefs[0][1]), float(eefs[0][2])))

    lifted = set(first_lift)
    lifted_not_target = lifted - ever_target
    final_positions = final.get('cookie_positions') or []
    still_lifted = {index for index in lifted_not_target
                    if index < len(final_positions)
                    and final_positions[index][2] > table_z + 0.03}
    source_loss = initial_source - min_source
    stuck_window = _stuck_window(eef_track)
    final_target = int(final.get('cookies_in_target') or 0)
    final_source = int(final.get('cookies_in_source') or 0)
    successful = bool(final.get('success'))

    evidence = {'first_target_step': first_target, 'max_target_step': max_target_step,
                'last_drop_step': last_drop_step, 'first_safety_step': first_safety,
                'first_lift_step': min(first_lift.values()) if first_lift else None,
                'stuck_window': stuck_window}
    metrics = {'cookies_in_target_final': final_target,
               'cookies_in_target_max': max_target,
               'cookies_in_source_initial': initial_source,
               'cookies_in_source_final': final_source,
               'source_loss': source_loss,
               'gripper_closes': closes,
               'gripper_min': round(gripper_min, 4),
               'gripper_max': round(gripper_max, 4),
               'lifted_count': len(lifted),
               'lifted_not_in_target': len(lifted_not_target),
               'unmet': final.get('unmet_success_conditions')}

    label, confidence = _label(successful, final_target, max_target, source_loss,
                               closes, lifted_not_target, still_lifted,
                               stuck_window, first_safety, last_drop_step)
    return EpisodeAnalysis(str(archive.directory), archive.seed, count,
                           label, confidence, evidence, metrics, archive.case)


def _stuck_window(track, window=600, threshold=0.01):
    """末端在 600 步内位移小于 1 cm，记为疑似卡住；返回窗口起点。"""
    if len(track) < 2:
        return None
    start = 0
    for index, (step, x, y, z) in enumerate(track):
        while step - track[start][0] > window:
            start += 1
        _, x0, y0, z0 = track[start]
        if ((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2) ** 0.5 >= threshold:
            continue
        if step - track[start][0] >= window * 0.8:
            return track[start][0]
    return None


def _label(successful, final_target, max_target, source_loss, closes,
           lifted_not_target, still_lifted, stuck_window,
           first_safety, last_drop_step):
    if successful:
        return 'success', 'high'
    if first_safety is not None:
        return 'safety_stop', 'high'
    if max_target >= 2 and final_target <= max_target - 2:
        return 'regressed', 'high'
    if max_target >= 1:
        return 'misplace_or_incomplete', 'medium'
    if source_loss - max_target >= 3:
        return 'source_disturbed', 'medium'
    if lifted_not_target:
        if still_lifted:
            return 'held_not_placed', 'medium'
        return 'slip_after_grasp', 'medium' if last_drop_step else 'low'
    if closes == 0:
        return 'no_grasp_attempt', 'medium'
    if stuck_window is not None:
        return 'stuck', 'medium'
    return 'other', 'low'


def build_pool(archives, output, per_label=None, min_steps=100, unique_seeds=False):
    """生成失败池 JSONL 与摘要；同一个档案只登记一次。

    少于 min_steps 的短冒烟不算失败样本，避免 20 步排障回合成池。
    默认保留不同档案中的重复种子，检查点、重复与尝试分别追溯。
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    kept, seen, seen_seeds = [], set(), set()
    counts = Counter()
    for archive in archives:
        if archive.declared_steps < int(min_steps):
            continue
        analysis = analyze(archive)
        if analysis.label == 'success':
            continue
        if per_label is not None and counts[analysis.label] >= per_label:
            continue
        key = str(archive.directory.resolve())
        if key in seen or (unique_seeds and analysis.seed in seen_seeds):
            continue
        seen.add(key)
        seen_seeds.add(analysis.seed)
        counts[analysis.label] += 1
        kept.append(analysis.as_dict())
    with output.open('w', encoding='utf-8') as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {'output': str(output), 'episodes': len(kept),
               'unique_seeds': unique_seeds,
               'by_label': dict(sorted(counts.items())),
               'labels': LABELS}
    summary_path = output.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary


def build_from_root(root, output, per_label=None, cache_root=None, min_steps=100,
                    unique_seeds=False):
    return build_pool(discover(root, cache_root=cache_root), output,
                      per_label=per_label, min_steps=min_steps,
                      unique_seeds=unique_seeds)


def load_pool(path):
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows
