"""1500 步开发预筛的只读规划器。

用 `python -m a3_teacher.development_gate INPUT.json` 读取冻结身份、可选缓存和
全面板审查记录，打印 JSON 请求或建议。请求没有执行命令，也不写任何账本。

输入：protocol（见 _protocol）、parent/candidate（见 _model）、可选的
parent_cache/candidate_cache（见 _cache）、可选的 full_development_review。
缓存是未来受控执行方导出的独立协议记录，目前没有 rollout 生产入口。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SCREEN = 'course-v1/2x5/basic/development-1500-v1'
MAX_STEPS = 1500
TARGET_COOKIES = 10
REPEATS = 2
MODEL_KEYS = ('checkpoint_id', 'processor_id')
PROTOCOL_IDS = ('contract_id', 'panel_id', 'code_version', 'scene_version',
                'dataset_id', 'effective_precision', 'device', 'render')


def _text(obj, key):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{key} 必须是非空标识')
    return value


def _model(model):
    if not isinstance(model, dict) or set(model) != set(MODEL_KEYS):
        raise ValueError('模型身份须包含 checkpoint_id 与 processor_id')
    return {key: _text(model, key) for key in MODEL_KEYS}


def _pair(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(x) is not int for x in value)):
        raise ValueError('配对键须为 [seed, repeat]')
    return tuple(value)


def _protocol(protocol):
    """冻结面板、录像选择和实际部署条件。版本标识由受控执行方核对。"""
    if not isinstance(protocol, dict):
        raise ValueError('缺少预筛协议对象')
    expected_fields = {*PROTOCOL_IDS, 'seeds', 'n_action_steps', 'num_steps',
                       'inference_seed', 'diagnostic_mode', 'diagnostic_selection'}
    if protocol.keys() != expected_fields:
        raise ValueError('预筛协议字段缺失或含未知项')
    for key in PROTOCOL_IDS:
        _text(protocol, key)
    seeds = protocol['seeds']
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 22000 <= seed <= 22019 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('预筛只使用冻结的 22000–22019 开发种子')
    for key in ('n_action_steps', 'num_steps'):
        if type(protocol[key]) is not int or protocol[key] < 1:
            raise ValueError(f'{key} 必须为正整数')
    inference_seed = protocol['inference_seed']
    if inference_seed != 'episode_seed' and (type(inference_seed) is not int or inference_seed < 0):
        raise ValueError('inference_seed 必须为 episode_seed 或非负整数')
    expected = {(seed, repeat): (seed + (repeat - 1) * 1000000
                                 if inference_seed == 'episode_seed'
                                 else inference_seed + repeat - 1)
                for seed in seeds for repeat in range(1, REPEATS + 1)}
    mode = protocol['diagnostic_mode']
    selected = protocol['diagnostic_selection']
    if mode not in ('off', 'all', 'selected') or not isinstance(selected, list):
        raise ValueError('预筛录像须明确为 off、all 或 selected')
    selection = [_pair(value) for value in selected]
    if (bool(selection) != (mode == 'selected') or len(set(selection)) != len(selection)
            or not set(selection) <= expected.keys()):
        raise ValueError('录像选择必须唯一且属于冻结面板')
    parameters = {**protocol, 'seeds': sorted(seeds),
                  'diagnostic_selection': [list(key) for key in sorted(selection)]}
    identity = {'protocol': SCREEN, 'parameters': parameters, 'max_steps': MAX_STEPS,
                'repeats': REPEATS, 'workers': 1, 'target_cookies': TARGET_COOKIES}
    return identity, expected


def _cache(cache, identity, expected):
    if cache is None:
        return {}, None
    if not isinstance(cache, dict) or cache.get('identity') != identity:
        return {}, '缓存与冻结身份不一致'
    if not isinstance(cache.get('rows'), list):
        return {}, '缓存缺少逐回合记录'
    completed = {}
    attempts = set()
    latest_attempt = {}
    parameters = identity['screen']['parameters']
    selected = {tuple(key) for key in parameters['diagnostic_selection']}
    mode = parameters['diagnostic_mode']
    try:
        for row in cache['rows']:
            key = _pair([row['seed'], row['repeat']])
            attempt = row['attempt']
            recorded = mode == 'all' or (mode == 'selected' and key in selected)
            if (key not in expected or type(attempt) is not int or attempt < 1
                    or (key, attempt) in attempts or type(row['inference_seed']) is not int
                    or row['inference_seed'] != expected[key]
                    or row['diagnostic_recorded'] is not recorded or type(row['valid']) is not bool):
                raise ValueError('回合身份不匹配或重复')
            attempts.add((key, attempt))
            latest_attempt[key] = max(attempt, latest_attempt.get(key, 0))
            if not row['valid']:
                continue
            if key in completed:
                raise ValueError('一个配对键出现多个有效回合')
            _text(row, 'report_id')
            success, safety, steps, count = (row[field] for field in (
                'success', 'safety_termination', 'steps', 'cookies_in_target'))
            if (type(success) is not bool or type(safety) is not bool or (success and safety)
                    or type(steps) is not int or not 1 <= steps <= MAX_STEPS
                    or type(count) is not int or count < 0
                    or (success and count != TARGET_COOKIES)
                    or (not success and not safety and steps != MAX_STEPS)):
                raise ValueError('有效回合的结果、步数或入盒数不自洽')
            completed[key] = row
        if any(row['attempt'] != latest_attempt[key] for key, row in completed.items()):
            raise ValueError('有效回合之后出现额外尝试')
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        return {}, f'缓存证据无效: {error}'
    return completed, None


def _metric(rows):
    size = len(rows)
    successes = sum(row['success'] for row in rows.values())
    cookies = sum(row['cookies_in_target'] for row in rows.values())
    # 保留原始入盒数，归一化进度最多为 100%。
    progress = sum(min(row['cookies_in_target'], TARGET_COOKIES) for row in rows.values())
    safety = sum(row['safety_termination'] for row in rows.values())
    return {'valid_pairs': size, 'successes': successes, 'success_rate': successes / size,
            'total_cookies_in_target': cookies, 'clipped_target_count_sum': progress,
            'mean_normalized_target_count': progress / (TARGET_COOKIES * size),
            'safety_terminations': safety}


def plan(payload):
    """准备孤立的预筛请求，完整配对后才给出下一阶段建议。"""
    protocol, expected = _protocol(payload.get('protocol'))
    identities = {role: {'screen': protocol, 'model': _model(payload.get(role))}
                  for role in ('parent', 'candidate')}
    if identities['parent']['model']['checkpoint_id'] == identities['candidate']['model']['checkpoint_id']:
        raise ValueError('父模型与候选必须有不同的 checkpoint_id')
    result = {'kind': 'development_screen', 'identities': identities,
              'official_marks': False, 'official_accounting': False,
              'launch_authorized': False, 'requests': [], 'cache_errors': {}}
    complete = {}
    for role, identity in identities.items():
        rows, error = _cache(payload.get(f'{role}_cache'), identity, expected)
        if error:
            result['cache_errors'][role] = error
        complete[role] = rows
        missing = expected.keys() - rows.keys()
        if missing and not error:
            result['requests'].append({'kind': 'prepare_short_development', 'role': role,
                                       'identity': identity,
                                       'pairs': [{'seed': seed, 'repeat': repeat,
                                                  'inference_seed': expected[seed, repeat]}
                                                 for seed, repeat in sorted(missing)]})
    if result['cache_errors'] or result['requests']:
        result['decision'] = 'insufficient_evidence'
        if result['cache_errors']:
            result['requests'] = []  # 身份冲突先对账，避免混用缓存或覆盖证据。
        return result

    metrics = {role: _metric(rows) for role, rows in complete.items()}
    result['short_metrics'] = metrics
    prior, current = metrics['parent'], metrics['candidate']
    gains = [current[key] - prior[key] for key in ('successes', 'clipped_target_count_sum')]
    new_safety_cases = [key for key in sorted(expected)
                        if complete['candidate'][key]['safety_termination']
                        and not complete['parent'][key]['safety_termination']]
    result['new_safety_cases'] = [list(key) for key in new_safety_cases]
    # 完全配对时分母一致，用整数判断避免浮点舍入。
    if min(gains) < 0 or max(gains) <= 0 or new_safety_cases:
        result['decision'] = 'do_not_escalate'
        return result
    result['decision'] = 'prepare_full_development_review'
    review = payload.get('full_development_review')
    if isinstance(review, dict) and review.get('identities') == identities:
        if review.get('status') == 'rejected' and isinstance(review.get('evidence_id'), str) and review['evidence_id'].strip():
            result['decision'] = 'full_development_rejected'
            return result
        if (review.get('status') == 'cleared' and review.get('panel_complete') is True
                and review.get('contract_criteria_met') is True
                and isinstance(review.get('evidence_id'), str) and review['evidence_id'].strip()):
            result['decision'] = 'prepare_confirmation_review'
            result['full_development_review_id'] = review['evidence_id']
    # 主线合同负责完整面板、旧组回归和正式确认批准。本模块只准备审查请求。
    result['requests'].append({'kind': result['decision'], 'identities': identities,
                               'requires_mainline_contract': True})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='冻结预筛协议和可选证据的 JSON')
    args = parser.parse_args(argv)
    try:
        result = plan(json.loads(args.input.read_text(encoding='utf-8')))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
