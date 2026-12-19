"""1500 步开发预筛的物理隔离执行器。

只执行 `course-v1/2x5/basic/development-1500-v1` 短预筛协议并导出供
`development_gate` 读取的 `parent_cache` / `candidate_cache` JSON。
不写正式考试 `ledger.jsonl`，不产生课程正式成绩。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading

from .development_gate import MAX_STEPS, REPEATS, SCREEN, TARGET_COOKIES, _cache, _model, _protocol
from .exam import (ExamSpec, _attempt_paths, _classify, _diagnostic_error, _marked_model, _next_attempt,
                   _run_one, build_command, strict_check_model)


def _now():
    return datetime.now().astimezone().isoformat(timespec='microseconds')


def _atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        json.dump(row, stream, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _check_precision_policy(model: str, policy: str | None, effective_precision: str,
                            role: str | None = None):
    actual_policy = policy or f'smolvla:{model}'
    marked = _marked_model(model, actual_policy)
    if effective_precision == 'fp32' and not marked and role != 'parent' and actual_policy != 'expert':
        raise ValueError('预筛协议声明 effective_precision=fp32，候选检查点缺少 FP32 精度标记')
    if effective_precision == 'bf16' and marked:
        raise ValueError('预筛协议声明 effective_precision=bf16，但检查点带 FP32 精度标记')


def _build_spec(screen_id: str, model: str, protocol: dict, output_root: Path,
                *, repo_root: Path, dataset_root: str, python: str,
                gpu: str | None = None, retries: int = 1,
                timeout_seconds: int | None = None, policy: str | None = None,
                strict_check: bool = True) -> ExamSpec:
    params = protocol['parameters']
    selection = tuple((int(pair[0]), int(pair[1])) for pair in params['diagnostic_selection'])
    return ExamSpec(
        exam_id=screen_id,
        model=str(Path(model).resolve()) if (policy or 'smolvla').startswith('smolvla') and str(model) != 'expert' else str(model),
        task='2x5',
        profile='basic',
        seeds=list(params['seeds']),
        max_steps=MAX_STEPS,
        output_root=Path(output_root).resolve(),
        repo_root=Path(repo_root).resolve(),
        python=python,
        dataset_root=str(dataset_root),
        n_action_steps=int(params['n_action_steps']),
        num_steps=int(params['num_steps']),
        inference_seed=params['inference_seed'],
        device=params['device'],
        render=params['render'],
        gpu=gpu,
        budget_label=SCREEN,
        retries=retries,
        repeats=REPEATS,
        timeout_seconds=timeout_seconds,
        policy=policy,
        contract_id=params['contract_id'],
        strict_check=strict_check,
        diagnostic_mode=params['diagnostic_mode'],
        diagnostic_selection=selection,
    )


def _bind_screen_dir(screen_dir: Path, full_identity: dict, spec: ExamSpec, rows: list,
                     *, write_binding: bool):
    if (screen_dir / 'ledger.jsonl').exists() or (screen_dir / 'exam_spec.json').exists():
        raise RuntimeError('1500 步预筛必须使用独立目录，禁止与正式考试目录混用')
    spec_path = screen_dir / 'screen_spec.json'
    bound = {
        'kind': 'development_screen_spec',
        'identity': full_identity,
        'model': spec.model,
        'policy': spec.policy,
        'dataset_root': str(Path(spec.dataset_root).resolve()) if Path(spec.dataset_root).exists() else spec.dataset_root,
    }
    if spec_path.exists():
        existing = json.loads(spec_path.read_text(encoding='utf-8'))
        if existing != bound:
            raise RuntimeError('已有预筛目录身份与本次请求不一致，请使用新目录')
    elif rows or (screen_dir / 'screen_cache.json').exists():
        raise RuntimeError('已有未绑定身份的预筛产物，拒绝接管')
    elif write_binding:
        _atomic_json(spec_path, bound)


def _to_cache_row(row: dict) -> dict:
    report_id = row.get('report') or f"invalid/seed_{row['seed']}_r{row['repeat']}_a{row['attempt']}"
    entry = {
        'seed': int(row['seed']),
        'repeat': int(row['repeat']),
        'attempt': int(row['attempt']),
        'inference_seed': int(row['inference_seed']),
        'diagnostic_recorded': bool(row['diagnostic_recorded']),
        'valid': bool(row['valid']),
        'report_id': str(report_id),
        'success': bool(row.get('success', False)),
        'safety_termination': bool(row.get('safety_termination', False)),
        'steps': int(row['steps']) if row.get('steps') is not None else 0,
        'cookies_in_target': int(row['cookies_in_target']) if row.get('cookies_in_target') is not None else 0,
    }
    return entry


def _validate_existing_rows(screen_dir: Path, spec: ExamSpec, full_identity: dict,
                            expected: dict, rows: list[dict]):
    # 先验证原始字段，不能让 int/bool 转换掩盖损坏的记录。
    cache_rows = [dict(row, report_id=row.get('report')) for row in rows]
    completed, error = _cache({'identity': full_identity, 'rows': cache_rows}, full_identity, expected)
    if error is not None:
        raise RuntimeError(f'已有预筛记录校验失败: {error}')
    selected = set(spec.diagnostic_selection)
    for key, cache_row in completed.items():
        seed, repeat = key
        raw = next(r for r in rows if (r.get('seed'), r.get('repeat'), r.get('attempt'))
                   == (seed, repeat, cache_row['attempt']))
        report_rel = raw.get('report')
        if not report_rel:
            raise RuntimeError(f'有效预筛记录缺少报告路径: {key}')
        report_path, _, diag_path = _attempt_paths(screen_dir, spec, seed, repeat, raw['attempt'])
        if (report_rel != str(report_path.relative_to(screen_dir))
                or report_path.resolve() != report_path):
            raise RuntimeError(f'预筛报告路径不匹配: {key}')
        ok, episode, _, safety = _classify(0, report_path, seed, '', MAX_STEPS)
        if (not ok or safety != cache_row['safety_termination']
                or any(episode.get(field) != cache_row[field]
                       for field in ('success', 'steps', 'cookies_in_target'))):
            raise RuntimeError(f'预筛报告文件复核失败: {key}')
        recorded = spec.diagnostic_mode == 'all' or (spec.diagnostic_mode == 'selected' and key in selected)
        diag_rel = raw.get('diagnostic_dir')
        if recorded:
            if (diag_rel != str(diag_path.relative_to(screen_dir)) or diag_path.resolve() != diag_path
                    or _diagnostic_error(diag_path, seed, episode)):
                raise RuntimeError(f'预筛诊断录像复核失败: {key}')
        elif diag_rel is not None or diag_path.exists():
            raise RuntimeError(f'未启用录像的预筛回合存在诊断目录: {key}')
    return completed


def run_screen(protocol_input: dict, model_identity: dict, *, model: str, output_root: Path,
               repo_root: Path, dataset_root: str, python: str = sys.executable,
               cache_output: Path | None = None, screen_id: str = 'dev_screen_1500',
               role: str | None = None, gpu: str | None = None, parallel_jobs: int = 1,
               retries: int = 1, timeout_seconds: int | None = None,
               policy: str | None = None, strict_check: bool = True,
               dry_run: bool = False) -> dict:
    """运行孤立 1500 步开发预筛并写出经过 development_gate._cache 核验的缓存文件。"""
    if type(parallel_jobs) is not int or parallel_jobs < 1:
        raise ValueError('parallel_jobs 必须为正整数')
    if type(retries) is not int or retries < 0:
        raise ValueError('retries 必须为非负整数')
    screen_protocol, expected = _protocol(protocol_input)
    checked_model = _model(model_identity)
    _check_precision_policy(model, policy, screen_protocol['parameters']['effective_precision'],
                            role=role)
    full_identity = {'screen': screen_protocol, 'model': checked_model}
    screen_dir = Path(output_root).resolve()
    spec = _build_spec(
        screen_id, model, screen_protocol, screen_dir, repo_root=repo_root,
        dataset_root=dataset_root, python=python, gpu=gpu, retries=retries,
        timeout_seconds=timeout_seconds, policy=policy, strict_check=strict_check)
    per_seed = screen_dir / 'per_seed.jsonl'
    rows = _read_jsonl(per_seed)
    _bind_screen_dir(screen_dir, full_identity, spec, rows, write_binding=False)
    completed = _validate_existing_rows(screen_dir, spec, full_identity, expected, rows)

    ordered_pairs = [(seed, repeat) for seed in spec.seeds for repeat in range(1, REPEATS + 1)]
    if dry_run:
        plan_rows = []
        for seed, repeat in ordered_pairs:
            if (seed, repeat) in completed:
                plan_rows.append({'seed': seed, 'repeat': repeat, 'action': 'skip'})
                continue
            attempt = _next_attempt(screen_dir, spec, seed, repeat, rows)
            seed_dir = screen_dir / (f'seed_{seed}' if repeat == 1 else f'seed_{seed}_repeat{repeat}')
            report_path = seed_dir / f'benchmark_attempt{attempt}.json'
            diag_dir = seed_dir / f'diagnostic_attempt{attempt}'
            plan_rows.append({
                'seed': seed,
                'repeat': repeat,
                'attempt': attempt,
                'action': 'run',
                'command': build_command(spec, seed, report_path, diag_dir, repeat),
            })
        return {'screen_id': screen_id, 'identity': full_identity, 'parallel_jobs': parallel_jobs,
                'plan': plan_rows, 'dry_run': True}

    strict_result = {'checked': False, 'ok': None, 'reason': '未要求'}
    if spec.strict_check:
        strict_result = strict_check_model(spec.model, spec.policy, spec.device)
        if not strict_result.get('checked') or not strict_result.get('ok'):
            raise RuntimeError('严格加载失败，拒绝启动 1500 步预筛: '
                               + json.dumps(strict_result, ensure_ascii=False))

    screen_dir.mkdir(parents=True, exist_ok=True)
    _bind_screen_dir(screen_dir, full_identity, spec, rows, write_binding=True)
    lock = threading.Lock()
    missing = [pair for pair in ordered_pairs if pair not in completed]

    def run_pair(pair: tuple[int, int]):
        seed, repeat = pair
        for _ in range(retries + 1):
            with lock:
                attempt = _next_attempt(screen_dir, spec, seed, repeat, rows)
            record = _run_one(spec, seed, attempt, repeat, usage=None)
            record.update(screen_id=screen_id, protocol=SCREEN, official_marks=False)
            with lock:
                _append_jsonl(per_seed, record)
                rows.append(record)
            if record['valid']:
                break

    if missing:
        if parallel_jobs == 1 or len(missing) == 1:
            for pair in missing:
                run_pair(pair)
        else:
            with ThreadPoolExecutor(max_workers=min(parallel_jobs, len(missing))) as pool:
                futures = [pool.submit(run_pair, pair) for pair in missing]
                for future in as_completed(futures):
                    future.result()

    rows_sorted = sorted(rows, key=lambda r: (int(r['seed']), int(r['repeat']), int(r['attempt'])))
    _validate_existing_rows(screen_dir, spec, full_identity, expected, rows_sorted)
    cache_payload = {
        'identity': full_identity,
        'rows': [_to_cache_row(r) for r in rows_sorted],
    }
    verified, error = _cache(cache_payload, full_identity, expected)
    if error is not None:
        raise RuntimeError(f'导出的预筛缓存未通过门控自检: {error}')
    target_cache = Path(cache_output).resolve() if cache_output is not None else (screen_dir / 'screen_cache.json')
    _atomic_json(target_cache, cache_payload)
    summary = {
        'kind': 'development_screen_execution',
        'created_at': _now(),
        'screen_id': screen_id,
        'official_marks': False,
        'official_accounting': False,
        'parallel_jobs': parallel_jobs,
        'strict_check': strict_result,
        'cache_path': str(target_cache),
        'expected_pairs': len(expected),
        'valid_pairs': len(verified),
        'complete': len(verified) == len(expected),
        'target_cookies': TARGET_COOKIES,
        'identity': full_identity,
    }
    _atomic_json(screen_dir / 'screen_summary.json', summary)
    return summary


def _load_input_identity(args) -> tuple[dict, dict]:
    if args.gate_input is not None:
        payload = json.loads(Path(args.gate_input).read_text(encoding='utf-8'))
        if args.role not in ('parent', 'candidate'):
            raise ValueError('使用 --gate-input 时必须指定 --role parent 或 candidate')
        return payload['protocol'], payload[args.role]
    if args.protocol_json is None or not args.checkpoint_id or not args.processor_id:
        raise ValueError('未提供 --gate-input 时，必须提供 --protocol-json、--checkpoint-id 与 --processor-id')
    protocol = json.loads(Path(args.protocol_json).read_text(encoding='utf-8'))
    return protocol, {'checkpoint_id': args.checkpoint_id, 'processor_id': args.processor_id}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-input', type=Path, default=None,
                        help='development_gate 输入 JSON（含 protocol 与 parent/candidate）')
    parser.add_argument('--role', choices=('parent', 'candidate'), default=None)
    parser.add_argument('--protocol-json', type=Path, default=None)
    parser.add_argument('--checkpoint-id', default=None)
    parser.add_argument('--processor-id', default=None)
    parser.add_argument('--screen-id', default='dev_screen_1500')
    parser.add_argument('--model', required=True)
    parser.add_argument('--policy', default=None)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--cache-output', type=Path, default=None)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default=None)
    parser.add_argument('--parallel-jobs', type=int, default=1)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--timeout-seconds', type=int, default=None)
    parser.add_argument('--skip-strict-check', action='store_false', dest='strict_check')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        protocol, model_id = _load_input_identity(args)
        result = run_screen(
            protocol, model_id, model=args.model, output_root=args.output_root,
            repo_root=args.repo_root, dataset_root=args.dataset_root, python=args.python,
            cache_output=args.cache_output, screen_id=args.screen_id, role=args.role,
            gpu=args.gpu, parallel_jobs=args.parallel_jobs, retries=args.retries,
            timeout_seconds=args.timeout_seconds, policy=args.policy,
            strict_check=args.strict_check, dry_run=args.dry_run)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
