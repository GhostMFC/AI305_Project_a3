"""历史档案视觉入口：宿主投影、固定路由、单案账本；不执行专家动作。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from .archive import Archive, CAMERAS
from .ledger import Ledger
from .recovery_subagent import PROTOCOL, Request, invoke, SubagentUnavailable
from .role_access import TEACHER_MODEL

CASES = {
    'baseline_parent_2x5_basic_fixed1000_seed22001': 22001,
    'dev_parent_2x5_basic_seed22003': 22003,
}
ARCHIVES = Path(__file__).resolve().parents[1] / 'runs' / 'agent_loop' / 'archives'
TASK = 'Fill the target box.'
PHASES = {'unknown', 'approach', 'grasp', 'lift', 'transport', 'placement', 'withdrawal', 'stall'}
ASSESSMENTS = {'suspected_anomaly', 'insufficient_evidence', 'no_anomaly_observed'}
STEPS = ('first_error_step', 'first_visible_step', 'consequence_step', 'near_step', 'far_step')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def identity(case, request_id):
    require(case in CASES, '未授权 archive')
    require(re.fullmatch(r'\d{8}_\d{6}(?:_\d{6})?', request_id), '无效请求编号')
    return dict(case_id=case, request_id=request_id, provider=TEACHER_MODEL[0], model=TEACHER_MODEL[1])


def _numeric_vector(value):
    return (isinstance(value, list) and len(value) == 16
            and all(type(v) in (float, int) and math.isfinite(v) for v in value))


def prepare(root, case, request_id, steps):
    """直接从授权的原始录像解码 PNG，只投影本体和实际动作。"""
    bound = identity(case, request_id)
    require(1 <= len(steps) <= 12 and all(type(t) is int and t >= 0 for t in steps)
            and sorted(set(steps)) == steps, '须提供最多12个严格递增的合法证据步')
    seed = CASES[case]
    location = ARCHIVES / case / f'seed_{seed}' / 'diagnostic' / f'seed_{seed}'
    require(location.resolve() == location and all((location / name).resolve().parent == location
            for name in ('trace.jsonl', *(f'{cam}.mp4' for cam in CAMERAS))), '档案路径越界')
    archive = Archive(location)
    decoded = {cam: archive._decode(cam, steps) for cam in CAMERAS}
    work = Path(root) / request_id
    work.mkdir(parents=True, exist_ok=False)
    rows = []
    for t in steps:
        raw = archive.row(t)
        state = raw['observation_before']['observation.state']
        action = raw['applied_action']
        require(_numeric_vector(state) and _numeric_vector(action), '动作或本体缺失')
        images = {}
        for cam in CAMERAS:
            path = f'{t:04d}_{cam}.png'
            decoded[cam][t].save(work / path, format='PNG')
            images[cam] = path
        rows.append(dict(step=t, state=state, applied_action=action, images=images))
    request = Request(request_id, 'archive_visual_diagnosis', dict(bound, instruction=TASK, rows=rows), case)
    save(work / 'request.json', request.as_dict())
    return work


def verify(response, request):
    """诊断不是分叉许可；不完整的视觉时间链不得产生候选点。"""
    bound = identity(request.contract, request.request_id)
    require(isinstance(response, dict) and all(response.get(k) == v for k, v in bound.items()),
            '响应案件、模型或 request_id 不匹配')
    keys = {*bound, *STEPS, 'failure_phase', 'assessment', 'viewed_steps', 'evidence_steps', 'explanation'}
    require(set(response) == keys, '响应字段不符合合同')
    phase, assessment = response['failure_phase'], response['assessment']
    require(phase in PHASES and assessment in ASSESSMENTS, '诊断阶段或分类不存在')
    projected = {r['step'] for r in request.payload['rows']}
    for key in ('viewed_steps', 'evidence_steps'):
        seq = response[key]
        require(isinstance(seq, list) and seq and all(type(t) is int for t in seq)
                and len(seq) == len(set(seq)), f'非法步序列 {key}')
    seen, evidence = set(response['viewed_steps']), set(response['evidence_steps'])
    require(evidence <= seen <= projected, '证据不是从实际包内所查看的投影取得')
    err, first, effect, near, far = (response[k] for k in STEPS)
    require(all(t is None or (type(t) is int and t in evidence) for t in (err, first, effect, near, far)),
            '标注或候选步缺少直接查阅证据')
    require(isinstance(response['explanation'], str) and 0 < len(response['explanation'].strip()) <= 2000,
            '诊断说明缺失或过长')
    if assessment == 'no_anomaly_observed':
        require(phase == 'unknown' and all(t is None for t in (err, first, effect, near, far)), '无异常却标注了异常')
    if err is not None and first is not None:
        require(err < first, '动作前帧时序要求错误动作早于首次可见异常')
    if first is not None and effect is not None:
        require(first <= effect, '最终后果早于首次可见异常')
    if near is not None or far is not None:
        require(assessment == 'suspected_anomaly' and phase != 'unknown'
                and None not in (err, first, effect, near, far)
                and far < near <= err <= first <= effect, '证据不足或分叉时序不合法')
    return dict(diagnosis=response, visual_points=near is not None, physical_screening_required=True)


def record(work, runner=None, *, dispatch=False, receive=False):
    """默认不可调用；宿主显式注入真实工具回执，账本不接受重复派发。"""
    work = Path(work).resolve()
    raw_request = json.loads((work / 'request.json').read_text(encoding='utf-8'))
    from .recovery_subagent import _request
    request = _request(raw_request)
    bound = identity(request.contract, request.request_id)
    require(work.name == request.request_id and all(request.payload.get(k) == v for k, v in bound.items()),
            '请求路径或身份不符')
    require(request.task == 'archive_visual_diagnosis' and request.budget == 1
            and set(request.payload) == {*bound, 'instruction', 'rows'} and request.payload['instruction'] == TASK,
            '未授权请求内容')
    rows = request.payload['rows']
    require(isinstance(rows, list) and 1 <= len(rows) <= 12, '证据不得为空或超限')
    steps = []
    for row in rows:
        require(set(row) == {'step', 'state', 'applied_action', 'images'} and type(row['step']) is int
                and row['step'] >= 0 and _numeric_vector(row['state']) and _numeric_vector(row['applied_action'])
                and set(row['images']) == set(CAMERAS), '请求包含未授权字段或证据缺失')
        steps.append(row['step'])
        for cam, name in row['images'].items():
            path = work / name
            require(name == f"{row['step']:04d}_{cam}.png" and path.resolve() == path, 'PNG 越界')
            with path.open('rb') as stream:
                require(stream.read(8) == b'\x89PNG\r\n\x1a\n', '不是 PNG 投影文件')
    require(steps == sorted(set(steps)), '重复或非递增证据步')
    common = dict(bound, evidence_steps=steps)
    projection = {}
    for row in rows:
        for name in row['images'].values():
            stat = (work / name).stat()
            projection[name] = [stat.st_size, stat.st_mtime_ns]
    with Ledger(work, windows_host=True) as log:
        for name in ('diagnosis_verified', 'unavailable', 'rejected'):
            old = log.find('visual_subagent_' + name, request_id=request.request_id)
            if old:
                return old[-1]
        sent = log.find('visual_subagent_dispatched', request_id=request.request_id)
        if dispatch:
            require(runner is None and not receive, '派发预登记不能接收响应')
            return sent[-1] if sent else log.add('visual_subagent_dispatched', **common, receipt='request.json',
                                                 projection=projection)
        if receive:
            require(sent and runner is not None, '响应必须对应已登记的宿主调用')
            require(sent[-1].get('projection', projection) == projection, '已派发的图像投影发生变化')
            require(not log.find('visual_subagent_response_received', request_id=request.request_id),
                    '已有未关闭响应，须核对原始回执，不自动覆盖')
        elif sent:
            raise ValueError('已有未关闭派发，不自动重试')
        elif runner is None:
            return log.add('visual_subagent_unavailable', **common, elapsed_seconds=0,
                           receipt='request.json', reason='未注入受信 DSH 宿主 runner')
        else:
            log.add('visual_subagent_dispatched', **common, receipt='request.json', projection=projection)
        try:
            host = invoke(request, runner)
        except SubagentUnavailable as exc:
            return log.add('visual_subagent_unavailable', **common, elapsed_seconds=0,
                           receipt='request.json', reason=str(exc))
        except Exception as exc:
            return log.add('visual_subagent_rejected', **common, elapsed_seconds=0,
                           receipt='request.json', reason=str(exc))
        save(work / 'response.json', host)
        elapsed = host.get('elapsed_seconds')
        valid_elapsed = type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0
        received = dict(common, receipt='response.json', elapsed_seconds=elapsed if valid_elapsed else None)
        log.add('visual_subagent_response_received', **received)
        try:
            require(all(host.get(k) == v for k, v in bound.items()) and host['status'] == 'ok'
                    and valid_elapsed and isinstance(host.get('agent'), str) and host['agent'], '宿主响应身份或耗时无效')
            raw_response = host['raw_response']
            require(isinstance(raw_response, str), '宿主原文必须是文本')
            diagnosis = json.loads(raw_response)
            require(host.get('failure_phase') == diagnosis.get('failure_phase'), '失败阶段不一致')
            verified = verify(diagnosis, request)
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            return log.add('visual_subagent_rejected', **received, reason=str(exc))
        save(work / 'diagnosis.json', verified)
        return log.add('visual_subagent_diagnosis_verified', **{**received, 'receipt': 'diagnosis.json',
                       'evidence_steps': diagnosis['evidence_steps']}, failure_phase=diagnosis['failure_phase'],
                       visual_points=verified['visual_points'])


def authorize_archive_point(archive, step, work, side):
    """仅选择已冻结的原父点；可在 Linux 读取已传输的宿主证据。"""
    from .ledger import read_ledger
    work = Path(work).resolve()
    require(side in ('near', 'far'), '必须分别选择 Near 或 Far')
    rows, status = read_ledger(work)
    require(not status.get('tail_partial'), '视觉账本存在未提交尾行')
    verified = [r for r in rows if r['event'] == 'visual_subagent_diagnosis_verified']
    require(len(verified) == 1 and verified[0].get('visual_points') is True, '未冻结可信视觉双点')
    event = verified[0]
    case, seed = event['case_id'], CASES[event['case_id']]
    require(archive.directory.parts[-4:] == (case, f'seed_{seed}', 'diagnostic', f'seed_{seed}'),
            '视觉账本不属于当前原始父档案')
    require(archive.seed == seed, '档案种子身份不符')
    from .recovery_subagent import _request
    request = _request(json.loads((work / 'request.json').read_text(encoding='utf-8')))
    result = json.loads((work / 'diagnosis.json').read_text(encoding='utf-8'))
    audited = [r for r in rows if r['event'] == 'visual_subagent_host_audited']
    require(len(audited) == 1 and audited[0]['request_id'] == request.request_id, '缺少宿主实际读图审计')
    host = json.loads((work / audited[0]['receipt']).read_text(encoding='utf-8'))
    require(json.loads(host['raw_response']) == result['diagnosis']
            and set(result['diagnosis']['viewed_steps']) == set(host['host_origin']['viewed_steps']),
            '诊断与宿主实际证据不一致')
    require(result == verify(result['diagnosis'], request) and result['visual_points'] is True
            and step > 0 and step == result['diagnosis'][side + '_step'], '拒绝更换视觉冻结点')


def main():
    parser = argparse.ArgumentParser(description='单案宿主视觉诊断，不控制仿真')
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('root', type=Path)
    p.add_argument('case', choices=CASES)
    p.add_argument('request_id')
    p.add_argument('steps', type=int, nargs='+')
    for name in ('dispatch', 'unavailable', 'receive'):
        p = sub.add_parser(name)
        p.add_argument('work', type=Path)
        if name == 'receive':
            p.add_argument('host_receipt', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(prepare(args.root, args.case, args.request_id, args.steps))
        return
    result = record(args.work, dispatch=True) if args.action == 'dispatch' else (
        record(args.work, lambda req: json.loads(args.host_receipt.read_text(encoding='utf-8-sig')), receive=True)
        if args.action == 'receive' else record(args.work))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
