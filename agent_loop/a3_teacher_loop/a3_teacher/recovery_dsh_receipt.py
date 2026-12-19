"""读取已安装 DSH v4 的本地宿主事件，输出最小单案审计回执。"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re

from .recovery_archive_vision import identity, require, save, verify
from .recovery_subagent import _request


def _events(root, session):
    import zstandard
    require(re.fullmatch(r'(?:session-)?[0-9a-f-]{36}', session), '非法宿主会话标识')
    path = root / session / 'session.v4.jsonl.zstd'
    require(path.resolve() == path, '会话路径越界')
    with path.open('rb') as source, io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(source),
                                                     encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def audit(work, parent, child, *, session_root=None, request_name='request.json'):
    work = Path(work).resolve()
    require(Path(request_name).name == request_name, '非法宿主请求文件名')
    request = _request(json.loads((work / request_name).read_text(encoding='utf-8')))
    archive = request.task == 'archive_visual_diagnosis'
    if archive:
        bound = identity(request.contract, request.request_id)
        require(work.name == request.request_id, '请求目录身份错误')
        route = {k: bound[k] for k in ('provider', 'model')}
        allowed = {name: [row['step']] for row in request.payload['rows'] for name in row['images'].values()}
    else:
        from .role_access import TEACHER_MODEL
        require(request.task == 'student_visual_diagnosis', '未授权任务')
        case = request.payload['identity']
        require(case['case_id'] == request.contract and request.request_id == f"{case['session_id']}_{case['index']}"
                and (case['provider'], case['model']) == TEACHER_MODEL, '开发父案身份错误')
        route = {k: case[k] for k in ('provider', 'model')}
        bound = dict(identity=case, request_id=request.request_id)
        allowed = {page['png']: page['steps'] for page in request.payload['pages']}
    root = (Path(session_root) if session_root else
            Path(os.environ['DSH_HOME']) / 'sessions' / '--D-AgentProject--').resolve()
    child_rows = _events(root, child)
    header = child_rows[0]
    require(header['id'] == child and header['parentSession'] == parent and header['isSeeded'] is False,
            '不是该主干的独立子会话')
    routes = [e['data']['header']['config'] for e in child_rows if e['type'] == 'request/header']
    require(routes and all(all(c.get(k) == v for k, v in route.items()) for c in routes), '宿主实际路由不符')
    descriptors = [e for e in child_rows if e['type'] == 'subagent/descriptor']
    require(len(descriptors) == 1, '缺少唯一宿主派发记录')
    descriptor = descriptors[0]
    require(descriptor['data'].get('agentProvider') == route['provider'] and
            descriptor['data'].get('agentModel') == route['model'], '宿主派发模型不符')
    parent_rows = _events(root, parent)
    finds = []
    for e in parent_rows:
        if e['type'] != 'tool/call' or e['data'].get('name') != 'subagent':
            continue
        args = json.loads(e['data']['arguments'])
        if args.get('cwd') == str(work) and request.request_id in args.get('prompt', ''):
            finds.append((e, args))
    require(len(finds) == 1, '未找到唯一主干派发')
    dispatch, args = finds[0]
    require(all(args.get(k) == v for k, v in route.items()) and descriptor['data']['label'] == args['description']
            and dispatch['time'] <= descriptor['time'], '主干与子会话派发不匹配')
    ends = [e for e in child_rows if e['type'] == 'turn/end']
    require(len(ends) == 1 and ends[0]['data']['reason']['kind'] == 'completed', '子会话未正常完成')
    results = {e['data']['message']['toolCallId']: e for e in child_rows if e['type'] == 'tool/result'}
    reads, viewed, request_read = [], set(), False
    for e in child_rows:
        if e['type'] != 'tool/call':
            continue
        call = e['data']
        tool, cid = call['name'], call['callId']
        result = results[cid]
        path = Path(result['data']['meta']['path']).resolve()
        msg = result['data']['message']
        require(path.parent == work and not msg['isError'], '未授权或失败的子 Agent 读取')
        if tool == 'read':
            require(path.name == request_name, '未授权文本读取')
            request_read = True
        else:
            require(tool == 'read_image' and path.name in allowed
                    and any(part.get('type') == 'image' for part in msg['content']), '未授权工具或未返回 PNG')
            viewed.update(allowed[path.name])
        reads.append(dict(tool=tool, file=path.name, call_seq=e['seq'], result_seq=result['seq'], call_id=cid))
    text = [e['data']['message']['content'] for e in child_rows if e['type'] == 'assistant/message'][-1]
    require(len(text) == 1 and text[0]['type'] == 'text', '子 Agent 无唯一结构化原文')
    raw = text[0]['text']
    diagnosis = json.loads(raw)
    require(request_read and viewed and set(diagnosis.get('viewed_steps', ())) == viewed, '模型自报查看步与宿主 PNG 结果不一致')
    if archive:
        verify(diagnosis, request)
    else:
        require(diagnosis.get('request_id') == request.request_id and diagnosis.get('identity') == case,
                '开发父案响应身份不符')
    elapsed = (ends[0]['time'] - descriptor['time']) / 1000
    require(elapsed >= 0, '宿主耗时无效')
    return dict(bound, status='ok', agent=args['name'], failure_phase=diagnosis['failure_phase'],
                raw_response=raw, elapsed_seconds=elapsed, elapsed_basis='DSH subagent/descriptor → turn/end',
                host_origin=dict(parent=parent, child=child, dispatch_call_id=dispatch['data']['callId'],
                                 dispatch_seq=dispatch['seq'], viewed_steps=sorted(viewed), reads=reads,
                                 dispatch_args=args, started_ms=descriptor['time'], finished_ms=ends[0]['time']))


def wait_for_child(work, request, parent, *, timeout):
    """主干可见队列：只接受 DSH 子会话编号，不接受手写模型结果。"""
    import time
    work = Path(work).resolve()
    index = request.payload['identity']['index']
    handoff = work / f'host_handoff_{index}.json'
    reply = work / f'host_child_{index}.json'
    save(handoff, dict(request_id=request.request_id, parent=parent,
                       request_file=f'host_request_{index}.json', child_reply=reply.name))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if reply.exists():
            require(reply.resolve() == reply, '宿主回复路径越界')
            ref = json.loads(reply.read_text(encoding='utf-8'))
            require(set(ref) == {'request_id', 'child'} and ref['request_id'] == request.request_id,
                    '宿主交接编号不符')
            return audit(work, parent, ref['child'], request_name=f'host_request_{index}.json')
        time.sleep(min(.25, max(0, deadline - time.monotonic())))
    # 已将任务交给宿主，无法确认是否实际派发；不能当作零调用重投。
    raise TimeoutError('宿主子会话交接超时；先核查会话和已登记派发，不自动重投')


def append_audit(work, receipt):
    from .ledger import Ledger
    work = Path(work).resolve()
    with Ledger(work, windows_host=True) as log:
        prior = log.find('visual_subagent_host_audited', request_id=receipt['request_id'])
        if prior:
            require(json.loads((work / prior[-1]['receipt']).read_text(encoding='utf-8')) == receipt,
                    '宿主审计证据变更')
            return prior[-1]
        original = json.loads((work / 'response.json').read_text(encoding='utf-8'))
        require(original['raw_response'] == receipt['raw_response'], '宿主原文与最初响应不一致')
        path = work / 'host-audit.json'
        if path.exists():
            require(json.loads(path.read_text(encoding='utf-8')) == receipt, '已有不同审计回执')
        else:
            save(path, receipt)
        fields = {k: receipt[k] for k in ('case_id', 'provider', 'model', 'request_id', 'failure_phase', 'elapsed_seconds')}
        return log.add('visual_subagent_host_audited', **fields, receipt=path.name,
                       evidence_steps=json.loads(receipt['raw_response'])['evidence_steps'])


def main():
    p = argparse.ArgumentParser(description='从本机 DSH v4 子会话审计实际可见步和模型路由')
    p.add_argument('work', type=Path)
    p.add_argument('parent')
    p.add_argument('child')
    p.add_argument('--output', type=Path, help='只输出回执，不记账')
    p.add_argument('--request-name', default='request.json')
    args = p.parse_args()
    if args.request_name != 'request.json' and args.output is None:
        p.error('开发父案必须指定 --output；审核由视觉桥负责记账')
    receipt = audit(args.work, args.parent, args.child, request_name=args.request_name)
    if args.output:
        save(args.output, receipt)
    else:
        print(json.dumps(append_audit(args.work, receipt), ensure_ascii=False))


if __name__ == '__main__':
    main()
