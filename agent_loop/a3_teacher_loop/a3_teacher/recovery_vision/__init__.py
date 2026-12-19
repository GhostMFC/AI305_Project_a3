"""C/D 单案 JSONL 桥。调用方负责启动受信进程；模型看不到远端文件系统。"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from .. import role_client
from ..ledger import Ledger
from ..recovery_subagent import Request, SubagentUnavailable, invoke
from ..role_access import RoleAccess, TEACHER_MODEL
from .evidence import Projection, check, read
from .points import candidates, require, select


def _save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, allow_nan=False, ensure_ascii=False)


def _send(stream, obj):
    stream.write(json.dumps(obj, allow_nan=False) + "\n")
    stream.flush()


def _receive(stream):
    line = stream.readline()
    if not line:
        raise EOFError("受控桥断开，未重试")
    return json.loads(line)


def _budget(limit):
    require(type(limit) is int and 1 <= limit <= 3, "单案额度须为1..3")
    return min(limit, 2)


def _payload(packet):
    content = [{"type": "text", "text": packet["question"] + "\n" + json.dumps(packet["rows"])}]
    for page in packet["pages"]:
        data = base64.b64decode(page["png"], validate=True)
        require(len(data) <= 4 * 1024 * 1024 and data.startswith(b"\x89PNG\r\n\x1a\n"), "非法图像")
        content.extend(
            [
                {"type": "text", "text": "从上到下动作前帧：" + str(page["steps"])},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + page["png"]}},
            ]
        )
    require(
        packet["pages"]
        and [t for p in packet["pages"] for t in p["steps"]] == [r["step"] for r in packet["rows"]],
        "图像和动作不对齐",
    )
    return dict(model=TEACHER_MODEL[1], stream=False, messages=[{"role": "user", "content": content}])


def _answer(receipt, identity):
    require(
        all(receipt.get(k) == v for k, v in identity.items())
        and receipt["status"] == "ok"
        and type(receipt["requests"]) is int
        and receipt["requests"] == 1
        and receipt["tools"] == []
        and receipt["elapsed_seconds"] >= 0
        and datetime.fromisoformat(receipt["time"]).tzinfo is not None,
        "回执不对应本案请求",
    )
    if 'host_agent' in receipt:
        from ..recovery_subagent import PROTOCOL
        host = receipt['host_response']
        rid = f"{identity['session_id']}_{identity['index']}"
        require(host.get('protocol') == PROTOCOL and host.get('status') == 'ok'
                and host.get('identity') == identity and host.get('request_id') == receipt.get('request_id') == rid
                and host.get('agent') == receipt['host_agent'], '宿主原始响应身份错误')
        answer = json.loads(host['raw_response'])
        require(isinstance(answer, dict) and host.get('failure_phase') == answer.get('failure_phase'),
                '宿主失败阶段不符')
        return answer
    raw = receipt["response"]
    require(receipt["usage"] == raw.get("usage") and receipt["cost"] == _cost(raw), "费用回执不符")
    require(
        raw["model"] == TEACHER_MODEL[1]
        and isinstance(raw["id"], str)
        and raw["id"]
        and len(raw["choices"]) == 1,
        "响应模型或调用标识不符",
    )
    choice = raw["choices"][0]
    msg = choice["message"]
    require(
        choice.get("finish_reason") == "stop"
        and msg["role"] == "assistant"
        and not msg.get("tool_calls")
        and not msg.get("function_call"),
        "未完成或请求越权工具",
    )
    answer = json.loads(msg["content"])
    require(isinstance(answer, dict), "非结构化响应")
    return answer


def _cost(raw):
    return raw.get("cost", (raw.get("usage") or {}).get("cost"))


def _call(work, identity, packet):
    access = RoleAccess(
        role="teacher",
        provider=TEACHER_MODEL[0],
        model=TEACHER_MODEL[1],
        session_id=identity["session_id"],
        case_id=identity["case_id"],
        experiment_root=work,
        preview_only=True,
    )
    receipt = dict(
        identity,
        status="error",
        requests=0,
        cost=None,
        usage=None,
        tools=[],
        time=datetime.now(timezone.utc).isoformat(),
    )
    begin = time.monotonic()
    try:
        url, key = role_client.load_route(access)
        payload = _payload(packet)
        # 只发一次固定请求，不接受远端提供的路由或工具。不把密钥写入回执。
        require(key not in json.dumps(payload, ensure_ascii=False), "拒绝凭据回显")
        _save(work / f"attempt_{identity['index']}.json", dict(receipt, status="reserved", requests=1))
        receipt["requests"] = 1
        raw = role_client.post_json(url + "/chat/completions", payload, key, 180)
        encoded = json.dumps(raw, ensure_ascii=False, allow_nan=False)
        require(key not in encoded, "拒绝凭据回显")
        receipt.update(
            response=raw,
            usage=raw.get("usage"),
            cost=_cost(raw),
            status="ok" if raw.get("model") == access.model else "wrong_model",
        )
    except Exception as exc:
        receipt["error_type"] = type(exc).__name__
    receipt["elapsed_seconds"] = time.monotonic() - begin
    return receipt


def _host_viewed(host, answer, packet):
    """按宿主成功返图的页码还原步号，不接受只有模型自报的回执。"""
    origin = host['host_origin']
    require(all(isinstance(origin.get(k), str) and origin[k] for k in ('parent', 'child', 'dispatch_call_id')),
            '缺少 DSH 主干、子会话或派发证据')
    pages = {f"projection_{host['identity']['index']}_{i}.png": part['steps']
             for i, part in enumerate(packet['pages'])}
    views = set()
    has_request = False
    for read in origin['reads']:
        if read['tool'] == 'read':
            require(read['file'] == f"host_request_{host['identity']['index']}.json", '非法文本读取')
            has_request = True
        else:
            require(read['tool'] == 'read_image' and read['file'] in pages, '未授权宿主图像读取')
            views.update(pages[read['file']])
    require(has_request and views and sorted(views) == origin['viewed_steps']
            and sorted(views) == sorted(answer['viewed_steps'])
            and answer.get('identity') == host['identity'] and answer.get('request_id') == host['request_id'],
            '响应未与实际宿主查看帧和身份绑定')
    return views


def _host_call(work, identity, packet, runner):
    """现代父案也走固定契约，宿主只拿投影；没有宿主时不发 HTTP。"""
    receipt = dict(identity, status='unavailable', requests=0, tools=[], usage=None, cost=None, host_only=True,
                   time=datetime.now(timezone.utc).isoformat())
    started = time.monotonic()
    rid = f"{identity['session_id']}_{identity['index']}"
    common = {k: identity[k] for k in ('case_id', 'provider', 'model')}
    common.update(request_id=rid, evidence_steps=[r['step'] for r in packet['rows']])
    if runner is not None:
        # PNG 独立落盘，不把体积大的 base64 塞进 JSONL 请求。
        _payload(packet)  # 先查图像格式、帧与动作对齐。
        rows = packet['rows']
        require(all(set(r) == {'step', 'state', 'action'} for r in rows), '投影包含未授权字段')
        pages = []
        for i, part in enumerate(packet['pages']):
            name = f"projection_{identity['index']}_{i}.png"
            with (work / name).open('xb') as stream:
                stream.write(base64.b64decode(part['png'], validate=True))
            pages.append(dict(steps=part['steps'], png=name))
        question = packet['question'] + ('\n响应还必须原样回填 identity、request_id，并返回实际读取 PNG 页覆盖的'
                                         ' viewed_steps。细看若有明确异常，另返回 evidence_steps，包含首错区间端点、'
                                         '首次可见、最终后果和近点，不得引用未读页。不调用任何未授权工具。')
        request = Request(rid, 'student_visual_diagnosis',
                          dict(identity=identity, request_id=rid, question=question, rows=rows, pages=pages),
                          identity['case_id'])
        name = f"host_request_{identity['index']}.json"
        _save(work / name, request.as_dict())
        with Ledger(work, windows_host=True) as ledger:
            ledger.add('visual_subagent_dispatched', **common, receipt=name)
        try:
            envelope = invoke(request, runner)
            name = f"host_response_{identity['index']}.json"
            _save(work / name, envelope)
            with Ledger(work, windows_host=True) as ledger:
                ledger.add('visual_subagent_response_received', **common, receipt=name,
                           elapsed_seconds=time.monotonic() - started)
            require(envelope['status'] == 'ok' and envelope.get('identity') == identity
                    and envelope.get('request_id') == rid
                    and isinstance(envelope.get('agent'), str) and envelope['agent'], '宿主身份或状态不符')
            raw = envelope['raw_response']
            parsed = json.loads(raw)
            require(isinstance(parsed, dict), '子 Agent 未返回 JSON 对象')
            require(envelope.get('failure_phase') == parsed.get('failure_phase'), '失败阶段不一致')
            _host_viewed(envelope, parsed, packet)
            receipt.update(status='ok', requests=1, host_agent=envelope['agent'], request_id=rid,
                           host_response=envelope)
        except SubagentUnavailable:
            pass
        except Exception as exc:
            receipt.update(status='error', requests=1, error_type=type(exc).__name__)
    receipt['elapsed_seconds'] = time.monotonic() - started
    if receipt['status'] != 'ok':
        name = f"host_status_{identity['index']}.json"
        _save(work / name, receipt)
        event = 'visual_subagent_unavailable' if receipt['status'] == 'unavailable' else 'visual_subagent_rejected'
        with Ledger(work, windows_host=True) as ledger:
            ledger.add(event, **common, receipt=name, elapsed_seconds=receipt['elapsed_seconds'],
                       reason=receipt.get('error_type', '未注入受信 DSH 宿主 runner'))
    return receipt


def client(proc, work: Path, limit: int, *, runner=None):
    """本机端只用显式注入的宿主 runner；独占保存投影和原始回执。"""
    count = _budget(limit)
    _save(work / "started.json", dict(limit=limit))
    requests = 0
    session = None
    last_ok = True
    for index in range(1, count + 2):
        message = _receive(proc.stdout)
        if message["op"] == "result":
            result = message["result"]
            require(
                result["requests"] == requests
                and (result["approved"] is False or (last_ok and requests == count)),
                "两端请求计数或通过状态不一致",
            )
            _save(work / "result.json", result)
            if requests and last_ok and receipt.get('host_agent'):
                with Ledger(work, windows_host=True) as ledger:
                    observed = ledger.find('visual_subagent_response_received', request_id=receipt['request_id'])[-1]
                    fields = {k: observed[k] for k in ('case_id', 'request_id', 'provider', 'model',
                                                      'evidence_steps', 'elapsed_seconds')}
                    if result['approved']:
                        final = json.loads(receipt['host_response']['raw_response'])
                        fields['evidence_steps'] = final['evidence_steps']
                        ledger.add('visual_subagent_diagnosis_verified', **fields, receipt='result.json',
                                   failure_phase=final['failure_phase'])
                    else:
                        ledger.add('visual_subagent_rejected', **fields, receipt='result.json',
                                   reason=result.get('reason', '未通过视觉门禁'))
            return result
        identity = message["identity"]
        bound = (identity["case_id"], identity["session_id"])
        session = session or bound
        require(
            last_ok
            and bound == session
            and message["op"] == "ask"
            and identity["index"] == index <= count
            and identity["provider"] == TEACHER_MODEL[0]
            and identity["role"] == "teacher"
            and identity["model"] == TEACHER_MODEL[1],
            "未授权请求",
        )
        _save(work / f"input_{index}.json", message)
        receipt = _host_call(work, identity, message["packet"], runner)
        requests += receipt["requests"]
        last_ok = receipt["status"] == "ok"
        _save(work / f"receipt_{index}.json", receipt)
        _send(proc.stdin, receipt)
    raise ValueError("请求已超预算")


def _run(parent, anomaly, work, limit, live):
    count = _budget(limit)
    result = dict(
        approved=False,
        near=None,
        far=None,
        first_error_step=None,
        failure_phase="unknown",
        requests=0,
        limit=limit,
    )
    try:
        projection = Projection(parent, anomaly)
        result["binding"] = projection.binding
        case = f"{anomaly['task']}_{anomaly['seed']}"
        session = work.resolve().name + "_" + case
        previous = None
        calls = []
        host_calls = []
        result["call_ids"] = calls
        for index in range(1, count + 1):
            packet = projection.packet(previous, coarse=index < count)
            identity = dict(
                role="teacher",
                provider=TEACHER_MODEL[0],
                model=TEACHER_MODEL[1],
                session_id=session,
                case_id=case,
                index=index,
            )
            message = dict(op="ask", identity=identity, packet=packet)
            if live:
                _save(work / f"input_{index}.json", message)
                _send(sys.stdout, message)
                receipt = _receive(sys.stdin)
                _save(work / f"receipt_{index}.json", receipt)
            else:
                require(read(work / f"input_{index}.json") == message, "投递内容与父证据不一致")
                receipt = read(work / f"receipt_{index}.json")
            result["requests"] += receipt["requests"]
            if receipt.get('host_only'):
                result['host_only'] = True
            if receipt.get('status') == 'unavailable' and receipt.get('requests') == 0:
                result['status'] = 'unavailable'
                raise ValueError('未注入受信 DSH 宿主 runner')
            if receipt.get("status") == "error" and receipt.get("requests") == 0:
                raise ValueError("受控路由或输入预检失败，未发送请求：" + str(receipt.get("error_type")))
            previous = _answer(receipt, identity)
            actual = _host_viewed(receipt['host_response'], previous, packet) if receipt.get('host_agent') else None
            if previous.get('assessment') in ('insufficient_evidence', 'no_anomaly_observed'):
                result['assessment'] = previous['assessment']
                raise ValueError('没有可冻结的视觉异常，不进入分叉')
            if actual and index == count and previous.get('assessment') == 'suspected_anomaly':
                projected = {row['step'] for row in packet['rows']}
                evidence, viewed = (previous.get(k) for k in ('evidence_steps', 'viewed_steps'))
                require(all(isinstance(seq, list) and seq and all(type(t) is int for t in seq)
                            and len(seq) == len(set(seq)) for seq in (evidence, viewed)), '宿主证据步缺失或重复')
                require({previous[k] for k in ('first_visible_step', 'consequence_step', 'near_step')}
                        | set(previous['error_interval']) <= set(evidence) <= actual <= projected,
                        '宿主关键帧未实际查看或未投影')
            call_id = receipt['request_id'] if receipt.get('host_agent') else receipt['response']['id']
            require(call_id not in calls, "重复调用回执")
            calls.append(call_id)
            if receipt.get('host_agent'):
                host_calls.append(call_id)
        if host_calls:
            require(host_calls == calls, '不能混用旧 HTTP 和新宿主回执')
            result['host_call_ids'] = host_calls
        check(previous, packet)
        result.update(
            select(candidates(parent, anomaly), previous, projection.blocks, projection.starts)
        )
        result["approved"] = True
    except Exception as exc:
        if not live:
            raise
        result["reason"] = str(exc)[:300]
        result["error_type"] = type(exc).__name__
    return result


def serve(parent: Path, anomaly: dict, work: Path, limit: int):
    """远端仅处理一次，拒绝自动重开，无 SSH 或模型凭据。"""
    _budget(limit)
    _save(work / "started.json", dict(limit=limit, parent=str(parent.resolve()), anomaly=anomaly))
    result = _run(parent, anomaly, work, limit, True)
    _save(work / "result.json", result)
    _send(sys.stdout, dict(op="result", result=result))
    return result


def validate(parent: Path, anomaly: dict, work: Path):
    """仅从受信目录读取回执；重建图像输入、诊断与物理选点，不联网。"""
    start = read(work / "started.json")
    require(start["parent"] == str(parent.resolve()) and start["anomaly"] == anomaly, "父案不一致")
    expected = _run(parent, anomaly, work, start["limit"], False)
    require(expected == read(work / "result.json") and expected["approved"] is True, "选点审计不符")
    return expected
