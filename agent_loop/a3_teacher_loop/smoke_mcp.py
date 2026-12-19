"""用真实 stdio 子进程验证服务，而不是直接调用 Python 对象。"""
import base64
from datetime import datetime
import json
import struct
import subprocess
from queue import Empty, Queue
from threading import Thread


def run(root, command):
    folder = root / 'runs' / ('mcp_smoke_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True)
    # 子进程工作目录固定为 ROOT，Windows 与 WSL 都可用相对产物路径。
    out = folder.relative_to(root).as_posix()
    reply_id = 0
    with (folder / 'server.stderr.log').open('wb') as log, subprocess.Popen(
            command('-m', 'a3_teacher.mcp_server', '--output-root', out), cwd=root,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as proc:
        lines = Queue()

        def receive():
            for line in proc.stdout:
                lines.put(line)
            lines.put(b'')

        Thread(target=receive, daemon=True).start()

        def send(method, params, notification=False):
            nonlocal reply_id
            payload = {'jsonrpc': '2.0', 'method': method, 'params': params}
            if not notification:
                reply_id += 1
                payload['id'] = reply_id
            proc.stdin.write((json.dumps(payload) + '\n').encode('utf-8'))
            proc.stdin.flush()
            if not notification:
                try:
                    line = lines.get(timeout=60)
                except Empty as exc:
                    raise TimeoutError(f'{method} 超时；查看 {log.name}') from exc
                if not line:
                    raise RuntimeError(f'{method} 未获得响应；查看 {log.name}')
                reply = json.loads(line)
                assert reply['id'] == reply_id and 'result' in reply, reply
                return reply['result']

        def tool(name, **arguments):
            result = send('tools/call', {'name': name, 'arguments': arguments})
            assert not result.get('isError'), result
            return json.loads(result['content'][0]['text']), result['content'][1:]

        try:
            info = send('initialize', {'protocolVersion': '2025-11-25', 'capabilities': {},
                                       'clientInfo': {'name': 'local-probe', 'version': '0.1'}})
            send('notifications/initialized', {}, notification=True)
            names = {tool_['name'] for tool_ in send('tools/list', {})['tools']}
            assert {'act_submit', 'branch_create', 'observe'} <= names
            doctor, _ = tool('doctor')
            assert doctor['protocol'] == 'course-v1'
            session, _ = tool('session_open', max_steps=3)
            run_id = session['run_id']
            initial, images = tool('observe', run_id=run_id)
            assert initial['step'] == 0 and len(images) == 3 and len(initial['body']) == 16
            sizes = []
            for camera, image in zip(initial['cameras'], images, strict=True):
                assert image['type'] == 'image' and image['mimeType'] == 'image/png'
                png = base64.b64decode(image['data'], validate=True)
                assert png.startswith(b'\x89PNG\r\n\x1a\n') and struct.unpack('>II', png[16:24]) == (256, 256)
                assert (folder / run_id / 'frames' / '0000' / f'{camera}.png').read_bytes() == png
                sizes.append(len(png))
            action = dict(run_id=run_id, action_id='move', expected_step=0, joint=1, delta_rad=0.01)
            first, _ = tool('act_submit', **action)
            assert first['end_step'] == 1 and tool('act_submit', **action)[0] == first
            archived, again = tool('inspect', run_id=run_id, step=0)
            assert archived == initial and again == images and tool('observe', run_id=run_id)[0]['step'] == 1
            branch, _ = tool('branch_create', run_id=run_id, step=1)
            assert tool('branch_verify', run_id=branch['run_id'])[0]['data_admission'] == 'not_admitted'
            summary = dict(protocol=info['protocolVersion'], tools=sorted(names), run_id=run_id,
                           cameras=dict(zip(initial['cameras'], sizes, strict=True)), action=first, branch=branch)
            proc.stdin.close()
            assert proc.wait(timeout=20) == 0
            (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(folder / 'summary.json')
        finally:
            if proc.poll() is None:
                proc.terminate()
