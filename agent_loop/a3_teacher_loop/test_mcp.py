"""Stdlib-only protocol checks; fail without mutating a real simulation."""
import base64
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from a3_teacher.mcp_server import Adapter, MAX_REQUEST, PNG_MAGIC, serve


def tiny_png():
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (PNG_MAGIC + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b'\0\x00\x80\xff')) + chunk(b'IEND', b''))


def rpc(method, params=None, *, ident=None):
    value = {'jsonrpc': '2.0', 'method': method}
    if ident is not None:
        value['id'] = ident
    if params is not None:
        value['params'] = params
    return json.dumps(value).encode() + b'\n'


def setup_wire():
    return (rpc('initialize', {'protocolVersion': '2025-11-25', 'clientInfo': {'name': 'test', 'version': '0'},
                              'capabilities': {}}, ident=1) + rpc('notifications/initialized'))


def call(name, arguments, ident):
    return rpc('tools/call', {'name': name, 'arguments': arguments}, ident=ident)


class FakeService:
    def __init__(self, images):
        self.images = images
        self.calls = []
        self.closed = False

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if arguments.get('run_id') == 'unknown':
            raise ValueError('Run not found.')
        return ({'ok': True, 'step': 0, 'cameras': ['front', 'left_wrist', 'right_wrist']}, self.images if name == 'observe' else [])

    def close(self):
        self.closed = True


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'runs'
        self.root.mkdir()
        self.png = tiny_png()
        self.images = [self.root / f'{i}.png' for i in range(3)]
        for path in self.images:
            path.write_bytes(self.png)
        self.service = FakeService(self.images)
        self.opened = 0

    def exchange(self, data, preview=False):
        def create():
            self.opened += 1
            return self.service
        buf = io.BytesIO()
        serve(Adapter(create, self.root, preview_only=preview), io.BytesIO(data), buf)
        return [json.loads(line) for line in buf.getvalue().splitlines()]

    def test_fallback_does_not_open_service(self):
        rows = self.exchange(rpc('server/discover', {'supportedVersions': ['2026-07-28']}, ident='probe') + rpc('ping', ident=2))
        self.assertEqual(rows[0]['error']['code'], -32601)
        self.assertEqual(rows[1]['result'], {})
        self.assertEqual(self.opened, 0)

    def test_initialized_lifecycle_and_preview_listing(self):
        rows = self.exchange(rpc('tools/list', ident=0) + setup_wire() + rpc('tools/list', ident=2), preview=True)
        self.assertEqual([r['id'] for r in rows], [0, 1, 2])
        self.assertEqual(rows[0]['error']['code'], -32002)
        self.assertEqual(rows[1]['result']['protocolVersion'], '2025-11-25')
        self.assertEqual(set(t['name'] for t in rows[2]['result']['tools']), {
            'doctor', 'session_open', 'session_status', 'observe', 'inspect', 'read_trace',
            'action_status', 'archive_list', 'archive_summary', 'archive_view',
            'archive_zoom', 'archive_actions', 'diagnosis_check'})
        self.assertEqual(self.opened, 0)

    def test_images_are_native_mcp_blocks_and_close_on_eof(self):
        rows = self.exchange(setup_wire() + call('doctor', {}, 2) + call('observe', {'run_id': 'r1'}, 3))
        observation = rows[-1]['result']
        self.assertFalse(observation['isError'])
        self.assertEqual(json.loads(observation['content'][0]['text'])['step'], 0)
        self.assertEqual(len(observation['content']), 4)
        for block in observation['content'][1:]:
            self.assertEqual(block['type'], 'image')
            self.assertEqual(block['mimeType'], 'image/png')
            self.assertEqual(base64.b64decode(block['data'], validate=True), self.png)
        self.assertEqual(self.service.calls, [('doctor', {}), ('observe', {'run_id': 'r1'})])
        self.assertTrue(self.service.closed)
        self.assertEqual(self.opened, 1)

    def test_preview_rejects_forced_action_call(self):
        result = self.exchange(setup_wire() + call('act_submit', {'run_id': 'r1', 'action_id': 'a1', 'expected_step': 0, 'gripper': 'open'}, 2), preview=True)[-1]['result']
        self.assertTrue(result['isError'])
        self.assertEqual(self.opened, 0)

    def test_argument_and_json_errors_do_not_dispatch(self):
        args = {'run_id': 'r1', 'action_id': 'a1', 'expected_step': 0}
        rows = self.exchange(setup_wire() + b'{bad}\n' + b'x' * MAX_REQUEST + b'\n'
                             + call('act_submit', {**args, 'joint': 1}, 2)
                             + call('act_submit', {**args, 'joint': 0, 'delta_rad': 0.02, 'gripper': 'open'}, 3)
                             + call('act_submit', {**args, 'joint': True, 'delta_rad': 0.1}, 4)
                             + call('observe', {'run_id': 'r1', 'file_path': 'not_allowed'}, 5))
        self.assertEqual([row['error']['code'] for row in rows[1:3]], [-32700, -32700])
        self.assertTrue(all(row['result']['isError'] for row in rows[3:]))
        self.assertEqual(self.service.calls, [])

    def test_action_shape_dispatches(self):
        args = {'run_id': 'r1', 'action_id': 'a1', 'expected_step': 0, 'joint': 0, 'delta_rad': 0.02}
        result = self.exchange(setup_wire() + call('act_submit', args, 2))[-1]['result']
        self.assertFalse(result['isError'])
        self.assertEqual(self.service.calls, [('act_submit', args)])

    def test_image_gate_rejects_outside_root_and_no_partial_result(self):
        outside = self.root.parent / 'outside.png'
        outside.write_bytes(self.png)
        self.images[1] = outside
        result = self.exchange(setup_wire() + call('observe', {'run_id': 'r1'}, 2))[-1]['result']
        self.assertTrue(result['isError'])
        self.assertEqual([block['type'] for block in result['content']], ['text'])

    def test_service_failure_is_visible(self):
        result = self.exchange(setup_wire() + call('observe', {'run_id': 'unknown'}, 2))[-1]['result']
        self.assertTrue(result['isError'])
        self.assertEqual(result['content'][0]['text'], 'Run not found.')


if __name__ == '__main__':
    unittest.main()
