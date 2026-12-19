"""MCP 档案工具的协议层检查：工具可见、只读调用、图像路径受控。"""
import io
import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.mcp_server import Adapter, serve

try:
    from test_archive import make_row, write_archive
except ImportError:  # 从项目根目录按包方式运行时
    from tests.test_archive import make_row, write_archive


def rpc(method, params=None, ident=None):
    value = {'jsonrpc': '2.0', 'method': method}
    if ident is not None:
        value['id'] = ident
    if params is not None:
        value['params'] = params
    return json.dumps(value).encode() + b'\n'


class MCPArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.archives = self.root / 'archives'
        write_archive(self.archives / 'exam' / 'seed_1',
                      [make_row(step) for step in range(10)])
        self.output = self.root / 'runs'
        self.output.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def exchange(self, *calls):
        data = (rpc('initialize', {'protocolVersion': '2025-11-25',
                                   'clientInfo': {'name': 'test', 'version': '0'},
                                   'capabilities': {}}, ident=1)
                + rpc('notifications/initialized')
                + b''.join(calls))
        buf = io.BytesIO()
        adapter = Adapter(lambda: None, self.output, archive_root=self.archives)
        serve(adapter, io.BytesIO(data), buf)
        return [json.loads(line) for line in buf.getvalue().splitlines()]

    def test_tools_visible_and_list_works(self):
        rows = self.exchange(rpc('tools/list', {}, ident=2),
                             rpc('tools/call', {'name': 'archive_list', 'arguments': {}}, ident=3))
        names = [tool['name'] for tool in rows[1]['result']['tools']]
        self.assertIn('archive_view', names)
        payload = json.loads(rows[2]['result']['content'][0]['text'])
        self.assertEqual(len(payload['archives']), 1)

    def test_missing_archive_root_reports_error(self):
        buf = io.BytesIO()
        data = (rpc('initialize', {'protocolVersion': '2025-11-25',
                                   'clientInfo': {'name': 'test', 'version': '0'},
                                   'capabilities': {}}, ident=1)
                + rpc('notifications/initialized')
                + rpc('tools/call', {'name': 'archive_list', 'arguments': {}}, ident=2))
        serve(Adapter(lambda: None, self.output), io.BytesIO(data), buf)
        rows = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertTrue(rows[1]['result']['isError'])

    def test_diagnosis_cannot_claim_unreturned_frames(self):
        proposal = {'assessment': 'no_anomaly_observed', 'evidence_steps': [1],
                    'explanation': 'No anomaly.'}
        rows = self.exchange(rpc('tools/call', {
            'name': 'diagnosis_check', 'arguments': {
                'archive': 'exam/seed_1', 'proposal': json.dumps(proposal),
                'viewed_steps': [1]}}, ident=2))
        self.assertTrue(rows[1]['result']['isError'])


if __name__ == '__main__':
    unittest.main()
