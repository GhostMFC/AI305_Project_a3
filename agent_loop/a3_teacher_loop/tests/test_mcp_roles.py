import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.mcp_server import Adapter, validate


class MCPRoleTest(unittest.TestCase):
    def test_unbound_adapter_has_no_teleop(self):
        adapter = Adapter(lambda: None, Path('.'))
        self.assertFalse(any(name.startswith('teleop_') for name in adapter.names))

    def test_authorization_runs_before_service(self):
        class Policy:
            def tools_for_role(self):
                return {'archive_summary'}

            def authorize_tool(self, name, arguments):
                raise ValueError('wrong case')

        adapter = Adapter(lambda: self.fail('backend reached'), Path('.'), role_access=Policy())
        result = adapter.call_tool('archive_summary', {'archive': 'other'})
        self.assertTrue(result['isError'])
        self.assertIn('wrong case', result['content'][0]['text'])
        self.assertIsNone(adapter.archive)

    def test_image_failure_does_not_confirm_evidence(self):
        class Archive:
            confirmed = False

            def call(self, name, args):
                return {'steps': [1]}, [Path('missing.png')]

            def confirm_delivery(self, payload):
                self.confirmed = True

        with tempfile.TemporaryDirectory() as root:
            adapter = Adapter(lambda: None, Path(root))
            adapter.archive = Archive()
            result = adapter.call_tool('archive_view', {'archive': 'one'})
            self.assertTrue(result['isError'])
            self.assertFalse(adapter.archive.confirmed)

    def test_translation_schema_rejects_nonfinite_or_wrong_length(self):
        args = dict(pair_id='one', track='A', action_id='move', expected_step=1200)
        validate('teleop_act_submit', dict(args, translation_mm=[1.0, 0, 0]))
        for translation in ([1, 2], [float('nan'), 0, 0], ['1', 0, 0]):
            with self.assertRaises(ValueError):
                validate('teleop_act_submit', dict(args, translation_mm=translation))


if __name__ == '__main__':
    unittest.main()
