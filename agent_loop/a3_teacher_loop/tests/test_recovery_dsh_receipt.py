"""宿主轨迹交叉核对测试；模拟轨迹不等于真实宿主调用。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from a3_teacher.recovery_dsh_receipt import audit, wait_for_child
from types import SimpleNamespace
from a3_teacher.recovery_archive_vision import CASES, identity
from a3_teacher.recovery_subagent import Request


class DshReceiptTest(unittest.TestCase):
    def test_handoff_accepts_only_child_reference_and_never_reuses(self):
        request = SimpleNamespace(request_id='rid', payload={'identity': {'index': 1}})
        for reply in ({'request_id': 'rid', 'child': 'child'},
                      {'request_id': 'rid', 'child': 'child', 'raw_response': '{}'}):
            with self.subTest(reply=reply), TemporaryDirectory() as tmp:
                work = Path(tmp).resolve()
                (work/'host_child_1.json').write_text(json.dumps(reply), encoding='utf8')
                with patch('a3_teacher.recovery_dsh_receipt.audit', return_value={'host': 'fixture'}) as check:
                    if len(reply) > 2:
                        with self.assertRaisesRegex(ValueError, '交接编号'):
                            wait_for_child(work, request, 'parent', timeout=1)
                        check.assert_not_called()
                    else:
                        self.assertEqual(wait_for_child(work, request, 'parent', timeout=1), {'host':'fixture'})
                        check.assert_called_once_with(work, 'parent', 'child', request_name='host_request_1.json')
                    with self.assertRaises(FileExistsError):
                        wait_for_child(work, request, 'parent', timeout=1)

    def test_actual_reads_and_fixed_route(self):
        with TemporaryDirectory() as tmp:
            rid = '20261219_151500'
            work = Path(tmp, rid).resolve()
            work.mkdir()
            bound = identity(next(iter(CASES)), rid)
            req = Request(rid, 'archive_visual_diagnosis', {'rows': [{'step': 10, 'images': {'front': '0010_front.png'}},
                                                                  {'step': 11, 'images': {'front': '0011_front.png'}}]}, bound['case_id'])
            (work/'request.json').write_text(json.dumps(req.as_dict()), encoding='utf-8')
            diagnostic = dict(bound, assessment='insufficient_evidence', failure_phase='unknown',
                              viewed_steps=[10], evidence_steps=[10], explanation='遮挡',
                              first_error_step=None, first_visible_step=None, consequence_step=None,
                              near_step=None, far_step=None)
            route = {k: bound[k] for k in ('provider','model')}
            parent = [{'type': 'tool/call', 'time': 1, 'seq': 1, 'data': dict(name='subagent', callId='p',
                       arguments=json.dumps(dict(route, cwd=str(work), prompt=rid, name='visual', description='单案')))}]
            child = [dict(id='child', parentSession='parent', isSeeded=False, type='session'),
                     dict(type='subagent/descriptor', time=2, data=dict(agentProvider=route['provider'],
                          agentModel=route['model'], label='单案')), dict(type='request/header', data={'header': {'config': route}})]
            for n, (tool, path) in enumerate([('read','request.json'), ('read_image','0010_front.png')], start=3):
                child.extend([dict(type='tool/call', seq=n*2, data=dict(name=tool, callId=str(n))),
                              dict(type='tool/result', seq=n*2+1, data=dict(meta={'path': str(work/path)},
                                   message=dict(toolCallId=str(n), isError=False, content=[{'type':'image'}])))])
            content = {'type':'text','text':json.dumps(diagnostic)}
            child.extend([dict(type='assistant/message', data={'message': {'content': [content]}}),
                          dict(type='turn/end', time=1102, data={'reason': {'kind':'completed'}})])
            with patch('a3_teacher.recovery_dsh_receipt._events', side_effect=lambda _, sid: child if sid=='child' else parent):
                tested = audit(work, 'parent', 'child', session_root=tmp)
                self.assertEqual(tested['host_origin']['viewed_steps'], [10])
                self.assertEqual(tested['elapsed_seconds'], 1.1)
                content['text'] = json.dumps(diagnostic | dict(viewed_steps=[10,11]))
                with self.assertRaisesRegex(ValueError, '查看步'):
                    audit(work, 'parent', 'child', session_root=tmp)
                content['text'] = json.dumps(diagnostic)
                child[6]['data']['meta']['path'] = str(work.parent/'other_case.png')
                with self.assertRaisesRegex(ValueError, '未授权'):
                    audit(work, 'parent', 'child', session_root=tmp)
                route['model'] = 'other'
                with self.assertRaisesRegex(ValueError, '实际路由'):
                    audit(work, 'parent', 'child', session_root=tmp)
