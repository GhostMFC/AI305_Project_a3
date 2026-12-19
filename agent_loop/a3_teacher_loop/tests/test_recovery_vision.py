"""离线合成单案；不加载凭据或访问网络。"""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from a3_teacher import recovery_vision as vision
from a3_teacher.recovery_vision import points


def answer():
    return dict(assessment='suspected_anomaly', error_interval=[60, 61], first_visible_step=62,
                consequence_step=70, failure_phase='pick', front='偏离', left_wrist='夹指空',
                action_evidence='闭合', reason='早闭合', consequence='未提起', gaps='遮挡',
                confidence=.8, near_step=55, near_reason='触碰前')


def response(index):
    raw = {'focus_step': 60, 'reason': '核查触碰'} if index == 1 else answer()
    return dict(id=f'mock_{index}', model=vision.TEACHER_MODEL[1], choices=[dict(finish_reason='stop',
                message={'role': 'assistant', 'content': json.dumps(raw)})])


class Vision(unittest.TestCase):
    def test_semantics(self):
        steps = {'rows': [{'step': i} for i in range(55,71)]}
        vision.check(answer(), steps)
        for change in (dict(first_visible_step=60), dict(error_interval=[54,60]), dict(confidence=True),
                       dict(failure_phase='unknown'), dict(assessment='insufficient_evidence'),
                       dict(consequence_step=71), dict(near_step=61), dict(left_wrist='')):
            with self.assertRaises(ValueError):
                vision.check({**answer(), **change}, steps)

    def test_planning(self):
        safe = {k: dict(done=[], held=[1,2,3,4,5] if k > 51 else []) for k in range(2,61)}
        result = points.select(safe, {**answer(), 'failure_phase':'place'},
                               [i//50 for i in range(80)], [i//50*50 for i in range(80)])
        self.assertEqual((result['near']['step'], result['far']['step']), (55,5))
        self.assertTrue(result['far']['covers_error_chunk'])
        self.assertEqual(result['error_chunk'], 1)

    def test_local_no_retry(self):
        for limit in (0, True, 4):
            with self.assertRaises(ValueError):
                vision._budget(limit)
        with tempfile.TemporaryDirectory() as folder, patch.object(vision.role_client, 'load_route',
                return_value=('https://example.invalid','never-expose-this')), patch.object(
                vision.role_client, 'post_json', side_effect=RuntimeError('never-expose-this')) as post:
            identity = dict(session_id='s', case_id='c', index=1)
            packet = dict(question='?', pages=[dict(steps=[2], png='iVBORw0KGgo=')], rows=[dict(step=2)])
            receipt = vision._call(Path(folder), identity, packet)
            self.assertEqual(post.call_count, 1)
            self.assertEqual(receipt['requests'], 1)
            self.assertNotIn('never-expose-this', json.dumps(receipt))
            self.assertEqual(receipt['status'], 'error')

    def test_wrong_model_and_tool_rejected(self):
        identity = dict(case_id='a', session_id='s', index=1)
        receipt = dict(identity, status='ok', requests=1, time='2026-12-19T00:00:00+00:00',
                       elapsed_seconds=1, usage=None, cost=None, tools=[], response=response(2))
        receipt['response']['model'] = 'other'
        with self.assertRaises(ValueError):
            vision._answer(receipt, identity)
        receipt['response'] = response(2)
        receipt['response']['choices'][0]['message']['tool_calls'] = [{'name': 'read_file'}]
        with self.assertRaises(ValueError):
            vision._answer(receipt, identity)
        receipt['response'] = response(2)
        with self.assertRaises(ValueError):
            vision._answer(receipt, dict(identity, case_id='b'))

    def test_bridge_and_revalidation(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent, remote, local = (root/k for k in ('archive', 'session', 'local'))
            for path in parent, remote, local:
                path.mkdir()
            n = 100
            first = dict(c=64, r=78, end=99, held=[], touch=58)
            anomaly = dict(status='anomaly', first=first, rounds=[first], done=[], task='2x5', seed=7, steps=n)
            vision._save(parent/'meta.json', dict(task='2x5', seed=7, steps=n, model='student', profile='basic'))
            np.savez(parent/'steps.npz', action=np.zeros((n,16)), state=np.zeros((n,16)),
                     chunk=np.arange(n)//50, chunk_start=np.arange(n)//50*50,
                     cookie_pos=np.full((n,10,3), 123456789))
            for camera in vision.evidence.CAMERAS:
                rgb = np.zeros((n,256,256,3), dtype='uint8')
                rgb[:,:,0] = 255
                np.save(parent/(camera+'.npy'), rgb)
            # 同一进程内对接两端，替代传输和模型，仍走真实图像编码与审计。
            class Wire(io.StringIO):
                def flush(self):
                    message = json.loads(self.getvalue().splitlines()[-1])
                    if message['op'] == 'ask':
                        packet = message['packet']
                        self.receipt = vision._call(local, message['identity'], packet)
                def readline(self):
                    return json.dumps(self.receipt)+'\n'
            wire = Wire()
            safe = {t: dict(done=[], held=[], screen={'ok':True}) for t in range(2,58)}
            with patch('sys.stdin', wire), patch('sys.stdout', wire), patch.object(vision, 'candidates', return_value=safe), patch.object(
                    vision.role_client, 'load_route', return_value=('https://example.invalid', 'secret-never-export')), patch.object(
                    vision.role_client, 'post_json', side_effect=[response(1),response(2)]) as post:
                result = vision.serve(parent, anomaly, remote, 3)
                self.assertTrue(result['approved'], result)
                self.assertEqual(result, vision.validate(parent, anomaly, remote))
                self.assertEqual(result['requests'], 2)
                self.assertEqual(post.call_count, 2)
                self.assertNotIn('123456789', wire.getvalue())
                self.assertNotIn('secret-never-export', wire.getvalue())
                self.assertNotIn('tools', post.call_args.args[1])
                other = root/'client'
                other.mkdir()
                # 新宿主桥只接受子 Agent 原文与固定身份；旧回执仍可只读复核。
                pending = SimpleNamespace(stdout=io.StringIO(wire.getvalue()), stdin=io.StringIO())
                legacy_result = dict(result, approved=False, requests=0, status='unavailable')
                messages = wire.getvalue().splitlines()
                pending.stdout = io.StringIO(messages[0] + '\n' + json.dumps(dict(op='result', result=legacy_result))+'\n')
                self.assertEqual(vision.client(pending, other, 3), legacy_result)
                self.assertEqual(json.loads(pending.stdin.getvalue())['status'], 'unavailable')
                host = root/'host'
                host.mkdir()
                packet = json.loads(messages[0])['packet']
                identity = json.loads(messages[0])['identity']
                def trusted(r):
                    steps = r.payload['pages'][0]['steps']
                    return dict(status='ok', request_id=r.request_id, identity=identity, agent='test-fixture',
                                raw_response=json.dumps(dict(focus_step=60, identity=identity, request_id=r.request_id,
                                                             viewed_steps=steps)),
                                host_origin=dict(parent='fixture', child='fixture', dispatch_call_id='fixture',
                                                 viewed_steps=steps, reads=[dict(tool='read', file='host_request_1.json'),
                                                     dict(tool='read_image', file=r.payload['pages'][0]['png'])]))
                self.assertEqual(vision._host_call(host, identity, packet, trusted)['status'], 'ok')
                rejected = root/'bad-host'
                rejected.mkdir()
                self.assertEqual(vision._host_call(rejected, identity, packet,
                    lambda r: trusted(r) | {'host_origin': {}})['status'], 'error')
                (remote/'result.json').write_text('{}')
                with self.assertRaises(ValueError):
                    vision.validate(parent, anomaly, remote)
