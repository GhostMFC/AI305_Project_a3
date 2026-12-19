"""按 capture 动作前/末状态格式合成 CPU 用例，不冒充历史录像回放。"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from a3_teacher.recovery_sim.detection import detect


class Trace:
    def __init__(self, n=100, task='2x10'):
        self.n, self.task = n, task
        self.action = np.ones((n, 16))
        self.data = d = dict(in_box=np.zeros((n+1, 20), bool), cookie_pos=np.zeros((n+1, 20, 3)),
                             cookie_quat=np.zeros((n+1, 20, 4)), finger=np.zeros((n+1, 2, 20), bool),
                             box_contact=np.zeros((n+1, 20), bool), grip_box=np.zeros(n+1, bool),
                             box_pos=np.zeros((n+1, 3)), box_quat=np.zeros((n+1, 4)),
                             hold=np.zeros(n+1, int), safety=np.zeros(n+1, bool))
        d['cookie_quat'][..., 0] = d['box_quat'][:, 0] = 1
        d['box_pos'][:, 0] = .2

    def grasp(self, c=10, r=60, touch=8, lift=20, transport=35, hit=55, first=0, count=5, new=5):
        d = self.data
        self.action[c:r, 7] = .365
        self.action[c, 7] = .36
        if r is not None:
            self.action[r, 7] = .37
        d['finger'][touch:c, 0, first] = True
        if count:
            ids = slice(first, first+count)
            d['finger'][c:hit, 0, first] = d['finger'][c:hit, 1, first+count-1] = True
            d['cookie_pos'][lift:hit, ids, 2] = .12
            d['cookie_pos'][transport:, ids, 0] = .2
            d['box_contact'][hit:, ids] = True
            d['in_box'][hit:, first:first+new] = True
        return self

    def run(self, success=False, columns=None):
        d, n = self.data, self.n
        d['contact'] = d['finger'].any(1)
        cap = 5 if self.task == '2x5' else 10
        total = d['in_box'].sum(1)
        d['columns'] = np.stack([np.minimum(total, cap), np.maximum(total-cap, 0)], 1)
        if columns:
            d['columns'][-5:] = columns
        terminal = np.zeros(n, bool)
        if success:
            terminal[-1] = True
            d['hold'][-5:] = np.arange(1, 6)
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            (parent/'meta.json').write_text(json.dumps(dict(task=self.task, seed=7, steps=n,
                                                          score=dict(success=success))), encoding='utf8')
            np.savez(parent/'after.npz', **{k: v[-1] for k, v in d.items()})
            np.savez(parent/'steps.npz', action=self.action, in_box_after=d['in_box'][1:],
                     success_after=terminal, term=terminal, **{k: v[:-1] for k, v in d.items()})
            result = detect(parent)
            json.dumps(result, allow_nan=False)
            return result


class Detection(unittest.TestCase):
    def test_six_lifted_five_delivered(self):
        # 83124100 的时序：短开三步后继续夹紧，第一次接触仍在 294。
        t = Trace(848).grasp(62, 221, 52, 113, 162, 218)
        t.grasp(329, 351, 294, first=5, count=0).grasp(354, 546, 352, 444, 485, 530, 5, 6)
        t.grasp(645, 827, 600, first=10, count=0)
        result = t.run()
        row = result['first']
        self.assertEqual((row['kind'], row['c'], row['touch'], row['r']), ('over_grasp', 329, 294, 546))
        self.assertEqual((row['net'], row['jump'], row['end'], row['cols']), (5, 0, 567, [10, 0]))
        self.assertEqual(row['held'], list(range(5, 11)))
        self.assertEqual(row['new'], list(range(5, 10)))
        self.assertEqual(result['done'], list(range(5)))

    def test_official_success_without_release(self):
        # 83124101 成功对照在第二次抬升后直接终止。
        t = Trace(428, '2x5').grasp(65, 186, 38, 100, 130, 183)
        t.grasp(295, None, 289, 329, 360, 424, 5)
        self.assertEqual(t.run()['status'], 'unknown')
        result = t.run(True)
        self.assertEqual(result['status'], 'success')
        self.assertTrue(result['rounds'][-1]['early_success'])
        self.assertIsNone(result['rounds'][-1]['r'])

    def test_empty_grasp_after_one_or_two_batches(self):
        for second in (False, True):
            t = Trace(778 if second else 473).grasp(62, 225, 37, 114, 163, 221)
            if second:
                t.grasp(322, 484, 314, 375, 423, 480, 5).grasp(583, 757, 555, first=10, count=0)
            else:
                t.grasp(328, 452, 302, first=5, count=0)
            row = t.run()['first']
            self.assertEqual((row['kind'], row['touch']), ('empty_grasp', 555 if second else 302))

    def test_threshold_noise_and_short_window(self):
        t = Trace().grasp(count=0)
        t.action[1:7:2, 7] = .35
        self.assertEqual(t.run()['reason'], 'empty_grasp')
        self.assertEqual(Trace(80).grasp(count=0).run()['status'], 'unknown')
        self.assertEqual(Trace(81).grasp(count=0).run()['reason'], 'empty_grasp')
        self.assertEqual(Trace().grasp(count=4, new=4).run()['reason'], 'under_grasp')
        self.assertEqual(Trace(600).run()['reason'], 'stall')
        self.assertEqual(Trace(510).grasp(r=None, count=0).run()['reason'], 'no_release')

    def test_delivery_checks(self):
        self.assertEqual(Trace(81).grasp().run(columns=[4, 1])['reason'], 'wrong_column')
        t = Trace().grasp()
        t.data['in_box'][80, 0] = False
        self.assertEqual(t.run()['reason'], 'unstable')
        t = Trace().grasp()
        t.data['in_box'][90:, 0] = False
        t.data['finger'][89, 0, 0] = True
        self.assertEqual(t.run()['reason'], 'retreat_knock')
        t = Trace().grasp()
        t.data['in_box'][55:, 0] = False
        t.data['in_box'][55:, 6] = True
        self.assertEqual(t.run()['reason'], 'id_mismatch')
        t = Trace().grasp()
        t.data['finger'][:] = False
        self.assertEqual(t.run()['status'], 'unknown')

    def test_phase_evidence(self):
        for step, phase in [(30, 'lift'), (40, 'transport')]:
            t = Trace().grasp(new=4)
            t.data['cookie_pos'][step:55, 4, 2] = 0
            self.assertEqual(t.run()['reason'], phase+'_slip')
        t = Trace().grasp(hit=90, new=0)
        self.assertEqual(t.run()['reason'], 'early_release')
        t = Trace().grasp(new=4)
        t.data['cookie_pos'][60:, 4, 0] = .3
        self.assertEqual(t.run()['reason'], 'misaligned')
        t = Trace().grasp()
        t.data['cookie_quat'][25:, 0] = [.707, .707, 0, 0]
        self.assertEqual(t.run()['reason'], 'toppled')
        t.data['grip_box'][12] = t.data['safety'][13] = True
        self.assertEqual(t.run()['reason'], 'collision')
