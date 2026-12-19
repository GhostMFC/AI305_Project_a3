from collections import Counter
from decimal import Decimal
from pathlib import Path
import unittest

from a3_teacher.recovery_data import historical_rows
from a3_teacher.recovery_data.sampling import batches, corrections, old_queue, phases, WEIGHTS


class RecoverySamplingTest(unittest.TestCase):
    @staticmethod
    def rows():
        return [dict(parent_episode_id=p, branch_type=s, branch_step=b, recovery_end_step=b+60,
                     expert_suffix_length=120, legal_starts=71, labels=['normal']*71,
                     offset=p*1000+i*200) for p in range(3) for i, (s,b) in enumerate([('near',40),('far',5)])]

    def test_unique_balanced_recovery_and_no_crossing(self):
        rows = self.rows()
        result, tails, capacity = corrections(rows, 400)
        self.assertEqual((len(set(result)), len(tails), capacity), (66, 0, 66))
        self.assertTrue(all(i%200 <= 10 for i in result))
        self.assertEqual(result, corrections(rows[::-1], 400)[0])
        for i in range(1, len(result)+1):
            self.assertLessEqual(max(Counter(x//1000 for x in result[:i]).values())*3-i, 2)
        with self.assertRaises(ValueError):
            corrections(rows[:-1], 30)
        with self.assertRaises(ValueError):
            corrections(rows+rows[:1], 10)

    def test_single_approved_branch_gets_only_one_parent_quota(self):
        rows = self.rows()[:-1]
        rows[-1]['approval_id'] = 'approved'
        result, _, _ = corrections(rows, 30)
        self.assertEqual(Counter(i//1000 for i in result), {0:10,1:10,2:10})

    def test_ordinary_only_one_side(self):
        result, tails, _ = corrections(self.rows(), 1000, .25)
        self.assertLessEqual(len(tails), .25*len(result))
        self.assertTrue(tails and all(60 <= i%1000 <= 70 for i in tails))
        self.assertTrue(all(i%200 <= 10 for i in set(result)-tails))

    def test_cumulative_quota_and_short_batch(self):
        for ratio, new, expected in [('.8',20,13),('.9',10,14),('.8',3,16)]:
            plan = list(batches(range(100), list(range(1000,1000+new)), 100, Decimal(ratio)))
            self.assertEqual(len(plan[-1]),4)
            self.assertEqual(sum(i<100 for i in plan[0]),expected)
            self.assertEqual(sum(i>=1000 for b in plan for i in b),new)
        with self.assertRaises(ValueError):
            list(batches([], [], 16, Decimal('.8')))

    def test_mid_grasp_and_tail_anchor(self):
        grip = [.49]*40 + [.28]*100 + [.49]*5
        labels, anchor = phases(grip, 75)
        self.assertEqual((len(labels),labels[0],labels[-1],anchor),(21,'transport','place',True))
        self.assertEqual(phases(grip,43)[0][0],'lift')
        self.assertEqual(phases(grip,95),(['place'],True))
        with self.assertRaises(ValueError):
            phases(grip,96)

    def test_old_weight_and_boundary(self):
        row = dict(source_index=0,global_start=10,source_start=10,source_end=70,length=60,
                   profile='basic',task='2x10',source_path='x',legal_starts=11,
                   windows=[dict(stage='normal', legal_starts=[0,10],tail_anchor=False),
                            dict(stage='retreat',legal_starts=[10,11],tail_anchor=False)])
        m = dict(task_interleaving=dict(seed=1141919,stage_weights=list(WEIGHTS.values())),
                 source_offsets=[dict(path='x',source_index=0,frame_offset=0,frames=70)],selected_episodes=[row])
        queue = list(old_queue(m))
        self.assertEqual((len(queue),max(queue),queue.count(20)),(11,20,3))
        row['windows'][0]['legal_starts'][1] += 1
        with self.assertRaises(ValueError):
            list(old_queue(m))

    def test_real_npy_parent_alignment_and_right_arm(self):
        import json
        import tempfile
        import numpy as np
        from a3_teacher.recovery_data.views import CAMS, PARENT, TASK, raw_data
        with tempfile.TemporaryDirectory() as tmp:
            branch = Path(tmp)/'branch'
            branch.mkdir()
            record = dict(cut=1, L=50, steps=51, starts=1, replay=True, takeover=True,
                          export=True, chain_ok=True, success=True, safety=False, protected=False,
                          instruction=TASK, model=str(PARENT), seed=890012, parent=tmp)
            action = np.zeros((52,16))
            action[:,0] = np.arange(52)
            state = action*2
            np.savez(Path(tmp)/'steps.npz',state=state[:2],action=action[1:2])
            np.savez(branch/'physics.npz',state=state,last_action=action,safety=np.zeros(52))
            np.save(branch/'action.npy',action[2:])
            np.save(branch/'state.npy',state[1:-1])
            for c in CAMS:
                for folder, frames in ((Path(tmp),2),(branch,50)):
                    images = np.lib.format.open_memmap(folder/(c+'.npy'),mode='w+',dtype='uint8',
                                                       shape=(frames,256,256,3))
                    images[:2, :8] = 128
                    del images
            for task, count in (('2x5',10),('2x10',20)):
                for profile in ('basic','medium','advanced'):
                    record.update(task=task,cookies_in_target=count,profile=profile)
                    (branch/'receipt.json').write_text(json.dumps(record))
                    (Path(tmp)/'meta.json').write_text(json.dumps(record))
                    self.assertEqual(raw_data(branch)[1]['action'].shape,(50,8))
            np.save(branch/'action.npy',action[1:-1])
            with self.assertRaisesRegex(ValueError,'misaligned'):
                raw_data(branch)
            action[2,8] = .002
            np.savez(branch/'physics.npz',state=state,last_action=action,safety=np.zeros(52))
            with self.assertRaisesRegex(ValueError,'drifting'):
                raw_data(branch)

    def test_historical_candidates_no_scan(self):
        path = Path(__file__).resolve().parents[1]/'independent/20261218_231241/receipts.json'
        if not path.exists():
            self.skipTest('independent archive not bundled')
        rows = historical_rows(path)
        self.assertEqual(len(rows),6)
        self.assertEqual(sum(r['legal_starts'] for r in rows),3874)
        self.assertEqual(sum(r['recovery_end_step']-r['branch_step']-49 for r in rows),1260)
        self.assertTrue(all(r['approval_id'] is None for r in rows))
