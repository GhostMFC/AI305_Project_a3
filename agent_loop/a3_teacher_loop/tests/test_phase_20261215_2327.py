import unittest
from collections import Counter
from a3_teacher.phase_config_20261215_2327 import phase_weights
from a3_teacher.phase_sampling_20261215_2327 import labels
from a3_teacher.replay_sampler import ReplayBatchSampler


class PhaseTest(unittest.TestCase):
    def test_boundaries(self):
        g = [1.] * 64 + [.28] * 120 + [.8] * 51
        stages = labels(g, 1)
        self.assertEqual(stages, ['normal']*32 + ['pick']*33 + ['lift']*20 + ['transport']*67 + ['place']*33 + ['retreat'])
        self.assertEqual(labels(g[:185], 1)[-1], 'place')

    def test_weights(self):
        self.assertEqual(list(phase_weights().values()), [1,3,2,2,3,1])
        for bad in (None, True, 0, float('inf'), -1, '3'):
            with self.assertRaises(ValueError):
                phase_weights(dict(phase_weights(),pick=bad))
        tags = {i: (i//40,'normal' if i%2 else 'pick') for i in range(80)}
        def batches(w):
            return ReplayBatchSampler(range(40),range(40,80),batch_size=8,old_ratio=.5,seed=5,phase_tags=tags,phase_weights=w)
        b = batches(phase_weights())
        ids = [x for batch in b for x in batch]
        self.assertEqual(Counter(tags[i] for i in ids), {(j,s):n for j in range(2) for s,n in [('normal',10),('pick',30)]})
        self.assertTrue(all(q.old==q.new==4 and sum(q.phase_counts.values())==8 for q in b.quotas))
        self.assertEqual(list(batches(None)), list(batches(dict.fromkeys(phase_weights(),1))))
