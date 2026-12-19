"""训练视图：链接原数据、替换统计量、逐位核对。"""
import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.training_view import build_training_view, verify_view


PARENT = {
    'action': {'mean': [1.0, 2.0], 'std': [0.1, 0.2]},
    'observation.state': {'mean': [3.0, 4.0], 'std': [0.3, 0.4]},
}


class TrainingViewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'dataset'
        (self.dataset / 'data' / 'chunk-000').mkdir(parents=True)
        (self.dataset / 'data' / 'chunk-000' / 'file-000.parquet').write_bytes(b'x')
        (self.dataset / 'meta').mkdir()
        stats = {
            'action': {'mean': [9.0, 9.0], 'std': [9.0, 9.0], 'count': [10],
                       'min': [0, 0], 'max': [1, 1]},
            'observation.state': {'mean': [8.0, 8.0], 'std': [8.0, 8.0], 'count': [10],
                                  'min': [0, 0], 'max': [1, 1]},
            'timestamp': {'mean': [0.0], 'std': [1.0]},
        }
        (self.dataset / 'meta' / 'stats.json').write_text(json.dumps(stats))
        (self.dataset / 'meta' / 'info.json').write_text('{"total_episodes":1}')
        (self.dataset / 'collection_summary.json').write_text('{}')

    def tearDown(self):
        self.temp.cleanup()

    def test_view_links_and_replaces_stats(self):
        view = self.root / 'view'
        report = build_training_view(self.dataset, view, PARENT)
        self.assertTrue(report['bitwise'])
        stats = json.loads((view / 'meta' / 'stats.json').read_text())
        self.assertEqual(stats['action']['mean'], [1.0, 2.0])
        self.assertEqual(stats['action']['count'], [10])       # 其余字段保持原样
        self.assertTrue((view / 'data' / 'chunk-000' / 'file-000.parquet').exists())
        self.assertTrue((view / 'meta' / 'info.json').exists())
        # 原数据集没有被改动。
        original = json.loads((self.dataset / 'meta' / 'stats.json').read_text())
        self.assertEqual(original['action']['mean'], [9.0, 9.0])

    def test_tampered_view_detected(self):
        view = self.root / 'view'
        build_training_view(self.dataset, view, PARENT)
        stats = json.loads((view / 'meta' / 'stats.json').read_text())
        stats['action']['mean'][0] = 1.5
        (view / 'meta' / 'stats.json').write_text(json.dumps(stats))
        report = verify_view(view, PARENT)
        self.assertFalse(report['bitwise'])
        self.assertFalse(report['features']['action']['mean'])


if __name__ == '__main__':
    unittest.main()
