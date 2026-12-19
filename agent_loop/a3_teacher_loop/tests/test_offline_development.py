import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from a3_teacher.offline_development import (
    CAMERAS, _verify_snapshot, load_offline_policy, main as offline_main, prepare_plan, summarize,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = pq = None


def start(sample, episode, index):
    return {'sample_id': sample, 'episode': episode, 'index': index,
            'noise_seed': 1000 + sample, 'environment_seed': 26000 + episode}


def batch(row, sign, *, change=False):
    zero = [[0.0] * 8 for _ in range(50)]
    if change:
        for step in zero[25:]:
            step[7] = 0.5
    return {**row, 'target': zero, 'prediction': [
        [expected + err for expected, err in zip(step, [sign] * 4 + [2 * sign] * 3 + [0.25])]
        for step in zero]}


class OfflineDevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [start(0, 0, 2), start(1, 0, 52), start(2, 1, 110)]
        self.plan = {'schema_version': 1, 'kind': 'offline_development_plan', 'chunk_size': 50,
                     'task_text': 'dataset_original', 'sources': [{'path': '/test', 'starts': self.rows}]}

    def test_group_units_and_equal_episode_weight(self):
        result = summarize(self.plan, [batch(self.rows[0], 1), batch(self.rows[1], -1),
                                       batch(self.rows[2], 3, change=True)])
        self.assertEqual(result['sample_count'], 3)
        self.assertEqual(result['episode_count'], 2)
        group = result['metrics']['all']['shoulder_elbow']
        self.assertEqual(group['mae'], 2.0)
        self.assertAlmostEqual(group['rmse'], 5 ** 0.5)
        self.assertEqual(group['scalar_count'], 600)
        self.assertEqual(result['metrics']['first']['wrist']['mae'], 4.0)
        self.assertEqual(result['metrics']['all']['gripper']['unit'], 'gripper_command')
        gripper = result['metrics']['transition_window']['gripper']
        self.assertEqual((gripper['mae'], gripper['episode_count'], gripper['scalar_count']), (0.25, 1, 21))

    def test_missing_wrong_noise_and_nonfinite_rejected(self):
        record = batch(self.rows[0], 1)
        with self.assertRaisesRegex(ValueError, '不全'):
            summarize(self.plan, [record])
        with self.assertRaisesRegex(ValueError, '重复'):
            summarize(self.plan, [record, record])
        with self.assertRaisesRegex(ValueError, '噪声'):
            summarize(self.plan, [{**record, 'noise_seed': 5}])
        record['prediction'][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError, '有限'):
            summarize(self.plan, [record])


@unittest.skipUnless(pa, '需 PyArrow 读写模拟元数据')
class PreparePlanTests(unittest.TestCase):
    def test_freezes_starts_checks_split_and_detects_metadata_change(self):
        with TemporaryDirectory() as td:
            base = Path(td)
            training, heldout = base / 'train', base / 'heldout'
            training.mkdir()
            source = training / 'a3_episode_metadata.jsonl'
            source.write_text('{"seed": 50000}\n', encoding='utf-8')
            manifest = base / 'manifest.json'
            manifest.write_text(json.dumps({'schema_version': 1, 'manifest_id': 'fixture',
                'episodes': [{'source': 'train', 'stage': 'S1-A', 'path': str(training),
                              'episode_count': 1, 'frame_count': 100}]}), encoding='utf-8')
            meta = heldout / 'meta'
            folder = meta / 'episodes/chunk-000'
            folder.mkdir(parents=True)
            (meta / 'info.json').write_text(json.dumps({'total_episodes': 2, 'total_frames': 125, 'fps': 20,
                'features': {'action': {'shape': [8]}, 'observation.state': {'shape': [8]},
                             **{camera: {'dtype': 'video'} for camera in CAMERAS}}}), encoding='utf-8')
            pq.write_table(pa.table({'task': ['Fill the target box.']}), meta / 'tasks.parquet')
            pq.write_table(pa.table({'episode_index': [0, 1], 'dataset_from_index': [0, 100],
                'dataset_to_index': [100, 125]}), folder / 'file-000.parquet')
            sidecar = heldout / 'a3_episode_metadata.jsonl'
            sidecar.write_text('{"episode_index": 0, "seed": 26000}\n{"episode_index": 1, "seed": 26001}\n',
                               encoding='utf-8')
            plan = prepare_plan(manifest, [heldout], starts_per_episode=3)
            self.assertEqual([row['index'] for row in plan['sources'][0]['starts']], [0, 25, 50])
            self.assertEqual(plan['sources'][0]['short_episodes_skipped'], 1)
            _verify_snapshot(plan)
            sidecar.write_text('{"episode_index": 0, "seed": 22100}\n{"episode_index": 1, "seed": 50000}\n',
                               encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '变更'):
                _verify_snapshot(plan)
            with self.assertRaisesRegex(ValueError, '种子'):
                prepare_plan(manifest, [heldout])


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),
                     '需要 CPU Torch 和 safetensors')
class PredictCliTests(unittest.TestCase):
    def test_predict_cli_loads_marked_fp32_or_native_bf16_and_summarizes(self):
        import torch
        from safetensors.torch import save_model
        from a3_teacher.training_precision import weight_precision, write_precision_marker

        class FakeConfig:
            type = 'smolvla'
            load_vlm_weights = False
            device = 'cpu'
            use_amp = True
            num_steps = 25
            max_action_dim = 32
            action_delta_indices = list(range(50))

            @classmethod
            def from_pretrained(cls, _path):
                return cls()

        class FakePolicy(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                assert not config.load_vlm_weights
                self.config = config
                self.model = torch.nn.Module()
                self.model.vlm_with_expert = torch.nn.Module()
                self.model.vlm_with_expert.vlm = torch.nn.Linear(1, 1).bfloat16().requires_grad_(False)
                self.model.vlm_with_expert.lm_expert = torch.nn.Linear(1, 1).bfloat16()
                for name in ('state_proj', 'action_in_proj', 'action_out_proj',
                             'action_time_mlp_in', 'action_time_mlp_out'):
                    setattr(self.model, name, torch.nn.Linear(1, 1).bfloat16())

            def reset(self):
                pass

            def predict_action_chunk(self, batch, noise=None):
                base = noise[:, :, :8].float() * 0.01
                bias = self.model.action_out_proj.bias.float().view(1, 1, 1)
                return base + bias + batch['observation.state'].float().mean()

        cfg_mod = ModuleType('lerobot.configs.policies')
        cfg_mod.PreTrainedConfig = FakeConfig
        pol_mod = ModuleType('lerobot.policies.smolvla.modeling_smolvla')
        pol_mod.SmolVLAPolicy = FakePolicy
        bundle_mod = ModuleType('a3_dual_arm_sim.learning.checkpoint_bundle')
        bundle_mod.load_processors = lambda cfg, ckpt, ds, dev: (lambda obs: obs, lambda chunk: chunk)

        with TemporaryDirectory() as td:
            base = Path(td)
            plan_path = base / 'plan.json'
            starts = [start(0, 0, 2), start(1, 1, 10)]
            plan_data = {'schema_version': 1, 'kind': 'offline_development_plan', 'chunk_size': 50,
                         'task_text': 'dataset_original', 'sources': [{'path': str(base), 'starts': starts}]}
            plan_path.write_text(json.dumps(plan_data), encoding='utf-8')

            native_dir = base / 'native_bf16'
            native_dir.mkdir()
            (native_dir / 'config.json').write_text('{"type": "smolvla"}', encoding='utf-8')
            native_net = FakePolicy(FakeConfig())
            save_model(native_net, str(native_dir / 'model.safetensors'))

            fp32_dir = base / 'marked_fp32'
            fp32_dir.mkdir()
            (fp32_dir / 'config.json').write_text('{"type": "smolvla"}', encoding='utf-8')
            fp32_net = FakePolicy(FakeConfig()).float()
            fp32_net.model.vlm_with_expert.vlm.bfloat16()
            save_model(fp32_net, str(fp32_dir / 'model.safetensors'))
            write_precision_marker(fp32_dir, weight_precision(fp32_net))

            def fake_iter(_plan, _cfg):
                for row in starts:
                    sample = {cam: torch.zeros((3, 8, 8), dtype=torch.float32) for cam in CAMERAS}
                    sample['observation.state'] = torch.zeros((8,), dtype=torch.float32)
                    sample['action'] = torch.zeros((50, 8), dtype=torch.float32)
                    sample['task'] = 'Fill the target box.'
                    yield row, sample

            with patch.dict(sys.modules, {m.__name__: m for m in (cfg_mod, pol_mod, bundle_mod)}), \
                 patch('a3_teacher.offline_development._verify_snapshot'), \
                 patch('a3_teacher.offline_development.iter_observations', side_effect=fake_iter):
                _, _, _, native_info = load_offline_policy(native_dir, device='cpu')
                self.assertEqual(native_info['precision']['mode'], 'native_safetensors')
                self.assertFalse(native_info['precision']['fp32_expert'])
                self.assertEqual(native_info['precision']['expert_projection_dtypes'], {'torch.bfloat16': 12})

                pred_out = base / 'fp32_preds.jsonl'
                meta_out = base / 'fp32_preds.meta.json'
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    offline_main(['predict', '--plan', str(plan_path), '--checkpoint', str(fp32_dir),
                                  '--device', 'cpu', '--num-steps', '25', '--output', str(pred_out),
                                  '--meta-output', str(meta_out)])
                receipt = json.loads(meta_out.read_text(encoding='utf-8'))
                self.assertTrue(receipt['precision']['fp32_expert'])
                self.assertEqual(receipt['precision']['autocast'], 'no')
                self.assertEqual(receipt['sample_count'], 2)

                summary_out = base / 'summary.json'
                offline_main(['summarize', '--plan', str(plan_path), '--predictions', str(pred_out),
                              '--output', str(summary_out)])
                summary_data = json.loads(summary_out.read_text(encoding='utf-8'))
                self.assertEqual(summary_data['sample_count'], 2)
                self.assertEqual(summary_data['episode_count'], 2)

                # 标记为 FP32 但磁盘实为 BF16 时必须拒绝加载。
                bad_dir = base / 'bad_fp32'
                bad_dir.mkdir()
                (bad_dir / 'config.json').write_text('{"type": "smolvla"}', encoding='utf-8')
                save_model(native_net, str(bad_dir / 'model.safetensors'))
                write_precision_marker(bad_dir, weight_precision(fp32_net))
                with self.assertRaisesRegex(ValueError, 'FP32'):
                    load_offline_policy(bad_dir, device='cpu')


if __name__ == '__main__':
    unittest.main()
