"""F1 的 CPU 权重文件、精度入口、分段曲线与回放行为。"""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from a3_teacher.contract import ContractError, validate_course_training
from a3_teacher.course_train import _FlatteningSampler, _full_horizon_optimizer, main
from a3_teacher.replay_sampler import ReplayBatchSampler
from a3_teacher.training_job import _training_argv
from a3_teacher.training_precision import (
    explicit_accelerator, install_requested_sdpa, load_fp32_policy, optimizer_precision, precision_marker,
    main as precision_main, scoped_fp32_loader, weight_precision, write_precision_marker,
)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),
                     '需要 CPU Torch 和 safetensors')
class PrecisionTest(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        nn = torch.nn

        class Policy(nn.Module):
            def __init__(self, config, **kwargs):
                super().__init__()
                assert not config.load_vlm_weights
                self.model = nn.Module()
                self.model.vlm_with_expert = nn.Module()
                self.model.vlm_with_expert.vlm = nn.Linear(1, 1).requires_grad_(False)
                self.model.vlm_with_expert.lm_expert = nn.Linear(1, 1).bfloat16()
                for name in ('state_proj', 'action_in_proj', 'action_out_proj',
                             'action_time_mlp_in', 'action_time_mlp_out'):
                    setattr(self.model, name, nn.Linear(1, 1).bfloat16())

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return 'legacy'

        self.cls = Policy
        self.cfg = SimpleNamespace(device='cpu', load_vlm_weights=False, use_amp=True)

    def test_strict_copy_preserves_fp32_and_backbone_dtype_on_reload(self):
        from safetensors.torch import save_model
        torch = self.torch
        source = self.cls(self.cfg).float()
        source.model.vlm_with_expert.vlm.bfloat16()
        with torch.no_grad():
            source.model.vlm_with_expert.lm_expert.weight.fill_(1.0003)
            source.model.action_out_proj.bias.fill_(0.12345)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            save_model(source, str(folder / 'model.safetensors'))
            write_precision_marker(folder, weight_precision(source))
            self.assertTrue(precision_marker(folder)['fp32_expert'])
            original_loader = self.cls.from_pretrained
            with scoped_fp32_loader(self.cls, folder, mode='eval', on_load=lambda _: None, require_fp32=True):
                self.assertEqual(self.cls.from_pretrained('legacy', config=self.cfg), 'legacy')
                loaded = self.cls.from_pretrained(folder, config=self.cfg)
                self.assertFalse(self.cfg.use_amp)
            self.assertEqual(self.cls.from_pretrained, original_loader)
            for name, target in loaded.state_dict().items():
                original = source.state_dict()[name]
                self.assertEqual(target.dtype, original.dtype, name)
                torch.testing.assert_close(target, original, rtol=0, atol=0)
            self.assertEqual(weight_precision(loaded)['frozen_backbone_dtypes'], {'torch.bfloat16': 2})

    def test_adam_moments_need_real_float32_state(self):
        torch = self.torch
        p = torch.nn.Parameter(torch.ones(2))
        optimizer = torch.optim.AdamW([p])
        with self.assertRaisesRegex(RuntimeError, '尚无'):
            optimizer_precision(optimizer)
        p.grad = torch.tensor([0.1, 0.2])
        optimizer.step()
        self.assertEqual(optimizer_precision(optimizer)['exp_avg_sq'], {'torch.float32': 1})
        optimizer.state[p]['exp_avg_sq'] = optimizer.state[p]['exp_avg_sq'].bfloat16()
        with self.assertRaisesRegex(RuntimeError, 'FP32'):
            optimizer_precision(optimizer)

    def test_legacy_weights_can_initialize_but_cannot_resume_and_keys_are_strict(self):
        from safetensors.torch import save_file, save_model
        source = self.cls(self.cfg)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            weights = str(folder / 'model.safetensors')
            save_model(source, weights)
            loaded = load_fp32_policy(self.cls, folder, config=self.cfg)
            self.assertEqual(weight_precision(loaded)['trainable_dtypes'], {'torch.float32': 12})
            with self.assertRaisesRegex(ValueError, 'FP32'):
                load_fp32_policy(self.cls, folder, config=self.cfg, require_fp32=True)
            state = dict(source.state_dict())
            state.pop('model.state_proj.bias')
            save_file(state, weights)
            with self.assertRaisesRegex(RuntimeError, 'state_proj.bias'):
                load_fp32_policy(self.cls, folder, config=self.cfg)

    def test_marked_eval_entry_uses_scoped_strict_loader_and_emits_evidence(self):
        from safetensors.torch import save_model
        source = self.cls(self.cfg).float()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            save_model(source, str(folder / 'model.safetensors'))
            write_precision_marker(folder, weight_precision(source))
            policy_module = ModuleType('lerobot.policies.smolvla.modeling_smolvla')
            policy_module.SmolVLAPolicy = self.cls
            benchmark = ModuleType('a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli')

            def benchmark_main():
                self.assertEqual(sys.argv[1:], ['--workers', '1'])
                self.cls.from_pretrained(folder, config=self.cfg)
                return 0
            benchmark.main = benchmark_main
            with patch.dict(sys.modules, {m.__name__: m for m in (policy_module, benchmark)}):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(precision_main(['--checkpoint', temp, '--', '--workers', '1']), 0)
                self.assertIn('"autocast": "no"', stdout.getvalue())
                benchmark.main = lambda: 0  # 模拟官方入口未调用 FP32 加载器。
                with self.assertRaisesRegex(RuntimeError, 'FP32'):
                    precision_main(['--checkpoint', temp, '--', '--workers', '1'])

    def test_accelerator_observes_real_cpu_context_and_rejects_silent_fallback(self):
        torch = self.torch
        def factory(*, mixed_precision, cpu):
            return SimpleNamespace(mixed_precision=mixed_precision, device=torch.device('cpu'),
                                   num_processes=1, autocast=lambda: torch.autocast(
                                       'cpu', dtype=torch.bfloat16, enabled=mixed_precision == 'bf16'))
        for mode in ('no', 'bf16'):
            _, evidence = explicit_accelerator(factory, mode, cpu=True)
            self.assertEqual(evidence['autocast_enabled'], mode == 'bf16')
            self.assertEqual(evidence['actual'], mode)
        def broken(**kwargs):
            result = factory(**kwargs)
            result.autocast = contextlib.nullcontext
            return result
        with self.assertRaisesRegex(RuntimeError, 'autocast'):
            explicit_accelerator(broken, 'bf16', cpu=True)


class F1ContractTest(unittest.TestCase):
    def recipe(self):
        return {'stage': 'S1-B', 'node_id': 'node', 'data_manifest': 'manifest.json',
                'budget': {'wall_hours': 8}, 'training': {
                    'steps': 2500, 'batch_size': 16, 'seed': 17, 'lr': 5e-5,
                    'warmup_steps': 500, 'decay_steps': 20000, 'decay_lr': 5e-6,
                    'replay_ratio': 0.5, 'initial_checkpoint': 'parent'}}

    def test_only_opt_in_values_change_argv_and_parser(self):
        contract = self.recipe()
        self.assertEqual(validate_course_training(contract), contract)
        args = dict(manifest='manifest.json', checkpoint='parent', output=Path('root/ck/node/job'))
        old_argv = _training_argv(contract, **args)
        contract['training'].update(fp32_expert=True, accelerator_mixed_precision='bf16',
                                    save_freq=2500, replay_shuffle='partition_frame')
        validate_course_training(contract)
        cmd = _training_argv(contract, **args, resume_step=2500)
        self.assertEqual(cmd[:len(old_argv)], old_argv)
        with patch('a3_teacher.course_train.run_training', return_value={}) as train:
            with contextlib.redirect_stdout(io.StringIO()):
                main(cmd[3:])
        self.assertTrue(train.call_args.kwargs['fp32_expert'])
        self.assertEqual(train.call_args.kwargs['save_freq'], 2500)
        self.assertEqual(train.call_args.kwargs['accelerator_mixed_precision'], 'bf16')
        self.assertEqual(train.call_args.kwargs['replay_shuffle'], 'partition_frame')
        self.assertEqual(train.call_args.kwargs['resume_step'], 2500)
        for changes in ({'fp32_expert': True}, {'fp32_expert': 'true'}, {'save_freq': True},
                        {'accelerator_mixed_precision': 'fp16'}, {'replay_shuffle': 'globally'}):
            contract = self.recipe()
            contract['training'].update(changes)
            with self.assertRaises(ContractError):
                validate_course_training(contract)

    def test_horizon_not_shortened_by_initial_or_resumed_stop(self):
        # 对拍实际 LeRobot 工厂所见的步数参数及冻结配置逻辑。
        class Cosine:
            num_decay_steps, num_warmup_steps, peak_lr, decay_lr = 20000, 500, 5e-5, 5e-6
        schedulers = ModuleType('lerobot.optim.schedulers')
        schedulers.CosineDecayWithWarmupSchedulerConfig = Cosine
        with patch.dict(sys.modules, {schedulers.__name__: schedulers}):
            for stop in (100, 2500, 5000, 20000, 22500):
                cfg = SimpleNamespace(steps=stop, scheduler=Cosine(), optimizer=SimpleNamespace(lr=5e-5))
                effective = _full_horizon_optimizer(lambda wired, _: wired.steps, cfg, None, 20000,
                                                    warmup_steps=500, decay_lr=5e-6, lr=5e-5)
                self.assertEqual(effective, max(stop, 20000))
                self.assertEqual(cfg.steps, stop)
            with self.assertRaisesRegex(ValueError, 'scheduler'):
                _full_horizon_optimizer(lambda *_: None, cfg, None, 20000,
                                        warmup_steps=1, decay_lr=5e-6, lr=5e-5)

    def test_partition_frame_shuffle_keeps_quota_tail_and_resume(self):
        old, new = list(range(7)), list(range(10, 16))
        def flat(mode, resume=0):
            return _FlatteningSampler(ReplayBatchSampler(old, new, batch_size=4, old_ratio=.5,
                                                         seed=17, drop_last=False,
                                                         episode_boundaries=[0, 10], replay_shuffle=mode),
                                      resume_step=resume)
        legacy, shuffled = flat('episode_block'), flat('partition_frame')
        first_legacy, first_shuffled = list(legacy), list(shuffled)
        self.assertNotEqual(first_legacy, first_shuffled)
        self.assertEqual(set(first_shuffled) - set(old + new), set())
        self.assertEqual(legacy.sampler.quotas, shuffled.sampler.quotas)
        second = list(shuffled)
        self.assertEqual(list(flat('partition_frame', resume=5)), second[4:])

    def test_requested_sdpa_rejects_failed_installer_and_restores_original(self):
        class Model:
            def get_attention_interface(self):
                return 'eager'
        original = Model.get_attention_interface
        attention = ModuleType('a3_dual_arm_sim.learning.smolvla_attention')
        experts = ModuleType('lerobot.policies.smolvla.smolvlm_with_expert')
        experts.SmolVLMWithExpertModel = Model
        with patch.dict(sys.modules, {m.__name__: m for m in (attention, experts)}):
            for failed in (False, True):
                attention.install_sdpa_attention = lambda: failed
                with self.assertRaisesRegex(RuntimeError, 'SDPA'):
                    with install_requested_sdpa():
                        self.fail('should not reach the trainer')
            def install():
                Model.get_attention_interface = lambda self: 'SDPA'
                return True
            attention.install_sdpa_attention = install
            with install_requested_sdpa():
                self.assertEqual(Model().get_attention_interface(), 'SDPA')
        self.assertIs(Model.get_attention_interface, original)
