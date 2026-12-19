"""课程作业合同的必要字段和冻结参数。"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.contract import ContractError, validate_course_training
from a3_teacher.contract import build_contract, create_contract, load_contract, model_registry


class CourseContractTest(unittest.TestCase):
    def setUp(self):
        self.contract = {
            'stage': 'S2', 'node_id': 'node', 'data_manifest': 'manifest.json',
            'budget': {'wall_hours': 8},
            'training': {'steps': 1000, 'batch_size': 32, 'decay_steps': 10000,
                         'warmup_steps': 500, 'seed': 1000, 'lr': 5e-5,
                         'decay_lr': 5e-6, 'replay_ratio': .5,
                         'initial_checkpoint': 'parent'},
        }

    def test_stage_ratios(self):
        for stage, ratios in [('S1-A', [0]), ('S1-B', [.5, .65]),
                              ('S2', [.5, .65]), ('S3', [.5, .65]),
                              ('S4', [.8, .9])]:
            for ratio in ratios:
                self.contract['stage'] = stage
                self.contract['training']['replay_ratio'] = ratio
                validate_course_training(self.contract)
        self.contract['training']['replay_ratio'] = .5
        with self.assertRaises(ContractError):
            validate_course_training(self.contract)

    def test_missing_and_nonfinite_parameters(self):
        for key in ('steps', 'seed', 'decay_steps', 'initial_checkpoint'):
            contract = copy.deepcopy(self.contract)
            del contract['training'][key]
            with self.assertRaises(ContractError):
                validate_course_training(contract)
        for value in (float('nan'), float('inf'), 0, -1, True):
            self.contract['budget']['wall_hours'] = value
            with self.assertRaises(ContractError):
                validate_course_training(self.contract)

    def test_engineering_scope_cannot_expand_training_or_evaluation(self):
        self.contract['stage'] = 'S1-A'
        self.contract['training'].update(steps=100, interval_steps=50, save_freq=50, replay_ratio=0,
                                        fp32_expert=True, accelerator_mixed_precision='bf16',
                                        replay_shuffle='episode_block')
        self.contract['engineering_scope'] = {
            'official': False, 'total_updates': 100,
            'evaluation_episodes': 1, 'evaluation_max_steps': 50}
        validate_course_training(self.contract)
        for field, value in [('official', True), ('total_updates', 200),
                             ('evaluation_episodes', 40), ('evaluation_max_steps', 6000)]:
            changed = copy.deepcopy(self.contract)
            changed['engineering_scope'][field] = value
            with self.assertRaises(ContractError):
                validate_course_training(changed)
        self.contract['training']['interval_steps'] = 100
        with self.assertRaises(ContractError):
            validate_course_training(self.contract)

    def test_node_id_cannot_escape_output_directory(self):
        for value in ('../other', '..\\other', '.', '..'):
            self.contract['node_id'] = value
            with self.assertRaises(ContractError):
                validate_course_training(self.contract)

    def test_frozen_manifest_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text('{}', encoding='utf-8')
            manifest = root / 'manifest.json'
            manifest.write_text('{}', encoding='utf-8')
            contract = build_contract(purpose='course', parent_dir=model)
            contract.update(copy.deepcopy(self.contract))
            contract['data_manifest'] = str(manifest)
            contract['training']['initial_checkpoint'] = str(model)
            contract['budget'].update({'2x5': 6000, '2x10': 12000})
            path, _ = create_contract(root / 'contracts', contract)
            load_contract(path)
            original = (model / 'config.json').read_bytes()
            (model / 'config.json').write_text('{"changed":true}', encoding='utf-8')
            with self.assertRaises(ContractError):
                load_contract(path)
            # 恢复内容仍改变登记时间，因此另建合同验证 manifest 变化。
            (model / 'config.json').write_bytes(original)
            contract['parent'] = model_registry(model)
            contract['examined_model'] = contract['parent']
            path, _ = create_contract(root / 'contracts', contract)
            manifest.write_text(json.dumps({'changed': True}), encoding='utf-8')
            with self.assertRaises(ContractError):
                load_contract(path)
