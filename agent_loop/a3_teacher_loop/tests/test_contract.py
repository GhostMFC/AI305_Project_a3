"""合同：种子隔离、只读冻结、模型登记核对。"""
import json
from pathlib import Path
import tempfile
import unittest

from a3_teacher.contract import (ContractError, build_contract, create_contract,
                                 load_contract, validate_contract)


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.parent = self.base / 'model'
        self.parent.mkdir()
        (self.parent / 'config.json').write_text('{"type":"smolvla"}')
        (self.parent / 'a3_inference_manifest.json').write_text('{"repo_id":"local/x"}')

    def tearDown(self):
        self.temp.cleanup()

    def _contract(self, **kwargs):
        return build_contract(purpose='test', parent_dir=self.parent, **kwargs)

    def test_create_and_load(self):
        path, contract = create_contract(self.base / 'contracts', self._contract())
        loaded = load_contract(path)
        self.assertEqual(loaded['contract_id'], contract['contract_id'])
        self.assertEqual(loaded['instruction'], 'Fill the target box.')

    def test_overlapping_groups_rejected(self):
        with self.assertRaises(ContractError):
            self._contract(groups={'development': [22000, 22019],
                                   'confirmation': [22010, 22100]})

    def test_training_seed_range_rejected(self):
        with self.assertRaises(ContractError):
            self._contract(groups={'development': [50000, 50010]})

    def test_excluded_seed_rejected(self):
        with self.assertRaises(ContractError):
            self._contract(groups={'development': [12990, 13010]})

    def test_modified_contract_rejected(self):
        path, _ = create_contract(self.base / 'contracts', self._contract())
        loaded = json.loads(path.read_text())
        loaded['purpose'] = 'changed on purpose'
        path.chmod(0o644)  # 模拟有写权限的人改动合同，load 必须发现
        path.write_text(json.dumps(loaded, indent=2) + '\n')
        with self.assertRaises(ContractError):
            load_contract(path)

    def test_changed_model_rejected(self):
        path, _ = create_contract(self.base / 'contracts', self._contract())
        (self.parent / 'config.json').write_text('{"type":"smolvla","changed":true}')
        with self.assertRaises(ContractError):
            load_contract(path)

    def test_candidate_can_change_deployment(self):
        contract = self._contract(candidate_of='20261209_120000_001',
                                  deployment={'n_action_steps': 16, 'num_steps': 5})
        self.assertEqual(contract['deployment']['n_action_steps'], 16)

    def test_final_exam_seeds_reserved(self):
        groups = {'development': [0, 9], 'confirmation': [22100, 22139],
                  'failure_pool': [24000, 24999],
                  'stage_b_collection': [40000, 49999]}
        with self.assertRaises(ContractError):
            self._contract(groups=groups)

    def test_budget_must_be_official(self):
        with self.assertRaises(ContractError):
            self._contract(budget={'2x5': 500, '2x10': 12000})

    def test_examined_model_defaults_to_parent(self):
        contract = self._contract()
        self.assertEqual(contract['examined_model']['path'],
                         contract['parent']['path'])
        self.assertEqual(contract['evaluation']['repeats'], 2)
        self.assertEqual(contract['budget']['development_screen'], 6000)

    def test_candidate_can_point_to_examined_model(self):
        candidate = self.base / 'candidate'
        candidate.mkdir()
        (candidate / 'config.json').write_text('{"type":"smolvla"}')
        contract = self._contract(candidate_of='20261209_120000_001',
                                  examined_model=candidate)
        self.assertEqual(contract['examined_model']['path'],
                         str(candidate.resolve()))
        self.assertEqual(contract['parent']['path'], str(self.parent.resolve()))

    def test_final_exam_plan_and_snapshot(self):
        contract = self._contract()
        plan = contract['seeds']['final_exam']
        self.assertEqual(plan['plan_id'], 'course-140-v1')
        self.assertEqual(len(plan['schedule']), 22)
        self.assertEqual(sum(row['episodes'] for row in plan['schedule']), 140)
        self.assertEqual(plan['guide_final_reserved'], [23000, 23019])
        self.assertIn('python', contract['environment'])
        self.assertIn('registered_at', contract['code_snapshot'])

    def test_bad_final_exam_plan_rejected(self):
        contract = self._contract()
        contract['seeds']['final_exam']['schedule'] = contract['seeds']['final_exam']['schedule'][:3]
        with self.assertRaises(ContractError):
            validate_contract(contract)

    def test_baseline_cannot_point_elsewhere(self):
        candidate = self.base / 'candidate'
        candidate.mkdir()
        (candidate / 'config.json').write_text('{"type":"smolvla"}')
        with self.assertRaises(ContractError):
            self._contract(examined_model=candidate)


if __name__ == '__main__':
    unittest.main()
