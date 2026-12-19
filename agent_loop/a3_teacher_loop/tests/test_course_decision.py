"""正式面板 schema 与原始 benchmark 报告重算的针对性测试。"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from a3_teacher import course_decision as cd
from a3_teacher.course_node import NodeError, validate_recovery_contract


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = []
        self.contracts = {}
        self.contract = self.make_contract('child', 'S1-A')
        self.status = {'node_id': 'child', 'contract_id': 'child', 'status_seq': 1,
                       'nodes': [{'node_id': 'child', 'status': 'waiting_evaluation',
                                  'training_jobs': [], 'budget_used': {'wall_hours': 2}}]}
        self.addCleanup(patch.stopall)
        patch.object(cd, 'load_contract', side_effect=lambda p: self.contracts[str(p)]).start()
        patch.object(cd, 'read_ledger', side_effect=lambda p: (self.rows, {'tail_partial': False})).start()
        patch('a3_teacher.loop.build_status', side_effect=lambda *a, **k: self.status).start()

    def event(self, event, **values):
        row = dict(event=event, seq=len(self.rows) + 1, **values)
        self.rows.append(row)
        return row

    def make_contract(self, node, stage):
        groups = {t: dict(tasks=[t], profile='basic', seeds=[22000, 22001, 22002] if t == '2x5'
                         else [22000, 22001], repeats=2, kind='new') for t in ('2x5', '2x10')}
        contract = dict(node_id=node, contract_id=node, stage=stage, budget={'wall_hours': 8},
                        formal_panel=dict(schema_version=1, groups=groups,
                                          reserved_next_segment=1, reserved_evaluation=.5))
        path = self.root / f'{node}.json'
        self.contracts[str(path)] = contract
        self.event('node_created', node_id=node, contract_id=node, stage=stage, contract=str(path),
                   budget_used={'wall_hours': 0})
        return contract

    def round(self, number=1, contract=None, wins=None):
        contract = contract or self.contract
        node = contract['node_id']
        checkpoint = self.root / f'{node}-{number}'
        checkpoint.mkdir(exist_ok=True)
        indices = {}
        for name, group in contract['formal_panel']['groups'].items():
            indices[name] = []
            for task in group['tasks']:
                exam_id = f'{node}-{number}-{name}-{task}'
                indices[name].append(exam_id)
                budget = 12000 if task.startswith('2x10') else 6000
                self.event('exam_started', exam_id=exam_id, node_id=node, contract=node, model=str(checkpoint),
                           task=task, profile=group['profile'], seeds=group['seeds'], repeats=2,
                           max_steps=budget, diagnostic_mode='off')
                for i, (seed, repeat) in enumerate((s, r) for s in group['seeds'] for r in (1, 2)):
                    passed = i < (wins or {}).get(name, 999)
                    report = self.root / f'{exam_id}-{seed}-{repeat}.json'
                    episode = dict(seed=seed, success=passed, steps=1 if passed else budget,
                                   cookies_in_target=(20 if task.startswith('2x10') else 10) if passed else 0)
                    report.write_text(json.dumps({'episodes': [episode]}), encoding='utf-8')
                    self.event('seed_completed', exam_id=exam_id, node_id=node, seed=seed, repeat=repeat,
                               attempt=1, valid=True, task=task, profile=group['profile'], max_steps=budget,
                               checkpoint=str(checkpoint), report=str(report), perfect=True)
        result = self.event('node_evaluated', node_id=node, contract_id=node, checkpoint=str(checkpoint),
                            round_id=number, step=1000 * number, panel='formal', valid=True, exam_ids=indices,
                            metrics={'fake': {'perfect_rate': .999}}, old_group_metrics={'fake': -1})
        if node == 'child':
            (checkpoint / 'training_receipt.json').write_text(
                json.dumps({'checkpoint': str(checkpoint)}), encoding='utf-8')
            self.status['nodes'][0]['training_jobs'] = [{'status': 'completed', 'job_id': f'job-{number}',
                                                        'checkpoint_dir': str(checkpoint)}]
        return result

    def build(self):
        return cd.build_panel(self.root, node_id='child')

    def actions(self, panel):
        return cd.allowed_actions(self.status, panel, stage=panel['stage'], status_seq=1, contract_id='child')

    def test_raw_episodes_override_all_self_reported_rates_and_live_budget(self):
        self.round(wins={'2x5': 3, '2x10': 1})
        panel = self.build()
        self.assertEqual(panel['groups']['2x5']['perfect_rate'], .5)
        self.assertEqual(panel['new_group_history'][0]['minimum_new_group_rate'], .25)
        self.assertEqual(panel['budget'], dict(used=2., limit=8., reserved_next_segment=1, reserved_evaluation=.5))
        self.assertNotIn('advance', self.actions(panel))
        self.status['nodes'][0]['budget_used']['wall_hours'] = 6.5
        self.assertIn('stop', self.actions(self.build()))

    def test_rounds_keep_checkpoints_separate_and_use_latest_four(self):
        for n, wins in enumerate((0, 6, 5, 4, 3), 1):
            self.round(n, wins={'2x5': wins})
        panel = self.build()
        self.assertEqual([x['minimum_new_group_rate'] for x in panel['new_group_history']], [1, 5/6, 4/6, .5])
        self.assertEqual(panel['groups']['2x5']['perfect_rate'], .5)
        self.assertIn('advance', self.actions(panel))

    def test_invalid_retry_selects_unique_valid_attempt(self):
        self.round()
        original = next(r for r in self.rows if r['event'] == 'seed_completed')
        invalid = dict(original, valid=False, report='missing.json')
        original['attempt'] = 2
        self.rows.insert(self.rows.index(original), invalid)
        for seq, row in enumerate(self.rows, 1):
            row['seq'] = seq
        self.assertEqual(self.build()['groups']['2x5']['perfect_rate'], 1)
        invalid['valid'] = True
        invalid['report'] = original['report']
        with self.assertRaises(cd.DecisionError):
            self.build()

    def test_missing_contract_and_group_fields_fail_closed(self):
        self.round()
        for field in ('tasks', 'profile', 'seeds', 'repeats', 'kind'):
            saved = self.contract['formal_panel']['groups']['2x5'].pop(field)
            with self.subTest(field=field), self.assertRaises(cd.DecisionError):
                self.build()
            self.contract['formal_panel']['groups']['2x5'][field] = saved
        del self.contract['formal_panel']['groups']['2x10']
        with self.assertRaises(cd.DecisionError):
            self.build()

    def test_missing_group_index_or_run_rejected(self):
        evaluation = self.round()
        saved = evaluation['exam_ids'].pop('2x10')
        with self.assertRaises(cd.DecisionError):
            self.build()
        evaluation['exam_ids']['2x10'] = saved
        self.rows.remove(next(r for r in self.rows if r['event'] == 'seed_completed'))
        with self.assertRaises(cd.DecisionError):
            self.build()

    def test_wrong_exam_checkpoint_seeds_budget_and_diagnostic_rejected(self):
        self.round()
        exam = next(r for r in self.rows if r['event'] == 'exam_started')
        for key, value in [('model', str(self.root)), ('seeds', [22019]), ('max_steps', 1500),
                           ('diagnostic_mode', 'all'), ('profile', 'advanced')]:
            saved = exam[key]
            exam[key] = value
            with self.subTest(key=key), self.assertRaises(cd.DecisionError):
                self.build()
            exam[key] = saved

    def test_latest_training_checkpoint_and_budget_state_required(self):
        self.round()
        node = self.status['nodes'][0]
        node['training_jobs'][0]['checkpoint_dir'] = str(self.root)
        with self.assertRaises(cd.DecisionError):
            self.build()
        self.round(2)
        for field in ('uncertain', 'active', 'exam_unresolved'):
            node['budget_used'][field] = True
            with self.subTest(field=field), self.assertRaises(cd.DecisionError):
                self.build()
            node['budget_used'][field] = False

    def test_safety_is_valid_nonperfect_and_blocks_s1_advance(self):
        self.round()
        run = next(r for r in self.rows if r['event'] == 'seed_completed')
        path = Path(run['report'])
        report = json.loads(path.read_text())
        report['episodes'][0]['safety_termination'] = True
        path.write_text(json.dumps(report))
        self.status['nodes'][0]['budget_used']['wall_hours'] = 7
        panel = self.build()
        self.assertEqual(panel['safety_terminations'], 1)
        self.assertEqual(panel['groups']['2x5']['perfect_rate'], 5/6)
        self.assertNotIn('advance', self.actions(panel))

    def test_old_group_drop_recomputed_from_parent_best(self):
        parent = self.make_contract('parent', 'S1-A')
        evaluation = self.round(contract=parent, wins={'2x5': 3})
        self.event('node_stopped', node_id='parent', best_checkpoint=evaluation['checkpoint'])
        self.contract.update(stage='S1-B', parent_experiment=str(self.root), parent_node_id='parent',
                             training={'initial_checkpoint': evaluation['checkpoint']})
        self.rows[0]['stage'] = 'S1-B'
        old = copy.deepcopy(parent['formal_panel']['groups']['2x5'])
        old.update(kind='old', baseline={'evaluation_seq': evaluation['seq'], 'group': '2x5'})
        self.contract['formal_panel']['groups']['old-basic'] = old
        self.round(wins={'old-basic': 2})
        panel = self.build()
        self.assertAlmostEqual(panel['old_group_drops']['old-basic'], 1/6)
        self.assertEqual(self.actions(panel), ('rollback', 'request_sol', 'stop_training'))
        old['baseline']['evaluation_seq'] = 999
        with self.assertRaises(cd.DecisionError):
            self.build()

    def test_old_contract_and_duplicate_round_rejected(self):
        self.round()
        self.round(2)
        self.rows[-1]['round_id'] = 1
        with self.assertRaises(cd.DecisionError):
            self.build()
        self.rows[-1]['round_id'] = 2
        del self.contract['formal_panel']['schema_version']
        with self.assertRaises(cd.DecisionError):
            self.build()

    def test_report_missing_or_wrong_seed_and_early_failure_rejected(self):
        self.round()
        run = next(r for r in self.rows if r['event'] == 'seed_completed')
        path = Path(run['report'])
        for report in ({'perfect': True}, {'episodes': []}, {'episodes': [dict(seed=22000,
                       success=False, steps=12, cookies_in_target=0)]}):
            path.write_text(json.dumps(report))
            with self.subTest(report=report), self.assertRaises(cd.DecisionError):
                self.build()

    def test_same_exam_cannot_create_fake_plateau_round(self):
        first = self.round()
        duplicate = dict(first, seq=len(self.rows) + 1, round_id=2)
        self.rows.append(duplicate)
        with self.assertRaises(cd.DecisionError):
            self.build()

    def test_multi_task_group_and_prefilled_use_actual_quota_counts(self):
        self.contract['formal_panel']['groups'] = {'bonus': dict(tasks=['prefilled', 'two-boxes'],
            profile='basic', seeds=[22000], repeats=2, kind='new')}
        evaluation = self.round()
        for run in [r for r in self.rows if r['event'] == 'seed_completed']:
            path = Path(run['report'])
            episode = json.loads(path.read_text())['episodes'][0]
            episode.update(score=5, max_score=5, cookies_in_target=5,
                           scenario_metrics={'target_counts': [10] if run['task'] == 'prefilled' else [5, 4]})
            path.write_text(json.dumps({'episodes': [episode]}))
        groups = cd._round_groups(self.root, self.rows, 'child', self.contract,
                                  self.contract['formal_panel'], evaluation)
        self.assertEqual(len(groups['bonus']['results']), 4)
        self.assertEqual(groups['bonus']['perfect_rate'], .5)
        del episode['scenario_metrics']
        path.write_text(json.dumps({'episodes': [episode]}))
        with self.assertRaises(cd.DecisionError):
            cd._round_groups(self.root, self.rows, 'child', self.contract,
                             self.contract['formal_panel'], evaluation)

    def test_decision_api_and_stale_status(self):
        self.round()
        panel = self.build()
        decision = cd.decide(self.status, panel, action='continue', decision_id='d1', stage='S1-A',
                             status_seq=1, contract_id='child')
        self.assertEqual(decision['node_id'], 'child')
        self.assertTrue(decision['contract_check'])
        with self.assertRaises(cd.DecisionError):
            cd.decide(self.status, panel, action='continue', decision_id='d2', stage='S1-A',
                      status_seq=2, contract_id='child')

    def test_advance_requires_stop_and_strict_plateau(self):
        self.round()
        panel = self.build()
        self.assertNotIn('advance', self.actions(panel))
        for rates, stopped in [([.5, .55, .58, .6], False), ([.7, .75, .78, .8], False),
                               ([.5, .54, .57, .59], True),
                               ([.5, .4, .3, .2], True)]:
            panel['new_group_history'] = [dict(valid=True, minimum_new_group_rate=x) for x in rates]
            self.assertEqual('stop' in self.actions(panel), stopped)

    def test_rollback_requires_real_drop_and_frozen_ratio(self):
        self.test_old_group_drop_recomputed_from_parent_best()
        old = self.contract['formal_panel']['groups']['old-basic']
        old['baseline']['evaluation_seq'] = next(r['seq'] for r in self.rows
            if r['event'] == 'node_evaluated' and r['node_id'] == 'parent')
        self.contract['training']['replay_ratio'] = .5
        evidence = cd.recovery_evidence(self.root, action='rollback', node_id='child')
        self.assertEqual(evidence['replay_ratio'], .65)
        self.assertEqual(evidence['to_checkpoint'], self.contract['training']['initial_checkpoint'])
        self.contract['training']['replay_ratio'] = .65
        with self.assertRaises(cd.DecisionError):
            cd.recovery_evidence(self.root, action='rollback', node_id='child')

    def confirmation(self, safety=False):
        formal = self.round()
        self.event('node_started', node_id='child', attempt=1)
        self.event('node_stopped', node_id='child', attempt=1, best_checkpoint=formal['checkpoint'])
        spec = copy.deepcopy(self.contract['formal_panel'])
        for group in spec['groups'].values():
            group['seeds'] = list(range(22100, 22105))
        self.contract['confirmation_panel'] = spec
        saved = self.contract['formal_panel']
        self.contract['formal_panel'] = spec
        begin = len(self.rows)
        self.round()
        self.contract['formal_panel'] = saved
        for row in self.rows[begin:]:
            if row['event'] in ('exam_started', 'node_evaluated'):
                row['panel'] = 'confirmation'
            if safety and row['event'] == 'seed_completed':
                path = Path(row['report'])
                payload = json.loads(path.read_text())
                payload['episodes'][0]['safety_termination'] = True
                path.write_text(json.dumps(payload))
        # 考试编号也必须独立，避免与开发报告和索引混用。
        for row in self.rows[begin:]:
            if 'exam_id' in row:
                row['exam_id'] += '-confirm'
            if 'exam_ids' in row:
                row['exam_ids'] = {k: [x + '-confirm' for x in v] for k, v in row['exam_ids'].items()}

    def test_confirmation_recomputes_failure_and_second_failure(self):
        self.confirmation(safety=True)
        result = cd.recovery_evidence(self.root, action='confirmation_callback', node_id='child')
        self.assertTrue(result['confirmation_failed'])
        self.assertFalse(result['review_required'])
        self.contract['callback_of'] = 'original'
        self.assertTrue(cd.recovery_evidence(self.root, action='confirmation_callback',
                                            node_id='child')['review_required'])

    def test_passed_confirmation_and_missing_report_cannot_claim_failure(self):
        self.confirmation()
        self.rows[-1]['confirmation_failed'] = True
        with self.assertRaisesRegex(cd.DecisionError, '实际确认通过'):
            cd.recovery_evidence(self.root, action='confirmation_callback', node_id='child')
        run = next(r for r in reversed(self.rows) if r['event'] == 'seed_completed')
        Path(run['report']).unlink()
        with self.assertRaises(cd.DecisionError):
            cd.recovery_evidence(self.root, action='confirmation_callback', node_id='child')

    def test_recovery_contract_single_factor_and_stage_ratios(self):
        for stage, before, after in [('S1-B', .5, .65), ('S2', .5, .65),
                                      ('S3', .5, .65), ('S4', .8, .9)]:
            parent = dict(stage=stage, node_id='parent', contract_id='old', budget={'wall_hours': 8},
                          training={'initial_checkpoint': str(self.root), 'lr': .00005, 'replay_ratio': before})
            child = copy.deepcopy(parent)
            child.update(node_id='child', contract_id='new', rollback_of='parent', changed_factor='replay_ratio')
            child['training']['replay_ratio'] = after
            validate_recovery_contract(parent, child, checkpoint=self.root, child_root=self.root, action='rollback')
            for field in ('budget', 'formal_panel'):
                forged = copy.deepcopy(child)
                forged[field] = {'changed': True}
                with self.subTest(stage=stage, field=field), self.assertRaises(NodeError):
                    validate_recovery_contract(parent, forged, checkpoint=self.root,
                                               child_root=self.root, action='rollback')
            child['training']['lr'] = .00001
            with self.assertRaises(NodeError):
                validate_recovery_contract(parent, child, checkpoint=self.root, child_root=self.root, action='rollback')

    def test_failure_classification_uses_raw_report_only(self):
        self.round()
        run = next(r for r in self.rows if r['event'] == 'seed_completed')
        run['failure_classifications'] = [{'category': 'forged'}]
        self.assertEqual(self.build()['groups']['2x5']['results'][0]['failure_classifications'], [])
        path = Path(run['report'])
        report = json.loads(path.read_text())
        report['episodes'][0].update(success=False, safety_termination=True,
                                      safety_reason='non-finite simulator state')
        path.write_text(json.dumps(report))
        result = self.build()['groups']['2x5']['results'][0]['failure_classifications']
        self.assertEqual(result[0]['category'], 'safety.non_finite_state')

    def test_exact_ten_percentage_points_does_not_trigger_rollback(self):
        self.test_old_group_drop_recomputed_from_parent_best()
        old = self.contract['formal_panel']['groups']['old-basic']
        baseline = next(r for r in self.rows if r['event'] == 'node_evaluated' and r['node_id'] == 'parent')
        old['baseline']['evaluation_seq'] = baseline['seq']
        self.contract['training']['replay_ratio'] = .5
        panel = self.build()
        panel['old_group_drops']['old-basic'] = .10
        with patch.object(cd, 'build_panel', return_value=panel), self.assertRaises(cd.DecisionError):
            cd.recovery_evidence(self.root, action='rollback', node_id='child')


if __name__ == '__main__':
    unittest.main()
