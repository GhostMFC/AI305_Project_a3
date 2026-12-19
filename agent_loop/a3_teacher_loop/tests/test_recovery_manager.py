"""管理状态机单测，不启动仿真、模型或训练。"""

from a3_teacher.ledger import Ledger, LedgerError, fcntl
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from a3_teacher.recovery_pool import scene, write
from a3_teacher.recovery import status, main
from a3_teacher.recovery_sim.verification import check_point
from a3_teacher.recovery_worker import devices, execute
from a3_teacher.course_manifest import _validate_s4_approval, ManifestError


class ManagerTest(unittest.TestCase):
    def test_closed(self):
        with patch.dict("os.environ", {"A3_RECOVERY": "0"}), self.assertRaises(PermissionError):
            main(["run", "20261219_002245"])

    def test_pool(self):
        for n in (0, 9, 13000, 22002, 24000, 24999, 210104, 910003, 83124100):
            with self.assertRaises(ValueError):
                scene("2x5_basic_" + str(n))
        for t in ("2x5", "2x10"):
            for p in ("basic", "medium", "advanced"):
                self.assertEqual(scene(f"{t}_{p}_84190001")["profile"], p)

    def test_insufficient_host_visual_never_falls_back_to_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = '2x5_advanced_84190001'
            write(root/'collection.json', dict(cases={case:{}}, limits={'requests':2, 'parents':1},
                                               registration_seconds=0, auto_approve=True, mechanical_review=True))
            rows = [dict(event='recovery_registered', contract_id=root.name, receipt=str(root/'collection.json'))]
            for stage, result in [('capture', {}), ('detect', {'status':'anomaly', 'first':{'c':10,'kind':'empty_grasp'}}),
                                  ('vision', {'approved':False, 'assessment':'insufficient_evidence', 'host_only':True})]:
                job = root/'jobs'/stage
                job.mkdir(parents=True)
                write(job/'result.json', result)
                write(job/'exit.json', {'reason':'visual evidence missing'})
                rows.append(dict(event='recovery_finished', attempt_id=stage, node=f'{case}/{stage}',
                                 ok=stage != 'vision', requests=0, seconds=0, receipt=str(job/'exit.json')))
            state = status(root, rows)
            self.assertIsNone(state['next'])
            self.assertNotIn('points', state['cases'][case])

    def test_progress(self):
        for n in (0, 5, 10, 15):
            state = dict(
                in_box=np.array([np.arange(25) < n]),
                columns=np.array([[min(10, n), max(0, n - 10)]]),
                grip_box=np.zeros(1, bool),
                safety=np.zeros(1, bool),
                finger=np.zeros((1, 2, 25), bool),
                contact=np.zeros((1, 25), bool),
                cookie_pos=np.zeros((1, 25, 3)),
            )
            check_point(state, 0, list(range(n)), [])
            state["contact"][0, n] = True
            state["finger"][0, 0, n] = True
            with self.assertRaises(ValueError):
                check_point(state, 0, list(range(n)), [])
            with self.assertRaises(ValueError):
                check_point(state, 0, list(range(n)), list(range(n, n + 5)))

    def test_real_held_gate_shape(self):
        state = dict(in_box=np.zeros((2, 10), bool), columns=np.zeros((2, 2),int),
                     grip_box=np.zeros(2,bool), safety=np.zeros(2,bool),
                     finger=np.zeros((2,2,10),bool), cookie_pos=np.zeros((2,10,3)),
                     box_contact=np.zeros((2,10),bool),last_action=np.zeros((2,16)))
        state['cookie_pos'][1,:5,2]=.06
        state['finger'][1,0,0]=state['finger'][1,1,4]=True
        state['contact']=state['finger'].any(1)
        check_point(state,1,[],list(range(5)))
        with self.assertRaises(ValueError): check_point(state,1,[],[])
        state['last_action'][1,7]=.4
        with self.assertRaises(ValueError): check_point(state,1,[],list(range(5)))

    @unittest.skipIf(fcntl is None,'需要 Linux 真实写锁')
    def test_ledger_rejects_extra_or_concurrent_node(self):
        with tempfile.TemporaryDirectory() as tmp, Ledger(tmp) as ledger:
            c='2x10_basic_84190008'; root=ledger.root; path=root/'collection.json'
            write(path,dict(cases={c:{}},limits=dict(requests=2,parents=1),registration_seconds=0,auto_approve=True))
            ledger.add('experiment_registered',purpose='failure_learning',contract=root.name,contract_id=root.name)
            ledger.add('recovery_registered',contract_id=root.name,receipt=str(path))
            def begin(stage,attempt):
                ledger.add('recovery_started',node=c+'/'+stage,attempt_id=attempt,contract_id=root.name,requests=0,receipt=str(path))
            with self.assertRaises(LedgerError): begin('extra','0')
            begin('capture','1')
            with self.assertRaises(LedgerError): begin('capture','2')
            with self.assertRaises(LedgerError): begin('near','3')

    def test_no_large_outputs_below_disk_floor(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ'):
            job = Path(tmp) / 'jobs' / 'attempt'
            job.mkdir(parents=True)
            for stage in ('capture', 'detect', 'near', 'far', 'export_near', 'export_far'):
                with self.subTest(stage=stage), patch('a3_teacher.recovery_worker.read', return_value={'node':'case/'+stage}), patch(
                        'a3_teacher.recovery_worker.shutil.disk_usage', return_value=SimpleNamespace(free=30*1024**3-1)), patch(
                        'a3_teacher.recovery_worker.devices', side_effect=AssertionError('门禁前不得准备设备')):
                    with self.assertRaisesRegex(RuntimeError, '不足30GiB'):
                        execute(job)

    def test_gpu(self):
        with (
            patch.dict("os.environ", {}),
            patch("subprocess.check_output", return_value="0,3,100,0\n1,4,30000,50\n2,4,30000,20"),
        ):
            self.assertEqual(devices("capture")["physical"], "2")

    def test_unapproved(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = dict(
                source="expert_x",
                source_type="expert_recovery",
                teacher_approval=dict(experiment=str(Path(tmp).resolve()), approval_id="x", case_id="c"),
            )
            with self.assertRaises(ManifestError):
                _validate_s4_approval(row)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = "2x10_basic_84190001"
            path = root / "collection.json"
            write(
                path,
                dict(
                    cases={c: {}},
                    limits=dict(requests=2, parents=1),
                    registration_seconds=0,
                    auto_approve=True,
                ),
            )
            rows = [dict(event="recovery_registered", contract_id=root.name, receipt=str(path))]
            self.assertEqual(status(root, rows)["next"], c + "/capture")
            rows.append(dict(event="recovery_started", attempt_id="a", node=c + "/capture", requests=0))
            self.assertIsNone(status(root, rows)["next"])
            rows.append(
                dict(
                    event="recovery_finished",
                    attempt_id="a",
                    node=c + "/capture",
                    requests=0,
                    ok=True,
                    seconds=4,
                )
            )
            self.assertEqual(status(root, rows)["next"], c + "/detect")
            self.assertFalse(status(root, rows)["training"])
