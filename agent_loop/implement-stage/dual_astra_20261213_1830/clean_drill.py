"""WP7 CPU 清洁目录演练。

只构造 synthetic 合同、检查点、模拟 job 与账本事件；不访问 GPU、不调用真实模型、
不启动训练。主代理集中 CPU 验收时运行本文件，产物只写入同目录下的新时间戳目录。
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PACKAGE_ROOT = REPO / "a3_teacher_loop"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from a3_teacher.contract import build_contract, create_contract
from a3_teacher.course_decision import DecisionError
from a3_teacher.ledger import DuplicateEvent, Ledger, LedgerError, read_ledger
from a3_teacher.loop import build_status, resume
from a3_teacher.role_access import RoleAccessError
from a3_teacher.role_host import Host
from a3_teacher.teacher_case import (
    TeacherCaseError,
    authorize_teleop,
    record_teleop_attempt,
    register_case,
    stage_budget,
    start_teleop_attempt,
)
from a3_teacher.training_job import recover


class DrillError(RuntimeError):
    pass


class _FakeFcntl:
    LOCK_EX = 1
    LOCK_NB = 2

    @staticmethod
    def flock(*_args):
        return None


@contextmanager
def ledger_platform_support():
    """Windows 仅替换文件锁实现；账本 schema/唯一性/前置校验仍走真实代码。"""
    import a3_teacher.ledger as ledger_module

    if ledger_module.fcntl is not None:
        yield
        return
    with mock.patch.object(ledger_module, "fcntl", _FakeFcntl):
        yield


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _snapshot(root: Path) -> dict:
    rows, state = read_ledger(root)
    counts = {}
    for row in rows:
        counts[row["event"]] = counts.get(row["event"], 0) + 1
    jobs = sorted((root / "jobs").glob("*.json")) if (root / "jobs").is_dir() else []
    return {
        "ledger_rows": len(rows),
        "event_counts": counts,
        "tail_partial": bool(state.get("tail_partial")),
        "job_records": len(jobs),
        "graph_exists": (root / "graph.json").is_file(),
    }


def _record(results: dict, name: str, status: str, **evidence) -> None:
    results[name] = {"status": status, **evidence}


def _expect_rejection(results: dict, name: str, fn, expected=Exception) -> None:
    try:
        fn()
    except expected as error:
        _record(results, name, "passed", rejection=type(error).__name__, message=str(error))
    else:
        _record(results, name, "failed", reason="应拒绝但实际未拒绝")


def _setup_experiment(root: Path) -> tuple[Path, dict, Path]:
    model = root / "synthetic_model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    (model / "a3_inference_manifest.json").write_text(
        '{"repo_id":"synthetic/wp7-cpu-drill"}\n', encoding="utf-8"
    )

    dataset = root / "synthetic_dataset"
    info = dataset / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text("{}\n", encoding="utf-8")
    stat = info.stat()
    manifest = root / "manifest.json"
    _write_json(
        manifest,
        {
            "schema_version": 1,
            "manifest_id": "wp7-clean-drill",
            "episodes": [
                {
                    "stage": "S1-A",
                    "source": "synthetic",
                    "path": str(dataset),
                    "episode_count": 1,
                    "frame_count": 1,
                    "metadata_snapshot": {
                        "meta/info.json": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                    },
                }
            ],
        },
    )

    training = {
        "steps": 100,
        "seed": 7,
        "batch_size": 1,
        "lr": 5e-5,
        "warmup_steps": 0,
        "decay_steps": 100,
        "decay_lr": 5e-6,
        "replay_ratio": 0.0,
        "initial_checkpoint": str(model),
    }
    contract = build_contract(
        purpose="WP7 CPU synthetic clean drill",
        parent_dir=model,
        budget={"wall_hours": 8},
        training=training,
    )
    contract.update(stage="S1-A", node_id="n1", data_manifest=str(manifest))
    contract_path, contract = create_contract(root / "contracts", contract)

    with Ledger(root) as ledger:
        ledger.add(
            "experiment_registered",
            purpose="WP7 CPU synthetic clean drill",
            contract=contract["contract_id"],
            contract_path=str(contract_path),
            node_id="n1",
        )
        ledger.add(
            "node_created",
            node_id="n1",
            stage="S1-A",
            contract_id=contract["contract_id"],
            parent_node_id=None,
            contract=str(contract_path),
            data_manifest=str(manifest),
            initial_checkpoint=str(model),
            budget={"wall_hours": 8},
            best_checkpoint=None,
            metrics={},
            old_group_metrics={},
            budget_used={},
        )
    return contract_path, contract, model


def _add_completed_job(root: Path, contract: dict) -> tuple[str, Path]:
    """复用 integration test 的完成 job + checkpoint + receipt 合同。"""
    job_id = "20261213_190000_001"
    checkpoint_root = root / "checkpoints" / "n1" / job_id
    pretrained = checkpoint_root / "checkpoints" / "000100" / "pretrained_model"
    pretrained.mkdir(parents=True)
    (pretrained / "config.json").write_text("{}\n", encoding="utf-8")
    (pretrained / "model.safetensors").write_bytes(b"synthetic-fixture")
    state = pretrained.parent / "training_state"
    state.mkdir()
    (state / "training_step.json").write_text('{"step":100}\n', encoding="utf-8")
    for name in (
        "optimizer_param_groups.json",
        "optimizer_state.safetensors",
        "scheduler_state.json",
        "rng_state.safetensors",
    ):
        (state / name).write_text("synthetic fixture\n", encoding="utf-8")
    (pretrained / "train_config.json").write_text("{}\n", encoding="utf-8")
    _write_json(
        checkpoint_root / "training_receipt.json",
        {
            "status": "complete",
            "checkpoint": str(pretrained),
            "stats_verified": True,
            "strict_checkpoint_load": True,
            "synthetic": True,
        },
    )

    jobs = root / "jobs"
    jobs.mkdir()
    _write_json(
        jobs / f"{job_id}.json",
        {
            "schema_version": 1,
            "job_id": job_id,
            "node_id": "n1",
            "contract_id": contract["contract_id"],
            "contract_path": str(root / "contracts" / f"{contract['contract_id']}.json"),
            "argv": ["synthetic-no-process"],
            "pid": 999999,
            "ended_at": 1765648860.0,
            "status": "completed",
            "started_at": "2026-12-13T11:00:00+00:00",
            "running_since": None,
            "wall_intervals": [[1765648800.0, 1765648860.0]],
            "gpu_count": 0,
            "gpu_hours": 0.0,
            "wall_hours_limit": 8,
            "checkpoint_dir": str(checkpoint_root),
            "checkpoint_required": ["checkpoints", "training_receipt.json"],
            "checkpoint_complete": True,
            "synthetic": True,
        },
    )
    with Ledger(root) as ledger:
        ledger.add(
            "course_training_submitted",
            job_id=job_id,
            node_id="n1",
            contract_id=contract["contract_id"],
            command=["synthetic-no-process"],
            pid=999999,
            physical_gpus=[],
            started_at="2026-12-13T11:00:00+00:00",
            checkpoint_dir=str(checkpoint_root),
            synthetic=True,
        )
        ledger.add(
            "node_started",
            job_id=job_id,
            node_id="n1",
            attempt=1,
            command=["synthetic-no-process"],
            pid=999999,
            gpu="cpu-synthetic",
            render="cpu",
            started_at="2026-12-13T11:00:00+00:00",
            synthetic=True,
        )
        ledger.add(
            "course_training_completed",
            job_id=job_id,
            node_id="n1",
            checkpoint=str(checkpoint_root),
            completed_at=1765648860.0,
            wall_seconds=60,
            gpu_hours=0.0,
            synthetic=True,
        )
    return job_id, pretrained


def _add_synthetic_evaluation(root: Path, contract: dict, checkpoint: Path) -> None:
    """登记真实 schema 的 synthetic 评测证据，不把它称为实训或正式成绩。"""
    exam_id = "wp7-synthetic-formal-schema"
    with Ledger(root) as ledger:
        ledger.add(
            "exam_started",
            exam_id=exam_id,
            model=str(checkpoint),
            node_id="n1",
            contract=contract["contract_id"],
            contract_id=contract["contract_id"],
            task="2x5",
            profile="basic",
            seeds=[31001],
            max_steps=6000,
            panel="formal",
            diagnostic_mode="off",
            synthetic=True,
        )
        for repeat in (1, 2):
            report = root / f"synthetic_eval_repeat{repeat}.json"
            _write_json(
                report,
                {
                    "perfect": False,
                    "official_success": False,
                    "safety_termination": False,
                    "synthetic": True,
                },
            )
            ledger.add(
                "seed_completed",
                exam_id=exam_id,
                seed=31001,
                repeat=repeat,
                attempt=1,
                node_id="n1",
                valid=True,
                success=False,
                steps=10,
                report=str(report),
                started_at=f"2026-12-13T11:0{repeat}:00+00:00",
                finished_at=f"2026-12-13T11:0{repeat}:10+00:00",
                gpu="cpu-synthetic",
                synthetic=True,
            )
        ledger.add(
            "node_evaluated",
            node_id="n1",
            step=100,
            checkpoint=str(checkpoint),
            panel="formal",
            attempt=1,
            metrics={"2x5/basic": {"perfect_rate": 0.0}},
            old_group_metrics={},
            valid=True,
            synthetic=True,
        )


def _manager_config(root: Path, contract: dict) -> dict:
    archive = root / "synthetic_case_archive"
    archive.mkdir(exist_ok=True)
    return {
        "archive_root": str(root),
        "output_root": str(root / "host_output"),
        "cases": {
            str(archive): {
                "case_id": "wp7-synthetic-case",
                "checkpoint": "synthetic",
                "task": "2x5",
                "seed": 31001,
                "repeat": 1,
                "attempt": 1,
            }
        },
        "access": {
            "role": "manager",
            "session_id": "wp7-clean-drill-manager",
            "provider": "yundou-gpt",
            "model": "gpt-6-astra",
            "case_id": "wp7-synthetic-case",
            "experiment_root": str(root),
            "node_id": "n1",
            "contract_id": contract["contract_id"],
            "archive": str(archive),
            "preview_only": False,
        },
    }


def _decision_drill(root: Path, contract: dict, results: dict) -> None:
    """只走 Host/status/decide 真实 schema；不传调用方自造 panel。"""
    host = Host(_manager_config(root, contract))
    status = host.status()
    identity = {
        "session_id": status["session_id"],
        "seq": status["status_seq"],
        "node_id": status["node_id"],
        "contract_id": status["contract_id"],
        "action": "stop_training",
        "decision_id": "wp7-stop-training",
    }
    try:
        decision = host.decide(**identity)
    except (DecisionError, RoleAccessError, LedgerError) as error:
        _record(
            results,
            "legal_rule_decision",
            "blocked",
            reason=str(error),
            note="未绕过 Host 或伪造 panel；当前实现若不接受该 synthetic schema 则明确阻塞。",
        )
        return
    _record(
        results,
        "legal_rule_decision",
        "passed",
        action=decision.get("action"),
        decision_id=decision.get("decision_id"),
        note="仅证明 synthetic 规则链路，不代表正式课程决策。",
    )
    _expect_rejection(
        results,
        "duplicate_manager_action_rejected",
        lambda: host.decide(**identity),
        (RoleAccessError, DuplicateEvent, DecisionError, LedgerError),
    )


def _unknown_interruption(root: Path, contract: dict, results: dict) -> None:
    job_id = "20261213_190500_002"
    record = {
        "schema_version": 1,
        "job_id": job_id,
        "node_id": "n1",
        "contract_id": contract["contract_id"],
        "contract_path": str(root / "contracts" / f"{contract['contract_id']}.json"),
        "argv": ["synthetic-interrupted"],
        "status": "running",
        "pid": 99999999,
        "pid_identity": "not-a-real-process",
        "supervisor_pid": 99999999,
        "supervisor_identity": "not-a-real-process",
        "started_at": "2026-12-13T11:05:00+00:00",
        "running_since": 1765649100.0,
        "last_seen_at": 1765649160.0,
        "wall_intervals": [],
        "gpu_count": 0,
        "gpu_hours": 0.0,
        "wall_hours_limit": 8,
        "checkpoint_dir": str(root / "checkpoints" / "n1" / job_id),
        "checkpoint_required": ["checkpoints", "training_receipt.json"],
        "checkpoint_complete": False,
        "synthetic": True,
    }
    _write_json(root / "jobs" / f"{job_id}.json", record)
    with Ledger(root) as ledger:
        ledger.add(
            "course_training_submitted",
            job_id=job_id,
            node_id="n1",
            contract_id=contract["contract_id"],
            command=["synthetic-interrupted"],
            pid=99999999,
            physical_gpus=[],
            started_at=record["started_at"],
            checkpoint_dir=record["checkpoint_dir"],
            synthetic=True,
        )
        ledger.add(
            "node_started",
            job_id=job_id,
            node_id="n1",
            attempt=2,
            command=["synthetic-interrupted"],
            pid=99999999,
            gpu="cpu-synthetic",
            render="cpu",
            started_at=record["started_at"],
            synthetic=True,
        )
    recovered = recover(root, clock=lambda: 1765649160.0)
    found = next((job for job in recovered["jobs"] if job["job_id"] == job_id), None)
    if found and found.get("status") == "stopped_unknown" and recovered.get("resubmitted") is False:
        _record(results, "unknown_interruption", "passed", job_id=job_id, recovered_status=found["status"])
    else:
        _record(results, "unknown_interruption", "failed", recovered=found)


def _resume_idempotency(root: Path, results: dict) -> None:
    first = resume(root)
    first_graph = (root / "graph.json").read_bytes()
    before = _snapshot(root)
    second = resume(root)
    second_graph = (root / "graph.json").read_bytes()
    after = _snapshot(root)
    same_semantics = first == second and json.loads(first_graph) == json.loads(second_graph)
    no_business_side_effect = (
        before["ledger_rows"] == after["ledger_rows"]
        and before["event_counts"] == after["event_counts"]
        and before["job_records"] == after["job_records"]
    )
    _record(
        results,
        "loop_resume_twice_no_business_side_effect",
        "passed" if same_semantics and no_business_side_effect else "failed",
        same_plan=same_semantics,
        ledger_rows_before=before["ledger_rows"],
        ledger_rows_after=after["ledger_rows"],
        job_records_before=before["job_records"],
        job_records_after=after["job_records"],
        note="graph.json 是 resume 允许重建的缓存，不计业务副作用。",
    )


def _duplicate_job(root: Path, contract: dict, results: dict) -> None:
    existing = next(row for row in read_ledger(root)[0] if row["event"] == "course_training_submitted")
    _expect_rejection(
        results,
        "duplicate_job_rejected",
        lambda: _duplicate_job_event(root, existing, contract),
        DuplicateEvent,
    )


def _duplicate_job_event(root: Path, existing: dict, contract: dict) -> None:
    with Ledger(root) as ledger:
        ledger.add(
            "course_training_submitted",
            job_id=existing["job_id"],
            node_id="n1",
            contract_id=contract["contract_id"],
            command=["synthetic-duplicate"],
            pid=1,
            physical_gpus=[],
            started_at="2026-12-13T11:10:00+00:00",
            checkpoint_dir=str(root / "duplicate"),
        )


def _charge_and_approval_cases(root: Path, results: dict) -> None:
    checkpoint = root / "synthetic_model"
    register_case(
        root,
        case_id="wp7-charge-case",
        checkpoint=checkpoint,
        case_kind="formal_failure",
        failure_seed=24001,
    )
    with Ledger(root) as ledger:
        ledger.add(
            "loop_decision",
            decision_id="wp7-authorize-teleop",
            node_id="n1",
            action="authorize_teleop",
            evidence={"case_id": "wp7-charge-case"},
            contract_check=True,
        )
    authorize_teleop(
        root,
        case_id="wp7-charge-case",
        authorization_id="wp7-teleop-auth",
        manager_decision_id="wp7-authorize-teleop",
    )
    first = start_teleop_attempt(
        root,
        attempt_id="wp7-attempt-1",
        case_id="wp7-charge-case",
        authorization_id="wp7-teleop-auth",
    )
    second = start_teleop_attempt(
        root,
        attempt_id="wp7-attempt-1",
        case_id="wp7-charge-case",
        authorization_id="wp7-teleop-auth",
    )
    record_teleop_attempt(
        root,
        attempt_id="wp7-attempt-1",
        case_id="wp7-charge-case",
        authorization_id="wp7-teleop-auth",
        success=False,
        wall_seconds=7,
        compute_seconds=11,
    )
    budget = stage_budget(root, "S1-A")
    _record(
        results,
        "duplicate_charge_rejected",
        "passed" if first["seq"] == second["seq"] and budget["total_attempts"] == 1 else "failed",
        attempt_seq_first=first["seq"],
        attempt_seq_second=second["seq"],
        total_attempts=budget["total_attempts"],
        wall_seconds=budget["wall_seconds"],
        compute_seconds=budget["compute_seconds"],
    )

    # 不制造伪 teacher review/host receipt 来获得批准；只证明同 attempt 重复批准在 schema 层拒绝。
    _expect_rejection(
        results,
        "approved_without_real_artifacts_rejected",
        lambda: _invalid_approval(root),
        (LedgerError, TeacherCaseError, OSError),
    )


def _invalid_approval(root: Path) -> None:
    with Ledger(root) as ledger:
        ledger.add(
            "teleop_approved",
            approval_id="wp7-invalid-approval",
            case_id="wp7-charge-case",
            attempt_id="wp7-attempt-1",
            trajectory_a=str(root / "missing-a.json"),
            trajectory_b=str(root / "missing-b.json"),
            program_audit=str(root / "missing-audit.json"),
            teacher_review=str(root / "missing-review.json"),
            teacher_model="GPT-6.3 Astra",
            manager_authorization="wp7-teleop-auth",
            dataset_path=str(root / "missing-dataset"),
            host_receipt=str(root / "missing-receipt.json"),
            approval_experiment=str(root),
        )


def _existing_test_evidence(results: dict) -> None:
    """引用现有小 case；本脚本本次不执行这些测试。"""
    teleop_test = REPO / "a3_teacher_loop" / "tests" / "test_teleop.py"
    teacher_test = REPO / "a3_teacher_loop" / "tests" / "test_teacher_case.py"
    ledger_test = REPO / "a3_teacher_loop" / "tests" / "test_ledger.py"
    refs = {
        "duplicate_action": f"{teleop_test}:232 test_duplicate_action_returns_receipt_without_advancing; :244 changed parameters rejected",
        "duplicate_approved": f"{teacher_test}:103 approval requires actual two-track/program audit/teacher review/manager auth; ledger.py also rejects same attempt twice",
        "duplicate_job": f"{ledger_test}: duplicate unique event cases; this drill additionally executes a duplicate course_training_submitted small case",
    }
    _record(results, "existing_regression_evidence", "not_run_here", references=refs)


def run() -> Path:
    run_dir = HERE / f"clean_drill_run_{_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    summary = {
        "schema_version": 1,
        "kind": "wp7_cpu_clean_directory_synthetic_drill",
        "synthetic_only": True,
        "gpu_used": False,
        "real_model_called": False,
        "training_started": False,
        "run_dir": str(run_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "items": results,
    }

    with ledger_platform_support():
        contract_path, contract, _model = _setup_experiment(run_dir)
        _record(
            results,
            "contract_registered",
            "passed",
            contract_id=contract["contract_id"],
            contract_path=str(contract_path),
        )

        job_id, checkpoint = _add_completed_job(run_dir, contract)
        status = build_status(run_dir, contract_id=contract["contract_id"])
        node = status["nodes"][0]
        _record(
            results,
            "synthetic_job_completed",
            "passed" if node["status"] == "waiting_evaluation" else "failed",
            job_id=job_id,
            node_status=node["status"],
            checkpoint=str(checkpoint),
            note="模拟作业完成，不是训练。",
        )

        _add_synthetic_evaluation(run_dir, contract, checkpoint)
        evaluated = build_status(run_dir, contract_id=contract["contract_id"])["nodes"][0]
        _record(
            results,
            "engineering_evaluation",
            "passed" if evaluated.get("latest_checkpoint") == str(checkpoint) else "failed",
            latest_checkpoint=evaluated.get("latest_checkpoint"),
            metrics=evaluated.get("metrics"),
            note="synthetic schema 工程评测，不是正式课程成绩。",
        )

        _decision_drill(run_dir, contract, results)
        _unknown_interruption(run_dir, contract, results)
        _resume_idempotency(run_dir, results)
        _duplicate_job(run_dir, contract, results)
        _charge_and_approval_cases(run_dir, results)
        _existing_test_evidence(results)

        summary["ledger_snapshot"] = _snapshot(run_dir)
        summary["course_status"] = build_status(run_dir, contract_id=contract["contract_id"])
        summary["recover_snapshot"] = recover(run_dir, clock=lambda: 1765649160.0)

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary["overall"] = (
        "passed_with_blocked_items"
        if any(item["status"] == "blocked" for item in results.values())
        else "passed"
        if all(item["status"] in {"passed", "not_run_here"} for item in results.values())
        else "failed"
    )
    path = run_dir / "summary.json"
    _write_json(path, summary)
    print(json.dumps({"summary": str(path), "overall": summary["overall"]}, ensure_ascii=False))
    return path


if __name__ == "__main__":
    run()
