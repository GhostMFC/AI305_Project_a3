from pathlib import Path

import pytest

from a3_teacher.memory_store import (
    MemoryStoreError,
    build_memory_allowlists,
    merge_teacher_proposal,
    teacher_node_status_view,
    update_node_status,
)
from a3_teacher.role_access import RoleAccess


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_host_allowlists_feed_role_access_exact_files(tmp_path):
    memory = tmp_path / "agent_memory"
    shared = _write(memory / "shared" / "common_rules.md", "shared")
    manager = _write(memory / "manager" / "global.md", "manager")
    teacher = _write(memory / "teacher" / "global.md", "teacher")
    proposal = _write(memory / "proposals" / "teacher" / "case-a.md", "proposal")
    legacy = _write(tmp_path / "runs" / "sol_memory" / "global" / "old.md", "legacy")
    secret = _write(memory / "manager" / "secret.txt", "secret")

    allow = build_memory_allowlists(
        memory,
        teacher_proposals=(proposal,),
        legacy_teacher_files=(legacy,),
    )
    assert shared.resolve() in allow.manager_files
    assert manager.resolve() in allow.manager_files
    assert proposal.resolve() in allow.manager_files
    assert teacher.resolve() not in allow.manager_files
    assert teacher.resolve() in allow.teacher_files
    assert legacy.resolve() in allow.teacher_files
    assert manager.resolve() not in allow.teacher_files
    assert secret.resolve() not in allow.manager_files

    access = RoleAccess(
        "teacher", "session", "yundou-gpt", "gpt-6.3-astra",
        case_id="case-a", experiment_root=tmp_path, archive=object(),
        memory_files=allow.teacher_files, proposal_root=allow.teacher_proposal_root,
    )
    assert access.read_file(teacher) == "teacher"
    with pytest.raises(PermissionError):
        access.read_file(manager)


def test_teacher_status_projection_hides_confirmation_and_final_results():
    status = {
        "status_seq": 12,
        "node_id": "S2-node",
        "final_score": 140,
        "confirmation_result": {"passed": True},
        "nodes": [{
            "node_id": "S2-node",
            "stage": "S2",
            "latest_checkpoint": "ckpt-12",
            "budget_used": {"wall_hours": 1.5},
            "official_score": 99,
        }],
        "blockers": [],
    }
    view = teacher_node_status_view(status, source="loop.status")
    assert view["status_seq"] == 12
    assert view["stage"] == "S2"
    assert view["checkpoint"] == "ckpt-12"
    text = repr(view)
    assert "final_score" not in text
    assert "confirmation" not in text
    assert "official_score" not in text


def test_node_status_is_versioned_and_never_overwrites(tmp_path):
    memory = tmp_path / "agent_memory"
    _write(memory / "shared" / "node_status.md", "template")
    status = {
        "status_seq": 7,
        "node_id": "n1",
        "nodes": [{"node_id": "n1", "stage": "S1-B", "budget": {"wall_hours": 8}}],
        "blockers": [],
    }
    target = update_node_status(memory, status, source="loop.build_status")
    assert target.is_file()
    assert (memory / "shared" / "node_status.md").read_text(encoding="utf-8") == "template"
    body = target.read_text(encoding="utf-8")
    assert "loop.build_status" in body
    assert "version_date" in body
    with pytest.raises(FileExistsError):
        update_node_status(memory, status, source="loop.build_status")

    allow = build_memory_allowlists(memory)
    assert target.resolve() in allow.manager_files
    assert target.resolve() not in allow.teacher_files
    explicit = build_memory_allowlists(memory, teacher_case_files=[target])
    assert target.resolve() in explicit.teacher_files


def test_manager_merge_is_controlled_and_append_only(tmp_path):
    memory = tmp_path / "agent_memory"
    proposal = _write(memory / "proposals" / "teacher" / "p1.md", "candidate rule")
    target = merge_teacher_proposal(
        memory, proposal, destination="common_rules.md", source="manager-review-17"
    )
    body = target.read_text(encoding="utf-8")
    assert "candidate rule" in body
    assert "manager-review-17" in body
    assert "version_date" in body
    with pytest.raises(FileExistsError):
        merge_teacher_proposal(
            memory, proposal, destination="common_rules.md", source="manager-review-17"
        )
    with pytest.raises(MemoryStoreError):
        merge_teacher_proposal(memory, proposal, destination="teacher.md", source="bad")


def test_legacy_memory_requires_explicit_sol_memory_file(tmp_path):
    memory = tmp_path / "agent_memory"
    other = _write(tmp_path / "history" / "old.md", "old")
    with pytest.raises(MemoryStoreError):
        build_memory_allowlists(memory, legacy_teacher_files=(other,))
