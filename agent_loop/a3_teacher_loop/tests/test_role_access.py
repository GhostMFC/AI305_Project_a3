from pathlib import Path

import pytest

from a3_teacher.role_access import RoleAccess, RoleAccessError


def manager(tmp_path: Path, **kwargs):
    return RoleAccess(
        "manager", "m-session", "yundou-gpt", "gpt-6-astra",
        case_id="case-a", experiment_root=tmp_path,
        node_id="node-7", contract_id="contract-9", **kwargs,
    )


def teacher(tmp_path: Path, **kwargs):
    return RoleAccess(
        "teacher", "t-session", "yundou-gpt", "gpt-6.3-astra",
        case_id="case-a", experiment_root=tmp_path, archive=object(), **kwargs,
    )


def test_model_routes_are_strict_and_sol_is_rejected(tmp_path):
    with pytest.raises(RoleAccessError):
        RoleAccess("manager", "m", "yundou-gpt", "gpt-5.6-sol", case_id="c", experiment_root=tmp_path)
    with pytest.raises(RoleAccessError):
        RoleAccess("teacher", "t", "yundou-gpt", "gpt-6-astra", case_id="c", experiment_root=tmp_path)


def test_teacher_has_no_shell_ssh_or_global_listing(tmp_path):
    access = teacher(tmp_path)
    for name in ("shell", "ssh", "list", "glob", "grep", "filesystem_list"):
        with pytest.raises(RoleAccessError):
            access.authorize_tool(name, {})


def test_teacher_reads_only_exact_authorized_files(tmp_path):
    evidence = tmp_path / "case" / "evidence.json"
    memory = tmp_path / "memory" / "lesson.md"
    other = tmp_path / "case" / "secret.txt"
    evidence.parent.mkdir(parents=True)
    memory.parent.mkdir(parents=True)
    evidence.write_text("evidence", encoding="utf-8")
    memory.write_text("lesson", encoding="utf-8")
    other.write_text("secret", encoding="utf-8")
    access = teacher(tmp_path, evidence_files=(evidence,), memory_files=(memory,))
    assert access.read_file(evidence) == "evidence"
    assert access.read_file(memory) == "lesson"
    with pytest.raises(RoleAccessError):
        access.read_file(other)
    with pytest.raises(RoleAccessError):
        access.read_file(evidence.parent)


def test_teacher_teleop_is_limited_to_explicit_run_ids(tmp_path):
    access = teacher(tmp_path, teleop_run_ids=("run-ok",))
    access.authorize_tool("teleop_observe", {"run_id": "run-ok"})
    with pytest.raises(RoleAccessError):
        access.authorize_tool("teleop_observe", {"run_id": "run-other"})


def test_proposal_write_cannot_escape_root(tmp_path):
    access = teacher(tmp_path, proposal_root=tmp_path / "proposals")
    target = access.write_proposal("case-a/proposal.md", "text")
    assert target.read_text(encoding="utf-8") == "text"
    with pytest.raises(RoleAccessError):
        access.write_proposal("../escape.md", "bad")


def test_manager_submission_requires_fresh_matching_status_identity(tmp_path):
    access = manager(tmp_path)
    status = {"ledger_seq": 11, "state": "ready"}
    identity = {"session_id": "m-session", "seq": 11, "node_id": "node-7", "contract_id": "contract-9"}
    with pytest.raises(RoleAccessError):
        access.require_submission(identity, status)
    access.record_status(seq=11, node_id="node-7", contract_id="contract-9", status=status)
    with pytest.raises(RoleAccessError):
        access.require_submission(dict(identity, seq=10), status)
    access.require_submission(identity, status)
    with pytest.raises(RoleAccessError):
        access.require_submission(identity, status)


def test_manager_rejects_stale_status_snapshot(tmp_path):
    access = manager(tmp_path)
    access.record_status(seq=11, node_id="node-7", contract_id="contract-9", status={"ledger_seq": 11})
    identity = {"session_id": "m-session", "seq": 11, "node_id": "node-7", "contract_id": "contract-9"}
    with pytest.raises(RoleAccessError):
        access.require_submission(identity, {"ledger_seq": 12})


def test_preview_only_filters_mutating_tools(tmp_path):
    t_access = teacher(tmp_path, teleop_run_ids=("run-ok",), preview_only=True)
    assert "teleop_observe" in t_access.tools_for_role()
    assert "teleop_act_submit" not in t_access.tools_for_role()
    assert "write_proposal" not in t_access.tools_for_role()
    assert manager(tmp_path, preview_only=True).tools_for_role() == ("read_file", "status")


def test_manager_reads_only_explicit_memory_files(tmp_path):
    memory = tmp_path / 'manager.md'
    memory.write_text('approved memory', encoding='utf-8')
    access = manager(tmp_path, memory_files=(memory,))
    assert access.read_file(memory) == 'approved memory'
    with pytest.raises(RoleAccessError):
        access.authorize_tool('read_file', {'path': str(tmp_path / 'other.md')})


def test_pair_track_and_cross_case_denied(tmp_path):
    access = teacher(tmp_path, teleop_pair_ids=("pair-a",))
    access.authorize_tool("teleop_observe", {"pair_id": "pair-a", "track": "A"})
    for args in ({"pair_id": "pair-b", "track": "A"}, {"pair_id": "pair-a", "track": "C"}):
        with pytest.raises(RoleAccessError):
            access.authorize_tool("teleop_observe", args)
    with pytest.raises(RoleAccessError):
        access.authorize_tool("archive_get", {"case_id": "case-b"})
    with pytest.raises(RoleAccessError):
        access.authorize_tool("archive_view", {"archive": "other"})


def test_snapshot_is_copied_and_identity_types_are_strict(tmp_path):
    access = manager(tmp_path)
    status = {"seq": 1}
    access.record_status(seq=1, node_id="node-7", contract_id="contract-9", status=status)
    identity = {"session_id": "m-session", "seq": 1, "node_id": "node-7", "contract_id": "contract-9"}
    with pytest.raises(RoleAccessError):
        access.require_submission(dict(identity, seq=True), status)
    status["seq"] = 2
    with pytest.raises(RoleAccessError):
        access.require_submission(identity, status)


def test_dispatch_rejection_never_calls_handler(tmp_path):
    access = manager(tmp_path)
    calls = []
    with pytest.raises(RoleAccessError):
        access.dispatch("submit", {}, {"submit": lambda **kw: calls.append(kw)}, status_provider=lambda: {})
    assert not calls
    with pytest.raises(RoleAccessError):
        access.write_proposal("no.txt", "no")


def test_proposals_never_overwrite_and_preview_direct_write_denied(tmp_path):
    access = teacher(tmp_path, proposal_root=tmp_path / "proposals")
    access.write_proposal("one.txt", "first")
    with pytest.raises(FileExistsError):
        access.write_proposal("one.txt", "second")
    with pytest.raises(RoleAccessError):
        teacher(tmp_path, proposal_root=tmp_path, preview_only=True).write_proposal("no.txt", "no")
