"""WP6 host-side memory policy and controlled memory maintenance.

This module does not provide a generic file service.  It only builds exact
file allowlists for ``RoleAccess.memory_files`` and performs the two host-side
mutations required by WP6: manager proposal merge and shared node-status
publication.  Historical ``sol_memory`` remains read-only and is never copied
or rewritten here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


class MemoryStoreError(RuntimeError):
    """Memory policy or controlled update is invalid."""


_SAFE_SHARED_FILES = frozenset(
    {
        "task_global.md",
        "interfaces_tools.md",
        "common_rules.md",
        "node_status.md",
    }
)
_TEACHER_SHARED_FILES = frozenset(
    {
        "task_global.md",
        "interfaces_tools.md",
        "common_rules.md",
        "node_status.md",
    }
)
_TEACHER_NODE_STATUS_KEYS = (
    "source",
    "version_date",
    "status_seq",
    "stage",
    "node_id",
    "checkpoint",
    "budget",
    "pending_failures",
    "diagnosis_queue",
    "blockers",
)
_FORBIDDEN_TEACHER_KEYS = frozenset(
    {
        "confirmation",
        "confirmation_result",
        "confirmed",
        "final_exam",
        "final_exam_result",
        "final_grade",
        "final_score",
        "heldout_result",
        "official_score",
        "per_seed",
        "teacher_answer",
    }
)
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.md$")


@dataclass(frozen=True)
class MemoryAllowlists:
    """Exact host-generated files supplied to ``RoleAccess.memory_files``."""

    manager_files: tuple[Path, ...]
    teacher_files: tuple[Path, ...]
    teacher_proposal_root: Path


def _root(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _existing_files(paths: Iterable[Path]) -> tuple[Path, ...]:
    return tuple(sorted((path.resolve() for path in paths if path.is_file()), key=str))


def _markdown_files(root: Path) -> tuple[Path, ...]:
    if not root.is_dir():
        return ()
    return _existing_files(path for path in root.rglob("*.md") if path.is_file())


def _shared_files(root: Path) -> tuple[Path, ...]:
    """Return only host-approved shared memory files as exact paths."""

    shared = root / "shared"
    if not shared.is_dir():
        return ()
    candidates = [shared / name for name in _SAFE_SHARED_FILES]
    candidates.extend(shared.glob("node_status_*.md"))
    candidates.extend(shared.glob("common_rules_*.md"))
    return _existing_files(candidates)


def build_memory_allowlists(
    memory_root: str | Path,
    *,
    teacher_proposals: Iterable[str | Path] = (),
    legacy_teacher_files: Iterable[str | Path] = (),
    teacher_case_files: Iterable[str | Path] = (),
) -> MemoryAllowlists:
    """Return exact manager/teacher memory files for the trusted host.

    Manager reads shared + manager plus only the teacher proposal files the
    host explicitly authorizes.  Teacher reads shared safe files + teacher
    domain plus explicitly authorized historical ``sol_memory`` files.  No
    directory path is returned as readable content.
    """

    root = _root(memory_root)
    shared = root / "shared"
    manager = root / "manager"
    teacher = root / "teacher"
    proposal_root = root / "proposals" / "teacher"

    manager_files = list(_shared_files(root))
    manager_files.extend(_markdown_files(manager))
    for proposal in teacher_proposals:
        candidate = _root(proposal)
        try:
            candidate.relative_to(proposal_root.resolve())
        except ValueError as exc:
            raise MemoryStoreError("manager 只能授权 teacher proposal 目录内的候选") from exc
        if not candidate.is_file():
            raise MemoryStoreError(f"授权 proposal 不存在: {candidate}")
        manager_files.append(candidate)

    # 公共经验可读；案件状态、历史版本和局部案例必须精确授权。
    teacher_files = list(_existing_files(shared / name for name in
                         ('task_global.md', 'interfaces_tools.md', 'common_rules.md')))
    teacher_files.extend(_existing_files(teacher / name for name in ('global.md', 'operations.md')))
    for item in teacher_case_files:
        candidate = _root(item)
        if not candidate.is_file() or not (candidate.is_relative_to(teacher.resolve())
                                         or candidate.is_relative_to(shared.resolve())):
            raise MemoryStoreError('本案记忆必须是teacher/shared内的显式文件')
        teacher_files.append(candidate)
    for legacy in legacy_teacher_files:
        candidate = _root(legacy)
        if not candidate.is_file():
            raise MemoryStoreError(f"授权旧记忆不存在: {candidate}")
        if "sol_memory" not in candidate.parts:
            raise MemoryStoreError("历史 teacher 记忆只能来自 sol_memory")
        teacher_files.append(candidate)

    return MemoryAllowlists(
        manager_files=tuple(sorted(set(manager_files), key=str)),
        teacher_files=tuple(sorted(set(teacher_files), key=str)),
        teacher_proposal_root=proposal_root.resolve(),
    )


def _clean_teacher_status(value: Any, *, key: str | None = None) -> Any:
    if key in _FORBIDDEN_TEACHER_KEYS:
        return None
    if isinstance(value, Mapping):
        cleaned = {}
        for child_key, child_value in value.items():
            child_key = str(child_key)
            if child_key in _FORBIDDEN_TEACHER_KEYS:
                continue
            cleaned[child_key] = _clean_teacher_status(child_value, key=child_key)
        return cleaned
    if isinstance(value, list):
        return [_clean_teacher_status(item) for item in value]
    if isinstance(value, tuple):
        return [_clean_teacher_status(item) for item in value]
    return value


def teacher_node_status_view(status: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    """Project real ``loop.build_status`` output into teacher-safe fields.

    The projection intentionally excludes confirmation/final-grade data even
    if an upstream caller accidentally attaches those fields to the status.
    """

    nodes = status.get("nodes") if isinstance(status.get("nodes"), list) else []
    node_id = status.get("node_id")
    current = next(
        (node for node in nodes if isinstance(node, Mapping) and node.get("node_id") == node_id),
        {},
    )
    projection = {
        "source": source,
        "version_date": date.today().isoformat(),
        "status_seq": status.get("status_seq"),
        "stage": current.get("stage"),
        "node_id": node_id,
        "checkpoint": current.get("latest_checkpoint") or current.get("best_checkpoint"),
        "budget": current.get("budget_used") or current.get("budget"),
        "pending_failures": [],
        "diagnosis_queue": [],
        "blockers": [],
    }
    projection = {key: projection.get(key) for key in _TEACHER_NODE_STATUS_KEYS}
    return _clean_teacher_status(projection)


def update_node_status(
    memory_root: str | Path,
    status: Mapping[str, Any],
    *,
    source: str,
) -> Path:
    """Create a new shared node-status version from real loop status.

    Existing versions are never overwritten.  ``shared/node_status.md`` is a
    stable bootstrap template and is deliberately left untouched.
    """

    if not source:
        raise MemoryStoreError("node_status 必须记录来源")
    root = _root(memory_root)
    shared = root / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    view = teacher_node_status_view(status, source=source)
    seq = view.get("status_seq")
    if type(seq) is not int or seq < 0:
        raise MemoryStoreError("node_status 必须来自带 status_seq 的真实 loop.status")
    target = shared / f"node_status_{date.today().strftime('%Y%m%d')}_seq{seq}.md"
    if target.exists():
        raise FileExistsError(target)
    body = [
        "# Node Status",
        "",
        f"- source: `{source}`",
        f"- version_date: `{view['version_date']}`",
        "- policy: teacher-safe projection of host loop.status; no confirmation or final-grade data",
        "",
        "```json",
        json.dumps(view, ensure_ascii=False, indent=2, sort_keys=True),
        "```",
        "",
    ]
    target.write_text("\n".join(body), encoding="utf-8")
    return target.resolve()


def update_node_status_from_loop(
    experiment_root: str | Path,
    memory_root: str | Path,
    *,
    contract_id: str | None = None,
    active_pids: Iterable[int] = (),
) -> Path:
    """Publish teacher-safe shared status from the authoritative loop replay."""

    from .loop import build_status

    experiment = _root(experiment_root)
    status = build_status(
        experiment,
        contract_id=contract_id,
        active_pids=tuple(active_pids),
    )
    return update_node_status(
        memory_root,
        status,
        source=f"loop.status:{experiment}",
    )


def merge_teacher_proposal(
    memory_root: str | Path,
    proposal: str | Path,
    *,
    destination: str,
    source: str,
) -> Path:
    """Manager-controlled, append-only promotion of one teacher proposal.

    The destination must be one exact shared or manager markdown filename;
    existing memory is never overwritten.  Promotion records source, proposal
    path, and version date before embedding the candidate text verbatim.
    """

    root = _root(memory_root)
    proposal_root = (root / "proposals" / "teacher").resolve()
    candidate = _root(proposal)
    try:
        candidate.relative_to(proposal_root)
    except ValueError as exc:
        raise MemoryStoreError("只能合并 teacher proposal 目录中的候选") from exc
    if not candidate.is_file():
        raise MemoryStoreError(f"proposal 不存在: {candidate}")
    if not source:
        raise MemoryStoreError("合并必须记录来源")
    if not _FILE_NAME.fullmatch(destination):
        raise MemoryStoreError("destination 必须是单个安全 markdown 文件名")

    if destination.startswith("manager_"):
        destination_root = root / "manager"
    elif destination in _SAFE_SHARED_FILES or destination.startswith("common_rules_"):
        destination_root = root / "shared"
    else:
        raise MemoryStoreError("proposal 只能晋升到 shared 公共规则或 manager 私域")
    destination_root.mkdir(parents=True, exist_ok=True)
    stem = Path(destination).stem
    target = destination_root / f"{stem}_{date.today().strftime('%Y%m%d')}.md"
    if target.exists():
        raise FileExistsError(target)

    text = candidate.read_text(encoding="utf-8")
    body = (
        f"# Promoted Memory\n\n"
        f"- source: `{source}`\n"
        f"- proposal: `{candidate}`\n"
        f"- version_date: `{date.today().isoformat()}`\n"
        f"- status: `candidate-promoted`\n\n"
        f"{text.rstrip()}\n"
    )
    target.write_text(body, encoding="utf-8")
    return target.resolve()
