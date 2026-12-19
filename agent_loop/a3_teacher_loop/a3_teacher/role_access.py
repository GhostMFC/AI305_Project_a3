from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping


MANAGER_MODEL = ("yundou-gpt", "gpt-6-astra")
TEACHER_MODEL = ("yundou-gpt", "gpt-6.3-astra")


class RoleAccessError(PermissionError):
    pass


_MANAGER_TOOLS = frozenset({"status", "decide", "submit", "authorize_diagnosis", "authorize_teleop", "authorize_recovery", "read_file", "publish_memory_status", "merge_memory_proposal"})
_TEACHER_TOOLS = frozenset(
    {
        "archive_get",
        "archive_summary",
        "archive_view",
        "archive_zoom",
        "archive_actions",
        "diagnosis_check",
        "teleop_select_track",
        "teleop_observe",
        "teleop_act_submit",
        "teleop_action_status",
        "teleop_session_resume",
        "teleop_resume",
        "read_file",
        "write_proposal",
    }
)
_PREVIEW_MUTATING = frozenset(
    {
        "decide",
        "submit",
        "authorize_diagnosis",
        "authorize_teleop",
        "authorize_recovery",
        "publish_memory_status",
        "merge_memory_proposal",
        "teleop_act_submit",
        "teleop_session_resume",
        "teleop_resume",
        "teleop_select_track",
        "write_proposal",
    }
)


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


@dataclass
class RoleAccess:
    role: str
    session_id: str
    provider: str
    model: str
    case_id: str
    experiment_root: str | Path
    node_id: str | None = None
    contract_id: str | None = None
    archive: Any = None
    evidence_files: tuple[str | Path, ...] = ()
    memory_files: tuple[str | Path, ...] = ()
    proposal_root: str | Path | None = None
    teleop_run_ids: tuple[str, ...] = ()
    teleop_pair_ids: tuple[str, ...] = ()
    preview_only: bool = False
    _status_identity: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _status_value: Any = field(default=None, init=False, repr=False)
    _status_consumed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.role not in {"manager", "teacher"}:
            raise RoleAccessError(f"未知角色: {self.role}")
        expected = MANAGER_MODEL if self.role == "manager" else TEACHER_MODEL
        if (self.provider, self.model) != expected:
            raise RoleAccessError(
                f"{self.role} 模型路由不匹配: {(self.provider, self.model)!r}, 期望 {expected!r}"
            )
        if not self.session_id or not self.case_id:
            raise RoleAccessError("session_id 和 case_id 不能为空")
        self.experiment_root = _resolved(self.experiment_root)
        self.evidence_files = tuple(_resolved(path) for path in self.evidence_files)
        self.memory_files = tuple(_resolved(path) for path in self.memory_files)
        self.proposal_root = _resolved(self.proposal_root) if self.proposal_root else None
        self.teleop_run_ids = tuple(self.teleop_run_ids)
        self.teleop_pair_ids = tuple(self.teleop_pair_ids)

    def tools_for_role(self) -> tuple[str, ...]:
        tools = _MANAGER_TOOLS if self.role == "manager" else _TEACHER_TOOLS
        if self.preview_only:
            tools = tools - _PREVIEW_MUTATING
        return tuple(sorted(tools))

    def authorize_tool(self, name: str, args: Mapping[str, Any] | None = None) -> None:
        args = args or {}
        if name not in self.tools_for_role():
            raise RoleAccessError(f"角色 {self.role} 不允许工具: {name}")
        if self.role == "teacher":
            self._authorize_teacher(name, args)
        elif name == "read_file":
            self._authorize_read_path(args.get("path"))

    def _authorize_teacher(self, name: str, args: Mapping[str, Any]) -> None:
        if name.startswith("archive_") or name == "diagnosis_check":
            requested = args.get("case_id", self.case_id)
            if requested != self.case_id or self.archive is None:
                raise RoleAccessError("teacher 只能读取当前案件绑定档案")
            if name != "archive_get" and args.get("archive") != self.archive:
                raise RoleAccessError("archive 必须匹配宿主绑定标识")
            return
        if name.startswith("teleop_"):
            if "pair_id" in args:
                if args["pair_id"] not in self.teleop_pair_ids or args.get("track") not in {"A", "B"}:
                    raise RoleAccessError("teleop pair_id/track 未授权")
                return
            run_id = args.get("run_id")
            if run_id not in self.teleop_run_ids:
                raise RoleAccessError("teacher 只能访问宿主授权的 teleop run_id")
            return
        if name == "read_file":
            self._authorize_read_path(args.get("path"))
            return
        if name == "write_proposal":
            self._proposal_path(args.get("name"))

    def _authorize_read_path(self, path: Any) -> Path:
        if not isinstance(path, (str, Path)):
            raise RoleAccessError("read_file 需要 path")
        candidate = _resolved(path)
        allowed = set(self.evidence_files) | set(self.memory_files)
        if candidate not in allowed:
            raise RoleAccessError("teacher 文件读取必须命中精确授权清单")
        return candidate

    def read_file(self, path: str | Path) -> str:
        candidate = self._authorize_read_path(path)
        return candidate.read_text(encoding="utf-8")

    def _proposal_path(self, name: Any) -> Path:
        if self.role != "teacher":
            raise RoleAccessError("该角色无 proposal 权限")
        if self.preview_only:
            raise RoleAccessError("preview-only 禁止写 proposal")
        if self.proposal_root is None or not isinstance(name, str) or not name:
            raise RoleAccessError("proposal_root/name 未授权")
        candidate = (self.proposal_root / name).resolve()
        if candidate == self.proposal_root or ":" in name or "\\" in name or Path(name).is_absolute():
            raise RoleAccessError("proposal 名称非法")
        try:
            candidate.relative_to(self.proposal_root)
        except ValueError as exc:
            raise RoleAccessError("proposal 路径越界") from exc
        return candidate

    def write_proposal(self, name: str, text: str) -> Path:
        candidate = self._proposal_path(name)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        with candidate.open("x", encoding="utf-8") as stream:
            stream.write(text)
        return candidate

    def record_status(self, *, seq: int, node_id: str, contract_id: str, status: Any) -> None:
        if self.role != "manager":
            raise RoleAccessError("仅 manager 可登记 status 身份")
        if type(seq) is not int or seq <= 0 or not node_id or not contract_id:
            raise RoleAccessError("status seq 必须为正整数")
        if self.node_id is not None and node_id != self.node_id:
            raise RoleAccessError("status node_id 与宿主绑定不一致")
        if self.contract_id is not None and contract_id != self.contract_id:
            raise RoleAccessError("status contract_id 与宿主绑定不一致")
        self._status_identity = {
            "session_id": self.session_id,
            "seq": seq,
            "node_id": node_id,
            "contract_id": contract_id,
        }
        self._status_value = deepcopy(status)
        self._status_consumed = False

    def require_submission(self, identity: Mapping[str, Any], current_status: Any) -> None:
        if self.role != "manager":
            raise RoleAccessError("仅 manager 可提交决策")
        if self.preview_only:
            raise RoleAccessError("preview-only 禁止 manager 提交")
        required = {"session_id", "seq", "node_id", "contract_id"}
        if set(identity) != required:
            raise RoleAccessError("提交身份必须完整包含 session_id/seq/node_id/contract_id")
        if type(identity["seq"]) is not int:
            raise RoleAccessError("seq 必须为整数")
        if self._status_identity is None:
            raise RoleAccessError("提交前必须先执行 status")
        if self._status_consumed:
            raise RoleAccessError("该 status 身份已消费，必须重新执行 status")
        if dict(identity) != self._status_identity:
            raise RoleAccessError("提交身份与最近 status 不一致")
        if current_status != self._status_value:
            raise RoleAccessError("提交前账本状态已变化，必须重新执行 status")
        self._status_consumed = True

    def dispatch(
        self,
        name: str,
        args: Mapping[str, Any],
        handlers: Mapping[str, Callable[..., Any]],
        *,
        status_provider: Callable[[], Any] | None = None,
    ) -> Any:
        self.authorize_tool(name, args)
        handler = handlers.get(name)
        if handler is None:
            raise RoleAccessError(f"宿主未注册工具 handler: {name}")
        if self.role == "manager" and name in {"decide", "submit"}:
            if status_provider is None:
                raise RoleAccessError("manager 提交需要受信 status_provider")
            identity = {
                "session_id": args.get("session_id"),
                "seq": args.get("seq"),
                "node_id": args.get("node_id"),
                "contract_id": args.get("contract_id"),
            }
            self.require_submission(identity, status_provider())
        return handler(**dict(args))
