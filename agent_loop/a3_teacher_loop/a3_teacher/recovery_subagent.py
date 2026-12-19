"""Controlled subagent boundary for recovery orchestration.

The installed DSH host exposes subagents to the host agent, not as a stable
Python API inside AgentProject.  This module therefore never pretends to call
DSH.  It provides a small JSONL protocol and an explicit runner injection
point.  Production wiring may inject a trusted runner later; without one the
entrypoint returns ``unavailable`` and performs no model/network call.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, TextIO


PROTOCOL = "recovery-subagent/v1"
MAX_TASK = 256
MAX_PAYLOAD_BYTES = 128 * 1024


class SubagentProtocolError(ValueError):
    """Request or response violated the controlled boundary."""


class SubagentUnavailable(RuntimeError):
    """No trusted programmatic DSH subagent runner has been installed."""


@dataclass(frozen=True)
class Request:
    request_id: str
    task: str
    payload: dict[str, Any]
    contract: str
    budget: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "op": "invoke",
            "request_id": self.request_id,
            "task": self.task,
            "payload": self.payload,
            "contract": self.contract,
            "budget": self.budget,
        }


def _request(value: Any) -> Request:
    if not isinstance(value, dict) or value.get("protocol") != PROTOCOL or value.get("op") != "invoke":
        raise SubagentProtocolError("expected recovery-subagent/v1 invoke")
    required = {"request_id", "task", "payload", "contract", "budget"}
    if set(value) != {"protocol", "op", *required}:
        raise SubagentProtocolError("unknown or missing request fields")
    if not all(isinstance(value[k], str) and value[k].strip() for k in ("request_id", "task", "contract")):
        raise SubagentProtocolError("request identifiers must be non-empty strings")
    if len(value["task"]) > MAX_TASK:
        raise SubagentProtocolError("task too long")
    if not isinstance(value["payload"], dict):
        raise SubagentProtocolError("payload must be an object")
    if type(value["budget"]) is not int or not 1 <= value["budget"] <= 3:
        raise SubagentProtocolError("budget must be an integer in 1..3")
    if len(json.dumps(value["payload"], ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise SubagentProtocolError("payload too large")
    return Request(value["request_id"], value["task"], value["payload"], value["contract"], value["budget"])


def invoke(request: Request | dict[str, Any], runner: Callable[[Request], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Invoke an explicitly injected trusted runner, never an implicit model.

    ``runner`` is intentionally required for a successful call.  A future DSH
    integration can adapt its host-side callback to this signature without
    changing the recovery protocol.
    """
    req = _request(request.as_dict() if isinstance(request, Request) else request)
    if runner is None:
        raise SubagentUnavailable("DSH subagent has no programmatic AgentProject API")
    result = runner(req)
    if not isinstance(result, dict) or result.get("status") not in {"ok", "error"}:
        raise SubagentProtocolError("runner must return an object with status ok/error")
    if ("protocol" in result and result["protocol"] != PROTOCOL
            or "request_id" in result and result["request_id"] != req.request_id):
        raise SubagentProtocolError("runner response binding mismatch")
    return {"protocol": PROTOCOL, "request_id": req.request_id, **result}


def serve(stdin: TextIO, stdout: TextIO, runner: Callable[[Request], dict[str, Any]] | None = None) -> None:
    """Process one JSONL request and emit one JSONL response.

    The default path is a truthful controlled refusal; it does not fabricate a
    subagent result and does not access credentials, network, or model APIs.
    """
    line = stdin.readline()
    if not line:
        return
    try:
        req = _request(json.loads(line))
        try:
            response = invoke(req, runner)
        except SubagentUnavailable as exc:
            response = {"protocol": PROTOCOL, "request_id": req.request_id, "status": "unavailable", "reason": str(exc)}
        except Exception as exc:
            response = {"protocol": PROTOCOL, "request_id": req.request_id, "status": "error", "error_type": type(exc).__name__, "reason": str(exc)[:200]}
    except Exception as exc:
        response = {"protocol": PROTOCOL, "status": "error", "error_type": type(exc).__name__, "reason": str(exc)[:200]}
    stdout.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
    stdout.flush()
