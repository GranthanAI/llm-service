"""
HTTP client for connector-service (the user's connected apps), internal API v1.

  POST /internal/v1/tools/list  {user_id}                      -> the tools this user can use right now
  POST /internal/v1/tools/call  {user_id, tool, args, ...}     -> ok | confirmation_required | problem+json {code}

One long-lived httpx client. The tool list is cached in this process per user (an empty list for a short time, so a
user who connects an app sees it quickly; a non-empty one for longer). Any failure to list returns [] and is logged as
`connectors_unavailable`: a connector outage must never stop a chat answer. Arguments and result content are never
logged (they are the user's own data).
"""

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import httpx
import structlog

from app.config.logging import get_logger

EMPTY_TTL_S = 60.0
NON_EMPTY_TTL_S = 300.0
MAX_CACHED_USERS = 10_000


@dataclass(frozen=True)
class ConnectorToolInfo:
    name: str
    app_id: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    when_to_use: str = ""
    when_not_to_use: str = ""
    user_description: str = ""
    user_selectable: bool = False
    risk: str = "read"


@dataclass(frozen=True)
class CallOk:
    app_id: str
    tool: str
    content: str
    truncated: bool = False
    result_chars: int = 0


@dataclass(frozen=True)
class CallConfirmation:
    action_id: str
    app_id: str
    summary: str
    expires_at: str


@dataclass(frozen=True)
class CallError:
    code: str
    detail: str = ""
    retry_after: float | None = None


CallOutcome = CallOk | CallConfirmation | CallError


def _tool_from_wire(raw: dict[str, Any]) -> ConnectorToolInfo:
    return ConnectorToolInfo(
        name=str(raw["name"]), app_id=str(raw["app_id"]), description=str(raw.get("description", "")),
        parameters=dict(raw.get("parameters") or {}), when_to_use=str(raw.get("when_to_use", "")),
        when_not_to_use=str(raw.get("when_not_to_use", "")), user_description=str(raw.get("user_description", "")),
        user_selectable=bool(raw.get("user_selectable", False)), risk="write" if raw.get("risk") == "write" else "read")


class ConnectorClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        list_timeout_ms: int = 1500,
        call_timeout_ms: int = 15000,
        transport: httpx.AsyncBaseTransport | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
    ):
        self.logger = logger or get_logger("connector_client")
        self._list_timeout = list_timeout_ms / 1000.0
        self._call_timeout = call_timeout_ms / 1000.0
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, transport=transport)
        self._cache: OrderedDict[str, tuple[float, list[ConnectorToolInfo]]] = OrderedDict()

    async def aclose(self) -> None:
        await self._http.aclose()

    def invalidate(self, user_id: str | None = None) -> None:
        if user_id is None:
            self._cache.clear()
        else:
            self._cache.pop(user_id, None)

    async def list_tools(self, user_id: str) -> list[ConnectorToolInfo]:
        """The user's tools, from the process cache when fresh. Never raises: any error or timeout gives []."""
        now = time.monotonic()
        hit = self._cache.get(user_id)
        if hit is not None and hit[0] > now:
            self._cache.move_to_end(user_id)
            return list(hit[1])
        try:
            resp = await self._http.post("/internal/v1/tools/list", json={"user_id": user_id}, timeout=self._list_timeout)
            resp.raise_for_status()
            tools = [_tool_from_wire(t) for t in resp.json()["tools"]]
        except Exception as exc:  # noqa: BLE001 - every failure mode means "no connector tools for this request"
            self.logger.warning("connectors_unavailable", error=type(exc).__name__)
            return []
        self._cache[user_id] = (now + (NON_EMPTY_TTL_S if tools else EMPTY_TTL_S), tools)
        self._cache.move_to_end(user_id)
        while len(self._cache) > MAX_CACHED_USERS:
            self._cache.popitem(last=False)
        return list(tools)

    async def call_tool(
        self,
        user_id: str,
        tool: str,
        args: dict[str, Any],
        *,
        request_message_id: str | None = None,
        conversation_id: str | None = None,
        trace_id: str | None = None,
    ) -> CallOutcome:
        """One tool call. Always returns a typed outcome; transport failures become TIMEOUT / APP_UNAVAILABLE."""
        body: dict[str, Any] = {"user_id": user_id, "tool": tool, "args": args}
        for key, value in (("request_message_id", request_message_id), ("conversation_id", conversation_id), ("trace_id", trace_id)):
            if value:
                body[key] = value
        try:
            resp = await self._http.post("/internal/v1/tools/call", json=body, timeout=self._call_timeout)
        except httpx.TimeoutException:
            return CallError("TIMEOUT")
        except httpx.HTTPError:
            return CallError("APP_UNAVAILABLE")
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if resp.status_code == 200:
            try:
                status = data.get("status") or ("confirmation_required" if "action_id" in data else "ok")      # contract: status has a default
                if status == "confirmation_required":
                    return CallConfirmation(
                        action_id=str(data["action_id"]), app_id=str(data["app_id"]), summary=str(data["summary"]),
                        expires_at=str(data["expires_at"]))
                if status == "ok":
                    return CallOk(
                        app_id=str(data["app_id"]), tool=str(data.get("tool", tool)), content=str(data["content"]),
                        truncated=bool(data.get("truncated", False)), result_chars=int(data.get("result_chars", 0)))
            except (KeyError, TypeError, ValueError):
                pass
            return CallError("INTERNAL")
        retry_after: float | None = None
        raw_retry = resp.headers.get("retry-after")
        if raw_retry:
            try:
                retry_after = float(raw_retry)
            except ValueError:
                retry_after = None
        code = data.get("code")
        if not isinstance(code, str) or not code:
            code = "INTERNAL"
        self.logger.info("connector_call_failed", tool=tool, code=code, http_status=resp.status_code)
        return CallError(code, str(data.get("detail") or ""), retry_after)
