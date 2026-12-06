"""
ConnectorTool: one tool of one of the user's connected apps (Notion, GitHub, ...), run by connector-service.

Built per request from the user's tool list (see ConnectorToolset) and offered to the planner and the dispatcher through the
registry's per-request overlay; it is never registered globally. The tool never sees credentials: connector-service holds
them and does the app call.
"""

from dataclasses import dataclass, field

from app.models.tool import ToolParams, ToolResult, ToolSchema
from app.tools.base import BaseTool
from app.tools.connector_client import (
    CallConfirmation,
    CallError,
    CallOk,
    ConnectorClient,
    ConnectorToolInfo,
)

_APP_NAMES = {"notion": "Notion", "github": "GitHub"}


def app_display_name(app_id: str) -> str:
    return _APP_NAMES.get(app_id, app_id.replace("_", " ").replace("-", " ").title())


def error_text(code: str, detail: str, app_id: str) -> str:
    """The short text the answer (and the model) sees for a failed connector call."""
    app = app_display_name(app_id)
    if code == "NEEDS_REAUTH":
        return f"The user's {app} connection needs to be reconnected in Settings -> Connectors."
    if code == "TOOL_ERROR":
        return detail or f"{app} tool unavailable ({code})"
    if code in ("RATE_LIMITED", "APP_RATE_LIMITED"):
        return f"{app} is busy; try again shortly."
    if code in ("APP_UNAVAILABLE", "TIMEOUT"):
        return f"{app} did not respond."
    if code == "WRITE_NOT_IN_PLAN":
        return "The user's plan doesn't include actions in connected apps."
    if code == "WRITE_LIMIT_REACHED":
        return "Today's limit for actions in connected apps is reached."
    return f"{app} tool unavailable ({code})"


@dataclass
class ConnectorRequestState:
    """Shared by the connector tools of ONE request: only the first write in an answer is sent for approval."""

    write_claimed: bool = False
    actions: list[dict[str, str]] = field(default_factory=list)

    @property
    def action(self) -> dict[str, str] | None:
        return self.actions[0] if self.actions else None


class ConnectorTool(BaseTool):
    kind = "connector"

    def __init__(self, info: ConnectorToolInfo, client: ConnectorClient, state: ConnectorRequestState, call_timeout_ms: int = 15000):
        self.info = info
        self.client = client
        self.state = state
        self.name = info.name
        self.description = info.description
        self.timeout_ms = call_timeout_ms + 1000        # the client's own timeout fires first

    @property
    def is_write(self) -> bool:
        return self.info.risk == "write"

    def get_schema(self) -> ToolSchema:
        i = self.info
        return ToolSchema(
            name=i.name, description=i.description, parameters=i.parameters, when_to_use=i.when_to_use,
            when_not_to_use=i.when_not_to_use, user_description=i.user_description, user_selectable=i.user_selectable,
            risk=i.risk)

    async def execute(self, params: ToolParams) -> ToolResult:
        if not params.user_id:
            return self._fail("INTERNAL", "")
        claimed_here = False
        if self.is_write:
            if self.state.write_claimed:
                return ToolResult(
                    tool_name=self.name, success=False, error="One action at a time: another action is already waiting for the user's approval.",
                    metadata={"code": "ONE_ACTION_AT_A_TIME"})
            self.state.write_claimed = claimed_here = True
        outcome = await self.client.call_tool(
            params.user_id, self.name, dict(params.params), request_message_id=params.request_message_id,
            conversation_id=params.conversation_id, trace_id=params.trace_id)
        if isinstance(outcome, CallOk):
            if claimed_here:
                self.state.write_claimed = False
            return ToolResult(
                tool_name=self.name, success=True,
                data={"connector": {"app_id": outcome.app_id, "tool": outcome.tool, "content": outcome.content, "truncated": outcome.truncated,
                                    "params": dict(params.params)}})
        if isinstance(outcome, CallConfirmation):
            action = {"action_id": outcome.action_id, "app_id": outcome.app_id, "summary": outcome.summary, "expires_at": outcome.expires_at}
            self.state.actions.append(action)
            return ToolResult(tool_name=self.name, success=True, data={"connector_action": action})
        assert isinstance(outcome, CallError)
        if claimed_here:
            self.state.write_claimed = False
        return self._fail(outcome.code, outcome.detail, outcome.retry_after, dict(params.params))

    def _fail(self, code: str, detail: str, retry_after: float | None = None, params: dict | None = None) -> ToolResult:
        meta: dict[str, object] = {"code": code}
        if params is not None:
            meta["params"] = params
        if retry_after is not None:
            meta["retry_after"] = retry_after
        return ToolResult(tool_name=self.name, success=False, error=error_text(code, detail, self.info.app_id), metadata=meta)


class ConnectorToolset:
    """Builds the per-request overlay: the user's tools as ConnectorTool instances sharing one approval state."""

    def __init__(self, client: ConnectorClient, call_timeout_ms: int = 15000):
        self.client = client
        self.call_timeout_ms = call_timeout_ms

    async def for_user(self, user_id: str) -> tuple[list[ConnectorTool], ConnectorRequestState]:
        state = ConnectorRequestState()
        infos = await self.client.list_tools(user_id)
        return [ConnectorTool(i, self.client, state, self.call_timeout_ms) for i in infos], state
