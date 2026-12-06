"""ConnectorToolProvider: the user's connected apps (GitHub, Notion, ...) as native tools, run by connector-service.

connector-service stays the gateway: it holds the tokens, enforces the allow-list and the plan, asks for approval before a
write and keeps the audit trail. This provider only lists the user's tools (cached per user by the client) and forwards
calls through the same internal API. The model-facing texts of the failures are the ones the old path already used."""

import re
from typing import Any

from app.agent.tool_call import ToolCall, ToolOutcome, ToolSpec
from app.prompts.repository import render_prompt
from app.tools.connector import ConnectorRequestState, app_display_name, error_text
from app.tools.connector_client import (
    CallConfirmation,
    CallError,
    CallOk,
    ConnectorClient,
    ConnectorToolInfo,
)
from app.tools.provider import ToolContext

_KEY = "connector"
_UUID = re.compile(r"^[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}$", re.IGNORECASE)
_SEARCHY = re.compile(r"search|list|find|query", re.IGNORECASE)
_PATH_KEYS = ("path", "file_path", "filepath", "filename", "url", "title", "name", "page_id", "id")
_ONE_ACTION = "One action at a time: another action is already waiting for the user's approval."


def source_label(args: dict[str, Any]) -> str:
    """A short, human label for what a call read, from its own arguments: "owner/repo: path", a page title or link, or the
    search query. Built by the service, never by the model. Opaque ids (UUIDs) are left out."""
    def clean(v: object, limit: int = 90) -> str:
        text = " ".join(str(v).split())
        return text if len(text) <= limit else text[: limit - 1] + "…"

    owner, repo = args.get("owner"), args.get("repo") or args.get("repository")
    head = f"{clean(owner, 40)}/{clean(repo, 60)}" if owner and repo else clean(repo, 100) if repo else ""
    detail = next((clean(args[k]) for k in _PATH_KEYS if isinstance(args.get(k), str) and args[k].strip()
                   and not _UUID.match(args[k].strip())), "")
    if not head and not detail and isinstance(args.get("query"), str) and args["query"].strip():
        detail = f"search: {clean(args['query'], 60)}"
    return f"{head}: {detail}" if head and detail else head or detail


class ConnectorToolProvider:
    def __init__(self, client: ConnectorClient):
        self.client = client

    @staticmethod
    def _spec(info: ConnectorToolInfo) -> ToolSpec:
        description = info.description
        if info.when_to_use:
            description += f" Use when: {info.when_to_use}"
        if info.when_not_to_use:
            description += f" Do not use when: {info.when_not_to_use}"
        if info.risk == "write":
            description += " This changes data in the user's app: it asks the user for approval first, so call it only when they explicitly asked for the change."
        return ToolSpec(info.name, description, info.parameters or {"type": "object", "properties": {}},
                        user_selectable=info.user_selectable and info.risk != "write")

    async def list_for(self, ctx: ToolContext) -> list[ToolSpec]:
        infos = await self.client.list_tools(ctx.user_id)         # never raises: an outage is an empty list
        ctx.state[_KEY] = {"infos": {i.name: i for i in infos}, "state": ConnectorRequestState()}
        return [self._spec(i) for i in infos]

    async def call(self, ctx: ToolContext, call: ToolCall) -> ToolOutcome:
        held: dict[str, Any] = ctx.state.get(_KEY) or {}
        info: ConnectorToolInfo | None = held.get("infos", {}).get(call.name)
        if info is None:
            return ToolOutcome(call.id, call.name, f"The tool '{call.name}' is not available.", is_error=True)
        state: ConnectorRequestState = held["state"]
        claimed_here = False
        if info.risk == "write":
            if state.write_claimed:
                return ToolOutcome(call.id, call.name, _ONE_ACTION, is_error=True, data={"code": "ONE_ACTION_AT_A_TIME"})
            state.write_claimed = claimed_here = True
        outcome = await self.client.call_tool(
            ctx.user_id, call.name, dict(call.args), request_message_id=ctx.message_id or None,
            conversation_id=ctx.conversation_id or None, trace_id=ctx.trace_id or None)
        if isinstance(outcome, CallOk):
            if claimed_here:
                state.write_claimed = False
            app = app_display_name(outcome.app_id)
            kind = "search" if _SEARCHY.search(info.name.split("__", 1)[-1]) else "read"
            return ToolOutcome(call.id, call.name, outcome.content, data={
                "connector": {"app_id": outcome.app_id, "tool": outcome.tool, "truncated": outcome.truncated},
                "source": {"app": app, "label": source_label(call.args), "kind": kind}})
        if isinstance(outcome, CallConfirmation):
            action = {"action_id": outcome.action_id, "app_id": outcome.app_id, "summary": outcome.summary, "expires_at": outcome.expires_at}
            state.actions.append(action)
            summary = " ".join(outcome.summary.split())[:500]
            return ToolOutcome(call.id, call.name, render_prompt("connectors.action_pending", summary=summary),
                               data={"connector_action": action})
        assert isinstance(outcome, CallError)
        if claimed_here:
            state.write_claimed = False
        return ToolOutcome(call.id, call.name, error_text(outcome.code, outcome.detail, info.app_id), is_error=True,
                           data={"code": outcome.code, **({"retry_after": outcome.retry_after} if outcome.retry_after else {})})
