"""ToolProvider: where tools come from. A provider only LISTS the tools it offers for a request and RUNS a call; it never
decides whether a tool is used (the model does) and never talks to a model.

The providers are singletons shared by every request, so nothing request-specific is stored on them: the per-request state
(e.g. "a write is already waiting for approval") lives in `ToolContext.state`, which exists for one request only."""

from dataclasses import dataclass, field
from typing import Any, Protocol

from app.agent.tool_call import ToolCall, ToolOutcome, ToolSpec


@dataclass
class ToolContext:
    user_id: str
    conversation_id: str = ""
    message_id: str = ""
    trace_id: str = ""
    mode: str = "default"
    # Free-form per-request state owned by the providers (one key per provider). Never shared between requests.
    state: dict[str, Any] = field(default_factory=dict)


class ToolProvider(Protocol):
    async def list_for(self, ctx: ToolContext) -> list[ToolSpec]:
        """The tools this provider offers for THIS request (per user, per mode). Never raises: a provider that cannot list
        returns []."""
        ...

    async def call(self, ctx: ToolContext, call: ToolCall) -> ToolOutcome:
        """Run one call this provider listed. Always returns an outcome; a failure is an outcome with is_error=True."""
        ...
