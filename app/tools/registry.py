"""
Tool Registry.
Implements LLD v2.0 Section 15.2.
"""

import asyncio
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import structlog

from app.agent.tool_call import ToolCall, ToolOutcome, ToolSpec
from app.config.logging import get_logger
from app.exceptions.tool import UnknownToolError
from app.models.tool import ToolSchema
from app.tools.base import BaseTool
from app.tools.provider import ToolContext, ToolProvider

# Tools that exist only for the request being served (the user's connected apps). A ContextVar, not registry state:
# concurrent requests of different users never see each other's tools, and asyncio tasks (LangGraph nodes included) copy it.
_request_tools: ContextVar[dict[str, BaseTool] | None] = ContextVar("request_tools", default=None)


class ToolRegistry:
    """
    Registry holding registered BaseTool instances and their activation states.
    Injected via DI container; not a global singleton.
    """

    def __init__(self, logger: structlog.stdlib.BoundLogger | None = None):
        self._tools: dict[str, BaseTool] = {}
        self._enabled: set[str] = set()
        self.logger = logger or get_logger("tool_registry")

    def register(self, tool: BaseTool, enabled: bool = True) -> None:
        """Register a new tool instance in the registry."""
        self._tools[tool.name] = tool
        if enabled:
            self._enabled.add(tool.name)
        self.logger.info(
            "Tool registered",
            tool_name=tool.name,
            version=tool.version,
            enabled=enabled,
        )

    @contextmanager
    def request_tools(self, extra: Iterable[BaseTool]) -> Iterator[None]:
        """Within the block, get(), is_enabled(), list_tools() and get_all_schemas() see the global tools PLUS `extra`.
        The global registry is never modified; a global tool is never shadowed by an extra of the same name."""
        token = _request_tools.set({t.name: t for t in extra})
        try:
            yield
        finally:
            _request_tools.reset(token)

    @staticmethod
    def _extra() -> dict[str, BaseTool]:
        return _request_tools.get() or {}

    def has_request_tools(self) -> bool:
        return bool(self._extra())

    def get(self, name: str) -> BaseTool:
        """Retrieve tool by name if registered and enabled."""
        if name not in self._tools and name in self._extra():
            return self._extra()[name]
        if name not in self._tools:
            raise UnknownToolError(
                f"Tool '{name}' is not registered in ToolRegistry", tool_name=name
            )
        if name not in self._enabled:
            raise UnknownToolError(f"Tool '{name}' is disabled in ToolRegistry", tool_name=name)
        return self._tools[name]

    def is_enabled(self, name: str) -> bool:
        """Check if tool is registered and enabled."""
        if name in self._tools:
            return name in self._enabled
        return name in self._extra()

    def is_user_selectable(self, name: str) -> bool:
        """Enabled AND offered to users for manual selection (see ToolSchema.user_selectable)."""
        return self.is_enabled(name) and self.get(name).get_schema().user_selectable

    def enable(self, name: str) -> None:
        """Enable a registered tool."""
        if name in self._tools:
            self._enabled.add(name)
            self.logger.info("Tool enabled", tool_name=name)

    def disable(self, name: str) -> None:
        """Disable a registered tool."""
        self._enabled.discard(name)
        self.logger.info("Tool disabled", tool_name=name)

    def list_tools(self, capability_filter: str | None = None) -> list[ToolSchema]:
        """Return list of ToolSchemas for all enabled tools."""
        schemas: list[ToolSchema] = []
        extra = {n: t for n, t in self._extra().items() if n not in self._tools}
        for name in sorted(self._enabled | set(extra)):
            tool = self._tools[name] if name in self._tools else extra[name]
            schema = tool.get_schema()
            if capability_filter is None or capability_filter.lower() in schema.description.lower():
                schemas.append(schema)
        return schemas

    def get_all_schemas(self) -> list[dict[str, Any]]:
        """Return raw dict schemas of all enabled tools for Request Analyzer prompt injection."""
        return [
            tool.get_schema().model_dump()
            for name, tool in self._tools.items()
            if name in self._enabled
        ] + [t.get_schema().model_dump() for n, t in self._extra().items() if n not in self._tools]


class RequestToolset:
    """The tools of ONE request: the composite of every ToolProvider's list for this user and mode.

    Built per request, never registered anywhere global, gone when the request ends. The agent loop offers `specs` to the
    model and sends each of the model's calls to `call()`, which routes it to the provider that listed that name. Smart and
    deep-research graph nodes use the same object, so there is no second path to the connected apps."""

    def __init__(self, providers: Sequence[ToolProvider], ctx: ToolContext, logger: structlog.stdlib.BoundLogger | None = None):
        self.ctx = ctx
        self._providers = list(providers)
        self._owner: dict[str, ToolProvider] = {}
        self._specs: dict[str, ToolSpec] = {}
        self.logger = logger or get_logger("request_toolset")
        self.prepared = False

    async def prepare(self) -> "RequestToolset":
        """List every provider (concurrently). A provider that fails to list contributes nothing: tools never stop an answer."""
        results = await asyncio.gather(*(p.list_for(self.ctx) for p in self._providers), return_exceptions=True)
        for provider, listed in zip(self._providers, results, strict=True):
            if isinstance(listed, BaseException):
                self.logger.warning("tool_provider_unavailable", provider=type(provider).__name__, error=type(listed).__name__)
                continue
            for spec in listed:
                if spec.name not in self._owner:        # the first provider to list a name owns it
                    self._owner[spec.name] = provider
                    self._specs[spec.name] = spec
        self.prepared = True
        return self

    @property
    def specs(self) -> list[ToolSpec]:
        """Offered to the model, in a fixed order (by name) so the tools array is a stable, cacheable prefix."""
        return [self._specs[n] for n in sorted(self._specs)]

    @property
    def names(self) -> list[str]:
        return sorted(self._specs)

    def has(self, name: str) -> bool:
        return name in self._owner

    def spec(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def __bool__(self) -> bool:
        return bool(self._owner)

    async def call(self, call: ToolCall) -> ToolOutcome:
        provider = self._owner.get(call.name)
        if provider is None:
            return ToolOutcome(call.id, call.name, f"Unknown tool '{call.name}'. Use only the tools you were given.", is_error=True)
        try:
            return await provider.call(self.ctx, call)
        except Exception as exc:  # noqa: BLE001 - a tool failure is a result the model reads, never a crashed answer
            self.logger.warning("tool_call_crashed", tool=call.name, error=type(exc).__name__)
            return ToolOutcome(call.id, call.name, f"The tool '{call.name}' failed unexpectedly.", is_error=True)
