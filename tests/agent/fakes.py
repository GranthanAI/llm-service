"""Scripted doubles for the agent: a model that plays a fixed sequence of turns (never a real vendor) and a toolset of plain async handlers."""

import asyncio
from collections.abc import Callable
from typing import Any

from app.agent.tool_call import Done, TextDelta, ToolCall, ToolOutcome, ToolSpec, Usage
from app.providers.usage_hook import report_usage


class ScriptedModel:
    """generate_with_tools plays turn N of `turns`; each turn is a list of events (TextDelta / ToolCall) or an Exception to raise.
    When the script runs out it answers "done". Everything the loop sent is recorded."""

    def __init__(self, turns: list[Any], parallel: bool = True, name: str = "scripted", usage: Usage | None = None,
                 report: bool = False):
        self.turns = list(turns)
        self.parallel_tools = parallel
        self.name = name
        self.provider_name = self.model_name = name
        self.think_spec: Any = None
        self.usage = usage or Usage(100, 20)
        self.report = report            # report each turn's usage to the request's collector, as a real adapter does
        self.requests: list[dict[str, Any]] = []
        self.plain_requests: list[Any] = []
        self.plain_text = ("plain ", "answer")

    async def generate_with_tools(self, messages, tools, tool_choice="auto", params=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": [t.name for t in tools], "choice": tool_choice})
        turn = self.turns.pop(0) if self.turns else [TextDelta("done")]
        if isinstance(turn, Exception):
            raise turn
        calls = [e for e in turn if isinstance(e, ToolCall)]
        for event in turn:
            if isinstance(event, Exception):
                raise event
            yield event
        if self.report:
            report_usage(params, provider="anthropic", model=self.name, input_tokens=self.usage.input_tokens,
                         output_tokens=self.usage.output_tokens)
        yield Done(self.usage, "tool_use" if calls else "end")

    async def stream(self, messages, params=None):
        """The plain (no tools) streaming call of a text answer, for requests that are answered without the loop."""
        self.plain_requests.append(messages)
        for piece in self.plain_text:
            yield piece

    @property
    def choices(self) -> list[Any]:
        return [r["choice"] for r in self.requests]


class FakeToolset:
    """specs + handlers by tool name; records calls and the highest number of calls running at once."""

    def __init__(self, handlers: dict[str, Callable[[ToolCall], Any]] | None = None, delay: float = 0.0):
        self.handlers = handlers or {}
        self.delay = delay
        self.called: list[ToolCall] = []
        self.running = 0
        self.max_running = 0
        self._specs = [ToolSpec(n, f"{n} tool") for n in self.handlers]

    @property
    def specs(self) -> list[ToolSpec]:
        return self._specs

    def has(self, name: str) -> bool:
        return name in self.handlers

    async def call(self, call: ToolCall) -> ToolOutcome:
        self.called.append(call)
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            result = self.handlers[call.name](call)
            if asyncio.iscoroutine(result):
                result = await result
            return result if isinstance(result, ToolOutcome) else ToolOutcome(call.id, call.name, str(result))
        finally:
            self.running -= 1


def call(name: str, args: dict | None = None, id: str | None = None) -> ToolCall:
    return ToolCall(id or f"c_{name}", name, args or {})


class Prompts:
    """A PromptRepository double for the loop's refusals."""

    def get(self, prompt_id):
        raise NotImplementedError

    def render(self, prompt_id: str, **variables) -> str:
        return f"[{prompt_id}]"


async def collect(agen) -> list[str]:
    return [t async for t in agen]
