"""Provider-neutral tool-calling types.

Nothing here knows a vendor. Each provider's translator (app/providers/tool_formats/) converts a ToolSpec to the vendor's
tool definition and a ToolOutcome to the vendor's tool-result message, and converts the vendor's tool-call answer back to
ToolCall. The conversation the loop keeps is a list of plain dicts in one neutral shape:

    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}          (the model's turn; tool_calls may be absent)
    {"role": "tool", "tool_call_id": str, "name": str, "content": str, "is_error": bool}   (one per executed call)

A model that supports tools yields a stream of TextDelta | ToolCall | Done from generate_with_tools(); every adapter yields
exactly this stream, so the loop and the chain never care which vendor answered.
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call: JSON-Schema `parameters` (an object schema), as every vendor takes it."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    # May the user pick this tool in the tool picker (it then runs first)? Service-side only: never sent to a model.
    user_selectable: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class ToolCall:
    """One call the model asked for. `id` pairs it with its result; `meta` is vendor data that must travel back with the
    call untouched (e.g. Gemini's thought signature) and that no other code reads."""

    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass
class ToolOutcome:
    """What a tool provider returns for one ToolCall. `content` is the text the model reads; `data` carries structured
    side information for the service only (sources, a pending action, raw search results), never sent to the model."""

    call_id: str
    name: str
    content: str
    is_error: bool = False
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int = 0


@dataclass(frozen=True)
class Done:
    """The model's turn is over. `stop` is "end" (finished), "tool_use" (it asked for tool calls) or "length" (cut off)."""

    usage: Usage = field(default_factory=Usage)
    stop: str = "end"


ModelEvent = TextDelta | ToolCall | Done

# "auto" the model decides | "none" it must answer in text | "required" it must call some tool | {"name": n} it must call n
ToolChoice = str | dict[str, str]


@runtime_checkable
class ModelWithTools(Protocol):
    """A model that can be offered tools. The loop depends on this, not on any adapter."""

    parallel_tools: bool

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        tool_choice: ToolChoice = "auto",
        params: dict[str, Any] | None = None,
    ) -> AsyncIterator[ModelEvent]: ...


def assistant_turn(text: str, calls: Sequence[ToolCall]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = list(calls)
    return msg


def tool_turn(call: ToolCall, content: str, is_error: bool = False) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content, "is_error": is_error}


def choice_name(tool_choice: ToolChoice) -> str | None:
    """The tool name of a forced choice ({"name": n}), else None."""
    return tool_choice.get("name") if isinstance(tool_choice, dict) else None
