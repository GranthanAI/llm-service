"""Neutral tool types <-> the OpenAI chat-completions tool format (also what Groq speaks, see groq.py)."""

import json
from collections.abc import Sequence
from typing import Any

from app.agent.tool_call import ToolCall, ToolChoice, ToolSpec, choice_name
from app.providers.tool_formats import error_prefixed, parse_json_args


def tools_to_openai(specs: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": s.name, "description": s.description, "parameters": s.parameters}}
        for s in specs
    ]


def tool_choice_to_openai(choice: ToolChoice) -> str | dict[str, Any]:
    name = choice_name(choice)
    if name:
        return {"type": "function", "function": {"name": name}}
    return choice if choice in ("auto", "none", "required") else "auto"  # type: ignore[return-value]


def messages_to_openai(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral messages -> chat messages: an assistant turn keeps its tool_calls, a tool result becomes role "tool"."""
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"],
                        "content": error_prefixed(str(m.get("content", "")), bool(m.get("is_error")))})
        elif role == "assistant" and m.get("tool_calls"):
            out.append({
                "role": "assistant", "content": m.get("content") or None,
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                    for c in m["tool_calls"]
                ],
            })
        else:
            out.append({k: v for k, v in m.items() if k in ("role", "content")})
    return out


def parse_tool_calls(vendor_calls: Sequence[Any]) -> list[ToolCall]:
    """The vendor's finished tool calls (SDK objects or dicts with id / function.name / function.arguments)."""
    calls: list[ToolCall] = []
    for i, vc in enumerate(vendor_calls):
        get = vc.get if isinstance(vc, dict) else lambda k, d=None, _o=vc: getattr(_o, k, d)
        fn = get("function") or {}
        fget = fn.get if isinstance(fn, dict) else lambda k, d=None, _o=fn: getattr(_o, k, d)
        args, problem = parse_json_args(fget("arguments"))
        meta = {"args_error": problem} if problem else {}
        calls.append(ToolCall(id=str(get("id") or f"call_{i}"), name=str(fget("name") or ""), args=args, meta=meta))
    return calls


class ToolCallAccumulator:
    """Streaming deltas (choice.delta.tool_calls) -> finished tool calls. Fragments of one call share an `index`."""

    def __init__(self) -> None:
        self._slots: dict[int, dict[str, Any]] = {}

    def add(self, deltas: Sequence[Any] | None) -> None:
        for d in deltas or []:
            index = int(getattr(d, "index", 0) or 0)
            slot = self._slots.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if getattr(d, "id", None):
                slot["id"] = d.id
            fn = getattr(d, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    slot["name"] += fn.name
                if getattr(fn, "arguments", None):
                    slot["arguments"] += fn.arguments

    def finish(self) -> list[ToolCall]:
        raw = [self._slots[i] for i in sorted(self._slots)]
        return parse_tool_calls([
            {"id": s["id"], "function": {"name": s["name"], "arguments": s["arguments"]}} for s in raw if s["name"]
        ])
