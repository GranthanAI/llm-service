"""Neutral tool types <-> the Anthropic Messages API (tool_use / tool_result blocks, cache_control)."""

from collections.abc import Sequence
from typing import Any

from app.agent.tool_call import ToolCall, ToolChoice, ToolSpec, choice_name
from app.providers.tool_formats import parse_json_args

EPHEMERAL = {"type": "ephemeral"}


def tools_to_anthropic(specs: Sequence[ToolSpec], cache: bool = True) -> list[dict[str, Any]]:
    """Tool definitions; the cache breakpoint on the LAST tool makes the whole array one cached prefix."""
    tools = [{"name": s.name, "description": s.description, "input_schema": s.parameters or {"type": "object", "properties": {}}}
             for s in specs]
    if cache and tools:
        tools[-1]["cache_control"] = dict(EPHEMERAL)
    return tools


def tool_choice_to_anthropic(choice: ToolChoice, parallel: bool = True) -> dict[str, Any]:
    name = choice_name(choice)
    if choice == "none":
        return {"type": "none"}
    if name:
        out: dict[str, Any] = {"type": "tool", "name": name}
    elif choice == "required":
        out = {"type": "any"}
    else:
        out = {"type": "auto"}
    if not parallel:
        out["disable_parallel_tool_use"] = True
    return out


def messages_to_anthropic(
    messages: Sequence[dict[str, Any]], cache_system: bool = True, cache_tail: bool = False
) -> tuple[str | list[dict[str, Any]] | None, list[dict[str, Any]]]:
    """Neutral messages -> (system, messages). System messages are joined (a cached block when `cache_system`); roles alternate
    and start with the user; the results of one assistant turn's calls form ONE user message of tool_result blocks (before any
    text, as the API requires). `cache_tail` marks the last block of the last message as a cache breakpoint (a growing tool
    loop re-sends everything before it on every step)."""
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        role = m.get("role", "user")
        text = str(m.get("content", "") or "")
        if role == "system":
            if text.strip():
                system_parts.append(text)
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": text or "(empty)",
                          **({"is_error": True} if m.get("is_error") else {})}])
        elif role == "assistant":
            blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text.strip() else []
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.get("tool_calls") or []]
            add("assistant", blocks)
        elif text.strip():
            blocks = [{"type": "text", "text": text}]
            # a tool_result block must lead its user message: text after results is fine, results after text is not
            add("user", blocks)
    if not out:
        out.append({"role": "user", "content": [{"type": "text", "text": "Hello"}]})
    elif out[0]["role"] == "assistant":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(earlier conversation)"}]})
    if cache_tail and out and out[-1]["content"]:
        out[-1]["content"][-1] = {**out[-1]["content"][-1], "cache_control": dict(EPHEMERAL)}
    joined = "\n\n".join(system_parts)
    system: str | list[dict[str, Any]] | None
    if not joined:
        system = None
    elif cache_system:
        system = [{"type": "text", "text": joined, "cache_control": dict(EPHEMERAL)}]
    else:
        system = joined
    return system, out


def parse_content(blocks: Sequence[Any]) -> tuple[str, list[ToolCall]]:
    """A finished assistant message's content blocks -> (text, tool calls)."""
    text: list[str] = []
    calls: list[ToolCall] = []
    for b in blocks:
        kind = getattr(b, "type", None) if not isinstance(b, dict) else b.get("type")
        get = (lambda k, _b=b: _b.get(k)) if isinstance(b, dict) else (lambda k, _b=b: getattr(_b, k, None))
        if kind == "text" and get("text"):
            text.append(str(get("text")))
        elif kind == "tool_use":
            args, problem = parse_json_args(get("input"))
            calls.append(ToolCall(id=str(get("id")), name=str(get("name")), args=args,
                                  meta={"args_error": problem} if problem else {}))
    return "".join(text), calls


class ToolUseAssembler:
    """Streaming events -> tool calls: content_block_start (a tool_use block opens), input_json_delta (its JSON arrives in
    pieces), content_block_stop (it is complete). Feed every event to feed(); finished calls come from finish()."""

    def __init__(self) -> None:
        self._open: dict[int, dict[str, Any]] = {}
        self._done: list[ToolCall] = []

    def feed(self, event: Any) -> None:
        etype = getattr(event, "type", "")
        index = int(getattr(event, "index", 0) or 0)
        if etype == "content_block_start":
            block = event.content_block
            if getattr(block, "type", "") == "tool_use":
                self._open[index] = {"id": block.id, "name": block.name, "json": ""}
        elif etype == "content_block_delta" and index in self._open:
            if getattr(event.delta, "type", "") == "input_json_delta":
                self._open[index]["json"] += event.delta.partial_json or ""
        elif etype == "content_block_stop" and index in self._open:
            slot = self._open.pop(index)
            args, problem = parse_json_args(slot["json"])
            self._done.append(ToolCall(id=slot["id"], name=slot["name"], args=args,
                                       meta={"args_error": problem} if problem else {}))

    def finish(self) -> list[ToolCall]:
        return list(self._done)
