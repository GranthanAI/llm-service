"""Neutral tool types <-> Gemini function calling (functionDeclarations, functionCall / functionResponse parts)."""

import itertools
from collections.abc import Sequence
from typing import Any

from google.genai import types

from app.agent.tool_call import ToolCall, ToolChoice, ToolSpec, choice_name

# Gemini 3 rejects a function call in the current turn that has no thought signature. A call that came from another
# vendor (a fallback in the middle of a loop) has none, so this documented placeholder is sent instead.
SKIP_SIGNATURE = b"skip_thought_signature_validator"
_ids = itertools.count(1)


def tools_to_gemini(specs: Sequence[ToolSpec]) -> list[types.Tool]:
    if not specs:
        return []
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(name=s.name, description=s.description, parameters_json_schema=s.parameters)
        for s in specs
    ])]


def tool_config_to_gemini(choice: ToolChoice) -> types.ToolConfig:
    name = choice_name(choice)
    if name:
        cfg = types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=[name])
    else:
        mode = {"none": types.FunctionCallingConfigMode.NONE, "required": types.FunctionCallingConfigMode.ANY}.get(
            str(choice), types.FunctionCallingConfigMode.AUTO)
        cfg = types.FunctionCallingConfig(mode=mode)
    return types.ToolConfig(function_calling_config=cfg)


def messages_to_gemini(
    messages: Sequence[dict[str, Any]], dummy_signature: bool = False
) -> tuple[str | None, list[types.Content]]:
    """Neutral messages -> (system instruction, contents). The results of one assistant turn's calls become ONE user
    content of functionResponse parts. A call whose id was made up by us (Gemini sent none) travels without an id."""
    system: list[str] = []
    contents: list[types.Content] = []
    synthetic: set[str] = set()      # ids we made up (Gemini sent none): they are not sent back

    def add(role: str, parts: list[types.Part]) -> None:
        if not parts:
            return
        if contents and contents[-1].role == role and role == "user":
            contents[-1].parts = [*(contents[-1].parts or []), *parts]
        else:
            contents.append(types.Content(role=role, parts=parts))

    for m in messages:
        role = m.get("role", "user")
        text = str(m.get("content", "") or "")
        if role == "system":
            system.append(text)
        elif role == "tool":
            fr = types.FunctionResponse(
                name=m["name"], response={"error": text} if m.get("is_error") else {"output": text},
                **({} if m["tool_call_id"] in synthetic else {"id": m["tool_call_id"]}))
            add("user", [types.Part(function_response=fr)])
        elif role == "assistant":
            parts: list[types.Part] = [types.Part.from_text(text=text)] if text.strip() else []
            for i, c in enumerate(m.get("tool_calls") or []):
                sig = c.meta.get("thought_signature") or (SKIP_SIGNATURE if dummy_signature and i == 0 else None)
                if c.meta.get("synth_id"):
                    synthetic.add(c.id)
                fc = types.FunctionCall(name=c.name, args=c.args, **({} if c.id in synthetic else {"id": c.id}))
                parts.append(types.Part(function_call=fc, thought_signature=sig))
            if parts:
                contents.append(types.Content(role="model", parts=parts))
        elif text.strip():
            add("user", [types.Part.from_text(text=text)])
    return ("\n\n".join(s for s in system if s) or None), contents


def parse_parts(parts: Sequence[Any] | None) -> tuple[str, list[ToolCall]]:
    """A candidate's parts -> (visible text, tool calls). Thought parts are never text; a function call keeps its signature."""
    text: list[str] = []
    calls: list[ToolCall] = []
    for part in parts or []:
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            meta: dict[str, Any] = {}
            if getattr(part, "thought_signature", None):
                meta["thought_signature"] = part.thought_signature
            call_id = getattr(fc, "id", None)
            if not call_id:
                call_id, meta["synth_id"] = f"call_{next(_ids)}", True
            calls.append(ToolCall(id=str(call_id), name=str(fc.name), args=dict(fc.args or {}), meta=meta))
        elif getattr(part, "text", None) and not getattr(part, "thought", False):
            text.append(part.text)
    return "".join(text), calls
