"""The last resort of an answer that needs tools: when every tool-capable model failed (or none fits its budget), the safety-net
model (config/models.yaml `safety_net`, the Free plan's model) writes the answer WITHOUT tools from what the turn already gathered.

The conversation the loop kept is in the neutral tool format (assistant turns with calls, `tool` turns with results). A model that
takes no tools cannot read that, so it is flattened here: a result becomes a user message "Result of <tool>: ...", the calls
disappear, and the system message gets a note that tools are gone. The results keep the untrusted wrapper they already have."""

from collections.abc import AsyncIterator
from typing import Any, Protocol

from app.context_window.models import TrimmedPrompt
from app.prompts.repository import PromptRepository


class LastResort(Protocol):
    def answer(self, messages: list[dict[str, Any]], params: dict[str, Any]) -> AsyncIterator[str]: ...


def plain_view(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """The same conversation without tool turns, `note` appended to the system message, neighbouring same-role messages merged."""
    out: list[dict[str, Any]] = []

    def add(role: str, content: str) -> None:
        if not content.strip():
            return
        if out and out[-1]["role"] == role and role != "system":
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})

    for m in messages:
        role, content = m.get("role"), m.get("content")
        text = content if isinstance(content, str) else ("" if content is None else str(content))
        if role == "tool":
            label = f"Result of {m.get('name', 'a tool')}" + (" (failed)" if m.get("is_error") else "")
            add("user", f"[{label}]\n{text}")
        elif role in ("system", "user", "assistant"):
            add(role, text)
    for m in out:
        if m["role"] == "system":
            m["content"] += "\n\n" + note
            return out
    return [{"role": "system", "content": note}] + out


class SafetyNetAnswer:
    """Answers through a chain holding only the safety-net model."""

    def __init__(self, chain: Any, prompts: PromptRepository):
        self.chain = chain
        self.prompts = prompts

    async def answer(self, messages: list[dict[str, Any]], params: dict[str, Any]) -> AsyncIterator[str]:
        note = self.prompts.render("agent.last_resort").strip()
        prompt = TrimmedPrompt(messages=plain_view(messages, note), mode="default")
        async for token in self.chain.generate_stream(prompt, params):
            yield token
