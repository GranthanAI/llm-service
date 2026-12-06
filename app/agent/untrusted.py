"""What the model reads of a tool result: wrapped as untrusted data and cut to what is left of the answer's result budget."""

import re

from app.agent.tool_call import ToolOutcome

_ATTR = re.compile(r"[^a-zA-Z0-9_-]")
_MAX_ERROR_CHARS = 500
CUT_NOTE = "\n[result cut to fit the budget]"
OMITTED = "[result omitted: the budget for tool results in this answer is used up]"


def _safe_attr(value: object) -> str:
    return _ATTR.sub("", str(value))[:64]


def wrap_outcome(outcome: ToolOutcome, remaining_chars: int) -> tuple[str, int]:
    """(text for the model, characters of the budget it used).

    A normal result is the user's own data or the open web's text: it is wrapped in a tag that says `untrusted="true"`, a closing
    tag inside it is broken so it cannot end the wrapper early, and it is cut so that ALL results of the answer together stay
    within the budget. A failure is a short text of ours (not charged to the budget), and a pending-approval notice is an
    instruction from the service to the model: neither is wrapped as untrusted."""
    if outcome.is_error:
        return outcome.content[:_MAX_ERROR_CHARS], 0
    if "connector_action" in outcome.data:
        return outcome.content, 0
    conn = outcome.data.get("connector")
    if isinstance(conn, dict):
        tag = "connector_result"
        attrs = f'app="{_safe_attr(conn.get("app_id", ""))}" tool="{_safe_attr(conn.get("tool", outcome.name))}"'
    else:
        tag, attrs = "tool_result", f'tool="{_safe_attr(outcome.name)}"'
    if remaining_chars <= 0:
        return f'<{tag} {attrs} untrusted="true">\n{OMITTED}\n</{tag}>', 0
    content = outcome.content
    if len(content) > remaining_chars:
        content = content[:remaining_chars] + CUT_NOTE
    content = content.replace(f"</{tag}", f"<​/{tag}")
    note = "\n[the app returned a shortened result]" if isinstance(conn, dict) and conn.get("truncated") else ""
    return f'<{tag} {attrs} untrusted="true">\n{content}{note}\n</{tag}>', min(len(outcome.content), remaining_chars)
