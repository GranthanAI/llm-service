"""Translators between the neutral tool types (app/agent/tool_call.py) and each vendor's native tool-calling format.

One module per vendor, beside the adapter that uses it. A translator only converts: it never calls a model, runs a tool or
decides anything."""

import json
from typing import Any


def parse_json_args(raw: Any) -> tuple[dict[str, Any], str | None]:
    """Tool arguments as a dict, from a JSON string or an already parsed value. A second value says what was wrong
    (None = fine); the dict is then empty so the tool can report the missing values."""
    if isinstance(raw, dict):
        return dict(raw), None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}, "arguments were not valid JSON"
    if not isinstance(value, dict):
        return {}, "arguments were not a JSON object"
    return value, None


def error_prefixed(content: str, is_error: bool) -> str:
    """For vendors with no error flag on a tool result: make the failure plain in the text itself."""
    if is_error and not content.lower().startswith("error"):
        return "Error: " + content
    return content
