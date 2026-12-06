"""The "Sources:" line at the end of an answer. Built by the service from what the tools really returned, never by the model, so
it cannot cite something that was not read."""

from collections.abc import Sequence

from app.agent.tool_call import ToolOutcome

MAX_LABELS_PER_APP = 4


def build_source_line(outcomes: Sequence[ToolOutcome]) -> str:
    """"Sources: GitHub (owner/repo: path/to/file), Notion" from the successful connected-app calls (each carries
    data["source"] = {app, label, kind}). Items that were actually read are listed; searches only when nothing from that app
    was read. "" when no connected app was read."""
    apps: dict[str, dict[str, list[str]]] = {}
    for o in outcomes:
        src = o.data.get("source") if not o.is_error else None
        if not isinstance(src, dict) or not src.get("app"):
            continue
        entry = apps.setdefault(str(src["app"]), {"read": [], "search": []})
        label = str(src.get("label") or "").strip()
        bucket = entry["search" if src.get("kind") == "search" else "read"]
        if label not in bucket:
            bucket.append(label)
    parts: list[str] = []
    for app, entry in apps.items():
        labels = [lb for lb in (entry["read"] or entry["search"]) if lb][:MAX_LABELS_PER_APP]
        parts.append(f"{app} ({'; '.join(labels)})" if labels else app)
    return "Sources: " + ", ".join(parts) if parts else ""
