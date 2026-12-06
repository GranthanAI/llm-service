"""The "Connected apps" block of the answering model's system prompt: one line per app, with the account named in the tools'
own descriptions (connector-service writes "Connected GitHub account: <login>.")."""

import re
from collections.abc import Sequence

from app.agent.tool_call import ToolSpec
from app.prompts.repository import PromptRepository

_ACCOUNT = re.compile(r"Connected [\w .-]+? account: ([^.]+(?:\.[\w-]+)*)\.")


def connected_app_lines(specs: Sequence[ToolSpec]) -> list[str]:
    apps: dict[str, str] = {}
    for spec in specs:
        if "__" not in spec.name:
            continue
        app_id = spec.name.split("__", 1)[0]
        match = _ACCOUNT.search(spec.description)
        if app_id not in apps or (match and not apps[app_id]):
            apps[app_id] = match.group(1).strip()[:64] if match else apps.get(app_id, "")
    return [f"- {app_id} (account: {account})" if account else f"- {app_id}" for app_id, account in sorted(apps.items())]


def connected_apps_block(specs: Sequence[ToolSpec], prompts: PromptRepository) -> str:
    """"" when the user has no connected app."""
    lines = connected_app_lines(specs)
    return prompts.render("agent.connected_apps", apps="\n".join(lines)) if lines else ""
