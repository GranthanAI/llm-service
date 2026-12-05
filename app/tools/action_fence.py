"""
The approval-card fence for a connected-app action.

When a write tool is waiting for the user's approval, the stored answer ends with exactly one

    ```connectoraction
    {"action_id": "<uuid>"}
    ```

fence, which the UI renders as the Allow / Deny card. Only the service writes it: a fence the model writes itself is
removed from the stream (it could point at someone else's action), and ours is appended once generation has finished,
as a single final token, so it is never split across chunks nor visible mid-stream.
"""

from collections.abc import AsyncIterator, Callable

from app.visualization.blocks import ACTION_FENCE_LANG, action_fence

_OPEN = "```" + ACTION_FENCE_LANG


def _held_back(text: str) -> int:
    """Length of the longest suffix of `text` that could still become the opening of the fence."""
    for n in range(min(len(text), len(_OPEN) - 1), 0, -1):
        if _OPEN.startswith(text[-n:].lower()):
            return n
    return 0


async def guard_action_fence(
    tokens: AsyncIterator[str], action: Callable[[], dict[str, str] | None]
) -> AsyncIterator[str]:
    """Pass `tokens` through minus any ```connectoraction fence, then (if `action()` has an action) the service's fence."""
    pending = ""
    in_fence = False
    try:
        async for token in tokens:
            pending += token
            out: list[str] = []
            while True:
                if in_fence:
                    end = pending.find("```")
                    if end < 0:
                        pending = pending[-2:]    # still inside the model's fence: drop it (keep a possible half closing)
                        break
                    pending = pending[end + 3:]
                    if pending.startswith("\n"):
                        pending = pending[1:]
                    in_fence = False
                    continue
                at = pending.lower().find(_OPEN)
                if at >= 0:
                    out.append(pending[:at])
                    pending = pending[at + len(_OPEN):]
                    # the opening line (language tag rest) belongs to the fence too
                    nl = pending.find("\n")
                    pending = pending[nl + 1:] if nl >= 0 else ""
                    in_fence = True
                    continue
                keep = _held_back(pending)
                out.append(pending[: len(pending) - keep])
                pending = pending[len(pending) - keep:]
                break
            text = "".join(out)
            if text:
                yield text
        if pending and not in_fence:
            yield pending
    finally:
        aclose = getattr(tokens, "aclose", None)
        if aclose is not None:
            await aclose()
    found = action()
    if found:
        yield action_fence(found["action_id"])
