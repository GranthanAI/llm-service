"""Ordered chain of tool-capable models for the agent loop.

Same rules as ProviderChain, applied to a model turn that may contain tool calls:
  * the models are the group's tool_order (config/models.yaml), every one of them takes tools natively;
  * an error, a rate limit or silence before the turn's FIRST event moves on to the next model;
  * once a turn has produced anything (text or a tool call) it is never re-run elsewhere (that would splice two answers);
  * a model that served a turn is tried first for the next one (a loop stays on one model unless it fails);
  * a model without generate_with_tools is never used, so a loop never lands on a text-only model halfway.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

import structlog

from app.agent.tool_call import ModelEvent, ToolChoice, ToolSpec
from app.config.logging import get_logger
from app.exceptions.provider import AllProvidersFailedError
from app.providers.chain import MAX_BUDGET_WAIT_S, ChainEntry
from app.providers.groq_budget import BUDGET_WAITS
from app.providers.router import with_deadlines
from app.utils.metrics import GENERATION_FALLBACK_TOTAL

logger = get_logger("tool_chain")


class ToolChain:
    def __init__(self, entries: list[ChainEntry], idle_timeout_s: float | None = 20.0,
                 logger_instance: structlog.stdlib.BoundLogger | None = None):
        capable = [e for e in entries if hasattr(e.adapter, "generate_with_tools")]
        if not capable:
            raise ValueError("ToolChain needs at least one model that takes tools")
        self.entries = capable
        self.idle_timeout_s = idle_timeout_s
        self.logger = logger_instance or logger
        self._sticky = 0
        # Whether the model that served the latest turn may ask for several calls at once (the loop reads it per turn).
        self.parallel_tools: bool = bool(capable[0].adapter.parallel_tools)

    def prefer(self, name: str) -> None:
        """Starts the next turn at this model (the one the prompt was fitted to); the models before it become later fallbacks."""
        for i, entry in enumerate(self.entries):
            if entry.name == name:
                self._sticky = i
                self.parallel_tools = bool(entry.adapter.parallel_tools)
                return

    async def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        tool_choice: ToolChoice = "auto",
        params: dict[str, Any] | None = None,
    ) -> AsyncIterator[ModelEvent]:
        params = params if params is not None else {}
        route: dict[str, Any] = params.setdefault("_route", {})
        failures: list[tuple[str, str]] = []
        for round_ in range(2):
            short_waits: list[float] = []
            order = self.entries[self._sticky:] + self.entries[:self._sticky]
            for entry in order:
                if entry.breaker and entry.breaker.is_open():
                    failures.append((entry.name, "circuit breaker open"))
                    continue
                hook = getattr(entry.adapter, "budget_wait", None)
                if hook is not None:
                    wait = await hook(messages, params)
                    if wait > 0:
                        short_waits.append(wait)
                        failures.append((entry.name, f"no token budget for {wait:.0f}s"))
                        continue
                emitted = False
                params.pop("_think_applied", None)
                try:
                    async for event in with_deadlines(
                        cast(Any, entry.adapter).generate_with_tools(messages, tools, tool_choice, params),
                        entry.first_token_timeout_s, self.idle_timeout_s, entry.name,
                    ):
                        if not emitted:
                            emitted = True
                            if entry.breaker:
                                await entry.breaker.on_success()
                            self._sticky = self.entries.index(entry)
                            self.parallel_tools = bool(entry.adapter.parallel_tools)
                            route.update(provider=entry.name, fallback_used=bool(failures) or bool(route.get("fallback_used")),
                                         fallback_reason=failures[-1][1] if failures else route.get("fallback_reason"))
                            if params.get("_think_applied"):
                                route["think"] = True
                            if entry.spec is not None:
                                route["model_id"] = entry.spec.id
                        yield event
                    return
                except Exception as exc:
                    if entry.breaker:
                        await entry.breaker.on_failure()
                    if emitted:
                        self.logger.error("Model failed after its turn started; not switching mid-turn",
                                          provider=entry.name, error=str(exc)[:200])
                        raise
                    failures.append((entry.name, f"{type(exc).__name__}: {exc}"))
                    self.logger.warning("Model produced nothing for this turn; trying the next one", provider=entry.name,
                                        reason=type(exc).__name__, error=str(exc)[:200])
                    self._record(entry)
            if round_ == 0 and short_waits and min(short_waits) <= MAX_BUDGET_WAIT_S:
                wait = min(short_waits)
                BUDGET_WAITS.labels(purpose="answer").inc()
                self.logger.warning("groq_budget_wait", wait_s=round(wait, 1))
                await asyncio.sleep(wait + 0.25)
                failures.clear()
                continue
            break
        raise AllProvidersFailedError("All tool-capable models failed. " + "; ".join(f"{n}: {m}" for n, m in failures))

    def _record(self, entry: ChainEntry) -> None:
        idx = self.entries.index(entry)
        to_name = self.entries[idx + 1].name if idx + 1 < len(self.entries) else "none"
        try:
            GENERATION_FALLBACK_TOTAL.labels(from_provider=entry.name, to_provider=to_name).inc()
        except Exception:
            pass
