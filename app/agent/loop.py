"""AgentLoop: the answering model gets the tools, calls them, reads the results and continues until it writes the answer.

This is the loop every tool-using assistant runs (Anthropic: repeat while stop_reason is "tool_use"; OpenAI: while the answer has
tool_calls): send the conversation and the tools; if the model asks for calls, run them, append the results, send again; stop when
it answers in text. The loop ONLY loops. Which tools exist is the toolset's business (ToolProvider), how a vendor spells a tool
call is the translator's, which model answers (and the fallback between models) is the chain's.

  * text the model writes is streamed to the client as it arrives, in order (text from several steps is separated by a blank line);
  * calls of one step run in parallel (at most `max_parallel`) when the model supports parallel tool use, else one after another;
  * limits (AgentBudgets): steps, tool calls, wall time. Past a limit ONE last call with tool_choice "none" makes the model answer
    with what it has;
  * a write tool that comes back confirmation_required ends the loop after the model's next (tool-less) text turn: one action per
    answer, the approval fence is appended by the pipeline from `pending_action`;
  * the closing "Sources:" line comes from the tool outcomes (sources.py), not from the model.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, Protocol

import structlog

from app.agent.budgets import AgentBudgets, BudgetTracker
from app.agent.last_resort import LastResort
from app.agent.sources import build_source_line
from app.agent.tool_call import (
    Done,
    ModelWithTools,
    TextDelta,
    ToolCall,
    ToolChoice,
    ToolOutcome,
    ToolSpec,
    assistant_turn,
    tool_turn,
)
from app.agent.untrusted import wrap_outcome
from app.config.logging import get_logger
from app.exceptions.provider import AllProvidersFailedError
from app.prompts.repository import PromptRepository


class Toolset(Protocol):
    """What the loop needs of the request's tools (RequestToolset satisfies it)."""

    @property
    def specs(self) -> list[ToolSpec]: ...

    async def call(self, call: ToolCall) -> ToolOutcome: ...


class AgentLoop:
    def __init__(
        self,
        model: ModelWithTools,
        toolset: Toolset,
        prompts: PromptRepository,
        budgets: AgentBudgets | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
        clock: Callable[[], float] = time.monotonic,
        last_resort: LastResort | None = None,
        only_last_resort: bool = False,
    ):
        self.model = model
        self.toolset = toolset
        self.prompts = prompts
        self.budgets = budgets or AgentBudgets()
        self.logger = logger or get_logger("agent_loop")
        self._clock = clock
        # When every tool-capable model fails (or none fits its budget) this model finishes the answer without tools.
        self.last_resort = last_resort
        self.only_last_resort = only_last_resort
        # what happened, for the pipeline (read after run() has finished)
        self.tools_used: list[str] = []
        self.outcomes: list[ToolOutcome] = []
        self.pending_action: dict[str, str] | None = None
        self.steps = 0
        self.stop_reason = ""

    async def run(
        self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None, first_choice: ToolChoice | None = None
    ) -> AsyncIterator[str]:
        """Yields the answer's text. `first_choice` forces the first step ({"name": tool} for a tool the user picked)."""
        params = params if params is not None else {}
        specs = self.toolset.specs
        convo = list(messages)
        tracker = BudgetTracker(self.budgets, self._clock)
        seen_calls: set[str] = set()
        wrote_text = False
        if self.only_last_resort and self.last_resort is not None:      # no tool model fits this request: answer without tools
            self.stop_reason = "last_resort"
            self.logger.warning("agent_last_resort", step=0, reason="no tool model fits the request")
            async for piece in self.last_resort.answer(convo, params):
                yield piece
            return
        while True:
            reason = tracker.exhausted()
            final = reason is not None or self.pending_action is not None
            if final:
                self.stop_reason = reason or "action_pending"
            choice: ToolChoice = "none" if final else (first_choice if tracker.steps == 0 and first_choice else "auto")
            text_parts: list[str] = []
            calls: list[ToolCall] = []
            stream = self.model.generate_with_tools(convo, specs, choice, params)
            failed: AllProvidersFailedError | None = None
            try:
                async for event in stream:
                    if isinstance(event, TextDelta):
                        if not event.text:
                            continue
                        if wrote_text and not text_parts:
                            yield "\n\n"          # text of an earlier step precedes this one
                        text_parts.append(event.text)
                        yield event.text
                    elif isinstance(event, ToolCall):
                        calls.append(event)
                    elif isinstance(event, Done):
                        self.logger.debug("agent_step_done", stop=event.stop)
            except AllProvidersFailedError as exc:
                if text_parts or calls or self.last_resort is None:
                    raise                      # nothing to fall back to, or the turn had already started
                failed = exc
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()
            if failed is not None:
                self.stop_reason = "last_resort"
                self.logger.warning("agent_last_resort", step=tracker.steps + 1, reason=str(failed)[:300])
                if wrote_text:
                    yield "\n\n"
                async for piece in self.last_resort.answer(convo, params):      # type: ignore[union-attr]  # failed implies last_resort
                    wrote_text = True
                    yield piece
                self.steps = tracker.steps + 1
                break
            wrote_text = wrote_text or bool(text_parts)
            tracker.steps += 1
            self.steps = tracker.steps
            self.logger.info("agent_step", step=tracker.steps, final=final, choice=choice if isinstance(choice, str) else "forced",
                             calls=[c.name for c in calls], text_chars=sum(map(len, text_parts)), elapsed_s=round(tracker.elapsed_s, 2))
            if final:
                if calls:
                    self.logger.warning("agent_final_step_asked_for_tools", calls=[c.name for c in calls])
                break
            if not calls:
                self.stop_reason = "answered"
                break
            results = await self._execute(calls, tracker, seen_calls)
            convo.append(assistant_turn("".join(text_parts), calls))
            for call, outcome in zip(calls, results, strict=True):
                text, used = wrap_outcome(outcome, tracker.result_chars_left)
                tracker.result_chars_left -= used
                convo.append(tool_turn(call, text, outcome.is_error))
                self.outcomes.append(outcome)
                if "connector_action" in outcome.data and self.pending_action is None:
                    self.pending_action = outcome.data["connector_action"]
        line = build_source_line(self.outcomes)
        if line:
            yield f"\n\n{line}" if wrote_text else line

    # ---- running the calls of one step -------------------------------------------------------------------------------

    async def _execute(self, calls: Sequence[ToolCall], tracker: BudgetTracker, seen: set[str]) -> list[ToolOutcome]:
        """One outcome per call, in the model's order. A call over the budget, a repeat of an earlier call or one with unusable
        arguments is not run: the model gets a short refusal to read instead."""
        todo: list[tuple[int, ToolCall]] = []
        results: list[ToolOutcome | None] = [None] * len(calls)
        for i, call in enumerate(calls):
            key = call.name + json.dumps(call.args, sort_keys=True, default=str)
            if call.meta.get("args_error"):
                results[i] = self._refusal(call, "agent.refused_bad_args")
            elif tracker.calls_left <= len(todo):
                results[i] = self._refusal(call, "agent.refused_limit")
            elif key in seen:
                results[i] = self._refusal(call, "agent.refused_duplicate")
            else:
                seen.add(key)
                todo.append((i, call))
        tracker.calls += len(todo)
        for _, call in todo:
            if call.name not in self.tools_used:
                self.tools_used.append(call.name)
        if todo:
            ran = await self._run_calls([c for _, c in todo], tracker)
            for (i, _), outcome in zip(todo, ran, strict=True):
                results[i] = outcome
        assert all(r is not None for r in results)
        return [r for r in results if r is not None]

    async def _run_calls(self, calls: list[ToolCall], tracker: BudgetTracker) -> list[ToolOutcome]:
        timeout = max(tracker.time_left_s, 2.0)
        parallel = bool(getattr(self.model, "parallel_tools", False)) and len(calls) > 1
        sem = asyncio.Semaphore(max(1, self.budgets.max_parallel if parallel else 1))

        async def one(call: ToolCall) -> ToolOutcome:
            async with sem:
                started = self._clock()
                outcome = await self.toolset.call(call)
                self.logger.info("agent_tool", tool=call.name, error=outcome.is_error, ms=round((self._clock() - started) * 1000))
                return outcome

        tasks = [asyncio.ensure_future(one(c)) for c in calls]
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        out: list[ToolOutcome] = []
        for call, task in zip(calls, tasks, strict=True):
            if task in pending:
                out.append(ToolOutcome(call.id, call.name, "The tool did not finish in time.", is_error=True))
            elif task.exception() is not None:
                out.append(ToolOutcome(call.id, call.name, f"The tool '{call.name}' failed unexpectedly.", is_error=True))
            else:
                out.append(task.result())
        return out

    def _refusal(self, call: ToolCall, prompt_id: str) -> ToolOutcome:
        return ToolOutcome(call.id, call.name, self.prompts.render(prompt_id), is_error=True, data={"refused": prompt_id})
