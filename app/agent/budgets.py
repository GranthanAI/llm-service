"""The limits of one agent answer. When any is reached the loop stops offering tools and makes ONE last call with
tool_choice "none", so the model answers with what it has instead of looping or failing."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentBudgets:
    max_steps: int = 6              # model turns that may ask for tools
    max_tool_calls: int = 8         # tool calls in total
    wall_time_s: float = 45.0       # from the first model call
    max_parallel: int = 4           # calls run at once (only when the model supports parallel tool use)
    result_chars: int = 24000       # all tool results together (CONNECTOR_RESULT_BUDGET_CHARS)

    @classmethod
    def from_settings(cls, settings: Any) -> "AgentBudgets":
        return cls(
            max_steps=int(settings.agent_max_steps), max_tool_calls=int(settings.agent_max_tool_calls),
            wall_time_s=float(settings.agent_wall_time_s), max_parallel=int(settings.agent_max_parallel_tools),
            result_chars=int(settings.connector_result_budget_chars))


class BudgetTracker:
    """Counts what one answer has used. `clock` is injectable so a test can move time without sleeping."""

    def __init__(self, budgets: AgentBudgets, clock: Callable[[], float] = time.monotonic):
        self.budgets = budgets
        self._clock = clock
        self._started = clock()
        self.steps = 0
        self.calls = 0
        self.result_chars_left = budgets.result_chars

    @property
    def elapsed_s(self) -> float:
        return self._clock() - self._started

    @property
    def time_left_s(self) -> float:
        return self.budgets.wall_time_s - self.elapsed_s

    @property
    def calls_left(self) -> int:
        return max(0, self.budgets.max_tool_calls - self.calls)

    def exhausted(self) -> str | None:
        """Why no further tool step may start (None = one may)."""
        if self.steps >= self.budgets.max_steps:
            return "steps"
        if self.calls >= self.budgets.max_tool_calls:
            return "tool_calls"
        if self.elapsed_s >= self.budgets.wall_time_s:
            return "time"
        return None
