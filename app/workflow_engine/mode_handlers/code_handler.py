"""
Code Mode Handler Implementation.
Implements LLD v2.0 Section 12.4.
"""

from typing import Any

import structlog

from app.config.logging import get_logger
from app.models.execution_plan import ExecutionPlan
from app.models.pipeline_context import PipelineContext
from app.models.tool import ToolResult
from app.workflow_engine.mode_handlers.base import (
    PromptRegistryProtocol,
    ToolDispatcherProtocol,
)
from app.workflow_engine.workflow_result import ModeHandlerOutput


class CodeHandler:
    """
    Code generation, debugging, and explanation mode handler.
    Stateless, single-pass; multi-file loops are relegated to agentic workflows.
    """

    def __init__(
        self,
        tool_dispatcher: ToolDispatcherProtocol | None = None,
        prompt_registry: PromptRegistryProtocol | Any | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
    ):
        self.tool_dispatcher = tool_dispatcher
        self.prompt_registry = prompt_registry
        self.logger = logger or get_logger("code_handler")

    async def handle(self, plan: ExecutionPlan, ctx: PipelineContext) -> ModeHandlerOutput:
        """Execute code mode handling."""
        tool_outputs: list[ToolResult] = []
        if plan.tools and self.tool_dispatcher:
            self.logger.debug(
                "Dispatching API/library search tools for code handler",
                tools_count=len(plan.tools),
                conversation_id=ctx.conversation_id,
            )
            tool_outputs = await self.tool_dispatcher.dispatch(
                plan.tools,
                trace_id=ctx.trace_id,
                user_id=ctx.user_id,
                conversation_id=ctx.conversation_id,
                request_message_id=ctx.message_id,
            )

        history = (
            ctx.context_bundle.memory.short_term_messages
            if ctx.context_bundle and ctx.context_bundle.memory
            else []
        )

        return ModeHandlerOutput(
            mode="code",
            tool_outputs=tool_outputs,
            conversation_history=list(history),
            user_message=ctx.user_message,
        )
