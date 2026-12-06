"""AgentRuntime: what the pipeline needs to run a request through the agent loop. Wiring only (main.py builds it): it opens the
request's toolset, picks the tool-capable model chain, and creates the loop. It decides nothing about the answer."""

from collections.abc import Sequence
from typing import Any

from app.agent.apps import connected_apps_block
from app.agent.budgets import AgentBudgets
from app.agent.loop import AgentLoop
from app.models.billing import BillingGrant
from app.models.pipeline_context import PipelineContext
from app.prompts.repository import PromptRepository
from app.providers.registry import ToolRoute
from app.providers.tool_chain import ToolChain
from app.tools.provider import ToolContext, ToolProvider
from app.tools.registry import RequestToolset


class AgentRuntime:
    def __init__(self, providers: Sequence[ToolProvider], group_chains: Any, prompts: PromptRepository, budgets: AgentBudgets):
        self.providers = list(providers)
        self.group_chains = group_chains       # GroupChainBuilder: the registry's tool_order and the adapters
        self.prompts = prompts
        self.budgets = budgets

    async def open_toolset(self, ctx: PipelineContext, mode: str) -> RequestToolset:
        """This request's tools: every provider's list for this user and mode. One object per request, gone with it."""
        tool_ctx = ToolContext(user_id=ctx.user_id, conversation_id=ctx.conversation_id, message_id=ctx.message_id,
                               trace_id=ctx.trace_id, mode=mode)
        return await RequestToolset(self.providers, tool_ctx).prepare()

    def tool_chain(self, grant: BillingGrant | None) -> tuple[ToolChain | None, ToolRoute]:
        return self.group_chains.build_tools(grant)

    def connected_apps(self, toolset: RequestToolset) -> str:
        return connected_apps_block(toolset.specs, self.prompts)

    def new_loop(self, chain: ToolChain, toolset: RequestToolset) -> AgentLoop:
        return AgentLoop(chain, toolset, self.prompts, self.budgets)
