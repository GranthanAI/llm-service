"""A real pipeline in agent mode (analyzer and Kafka are doubles; registry, prompt builder, tool chain, toolset, loop, streaming engine, fence
guard and the fake connector-service are real) around SCRIPTED models. No vendor, no network."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.agent.budgets import AgentBudgets
from app.config.settings import LLMServiceConfig
from app.context.schemas import ContextBundle
from app.models.execution_plan import ExecutionPlan, UserMode
from app.models.request import ChatMessageCreatedEvent
from app.pipeline.agent_runtime import AgentRuntime
from app.pipeline.request_pipeline import RequestPipeline
from app.prompts.builder import PromptBuilder
from app.prompts.loader import PromptLoader
from app.prompts.registry import PromptRegistry
from app.prompts.repository import get_prompt_repository
from app.providers.group_chain import GroupChainBuilder
from app.providers.registry import ModelRegistry
from app.services.streaming_service import StreamingEngine
from app.tools.dispatcher import ToolDispatcher
from app.tools.providers.connectors import ConnectorToolProvider
from app.tools.providers.web_search import WebSearchToolProvider
from app.tools.registry import ToolRegistry
from app.tools.search_providers.base import BaseSearchProvider
from app.tools.web_search import WebSearchTool
from app.workflow_engine.engine import WorkflowEngine
from app.workflow_engine.langgraph_workflows.smart.graph import SmartGraphBuilder
from app.workflow_engine.mode_dispatcher import ModeDispatcher
from app.workflow_engine.mode_handlers.default_handler import DefaultHandler
from app.workflow_engine.mode_handlers.web_search_handler import WebSearchHandler
from tests.connectors.fake_connector import USER, FakeConnectorService
from tests.connectors.harness import make_client
from tests.doubles import manager_double, trimmed_prompt

REGISTRY_FILE = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


class FakeSearch(BaseSearchProvider):
    name = "fake"

    def __init__(self):
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int, client: httpx.AsyncClient):
        self.queries.append(query)
        return [{"title": "FastAPI", "url": "https://fastapi.tiangolo.com/", "snippet": "A web framework", "source": "fake"}]


def event(content="What are the connectors we use in connector-service of Granthan AI?", user_id=USER, billing=None, selected=None,
          defaults_tools=False):
    return ChatMessageCreatedEvent.model_validate({
        "message_id": "msg_1", "response_message_id": "resp_1", "conversation_id": "conv_1", "user_id": user_id, "content": content,
        "selected_tools": selected or [], "billing": billing, "trace_context": {"traceparent": "00-abc-def-01"},
        **({"defaults_applied": {"tools": True}} if defaults_tools else {})})


class AgentHarness:
    """adapters: catalog id -> scripted adapter (default: one scripted model per tool model of the registry is NOT created: pass what the
    scenario needs). plan_mode: the mode the (fake) analyzer returns."""

    def __init__(self, adapters: dict, *, fake: FakeConnectorService | None = None, agent_tools: bool = True, plan_mode=UserMode.DEFAULT,
                 connector_transport=None, web_enabled: bool = True, plain_tokens=("plain ", "answer"), wire_agent: bool = True, groq_tpm_limit: int = 0):
        self.fake = fake or FakeConnectorService()
        self.adapters = adapters
        self.search = FakeSearch()
        self.config = LLMServiceConfig(_env_file=None, agent_tools=agent_tools, enable_connectors=True, groq_tpm_limit=groq_tpm_limit)  # type: ignore[call-arg]
        manager = manager_double()
        manager.manage.side_effect = lambda composed, **kw: trimmed_prompt(messages=composed.messages, sections=composed.sections)
        registry = ModelRegistry.load(REGISTRY_FILE)
        self.builder = GroupChainBuilder(registry, self.config, manager, lambda spec: self.adapters.get(spec.id), lambda p: True)
        if connector_transport is not None:
            from app.tools.connector_client import ConnectorClient
            client = ConnectorClient("http://connector.test", "tok", transport=connector_transport)
        else:
            client = make_client(self.fake)
        web = WebSearchToolProvider(WebSearchTool(providers=[self.search], timeout_ms=2000), enabled=web_enabled)
        self.runtime = AgentRuntime([web, ConnectorToolProvider(client)], self.builder, get_prompt_repository(),
                                    AgentBudgets.from_settings(self.config))
        # the old path's collaborators (they must stay idle in agent mode)
        self.registry = ToolRegistry()
        self.dispatcher = ToolDispatcher(registry=self.registry)
        self.registry.register(WebSearchTool(providers=[self.search], timeout_ms=2000))
        handlers = {"default": DefaultHandler(tool_dispatcher=self.dispatcher), "web_search": WebSearchHandler(tool_dispatcher=self.dispatcher)}
        graphs = {"smart": SmartGraphBuilder(tool_dispatcher=self.dispatcher, max_iterations=5).build()}
        self.workflow = WorkflowEngine(ModeDispatcher(handlers=handlers, graphs=graphs))
        self.builder_prompts = PromptBuilder(registry=PromptRegistry(loader=PromptLoader()))
        self.composed: list = []
        real_build = self.builder_prompts.build

        def build(result, ctx):
            out = real_build(result, ctx)
            self.composed.append(out)
            return out

        self.builder_prompts.build = build      # type: ignore[method-assign]
        self.plan = ExecutionPlan(mode=plan_mode, max_iterations=5 if plan_mode == UserMode.SMART else 1)
        self.analyzer = AsyncMock()
        self.analyzer.analyze.return_value = self.plan
        collector = AsyncMock()
        collector.collect.return_value = ContextBundle()
        self.plain_router = MagicMock()

        async def plain(*_a, **_k):
            for t in plain_tokens:
                yield t

        self.plain_router.generate_stream = MagicMock(side_effect=lambda *a, **k: plain())
        self.publisher = AsyncMock()
        self.pipeline = RequestPipeline(
            context_collector=collector, request_analyzer=self.analyzer, workflow_engine=self.workflow, prompt_builder=self.builder_prompts,
            context_window_manager=manager, generation_router=self.plain_router, streaming_engine=StreamingEngine(self.publisher),
            publisher=self.publisher, config=self.config, tool_registry=self.registry, tool_dispatcher=self.dispatcher,
            group_chains=self.builder, agent_runtime=self.runtime if wire_agent else None)

    async def run(self, ev=None):
        await self.pipeline.run(ev or event())
        return self

    @property
    def chunks(self) -> list[str]:
        return [c.args[0].content for c in self.publisher.publish_chunk.await_args_list]

    @property
    def stored(self) -> str:
        return self.publisher.publish_response.await_args.args[1]

    @property
    def ctx(self):
        return self.publisher.publish_response.await_args.args[0]

    @property
    def system_prompt(self) -> str:
        return self.composed[-1].messages[0]["content"]

    @property
    def errors(self) -> int:
        return self.publisher.publish_error_response.await_count


def settings_obj(**kw):
    return SimpleNamespace(**kw)
