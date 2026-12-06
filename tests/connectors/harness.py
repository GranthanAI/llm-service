"""A real pipeline (registry, dispatcher, handlers/graphs, prompt builder, streaming engine) around a fake connector-service.
Only the model calls (analysis, generation) and Kafka are doubles."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.context.schemas import ContextBundle
from app.models.execution_plan import ExecutionPlan, ToolCall, UserMode
from app.models.request import ChatMessageCreatedEvent, TraceContext
from app.pipeline.request_pipeline import RequestPipeline
from app.prompts.builder import PromptBuilder
from app.prompts.loader import PromptLoader
from app.prompts.registry import PromptRegistry
from app.services.streaming_service import StreamingEngine
from app.tools.connector import ConnectorToolset
from app.tools.connector_client import ConnectorClient
from app.tools.dispatcher import ToolDispatcher
from app.tools.registry import ToolRegistry
from app.workflow_engine.engine import WorkflowEngine
from app.workflow_engine.langgraph_workflows.smart.graph import SmartGraphBuilder
from app.workflow_engine.mode_dispatcher import ModeDispatcher
from app.workflow_engine.mode_handlers.default_handler import DefaultHandler
from tests.connectors.fake_connector import USER, FakeConnectorService
from tests.doubles import manager_double, trimmed_prompt


def make_client(fake: FakeConnectorService) -> ConnectorClient:
    return ConnectorClient("http://connector.test", "tok-llm", transport=fake.transport())


def event(content: str = "find my roadmap in notion", user_id: str = USER, mode_hint: str | None = None, selected: list[str] | None = None):
    return ChatMessageCreatedEvent(
        message_id="msg_1", response_message_id="resp_1", conversation_id="conv_1", user_id=user_id, content=content,
        mode_hint=mode_hint, selected_tools=selected or [], file_ids=[], trace_context=TraceContext(traceparent="00-abc-def-01"))


def calls(*names_params: tuple[str, dict]) -> list[ToolCall]:
    return [ToolCall(tool_name=n, params=p, parallel=False, required=False) for n, p in names_params]


class Harness:
    def __init__(self, fake: FakeConnectorService, plan_tools: list[ToolCall], tokens: list[str], *, enabled: bool = True, smart: bool = False, followup=None):
        self.fake = fake
        self.registry = ToolRegistry()
        self.dispatcher = ToolDispatcher(registry=self.registry)
        self.client = make_client(fake)
        handlers = {"default": DefaultHandler(tool_dispatcher=self.dispatcher)}
        graphs = {"smart": SmartGraphBuilder(tool_dispatcher=self.dispatcher, max_iterations=5).build()} if smart else {}
        self.workflow = WorkflowEngine(ModeDispatcher(handlers=handlers, graphs=graphs))
        self.builder = PromptBuilder(registry=PromptRegistry(loader=PromptLoader()))
        self.composed: list = []
        real_build = self.builder.build

        def build(result, ctx):
            out = real_build(result, ctx)
            self.composed.append(out)
            return out

        self.builder.build = build      # type: ignore[method-assign]
        self.plan = ExecutionPlan(tools=plan_tools, mode=UserMode.SMART if smart else UserMode.DEFAULT, max_iterations=5 if smart else 1)
        analyzer = AsyncMock()
        analyzer.analyze.side_effect = self._analyze
        self.seen_in_analysis: list[list[str]] = []
        collector = AsyncMock()
        collector.collect.return_value = ContextBundle()

        async def gen(*_a, **_k):
            for t in tokens:
                yield t

        router = MagicMock()
        router.generate_stream = MagicMock(side_effect=lambda *a, **k: gen())
        self.publisher = AsyncMock()
        engine = StreamingEngine(self.publisher)
        self.pipeline = RequestPipeline(
            context_collector=collector, request_analyzer=analyzer, workflow_engine=self.workflow, prompt_builder=self.builder,
            context_window_manager=manager_double(trimmed_prompt()), generation_router=router, streaming_engine=engine,
            publisher=self.publisher, tool_registry=self.registry, tool_dispatcher=self.dispatcher,
            connector_toolset=ConnectorToolset(self.client) if enabled else None,
            connector_followup=followup(self.registry, self.dispatcher) if followup and enabled else None)

    async def _analyze(self, ctx):
        self.seen_in_analysis.append([s["name"] for s in self.registry.get_all_schemas()])
        return self.plan

    async def run(self, ev=None):
        await self.pipeline.run(ev or event())
        return self

    @property
    def prompt_text(self) -> str:
        return "\n".join(m["content"] for m in self.composed[-1].messages)

    @property
    def chunks(self) -> list[str]:
        return [c.args[0].content for c in self.publisher.publish_chunk.await_args_list]

    @property
    def stored(self) -> str:
        return self.publisher.publish_response.await_args.args[1]

    @property
    def errors(self):
        return self.publisher.publish_error_response.await_count


def settings_obj(**kw):
    return SimpleNamespace(**kw)
