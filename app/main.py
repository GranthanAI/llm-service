"""
Main FastAPI Application Bootstrap.
Implements LLD v2.0 Section 3.1 and Section 29.1.
"""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from groq import AsyncGroq

from app.agent.budgets import AgentBudgets
from app.api.dependencies import Container, init_container
from app.api.internal.health import router as health_router
from app.api.internal.metrics import router as metrics_router
from app.api.internal.readiness import router as readiness_router
from app.api.routers import api_router
from app.config.logging import (
    correlation_request_id,
    get_logger,
    setup_logging,
)
from app.config.settings import LLMServiceConfig, get_settings
from app.consumers.chat_consumer import ChatConsumer
from app.consumers.kafka_consumer import KafkaConsumerEngine
from app.context.collector import ContextCollector
from app.context.merger import ContextMerger
from app.context.retrieval_query import RetrievalQueryRewriter
from app.context_window import ContextWindowManager
from app.context_window.fit import build_chain_fitter
from app.grpc.clients import (
    GraphServiceClient,
    MemoryServiceClient,
    RetrievalServiceClient,
)
from app.pipeline.agent_runtime import AgentRuntime
from app.pipeline.request_pipeline import RequestPipeline
from app.producers.kafka_producer import KafkaPublisher
from app.prompts import PromptBuilder, PromptLoader, PromptRegistry
from app.prompts.repository import get_prompt_repository
from app.providers import (
    GeminiAdapter,
    GenerationRouter,
    GroqAdapter,
    NVIDIAAdapter,
)
from app.providers.chain import ChainEntry, ProviderChain
from app.providers.group_chain import build_group_chains
from app.request_analyzer.analyzer import RequestAnalyzer
from app.request_analyzer.groq_client import GroqAnalysisClient
from app.request_analyzer.prompt_template import AnalysisPromptBuilder
from app.services.streaming_service import StreamingEngine
from app.tools.connector import ConnectorToolset
from app.tools.connector_client import ConnectorClient
from app.tools.connector_loop import ConnectorFollowUp, ExecuteAdapterAsComplete
from app.tools.dispatcher import ToolDispatcher
from app.tools.executor import ToolExecutor
from app.tools.providers.connectors import ConnectorToolProvider
from app.tools.providers.web_search import WebSearchToolProvider
from app.tools.registry import ToolRegistry
from app.tools.web_search import WebSearchTool
from app.utils.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerRegistry,
)
from app.utils.error_handler import ErrorHandler
from app.utils.helpers import generate_request_id
from app.utils.metrics import REQUEST_DURATION, REQUESTS_TOTAL
from app.utils.retry import RetryManager, RetryPolicy
from app.utils.sentry import init_sentry_from_env
from app.utils.tracing import setup_tracing
from app.workflow_engine.engine import WorkflowEngine
from app.workflow_engine.langgraph_workflows import (
    DeepResearchGraphBuilder,
    SmartGraphBuilder,
)
from app.workflow_engine.mode_dispatcher import ModeDispatcher
from app.workflow_engine.mode_handlers import (
    AskFilesHandler,
    CodeHandler,
    DefaultHandler,
    TutorHandler,
    WebSearchHandler,
)


def _build_followups(config, publisher, groq_key, groq_budget, model_resolver):
    """The follow-up suggestion service, or None when disabled / no model is configured. The model is FOLLOWUP_MODEL, else a
    Gemini Flash-Lite when a Google key exists, else the Groq request-analysis model (never the answers' Groq model)."""
    from app.followups import FollowupService
    from app.providers.gemini import GeminiAdapter
    from app.providers.groq import GroqAdapter

    if not config.followups_enabled:
        return None
    google_key = config.gemini_api_key.get_secret_value()
    model = config.followup_model
    adapter = None
    if google_key and (not model or model.startswith("gemini")):
        model = model or "gemini-3.1-flash-lite"
        adapter = GeminiAdapter(api_key=google_key, model=model)
    elif groq_key:
        model = model if model and not model.startswith("gemini") else config.request_analysis_model
        adapter = GroqAdapter(api_key=groq_key, model=model, timeout_s=config.groq_timeout_ms / 1000.0,
                              tpm_limit=config.groq_tpm_limit, budget=groq_budget)
    if adapter is None:
        return None
    return FollowupService(publisher, adapter, model, timeout_ms=config.followup_timeout_ms,
                           max_tokens=config.followup_max_tokens, model_resolver=model_resolver)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Service lifecycle manager.
    Initializes dependencies in order per LLD v2.0 Section 3.1.
    """
    config: LLMServiceConfig = get_settings()

    # 1. Initialize logging
    setup_logging(
        log_level=config.log_level, service_name=config.service_name, version=config.service_version
    )
    log = get_logger("bootstrap")
    init_sentry_from_env(config.environment)  # also covers the Kafka consumer loop, which runs in this process
    log.info(
        "Service starting",
        service=config.service_name,
        version=config.service_version,
        environment=config.environment,
    )

    # 2. Initialize OTel tracer
    setup_tracing(service_name=config.service_name, endpoint=config.otel_endpoint, enabled=config.otel_enabled)

    # 3. Initialize DI Container
    container: Container = init_container(config=config)
    app.state.container = container

    if problem := config.retrieval_deadline_warning():
        log.warning("Retrieval deadlines do not nest", problem=problem)

    # 4. Initialize Baseline gRPC Clients (Context Collector providers only)
    container.memory_client = MemoryServiceClient(
        host=config.memory_service_host,
        port=config.memory_service_port,
        pool_size=config.grpc_max_connections,
        deadline_ms=config.grpc_deadline_ms,
        keepalive_enabled=config.feature_grpc_keepalive,
    )
    container.graph_client = GraphServiceClient(
        host=config.graph_service_host,
        port=config.graph_service_port,
        pool_size=config.grpc_max_connections,
        deadline_ms=config.grpc_deadline_ms,
        keepalive_enabled=config.feature_grpc_keepalive,
    )
    container.retrieval_client = RetrievalServiceClient(
        host=config.retrieval_service_host,
        port=config.retrieval_service_port,
        pool_size=config.grpc_max_connections,
        deadline_ms=config.retrieval_deadline_ms,
        keepalive_enabled=config.feature_grpc_keepalive,
    )

    # 5. Initialize Context Collector (Phase 5)
    container.context_collector = ContextCollector(
        memory_client=container.memory_client,
        graph_client=container.graph_client,
        retrieval_client=container.retrieval_client,
        merger=ContextMerger(),
    )

    # 6. Initialize Tool Framework (Phase 9 & 10: Multi-source Web Search)
    tool_registry = ToolRegistry()
    web_search_tool = WebSearchTool(
        timeout_ms=config.web_search_timeout_ms,
    )
    tool_registry.register(web_search_tool, enabled=config.enable_web_search)
    tool_dispatcher = ToolDispatcher(registry=tool_registry, executor=ToolExecutor())
    container.tool_registry = tool_registry
    container.tool_dispatcher = tool_dispatcher
    # Connected apps (Notion, GitHub, ...): per-request tools served by connector-service. Off = nothing is contacted.
    connector_toolset = None
    if config.enable_connectors:
        connector_client = ConnectorClient(
            config.connector_service_url, config.connector_service_token.get_secret_value(),
            list_timeout_ms=config.connector_list_timeout_ms, call_timeout_ms=config.connector_call_timeout_ms)
        container.connector_client = connector_client
        connector_toolset = ConnectorToolset(connector_client, call_timeout_ms=config.connector_call_timeout_ms)

    # 7. Initialize Request Analyzer (Phase 6)
    # NVIDIA adapter is constructed here (ahead of its normal Phase 15 slot
    # below) so it can be injected as the Request Analyzer's fallback when
    # Groq analysis fails, before giving up to the heuristic SafeDefaultPlan.
    # This is the analysis-only fallback — Generation Router's provider order
    # (NVIDIA primary / Gemini fallback, or Groq primary when ENABLE_NVIDIA is
    # false) is unrelated and unaffected.
    nvidia_adapter = NVIDIAAdapter(
        api_key=config.nvidia_api_key.get_secret_value(),
        model=config.nvidia_model,
        base_url=config.nvidia_base_url,
        timeout_s=config.nvidia_timeout_ms / 1000.0,
        temperature=config.nvidia_temperature,
        top_p=config.nvidia_top_p,
        max_tokens=config.nvidia_max_tokens,
    )
    groq_key = config.groq_api_key.get_secret_value() if config.groq_api_key else ""
    from app.providers.groq_budget import budget_from_settings

    groq_budget = budget_from_settings(config.groq_budget_redis_url, config.groq_tpm_limit)
    groq_budget.output_estimate = config.groq_output_estimate_tokens
    container.groq_budget = groq_budget

    def _analysis_client(model: str) -> GroqAnalysisClient:
        # max_retries=0: a rate-limited Groq model must fail fast so the next one is tried, not back off silently.
        return GroqAnalysisClient(
            api_key=groq_key,
            model=model,
            timeout_ms=config.groq_timeout_ms,
            client=AsyncGroq(api_key=groq_key or "not-set", max_retries=0),
            budget=groq_budget,
            max_tokens=config.request_analysis_max_tokens,
            retry_max_tokens=config.request_analysis_retry_max_tokens,
        )

    groq_client = _analysis_client(config.request_analysis_model)
    # Request planning falls back through the same Groq models as answer generation, in the same order.
    analysis_fallbacks = (
        [_analysis_client(m) for m in dict.fromkeys(config.groq_order_models) if m != config.request_analysis_model]
        if groq_key
        else []
    )
    # Standalone/English rewrite of document questions uses the same fast models as request analysis.
    container.context_collector.query_rewriter = RetrievalQueryRewriter(
        clients=[groq_client, *analysis_fallbacks],
        timeout_s=config.retrieval_query_rewrite_timeout_s,
        turns=config.retrieval_query_rewrite_turns,
    )
    container.request_analyzer = RequestAnalyzer(
        groq_client=groq_client,
        prompt_builder=AnalysisPromptBuilder(),
        circuit_breaker=CircuitBreaker(
            name="groq",
            config=CircuitBreakerConfig(failure_threshold=5, recovery_timeout_seconds=30),
        ),
        retry_manager=RetryManager(
            policy=RetryPolicy(max_attempts=2, initial_delay_ms=50, max_delay_ms=200)
        ),
        config=config,
        nvidia_adapter=nvidia_adapter,
        tool_registry=tool_registry,
        fallback_clients=analysis_fallbacks,
    )
    # After the first connector results: a bounded read-only follow-up (refine a search, fetch what it found).
    connector_followup = (
        ConnectorFollowUp(
            [groq_client, *analysis_fallbacks], tool_registry, tool_dispatcher,
            max_rounds=config.connector_followup_rounds, budget_ms=config.connector_followup_budget_ms)
        if connector_toolset is not None else None
    )

    # 8. Initialize Prompt Engine (Phase 13) & Context Window Manager (Phase 14)
    prompt_repository = get_prompt_repository()      # validates every prompt file: a broken or missing prompt stops startup
    prompt_loader = PromptLoader(repository=prompt_repository)
    prompt_registry = PromptRegistry(loader=prompt_loader)
    prompt_builder = PromptBuilder(registry=prompt_registry)
    context_window_manager = ContextWindowManager()
    context_window_manager.apply_config(config)
    container.prompt_registry = prompt_registry
    container.prompt_builder = prompt_builder
    container.context_window_manager = context_window_manager

    # 9. Initialize Deterministic Mode Handlers (Phase 8), SmartGraph (Phase 11), & Mode Dispatcher (Phase 7)
    handlers = {
        "default": DefaultHandler(tool_dispatcher=tool_dispatcher, prompt_registry=prompt_registry),
        "tutor": TutorHandler(tool_dispatcher=tool_dispatcher, prompt_registry=prompt_registry),
        "code": CodeHandler(tool_dispatcher=tool_dispatcher, prompt_registry=prompt_registry),
        "ask_files": AskFilesHandler(),
        "web_search": WebSearchHandler(tool_dispatcher=tool_dispatcher),
    }
    smart_graph = SmartGraphBuilder(
        tool_dispatcher=tool_dispatcher,
        config=config,
    ).build()
    deep_research_graph = DeepResearchGraphBuilder(
        tool_dispatcher=tool_dispatcher,
        prompt_registry=prompt_registry,
        config=config,
    ).build()
    graphs = {
        "smart": smart_graph,
        "deep_research": deep_research_graph,
    }
    mode_dispatcher = ModeDispatcher(handlers=handlers, graphs=graphs)
    workflow_engine = WorkflowEngine(mode_dispatcher=mode_dispatcher)
    container.mode_dispatcher = mode_dispatcher
    container.workflow_engine = workflow_engine

    # 10. Initialize Provider Adapters & Generation Router (Phase 15)
    # nvidia_adapter was already constructed above (Phase 6) so it could be
    # injected into the Request Analyzer's fallback — reused here as-is.
    gemini_adapter = GeminiAdapter(
        api_key=config.gemini_api_key.get_secret_value(),
        model=config.gemini_model,
    )
    if config.gemini_api_key.get_secret_value():
        # Gemini also backs up request planning and search-query rewriting (after the Groq models).
        container.request_analyzer.fallback_adapters = [gemini_adapter]
        if connector_followup is not None:
            # Same fallback, same order, for the connector follow-up loop's decision calls: when every Groq model
            # is rate-limited or rejects the prompt (gpt-oss's native tool-call quirk), Gemini still answers.
            connector_followup.clients.append(ExecuteAdapterAsComplete(gemini_adapter, model=f"gemini:{config.gemini_model}"))
    groq_adapter = GroqAdapter(
        api_key=config.groq_api_key.get_secret_value(),
        model=config.groq_model,
        timeout_s=config.groq_timeout_ms / 1000.0,
        tpm_limit=config.groq_tpm_limit,
        budget=groq_budget,
    )
    # 10. Initialize Provider Adapters & Generation Router (Phase 15)
    cb_registry = CircuitBreakerRegistry(
        default_config=CircuitBreakerConfig(failure_threshold=3, recovery_timeout_seconds=30)
    )
    cb_nvidia = cb_registry.get_or_create("nvidia")
    cb_gemini = cb_registry.get_or_create("gemini")
    cb_groq = cb_registry.get_or_create("groq")
    cb_registry.get_or_create("memory_service")
    cb_registry.get_or_create("graph_service")
    cb_registry.get_or_create("retrieval_service")
    cb_registry.get_or_create("web_search")

    retry_manager = RetryManager(
        policy=RetryPolicy(max_attempts=3, initial_delay_ms=100, max_delay_ms=2000)
    )
    error_handler = ErrorHandler()

    container.circuit_breaker_registry = cb_registry
    container.retry_manager = retry_manager
    container.error_handler = error_handler

    # ENABLE_NVIDIA toggle: when true, NVIDIA is the primary generation
    # provider (HLD default). When false, Groq is used as the primary
    # generation provider instead (e.g. NVIDIA model unavailable / Gemini
    # key revoked) — Gemini remains the fallback slot either way.
    # Note: GenerationRouter's internal circuit-breaker/metric labels are
    # hardcoded to the key "nvidia" for the primary slot regardless of which
    # adapter actually occupies it.
    primary_adapter: Any
    fallback_adapter: Any
    if config.enable_nvidia:
        primary_adapter, primary_cb = nvidia_adapter, cb_nvidia
    else:
        primary_adapter, primary_cb = groq_adapter, cb_groq

    # GENERATION_FALLBACK_PROVIDER picks who answers when the primary fails.
    fallback_name = config.generation_fallback_provider
    if fallback_name == "groq":
        fallback_adapter, fallback_cb = groq_adapter, cb_groq
    else:
        fallback_adapter, fallback_cb = gemini_adapter, cb_gemini
    # A fallback identical to the primary (ENABLE_NVIDIA=false + groq) would just retry the
    # same provider, so treat it as no fallback.
    fallback_enabled = fallback_name != "none" and fallback_adapter is not primary_adapter
    log.info("Generation providers configured", primary="nvidia" if config.enable_nvidia else "groq",
                fallback=fallback_name if fallback_enabled else "none")
    generation_router: Any = GenerationRouter(   # may be replaced by a ProviderChain below
        nvidia_adapter=primary_adapter,
        gemini_adapter=fallback_adapter,
        circuit_breakers={"nvidia": primary_cb, fallback_name: fallback_cb},
        fallback_enabled=fallback_enabled,
        fallback_name=fallback_name if fallback_name != "none" else "gemini",
        first_token_timeout_s=config.generation_first_token_timeout_ms / 1000.0 or None,
        idle_timeout_s=config.generation_idle_timeout_ms / 1000.0 or None,
        fallback_first_token_timeout_s=config.generation_fallback_first_token_timeout_ms / 1000.0 or None,
    )
    # Ordered provider chain (GENERATION_PROVIDER_ORDER): first to produce a token wins, the rest are fallbacks.
    chain_entries: list[ChainEntry] = []
    for spec in config.generation_order_list:
        if spec.startswith("groq:") and groq_key:
            model_id = spec.split(":", 1)[1]
            chain_entries.append(
                ChainEntry(
                    name=spec,
                    adapter=GroqAdapter(
                        api_key=groq_key,
                        model=model_id,
                        timeout_s=20.0,
                        tpm_limit=config.groq_tpm_limit,
                        budget=groq_budget,
                    ),
                    breaker=cb_registry.get_or_create(spec),
                    first_token_timeout_s=config.groq_first_token_timeout_ms / 1000.0 or None,
                )
            )
        elif spec == "nvidia" and config.enable_nvidia and config.nvidia_api_key.get_secret_value():
            chain_entries.append(
                ChainEntry(
                    name="nvidia",
                    adapter=nvidia_adapter,
                    breaker=cb_nvidia,
                    first_token_timeout_s=config.generation_first_token_timeout_ms / 1000.0 or None,
                )
            )
        elif spec == "gemini" and config.gemini_api_key.get_secret_value():
            chain_entries.append(
                ChainEntry(
                    name="gemini",
                    adapter=gemini_adapter,
                    breaker=cb_gemini,
                    first_token_timeout_s=config.gemini_timeout_ms / 1000.0 or None,
                )
            )
    if chain_entries:
        generation_router = ProviderChain(
            chain_entries,
            idle_timeout_s=config.generation_idle_timeout_ms / 1000.0 or None,
            fitter=build_chain_fitter(config, context_window_manager, log),
        )
        log.info("Generation chain configured", order=[e.name for e in chain_entries])
    # Billing model groups (config/models.yaml): an invalid registry is a startup error.
    group_chains = build_group_chains(config, context_window_manager, cb_registry, groq_budget=groq_budget)
    context_window_manager.apply_registry(group_chains.registry)   # real windows and output limits from models.yaml
    container.group_chains = group_chains
    container.nvidia_adapter = nvidia_adapter
    container.gemini_adapter = gemini_adapter
    container.groq_adapter = groq_adapter
    container.generation_router = generation_router

    # 11. Initialize Kafka Producer & Streaming Engine (Phase 16)
    publisher = KafkaPublisher(config=config)
    followups = _build_followups(config, publisher, groq_key, groq_budget, (lambda p, m: cast(Any, container.catalog_model)(p, m) if getattr(container, "catalog_model", None) else m))
    streaming_engine = StreamingEngine(publisher=publisher, followups=followups)
    container.followups = followups
    container.kafka_producer = publisher
    container.streaming_engine = streaming_engine

    # Manim x billing: reserve (BILLING_RESERVE_MANIM=off|shadow|enforce) and artifact.manim.rendered on a job's end.
    from app.grpc.clients.billing_client import BillingClient
    from app.visualization.billing import ManimBilling
    billing_client = None
    if config.billing_reserve_manim != "off":
        billing_client = BillingClient(config.billing_grpc_target, config.billing_service_token.get_secret_value())
    container.manim_billing = ManimBilling(config.billing_reserve_manim, billing_client, publisher)
    container.billing_client = billing_client
    if group_chains is not None:
        container.catalog_model = lambda provider, model: group_chains.registry.catalog_id(provider, model) or model
        # Catalog check (never blocks startup): billing's models vs this registry, now and every 10 minutes.
        from app.providers.catalog_check import CatalogChecker
        container.catalog_checker = CatalogChecker(
            config.billing_service_url, group_chains.registry, group_chains._has_credentials, group_chains.can_serve)
        container.catalog_checker.start()

    # Agent tools (AGENT_TOOLS): the answering model gets web search and the user's connected apps natively and runs the loop. Needs the
    # model registry (tool_order); off = the old path (analyzer plans tools) stays in charge.
    agent_runtime = None
    if config.agent_tools and group_chains is not None:
        tool_providers: list[Any] = [WebSearchToolProvider(web_search_tool, ToolExecutor(), enabled=config.enable_web_search)]
        if config.enable_connectors:
            tool_providers.append(ConnectorToolProvider(cast(Any, container.connector_client)))
        agent_runtime = AgentRuntime(tool_providers, group_chains, prompt_repository, AgentBudgets.from_settings(config))
        log.info("Agent tools enabled", providers=[type(p).__name__ for p in tool_providers])
    container.agent_runtime = agent_runtime

    # 12. Initialize Kafka Consumer
    request_pipeline = RequestPipeline(
        context_collector=container.context_collector,
        request_analyzer=container.request_analyzer,
        workflow_engine=workflow_engine,
        prompt_builder=prompt_builder,
        context_window_manager=context_window_manager,
        generation_router=generation_router,
        streaming_engine=streaming_engine,
        publisher=publisher,
        config=config,
        tool_registry=tool_registry,
        tool_dispatcher=tool_dispatcher,
        group_chains=group_chains,
        connector_toolset=connector_toolset,
        connector_followup=connector_followup,
        agent_runtime=agent_runtime,
    )
    container.request_pipeline = request_pipeline
    chat_consumer = ChatConsumer(pipeline=request_pipeline)
    consumer_engine = KafkaConsumerEngine(
        config=config,
        publisher=publisher,
        event_handler=chat_consumer.handle,
    )
    container.kafka_consumer = consumer_engine

    if config.environment != "test":
        try:
            await publisher.start()
            await consumer_engine.start()
            log.info("Kafka Producer and Consumer started")
        except Exception as exc:
            log.warning("Kafka broker connection deferred or offline", error=str(exc))

    # Mark service ready to accept traffic
    container.mark_ready(True)
    log.info("Service boot completed successfully — ready to accept traffic")

    try:
        yield
    finally:
        log.info("Service shutting down — cleaning up resources")
        container.mark_ready(False)
        if container.kafka_consumer:
            try:
                await container.kafka_consumer.stop()
            except Exception:
                pass
        if container.kafka_producer:
            try:
                await container.kafka_producer.stop()
            except Exception:
                pass
        if getattr(container, "catalog_checker", None):
            await container.catalog_checker.stop()
        if getattr(container, "billing_client", None):
            try:
                await container.billing_client.close()
            except Exception:
                pass
        if getattr(container, "connector_client", None):
            try:
                await cast(Any, container.connector_client).aclose()
            except Exception:
                pass
        # Close gRPC connection pools
        if container.memory_client:
            await container.memory_client.close()
        if container.graph_client:
            await container.graph_client.close()
        if container.retrieval_client:
            await container.retrieval_client.close()
        log.info("Service shutdown completed")


def create_app() -> FastAPI:
    """Create and configure FastAPI instance."""
    config: LLMServiceConfig = get_settings()

    app = FastAPI(
        title="GraphGPT LLM Service",
        description="LLM Orchestration and Generation Engine for GraphGPT",
        version=config.service_version,
        lifespan=lifespan,
    )

    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request correlation and logging middleware
    @app.middleware("http")
    async def request_correlation_middleware(request: Request, call_next):
        req_id = request.headers.get("x-request-id") or generate_request_id()
        correlation_request_id.set(req_id)
        start_time = time.perf_counter()

        response = await call_next(request)

        duration = time.perf_counter() - start_time
        response.headers["x-request-id"] = req_id

        # Update metrics for HTTP requests
        if request.url.path not in ("/metrics", "/health", "/healthz", "/ready", "/readyz"):
            REQUESTS_TOTAL.labels(
                mode="http",
                skill="none",
                engine_type="api",
                provider="none",
                status=str(response.status_code),
            ).inc()
            REQUEST_DURATION.labels(
                mode="http",
                skill="none",
                engine_type="api",
                provider="none",
            ).observe(duration)

        return response

    # Mount internal routes at root level for Kubernetes probes / Prometheus scrapers
    app.include_router(health_router)
    app.include_router(readiness_router)
    app.include_router(metrics_router)
    from app.api.internal.models import router as models_internal_router
    app.include_router(models_internal_router, prefix="/internal")   # GET /internal/models/availability (service token)

    # Mount API router
    app.include_router(api_router, prefix="/api")

    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse(
            {
                "service": config.service_name,
                "version": config.service_version,
                "status": "online",
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "app.main:app", host=cfg.host, port=cfg.port, reload=(cfg.environment == "development")
    )
