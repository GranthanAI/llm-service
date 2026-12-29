"""
Request Pipeline Orchestrator.
Wires together Context Collection -> Request Analysis -> Workflow Dispatch ->
Prompt Build -> Context Window Management -> Generation Router -> Streaming
Engine into the single callable invoked by the Kafka consumer for every
chat.message.created event, per HLD v2.0 Section 5.1 (Canonical Pipeline).
"""

import time
from datetime import UTC, datetime
from typing import Any, cast

import structlog

from app.config.logging import get_logger
from app.config.settings import LLMServiceConfig, get_settings
from app.context.collector import ContextCollector
from app.context.full_text import is_whole_document_task
from app.context.merger import ContextMerger
from app.context.schemas import ContextBundle, MemoryContext, Message, Role
from app.context_window.budget_policy import ContextBudgetError, provider_of, resolve_context_budget
from app.context_window.fit import fit_prompt, group_limits
from app.context_window.manager import ContextWindowManager
from app.exceptions.analysis import ContextOverflowError
from app.exceptions.user_facing import DocumentContextUnavailableError, InvalidModeError
from app.models.execution_plan import UserMode
from app.models.pipeline_context import PipelineContext
from app.models.request import ChatMessageCreatedEvent
from app.pipeline.agent_runtime import AgentRuntime
from app.producers.kafka_producer import KafkaPublisher
from app.prompts.builder import PromptBuilder
from app.prompts.repository import render_prompt
from app.providers.registry import think_output_tokens
from app.providers.router import GenerationRouter
from app.request_analyzer.analyzer import RequestAnalyzer
from app.request_analyzer.fast_path import is_simple_smalltalk
from app.request_analyzer.safe_default import SafeDefaultFactory
from app.security.pii import PIIDetector
from app.security.sanitizer import InputSanitizer
from app.services.streaming_service import StreamingEngine
from app.tools.action_fence import guard_action_fence
from app.tools.query_rewrite import SearchQueryRewriter
from app.tools.selection import (
    build_selected_calls,
    drop_calls_covered_by_mode,
    filter_default_tools,
    normalize_selection,
    select_from_toolset,
)
from app.usage.collector import UsageCollector, current_collector, usage_purpose, use_collector
from app.utils.error_handler import ErrorHandler
from app.utils.helpers import generate_request_id
from app.visualization.guidance import visualization_guidance
from app.workflow_engine.engine import WorkflowEngine
from app.workflow_engine.modes import apply_requested_mode, custom_mode_base, resolve_requested_mode


class RequestPipeline:
    """
    Single orchestration point that turns an incoming ChatMessageCreatedEvent
    into a fully streamed and published response. Reused as-is by the Kafka
    consumer path; every downstream component is unchanged and shared.
    """

    def __init__(
        self,
        context_collector: ContextCollector,
        request_analyzer: RequestAnalyzer,
        workflow_engine: WorkflowEngine,
        prompt_builder: PromptBuilder,
        context_window_manager: ContextWindowManager,
        generation_router: GenerationRouter,
        streaming_engine: StreamingEngine,
        publisher: KafkaPublisher,
        config: LLMServiceConfig | None = None,
        sanitizer: InputSanitizer | None = None,
        pii_detector: PIIDetector | None = None,
        error_handler: ErrorHandler | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
        tool_registry: Any | None = None,
        tool_dispatcher: Any | None = None,
        query_rewriter: SearchQueryRewriter | None = None,
        group_chains: Any | None = None,
        connector_toolset: Any | None = None,
        connector_followup: Any | None = None,
        agent_runtime: AgentRuntime | None = None,
    ):
        self.context_collector = context_collector
        # The collector runs before a model is chosen: it sizes document text for the smallest one that may answer.
        context_collector.model_input_limit = self.smallest_input_budget
        self.request_analyzer = request_analyzer
        self.workflow_engine = workflow_engine
        self.prompt_builder = prompt_builder
        self.context_window_manager = context_window_manager
        self.generation_router = generation_router
        self.streaming_engine = streaming_engine
        self.publisher = publisher
        self.config = config or get_settings()
        self.sanitizer = sanitizer or InputSanitizer()
        self.pii_detector = pii_detector or PIIDetector()
        self.error_handler = error_handler or ErrorHandler()
        self.logger = logger or get_logger("request_pipeline")
        self.tool_registry = tool_registry
        self.tool_dispatcher = tool_dispatcher
        # ConnectorToolset: the user's connected apps as per-request tools. None = connectors off (ENABLE_CONNECTORS).
        self.connector_toolset = connector_toolset
        # ConnectorFollowUp: a bounded read-only second look after the first connector results. None = no follow-up.
        self.connector_followup = connector_followup
        # AgentRuntime: the answering model gets the tools (AGENT_TOOLS). None = not wired; the old path runs.
        self.agent = agent_runtime
        # GroupChainBuilder (billing model groups); None = group routing not configured.
        self.group_chains = group_chains
        # Default: rewrite follow-up search queries with the analyzer's Groq client when one exists.
        self.query_rewriter = query_rewriter or SearchQueryRewriter(
            getattr(request_analyzer, "groq_client", None),
            fallback_clients=getattr(request_analyzer, "fallback_clients", None),
            fallback_adapters=getattr(request_analyzer, "fallback_adapters", None),
        )

    def _catalog_model(self, provider: str, provider_model: str) -> str:
        """Billing's catalog id for a model call (the provider's own model string for a legacy-only model)."""
        registry = getattr(self.group_chains, "registry", None)
        provider = {"gemini": "google"}.get(provider, provider)
        return (registry.catalog_id(provider, provider_model) if registry is not None else None) or provider_model

    @property
    def agent_mode(self) -> bool:
        """AGENT_TOOLS on AND the agent runtime wired: the answering model has the tools; the analyzer plans none."""
        return bool(self.config.agent_tools) and self.agent is not None

    def smallest_input_budget(self, ctx: PipelineContext) -> int | None:
        """Input tokens (answer already reserved) of the most limited model in this request's chains; None if unknown.
        A model that cannot take any request is skipped here as it is when the prompt is fitted."""
        chain = self._group_chain(ctx)
        candidates: list[tuple[str, str, int, Any, int | None]] = []
        if chain is not None:
            entries = list(chain.entries)
            if self.agent_mode and self.agent is not None:
                tools, _ = self.agent.tool_chain(ctx.billing)
                entries += list(tools.entries) if tools is not None else []
            for e in entries:
                max_out = think_output_tokens(e.spec) if ctx.think else e.spec.max_output_tokens
                candidates.append((provider_of(e.name), e.spec.provider_model, max_out, group_limits(e.spec), e.input_cap))
        else:
            for provider, model, max_out in self._provider_candidates():
                limits, _ = self.context_window_manager.resolve_limits(model)
                candidates.append((provider, model, max_out, limits, None))
        budgets: list[int] = []
        for provider, model, max_out, limits, input_cap in candidates:
            try:
                budgets.append(resolve_context_budget(
                    self.config, provider, model, limits, window_assumed=limits is None,
                    requested_output_tokens=max_out, input_cap=input_cap).input_budget)
            except ContextBudgetError:
                continue
        return min(budgets) if budgets else None

    async def run(self, event: ChatMessageCreatedEvent) -> None:
        """One request = one usage collector (a ContextVar, so shared adapters report into the right request)."""
        with use_collector(UsageCollector(model_resolver=self._catalog_model)):
            if self.agent_mode or self.connector_toolset is None or self.tool_registry is None:
                await self._run(event)
                return
            # The user's connected-app tools exist for THIS request only: the whole request (analysis, selected tools,
            # handlers, LangGraph graphs, generation) runs inside the overlay, and it is gone when the request ends.
            try:
                tools, state = await self.connector_toolset.for_user(event.user_id)
            except Exception as exc:  # noqa: BLE001 - connectors never stop a chat answer
                self.logger.warning("connectors_unavailable", error=type(exc).__name__)
                tools, state = [], None
            with self.tool_registry.request_tools(tools):
                await self._run(event, connector_state=state)

    async def _run(self, event: ChatMessageCreatedEvent, connector_state: Any = None) -> None:
        """
        Executes the full canonical pipeline for one chat.message.created event.
        Never raises — on failure, publishes an error-variant chat.response.generated
        event so the Conversation Service is never left waiting indefinitely.
        """
        request_id = generate_request_id()
        ctx = PipelineContext.from_event(event, request_id=request_id)
        ctx.usage_collector = current_collector()
        ctx.connector_state = connector_state
        t_start = time.perf_counter()
        # Timing fields (ms). Never contains message content.
        timing: dict[str, float | bool | str | None] = {
            # Kafka produce -> consume (event.timestamp is set by Conversation Service's outbox).
            "queue_delay_ms": round(
                max(0.0, (datetime.now(UTC) - event.timestamp).total_seconds() * 1000.0), 1
            ),
        }
        ids = {
            "conversation_id": ctx.conversation_id,
            "message_id": ctx.message_id,
            "response_message_id": ctx.response_message_id,
            "request_id": ctx.request_id,
            "trace_id": ctx.trace_id,
        }

        def _lap(name: str, since: float) -> float:
            now = time.perf_counter()
            timing[name] = round((now - since) * 1000.0, 1)
            return now

        try:
            # 1. Input sanitization + PII redaction (mutates ctx.safety_check_failed / pii_detected)
            sanitized = self.sanitizer.sanitize(ctx.user_message, ctx=ctx)
            redacted, _ = self.pii_detector.detect_and_redact(sanitized, ctx=ctx)
            ctx.user_message = redacted

            # Explicit tool selection: validate against the live registry BEFORE doing any work.
            # Unknown / disabled / un-runnable tools are rejected with a clear message; nothing runs.
            # Saved DEFAULT tools (not chosen on this message) are filtered to what still
            # works instead of failing the message; explicit choices stay strict.
            agent_mode = self.agent_mode
            if agent_mode:
                # The user's picks are checked against this request's toolset (opened after analysis) and become the model's
                # first tool_choice; nothing is dispatched here.
                selected_calls: list = []
                timing["tools_selected"] = len(normalize_selection(ctx.selected_tools))
            else:
                if event.defaults_applied.tools:
                    ctx.selected_tools, dropped_tools = filter_default_tools(ctx.selected_tools, self.tool_registry)
                    if dropped_tools:
                        self.logger.info("default_tools_skipped", dropped=dropped_tools, **ids)
                selected_calls = build_selected_calls(ctx.selected_tools, self.tool_registry, ctx.user_message)
                timing["tools_selected"] = len(selected_calls)
            # Explicit response mode (None = Auto). Unknown / disabled modes are rejected, never ignored.
            # A saved DEFAULT mode that is no longer available falls back to Auto.
            requested_mode: UserMode | None
            try:
                if event.custom_mode is not None:
                    requested_mode = custom_mode_base(event.custom_mode, self.config)
                else:
                    requested_mode = resolve_requested_mode(event.mode_hint, self.config)
            except InvalidModeError:
                if not event.defaults_applied.mode:
                    raise
                self.logger.info("default_mode_skipped", mode=event.mode_hint, custom=event.custom_mode is not None, **ids)
                requested_mode = None
                ctx.custom_mode = None          # the default could not run: Auto, without its instructions
            timing["mode"] = requested_mode.value if requested_mode else "auto"
            timing["custom_mode_version"] = ctx.custom_mode.version if ctx.custom_mode else None

            # Fast path: an obvious greeting / thanks / goodbye needs no Memory/Graph context,
            # no analysis call and no tools. Safety checks above still ran, and generation,
            # streaming and persistence below are the normal path.
            fast = (
                self.config.enable_fast_path
                and not ctx.safety_check_failed
                and not selected_calls
                and not (agent_mode and ctx.selected_tools)
                and ctx.custom_mode is None          # a custom mode always runs its own path
                and is_simple_smalltalk(
                    ctx.user_message, file_ids=ctx.file_ids, mode_hint=ctx.mode_hint
                )
            )
            timing["fast_path"] = fast
            t = time.perf_counter()

            # 2. Context Collection (Memory, Graph, Retrieval) — never raises
            if fast:
                ctx.context_bundle = ContextMerger().merge()
            else:
                with usage_purpose("query_rewrite"):      # the only model call in context collection
                    ctx.context_bundle = await self.context_collector.collect(ctx)
            ctx.context_collected_at = datetime.now(UTC)
            self._enforce_document_context(ctx)
            self._ensure_conversation_history(ctx)
            t = _lap("context_ms", t)

            # 3. Request Analysis -> ExecutionPlan — never raises, falls back internally
            if fast:
                plan = SafeDefaultFactory.create(latency_ms=0.0, reason="fast_path")
                plan.groq_model_used = "fast_path"
                plan.analysis_confidence = 1.0
            else:
                with usage_purpose("request_analysis"):
                    plan = await (self.request_analyzer.analyze(ctx, plan_tools=False) if agent_mode
                                  else self.request_analyzer.analyze(ctx))
            if agent_mode:
                plan.tools = []          # the answering model chooses its tools; a plan never carries any
            plan = apply_requested_mode(plan, requested_mode, self.config)
            # "Summarise / translate this" (or a paste sent with no words of the user's own): whatever the document says,
            # it cannot start a tool or a connected app. An explicit tool pick or tool mode is the user's own wish.
            document_only = self._is_document_only_turn(ctx, requested_mode)
            if document_only:
                plan.tools = []
                if requested_mode is None:
                    plan.mode, plan.max_iterations = UserMode.ASK_FILES, 1
            # Web search mode already runs the search: do not run it again for an explicit tool pick.
            selected_calls = drop_calls_covered_by_mode(selected_calls, plan.mode)
            ctx.plan = plan
            ctx.visualization_guidance = visualization_guidance(
                self.config, getattr(plan.mode, "value", plan.mode), requested=ctx.include_diagrams)
            t = _lap("analysis_ms", t)

            # 3b. Agent tools: this request's toolset, the tool-capable model chain, and the user's picks as the first tool_choice.
            agent_run: dict[str, Any] | None = None
            if agent_mode and not fast and not document_only:
                agent_run = await self._prepare_agent(ctx, event, plan, ids)

            # 4. Workflow Dispatch (Mode Handler or LangGraph)
            # A follow-up like "check again and tell" is useless to a search engine on its own: build a
            # standalone query from the conversation before any search tool runs.
            search_plan_tools = [t_ for t_ in plan.tools if t_.tool_name == "web_search"]
            if agent_run is None and (
                plan.mode == UserMode.WEB_SEARCH
                or search_plan_tools
                or any(c.tool_name == "web_search" for c in selected_calls)
            ):
                history = ctx.context_bundle.memory.short_term_messages if ctx.context_bundle and ctx.context_bundle.memory else []
                with usage_purpose("query_rewrite"):
                    ctx.search_query = await self.query_rewriter.rewrite(ctx.user_message, list(history))
                for c in selected_calls:
                    if c.tool_name == "web_search" and "query" in c.params:
                        c.params["query"] = ctx.search_query
                for t_ in search_plan_tools:
                    if str(t_.params.get("query", "")).strip() in ("", ctx.user_message.strip()):
                        t_.params["query"] = ctx.search_query
                timing["search_query_rewritten"] = ctx.search_query != ctx.user_message
            if selected_calls:
                # The user chose these tools explicitly, so they run exactly once and are required
                # (a failure is reported to the user, not silently dropped). Remove any duplicate the
                # planner also asked for so the workflow does not run it a second time.
                chosen = {c.tool_name for c in selected_calls}
                plan.tools = [t_ for t_ in plan.tools if t_.tool_name not in chosen]
            with usage_purpose("research" if getattr(plan.mode, "value", plan.mode) == "deep_research" else "workflow"):
                result = await self.workflow_engine.execute(plan, ctx)
            if selected_calls:
                forced = await cast(Any, self.tool_dispatcher).dispatch(  # wired whenever tools can be selected
                    selected_calls,
                    trace_id=ctx.trace_id,
                    user_id=ctx.user_id,
                    conversation_id=ctx.conversation_id,
                    request_message_id=ctx.message_id,
                )
                result.tool_outputs.extend(forced)
                self.logger.info(
                    "selected_tools_executed",
                    **ids,
                    tools=[c.tool_name for c in selected_calls],
                    succeeded=[r.tool_name for r in forced if r.success],
                )
            if self.connector_followup is not None and ctx.connector_state is not None and not document_only:
                with usage_purpose("request_analysis"):
                    result.tool_outputs.extend(await self.connector_followup.run(ctx, result.tool_outputs))
            if ctx.connector_state is not None:
                ctx.connector_action = ctx.connector_state.action      # the first action waiting for approval, if any
            t = _lap("workflow_ms", t)

            # 5. Prompt Build
            composed = self.prompt_builder.build(result, ctx)
            if ctx.file_ids:
                section_names = {sec.name for sec in getattr(composed, "sections", [])}
                bundle = ctx.context_bundle
                self.logger.info(
                    "rag_prompt_context",
                    **ids,
                    file_ids=len(ctx.file_ids),
                    retrieval_status=bundle.retrieval.status if bundle and bundle.retrieval else "MISSING",
                    chunks=len(bundle.retrieval.chunks) if bundle and bundle.retrieval else 0,
                    retrieval_in_prompt="retrieval" in section_names,
                )

            # 6. Context Window Management (trim to model budget)
            group_chain = agent_run["chain"] if agent_run else self._group_chain(ctx)       # None = legacy chain (no billing grant)
            net_entry = self.agent.safety_entry(ctx.billing) if agent_run and self.agent is not None else None
            provider_name, target_model, max_tokens, trimmed, fit = self._fit_to_first_fitting_provider(
                result=result, ctx=ctx, composed=composed, chain=group_chain,
                extra_reserve=agent_run["reserve_tokens"] if agent_run else 0,
                extra_entries=[net_entry] if net_entry is not None else None)
            # No tool model fits this request (e.g. a free-tier cap): the safety-net model answers without tools.
            net_only = bool(agent_run) and provider_name not in {e.name for e in agent_run["chain"].entries}     # type: ignore[index]
            if agent_run and not net_only:
                agent_run["chain"].prefer(provider_name)      # start at the model the prompt was fitted to; the others stay as fallbacks
            retrieval = ctx.context_bundle.retrieval if ctx.context_bundle else None
            if retrieval is not None and retrieval.full_text and "retrieval" in fit.trimmed_sections:
                # The text sent as "the whole document" was cut to fit after all: the model must be told, then fit again.
                ctx.document_notice = " ".join(filter(None, [ctx.document_notice, render_prompt("retrieval.passages_only")]))
                composed = self.prompt_builder.build(result, ctx)
                provider_name, target_model, max_tokens, trimmed, fit = self._fit_to_first_fitting_provider(
                    result=result, ctx=ctx, composed=composed, chain=group_chain,
                    extra_reserve=agent_run["reserve_tokens"] if agent_run else 0,
                    extra_entries=[net_entry] if net_entry is not None else None)
            timing["context_tokens"] = fit.tokens_after
            timing["context_compaction"] = fit.compaction
            t = _lap("prompt_ms", t)

            # 7. Generation (streaming) with provider fallback
            ctx.inference_started_at = datetime.now(UTC)
            ctx.selected_provider = provider_name
            ctx.final_prompt_messages = trimmed.messages
            params: dict = {
                "temperature": plan.suggested_temperature,
                "max_tokens": max_tokens,
            }
            if ctx.think:           # each adapter that can reason maps this to its own parameter; others ignore it
                params["think"] = True
            if agent_run is not None:
                # The answering model runs the loop: tools, results, more tools, until it writes the answer. The approval fence
                # of a write is appended by the service once the loop has ended.
                loop = self.agent.new_loop(agent_run["chain"], ctx.toolset, ctx.billing, only_last_resort=net_only)   # type: ignore[union-attr]  # agent_run implies self.agent
                token_iter = self._track_route(
                    self._agent_tokens(loop, trimmed.messages, params, agent_run["first_choice"], ctx), params, ctx)
                token_iter = guard_action_fence(token_iter, lambda: ctx.connector_action)
            else:
                router = group_chain if group_chain is not None else self.generation_router
                token_iter = self._track_route(router.generate_stream(trimmed, params), params, ctx)
            if agent_run is None and self.connector_toolset is not None:
                # Only the service may write the approval-card fence: drop one the model wrote, append ours at the very end.
                token_iter = guard_action_fence(token_iter, lambda: ctx.connector_action)

            # 8. Streaming Engine: publishes chat.response.chunk incrementally, then
            # chat.response.generated + memory.update.requested on completion.
            with usage_purpose("answer"):
                await self.streaming_engine.stream(token_iter, ctx)
            _lap("generation_ms", t)
            if ctx.first_chunk_at and ctx.inference_started_at:
                timing["ttft_ms"] = round(
                    (ctx.first_chunk_at - ctx.inference_started_at).total_seconds() * 1000.0, 1
                )
            timing["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            timing["provider"] = ctx.selected_provider
            timing["fallback_used"] = ctx.generation_fallback_used
            timing["outcome"] = "ok"
            self.logger.info("pipeline_timing", **ids, **timing)

        except Exception as exc:
            timing["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            timing["outcome"] = "error"
            timing["error_type"] = type(exc).__name__
            self.logger.info("pipeline_timing", **ids, **timing)
            self.logger.error(
                "Request pipeline failed — publishing error response",
                conversation_id=ctx.conversation_id,
                message_id=ctx.message_id,
                error=str(exc),
                exc_info=True,
            )
            self.error_handler.record_metrics(exc, stage=ctx.engine_type or "pipeline")
            error_event = self.error_handler.build_error_response_event(ctx, exc)
            try:
                await self.publisher.publish_error_response(ctx, error_event)
            except Exception:
                self.logger.error(
                    "Failed to publish error response event — request will time out downstream",
                    conversation_id=ctx.conversation_id,
                    message_id=ctx.message_id,
                )

    async def _prepare_agent(self, ctx: PipelineContext, event: ChatMessageCreatedEvent, plan: Any, ids: dict) -> dict[str, Any] | None:
        """Opens the request's toolset and, when a tool-capable model may serve it, returns what the loop needs:
        {"chain", "first_choice", "reserve_tokens"}. None = this request is answered without tools (no tools exist for the user,
        or the chosen model / plan cannot take them: then the answer says so in one line when the user has connected apps)."""
        assert self.agent is not None
        mode = getattr(plan.mode, "value", str(plan.mode))
        toolset = await self.agent.open_toolset(ctx, mode)
        ctx.toolset = toolset
        picks, dropped = select_from_toolset(ctx.selected_tools, toolset, strict=not event.defaults_applied.tools)
        if dropped:
            self.logger.info("default_tools_skipped", dropped=dropped, **ids)
        ctx.selected_tools = picks
        if not toolset:
            return None
        chain, route = self.agent.tool_chain(ctx.billing)
        if chain is None:
            self.logger.info("agent_tools_not_offered", reason=route.reason, group=route.group, tools=toolset.names, **ids)
            ctx.agent_tools_unavailable = bool(picks) or any("__" in n for n in toolset.names)
            return None
        ctx.agent_tools_active = True
        ctx.agent_apps = self.agent.connected_apps(toolset)
        first_choice: Any = None
        if len(picks) == 1:
            first_choice = {"name": picks[0]}
        elif picks:
            first_choice = "required"               # several picks: one API choice cannot name them all; the model calls at least one
        elif plan.mode == UserMode.WEB_SEARCH and toolset.has("web_search"):
            first_choice = {"name": "web_search"}   # Web search mode always searches; the model writes the query itself
        tool_chars = sum(len(s.name) + len(s.description) + len(str(s.parameters)) for s in toolset.specs)
        reserve = tool_chars // 3 + self.agent.budgets.result_chars // 3      # the tools array and the tool results to come
        self.logger.info("agent_tools_ready", group=route.group, promoted=route.promoted, models=[e.name for e in chain.entries],
                         tools=toolset.names, forced=picks or None, **ids)
        return {"chain": chain, "first_choice": first_choice, "reserve_tokens": reserve}

    async def _agent_tokens(self, loop: Any, messages: list[dict[str, Any]], params: dict, first_choice: Any, ctx: PipelineContext):
        """The loop's text as a token stream. When it ends (or is cancelled) the context learns what really happened."""
        try:
            async for piece in loop.run(list(messages), params, first_choice):
                yield piece
        finally:
            ctx.tools_used = list(loop.tools_used)
            ctx.connector_action = loop.pending_action
            route = params.get("_route") or {}
            if route.get("model_id"):
                ctx.answered_model = route["model_id"]
            if route.get("provider") and route["provider"] != "primary":
                ctx.selected_provider = route["provider"]
            self.logger.info("agent_finished", steps=loop.steps, tools=loop.tools_used, stop=loop.stop_reason,
                             action_pending=loop.pending_action is not None, conversation_id=ctx.conversation_id)

    def _group_chain(self, ctx: PipelineContext) -> Any | None:
        """The request-scoped chain for a billing grant, or None for legacy routing. A grant for a model group is never
        answered by the legacy chain: if group routing is not configured the request fails instead."""
        grant = ctx.billing
        if grant is None or not grant.granted_group:
            return None
        if self.group_chains is None:
            from app.exceptions.provider import AllProvidersFailedError
            raise AllProvidersFailedError(
                f"billing granted model group {grant.granted_group!r} but group routing is not configured (MODEL_REGISTRY_FILE)")
        return self.group_chains.build(grant, think=bool(getattr(ctx, "think", False)))

    def _provider_candidates(self) -> list[tuple[str, str, int]]:
        """(provider, model, max output tokens) for every provider the generation chain may try, in order. Without a
        configured chain it is the single legacy primary."""
        def entry(name: str) -> tuple[str, str, int]:
            provider = name.split(":", 1)[0]
            model = name.split(":", 1)[1] if ":" in name else {
                "gemini": self.config.gemini_model, "nvidia": self.config.nvidia_model}.get(provider, name)
            max_tokens = {"nvidia": self.config.nvidia_max_tokens, "gemini": self.config.gemini_max_tokens}.get(
                provider, self.config.groq_max_tokens)
            return provider, model, max_tokens

        entries = getattr(self.generation_router, "entries", None)
        if isinstance(entries, (list, tuple)) and entries:
            return [entry(e.name) for e in entries]
        provider, model = ("nvidia", self.config.nvidia_model) if self.config.enable_nvidia else ("groq", self.config.groq_model)
        return [entry(f"{provider}:{model}")]

    def _first_provider(self) -> tuple[str, str, int]:
        """The provider that will be tried FIRST. Other providers re-validate when they are tried (see ProviderChain)."""
        return self._provider_candidates()[0]

    def _fit_to_first_fitting_provider(self, *, result: Any, ctx: PipelineContext, composed: Any, chain: Any = None,
                                       extra_reserve: int = 0, extra_entries: list | None = None) -> tuple:
        """Fits the prompt to the first provider in the chain; when even its mandatory content does not fit that
        provider's budget (a small free-tier cap), the next provider is tried instead of failing the request (the chain
        itself then skips the providers that were too small). Raises the overflow only when NO provider can take it."""
        last: ContextOverflowError | ContextBudgetError | None = None
        if chain is not None:
            # Billing group chain: each model's registry window and the grant's context cap bound the budget.
            from app.context_window.budget_policy import provider_of
            from app.context_window.fit import group_limits
            candidates = [(e.name, e.spec.provider_model, think_output_tokens(e.spec) if ctx.think else e.spec.max_output_tokens, e)
                          for e in chain.entries]
            known = {c[0] for c in candidates}
            candidates += [(e.name, e.spec.provider_model, think_output_tokens(e.spec) if ctx.think else e.spec.max_output_tokens, e)
                           for e in (extra_entries or []) if e.name not in known]       # the last resort comes after the whole chain
        else:
            candidates = [(n, m, t, None) for n, m, t in self._provider_candidates()]
        for provider_name, target_model, max_tokens, entry in candidates:
            try:
                extra = {}
                if entry is not None:
                    extra = {"limits": group_limits(entry.spec), "input_cap": entry.input_cap}
                trimmed, fit = fit_prompt(
                    config=self.config, manager=self.context_window_manager, prompt_builder=self.prompt_builder,
                    result=result, ctx=ctx, composed=composed,
                    provider=provider_of(provider_name) if entry is not None else provider_name, model=target_model,
                    max_output_tokens=max_tokens + extra_reserve, logger=self.logger, **extra)
            except (ContextOverflowError, ContextBudgetError) as exc:     # too small for this model (e.g. a free-tier TPM cap)
                last = exc
                self.logger.warning("context_overflow_trying_next_provider", provider=provider_name, model=target_model)
                continue
            return provider_name, target_model, max_tokens, trimmed, fit
        assert last is not None
        if isinstance(last, ContextBudgetError):       # no model can take it: a controlled, user-visible error
            raise ContextOverflowError(str(last)) from last
        raise last

    @staticmethod
    def merge_histories(memory_messages: list[Message], event_messages: list[Message]) -> list[Message]:
        """Memory's window (asynchronous: it may lack the newest turns) merged with the history that came with the request
        (synchronous: always has them). The request's history is authoritative for the recent turns; memory contributes
        only the messages OLDER than the first one both sources know. A message is recognised by id when both sides have
        one, else by role + whitespace-normalised text. If the two sources share nothing there is no evidence that memory is
        stale, so memory's window is kept as is (the long-standing contract)."""
        if not event_messages:
            return list(memory_messages)
        if not memory_messages:
            return list(event_messages)

        def sig(m: Message) -> tuple[str, str]:
            return m.role.value, " ".join(m.content.split())

        event_ids = {m.message_id for m in event_messages if m.message_id}
        event_sigs = {sig(m) for m in event_messages}
        for index, m in enumerate(memory_messages):
            if (m.message_id and m.message_id in event_ids) or sig(m) in event_sigs:
                return list(memory_messages[:index]) + list(event_messages)
        return list(memory_messages)

    def _ensure_conversation_history(self, ctx: PipelineContext) -> None:
        """Make sure the model and tools see the whole conversation, including the newest turns: memory's window is
        asynchronous (and was observed degraded), the history that came with the request is not. Both are merged,
        de-duplicated by message id, instead of falling back to the request history only when memory returned nothing."""
        bundle = ctx.context_bundle
        memory = bundle.memory if bundle else None
        inherited = [
            Message(role=Role(role), content=content)
            for role, content in ctx.inherited_history
            if role in ("user", "assistant") and content.strip()
        ]
        known_ids = list(getattr(ctx, "event_history_ids", None) or [])
        ids = known_ids + [None] * max(0, len(ctx.event_history) - len(known_ids))
        event_messages = [
            Message(role=Role(role), content=content, message_id=ids[i])
            for i, (role, content) in enumerate(ctx.event_history)
            if role in ("user", "assistant") and content.strip()
        ]
        if memory and memory.short_term_messages and event_messages:
            merged = self.merge_histories(list(memory.short_term_messages), event_messages)
            if inherited:
                merged = inherited + merged
            if [m.content for m in merged] != [m.content for m in memory.short_term_messages]:
                self.logger.info(
                    "history_merged_with_event",
                    conversation_id=ctx.conversation_id,
                    memory_count=len(memory.short_term_messages),
                    event_history_count=len(event_messages),
                    merged_count=len(merged),
                )
            memory.short_term_messages = merged
            return
        if inherited and memory and memory.short_term_messages:
            # A branch: the memory service only knows this conversation's own turns. Ancestor turns
            # (up to the branch point) come first, then the branch's own.
            memory.short_term_messages = inherited + list(memory.short_term_messages)
            self.logger.info("inherited_history_added", conversation_id=ctx.conversation_id, count=len(inherited))
            return
        if (memory and memory.short_term_messages) or not (ctx.event_history or inherited):
            return
        messages = inherited + event_messages
        if not messages:
            return
        bundle = bundle or ContextBundle()
        memory = memory or MemoryContext()
        memory.short_term_messages = messages
        bundle.memory = memory
        ctx.context_bundle = bundle
        self.logger.info(
            "history_from_event",
            conversation_id=ctx.conversation_id,
            request_id=ctx.request_id,
            messages=len(messages),
            memory_degraded=bool(bundle.degraded),
        )

    def _is_document_only_turn(self, ctx: PipelineContext, requested_mode: UserMode | None) -> bool:
        """The message is only a task on the attached documents, and the user asked for no tool and no tool mode."""
        if not ctx.file_ids or ctx.selected_tools:
            return False
        if requested_mode in (UserMode.WEB_SEARCH, UserMode.SMART, UserMode.DEEP_RESEARCH):
            return False
        has_history = any(role == "assistant" for role, _ in [*ctx.inherited_history, *ctx.event_history])
        return is_whole_document_task(ctx.user_message, has_history)

    def _enforce_document_context(self, ctx: PipelineContext) -> None:
        """Attached documents must actually be searched.

        If the question carries file_ids and the Retrieval Service could not use them (no access, not
        indexed yet, indexing failed, service down, timeout), fail the turn with an actionable message
        instead of answering from general knowledge as though the document had been read. An indexed
        document with no relevant passage is allowed through, with a notice so the model says so.
        """
        if not ctx.file_ids:
            return
        bundle = ctx.context_bundle
        retrieval = bundle.retrieval if bundle else None
        if retrieval is None:
            # The gRPC call itself failed (collector degraded gracefully): treat as unavailable.
            raise DocumentContextUnavailableError("UNAVAILABLE", "retrieval service unreachable")
        if retrieval.status in ("ACCESS_DENIED", "NOT_INDEXED", "INDEXING", "INDEXING_FAILED", "UNAVAILABLE", "TIMEOUT"):
            raise DocumentContextUnavailableError(retrieval.status, retrieval.status_detail)
        notes = []
        if retrieval.choice == "partial":
            notes.append(render_prompt("retrieval.partial_document", share=retrieval.included_share))
        elif retrieval.whole_document_task and retrieval.choice == "retrieval" and retrieval.chunks:
            notes.append(render_prompt("retrieval.passages_only"))
        if retrieval.full_text and 0 < retrieval.ready_count < retrieval.authorized_count:
            notes.append(
                f"{retrieval.authorized_count - retrieval.ready_count} of the attached documents are not ready yet and are not included."
            )
        if retrieval.status == "NO_MATCH":
            notes.append(
                "The user attached document(s), but no passage in them was relevant to this question. "
                "Say clearly that the attached document does not appear to contain the answer; do not invent its contents."
            )
        if 0 < retrieval.authorized_count < retrieval.requested_count:
            notes.append(
                f"{retrieval.requested_count - retrieval.authorized_count} of the attached documents could not be accessed and were skipped."
            )
        if notes:
            ctx.document_notice = " ".join(notes)

    @staticmethod
    async def _track_route(token_iter, params: dict, ctx: PipelineContext):
        """Copy the router's actual provider choice onto the context once streaming starts."""
        first = True
        async for token in token_iter:
            if first:
                first = False
                route = params.get("_route") or {}
                # The provider that actually produced the first token (the chain reports it on every turn).
                if route.get("provider") and route["provider"] != "primary":
                    ctx.selected_provider = route["provider"]
                if route.get("fallback_used"):
                    ctx.generation_fallback_used = True
                if route.get("model_id"):               # billing group chain: the catalog id that answered
                    ctx.answered_model = route["model_id"]
                ctx.think_used = bool(route.get("think"))   # reasoning was really used for the answering call
            yield token
