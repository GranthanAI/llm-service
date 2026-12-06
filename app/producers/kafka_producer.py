"""
Kafka Producer and Publisher Implementation.
Implements LLD v2.0 Section 7 and HLD v2.0 Section 26.3.
"""

import json
from datetime import UTC, datetime
from typing import Any

import structlog
from aiokafka import AIOKafkaProducer
from pydantic import BaseModel

from app.config.logging import get_logger
from app.config.settings import LLMServiceConfig, get_settings
from app.context.timecodes import parse_time_section
from app.models.pipeline_context import PipelineContext
from app.models.request import TraceContext
from app.models.response import (
    ChatMessageDLQEvent,
    ChatResponseCancelledEvent,
    ChatResponseChunkEvent,
    ChatResponseGeneratedEvent,
    MemoryUpdateRequestedEvent,
    UsageMetrics,
)
from app.producers.billing_fields import billing_fields
from app.utils.retry import RetryManager, RetryPolicy


def _build_citations(ctx: PipelineContext) -> list[dict[str, Any]]:
    """Distinct (file, page, section) sources of the retrieved chunks, in
    relevance order, for the frontend to render next to the answer."""
    bundle = ctx.context_bundle
    if not bundle or not bundle.retrieval:
        return []
    seen: set[tuple[str, int | None, str]] = set()
    citations: list[dict[str, Any]] = []
    for chunk in bundle.retrieval.chunks:
        key = (chunk.file_id, chunk.page_number, chunk.section)
        if key in seen:
            continue
        seen.add(key)
        citation: dict[str, Any] = {
            "file_id": chunk.file_id,
            "source_name": chunk.source_name,
            "page_number": chunk.page_number,
            "section": chunk.section,
        }
        rng = parse_time_section(chunk.section)
        if rng is not None:                       # a video transcript passage: where in the video it was said
            citation["start_seconds"], citation["end_seconds"] = rng
        citations.append(citation)
    return citations


def _uuid7_datetime(value: str | None) -> datetime | None:
    """Creation time encoded in a UUIDv7 (first 48 bits = unix ms); None for any other id."""
    import uuid as _uuid

    try:
        parsed = _uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None
    if parsed.version != 7:
        return None
    return datetime.fromtimestamp(int(parsed.hex[:12], 16) / 1000.0, tz=UTC)


class KafkaPublisher:
    """
    Centralized Kafka Event Publisher.
    Handles message serialization, partitioning by conversation_id,
    W3C trace header propagation, and retries.
    """

    def __init__(
        self,
        config: LLMServiceConfig | None = None,
        producer: AIOKafkaProducer | None = None,
        retry_manager: RetryManager | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
    ):
        self.config: LLMServiceConfig = config or get_settings()
        self._producer: AIOKafkaProducer | None = producer
        self._retry_manager: RetryManager = retry_manager or RetryManager(
            RetryPolicy(max_attempts=3)
        )
        self.logger = logger or get_logger("kafka_publisher")
        self._started: bool = False

    async def start(self) -> None:
        """Initialize and start the underlying AIOKafkaProducer."""
        if self._started:
            return

        if self._producer is None:
            producer_kwargs: dict[str, Any] = {
                "bootstrap_servers": self.config.kafka_bootstrap_servers,
                "acks": "all",
                "compression_type": "lz4",
                "max_request_size": 2097152,  # 2MB
                "linger_ms": 5,
                "enable_idempotence": True,
            }
            if self.config.kafka_username and self.config.kafka_password:
                producer_kwargs["security_protocol"] = "SASL_SSL"
                producer_kwargs["sasl_mechanism"] = "SCRAM-SHA-512"
                producer_kwargs["sasl_plain_username"] = self.config.kafka_username
                producer_kwargs["sasl_plain_password"] = (
                    self.config.kafka_password.get_secret_value()
                )

            self._producer = AIOKafkaProducer(**producer_kwargs)

        await self._producer.start()
        self._started = True
        self.logger.info(
            "KafkaPublisher started successfully",
            bootstrap_servers=self.config.kafka_bootstrap_servers,
        )

    # --- exactly one terminal event per request -------------------------------------------------------------------
    # A request ends in exactly one of: chat.response.generated (success), chat.response.generated status=error, or
    # chat.response.cancelled. Whichever is published first wins; a later attempt (an error raised after the answer was
    # already published, a cancel racing a failure) is dropped. The guard is per process (bounded); across a process
    # restart delivery is at-least-once (see reports/P5-report.md).
    _TERMINAL_MAX = 20_000

    def _terminal_already_published(self, ctx: PipelineContext, kind: str) -> bool:
        done: dict[Any, Any] | None = getattr(self, "_terminal_ids", None)
        if done is None:
            self._terminal_ids: dict[Any, Any] = {}
            done = self._terminal_ids
        if getattr(ctx, "terminal_published", False) or ctx.message_id in done:
            self.logger.warning("terminal_event_suppressed", kind=kind, message_id=ctx.message_id,
                                conversation_id=ctx.conversation_id)
            return True
        return False

    def _mark_terminal_published(self, ctx: PipelineContext) -> None:
        ctx.terminal_published = True
        done = self._terminal_ids
        done[ctx.message_id] = True
        while len(done) > self._TERMINAL_MAX:
            done.pop(next(iter(done)))

    async def stop(self) -> None:
        """Flush and stop the producer."""
        if self._producer and self._started:
            await self._producer.stop()
            self._started = False
            self.logger.info("KafkaPublisher stopped successfully")

    async def _send(
        self,
        topic: str,
        key: str,
        payload: BaseModel | dict[str, Any] | str | bytes,
        trace_context: TraceContext | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """Internal method to send serialized bytes to Kafka with headers and retry."""
        if not self._started or self._producer is None:
            raise RuntimeError("KafkaPublisher is not started. Call start() before publishing.")

        # Serialize value to bytes
        if isinstance(payload, BaseModel):
            value_bytes = payload.model_dump_json().encode("utf-8")
        elif isinstance(payload, dict):
            value_bytes = json.dumps(payload, default=str).encode("utf-8")
        elif isinstance(payload, str):
            value_bytes = payload.encode("utf-8")
        elif isinstance(payload, bytes):
            value_bytes = payload
        else:
            value_bytes = str(payload).encode("utf-8")

        key_bytes = key.encode("utf-8")

        # Build W3C Trace headers
        headers: list[tuple[str, bytes]] = []
        if trace_context:
            if trace_context.traceparent:
                headers.append(("traceparent", trace_context.traceparent.encode("utf-8")))
            if trace_context.tracestate:
                headers.append(("tracestate", trace_context.tracestate.encode("utf-8")))
        if correlation_id:
            headers.append(("correlation_id", correlation_id.encode("utf-8")))

        async def _publish():
            await self._producer.send_and_wait(
                topic=topic,
                key=key_bytes,
                value=value_bytes,
                headers=headers,
            )

        await self._retry_manager.execute_with_retry(
            _publish,
            operation_name=f"kafka_publish_{topic}",
        )

    async def publish_chunk(self, event: ChatResponseChunkEvent) -> None:
        """Publish a single streaming token chunk to chat.response.chunk."""
        await self._send(
            topic=self.config.kafka_chunk_topic,
            key=event.conversation_id,
            payload=event,
            correlation_id=event.message_id,
        )

    async def publish_response(self, ctx: PipelineContext, full_response: str) -> None:
        """
        Publish final chat.response.generated event with complete telemetry.
        Called once generation and streaming complete.
        """
        plan = ctx.plan
        mode_val = (
            plan.mode.value
            if plan and hasattr(plan.mode, "value")
            else (str(plan.mode) if plan else "default")
        )
        skill_val = (
            plan.skill.value
            if plan and hasattr(plan.skill, "value")
            else (str(plan.skill) if plan else "general_chat")
        )

        final_event = ChatResponseGeneratedEvent(
            response_id=f"resp_{ctx.request_id[:12]}",
            conversation_id=ctx.conversation_id,
            user_id=ctx.user_id,
            request_message_id=ctx.message_id,
            response_message_id=ctx.response_message_id,
            full_content=full_response,
            provider=ctx.selected_provider or "nvidia",
            generation_fallback_used=ctx.generation_fallback_used,
            mode=mode_val,
            skill=skill_val,
            engine_type=ctx.engine_type or "mode_handler",
            usage=ctx.usage if isinstance(ctx.usage, UsageMetrics) else UsageMetrics(),
            cost_usd=ctx.cost_usd or 0.0,
            latency_ms=(datetime.now(UTC) - ctx.started_at).total_seconds() * 1000.0,
            ttft_ms=(
                (ctx.first_chunk_at - ctx.inference_started_at).total_seconds() * 1000.0
                if ctx.first_chunk_at and ctx.inference_started_at
                else 0.0
            ),
            finish_reason="stop",
            # what the answering model really called (AGENT_TOOLS), else what the planner planned (old path)
            tools_used=list(ctx.tools_used) or [t.tool_name for t in (plan.tools if plan else [])],
            context_sources=list(
                filter(
                    None,
                    [
                        "memory" if ctx.context_bundle and ctx.context_bundle.memory else None,
                        "graph" if ctx.context_bundle and ctx.context_bundle.graph else None,
                        "retrieval"
                        if ctx.context_bundle
                        and ctx.context_bundle.retrieval
                        and ctx.context_bundle.retrieval.chunks
                        else None,
                    ],
                )
            ),
            # The user's "hide citations" preference: no sources attached to the answer.
            citations=[] if ctx.preferences.citations == "hide" else _build_citations(ctx),
            trace_context=TraceContext(traceparent=ctx.trace_id),
            status="success",
            timestamp=datetime.now(UTC),
            think=bool(getattr(ctx, "think_used", False)),
            **billing_fields(ctx, answered=True),
        )

        if self._terminal_already_published(ctx, "generated"):
            return
        await self._send(
            topic=self.config.kafka_output_topic,
            key=ctx.conversation_id,
            payload=final_event,
            trace_context=TraceContext(traceparent=ctx.trace_id),
            correlation_id=ctx.request_id,
        )
        self._mark_terminal_published(ctx)
        self.logger.info(
            "Published final response event",
            conversation_id=ctx.conversation_id,
            message_id=ctx.message_id,
            engine_type=ctx.engine_type,
            provider=ctx.selected_provider,
        )

    async def publish_error_response(
        self, ctx: PipelineContext, event: ChatResponseGeneratedEvent
    ) -> None:
        """Publish an error-variant chat.response.generated event so the caller is never left waiting."""
        if self._terminal_already_published(ctx, "error"):
            return
        for name, value in billing_fields(ctx).items():       # the grant echo and every call made so far
            if hasattr(event, name):
                setattr(event, name, value)
        await self._send(
            topic=self.config.kafka_output_topic,
            key=ctx.conversation_id,
            payload=event,
            trace_context=TraceContext(traceparent=ctx.trace_id),
            correlation_id=ctx.request_id,
        )
        self._mark_terminal_published(ctx)
        self.logger.warning(
            "Published error response event",
            conversation_id=ctx.conversation_id,
            message_id=ctx.message_id,
            error_code=event.error_code,
        )

    async def publish_memory_update(self, ctx: PipelineContext, full_response: str) -> None:
        """Publish memory.update.requested event to trigger async memory synthesis. Never for a temporary chat."""
        if getattr(ctx, "temporary", False):
            self.logger.info("memory_update_skipped_temporary", conversation_id=ctx.conversation_id)
            return
        mode_val = (
            ctx.plan.mode.value if ctx.plan and hasattr(ctx.plan.mode, "value") else "default"
        )
        now = datetime.now(UTC)
        # User message: created when the client sent it (its UUIDv7 encodes that), else when this request started.
        # Assistant message: completed now, which is after the user message by construction.
        user_created_at = _uuid7_datetime(ctx.message_id) or ctx.started_at
        memory_event = MemoryUpdateRequestedEvent(
            conversation_id=ctx.conversation_id,
            user_id=ctx.user_id,
            user_message=ctx.user_message,
            assistant_response=full_response,
            mode=mode_val,
            timestamp=now,
            user_message_id=ctx.message_id or None,
            assistant_message_id=ctx.response_message_id or None,
            user_created_at=user_created_at,
            assistant_created_at=max(now, user_created_at),
            replaces_message_id=ctx.replaces_message_id,
            request_message_id=ctx.message_id or None,
        )
        await self._send(
            topic="memory.update.requested",
            key=ctx.conversation_id,
            payload=memory_event,
            correlation_id=ctx.request_id,
        )

    async def publish_cancellation(
        self, ctx: PipelineContext, reason: str = "client_disconnected"
    ) -> None:
        """Publish chat.response.cancelled event on client abort."""
        cancel_event = ChatResponseCancelledEvent(
            conversation_id=ctx.conversation_id,
            user_id=ctx.user_id,
            message_id=ctx.message_id,
            response_message_id=ctx.response_message_id,
            reason=reason,
            timestamp=datetime.now(UTC),
            **billing_fields(ctx),
        )
        if self._terminal_already_published(ctx, "cancelled"):
            return
        await self._send(
            topic="chat.response.cancelled",
            key=ctx.conversation_id,
            payload=cancel_event,
            correlation_id=ctx.request_id,
        )
        self._mark_terminal_published(ctx)

    async def publish_suggestions(self, ctx: PipelineContext, suggestions: list[str], model: str) -> None:
        """Publish chat.response.suggestions 1.0 (flat JSON, keyed by conversation_id): 2 or 3 follow-up questions for a
        finished answer. At most once per answer, and only after a successful chat.response.generated."""
        import uuid

        event = {
            "event_type": "chat.response.suggestions",
            "schema_version": "1.0",
            "event_id": str(uuid.uuid4()),
            "occurred_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "conversation_id": ctx.conversation_id,
            "user_id": ctx.user_id,
            "request_message_id": ctx.message_id,
            "response_message_id": ctx.response_message_id,
            "suggestions": suggestions,
            "model": model,
        }
        await self._send(topic="chat.response.suggestions", key=ctx.conversation_id, payload=event,
                         correlation_id=ctx.request_id)

    async def publish_usage_metered(
        self, *, user_id: str, feature: str, calls: list[dict[str, Any]], conversation_id: str | None = None,
        request_message_id: str | None = None, fixed_cost_micro_inr: int = 0,
    ) -> None:
        """Publish usage.metered 1.0 (billing plan 4.4.5): a model call that costs money but counts against no limit."""
        import uuid

        event = {
            "event_type": "usage.metered",
            "schema_version": "1.0",
            "event_id": str(uuid.uuid4()),
            "occurred_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "producer": "llm-service",
            "user_id": user_id,
            "conversation_id": conversation_id,
            "request_message_id": request_message_id,
            "feature": feature,
            "calls": calls,
            "fixed_cost_micro_inr": fixed_cost_micro_inr,
        }
        await self._send(topic="usage.metered", key=user_id, payload=event)

    async def publish_manim_rendered(
        self, *, user_id: str, job_id: str, attempt: int, hold_id: str | None, status: str, calls: list[dict[str, Any]]
    ) -> None:
        """Publish artifact.manim.rendered 1.0 (billing plan 4.4.3): one per billing attempt of a Manim job."""
        import uuid

        event = {
            "event_type": "artifact.manim.rendered",
            "schema_version": "1.0",
            "event_id": str(uuid.uuid4()),
            "occurred_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "user_id": user_id,
            "job_id": job_id,
            "attempt": attempt,
            "hold_id": hold_id,
            "status": status,
            "calls": calls,
        }
        await self._send(topic="artifact.manim.rendered", key=user_id, payload=event, correlation_id=job_id)

    async def publish_dlq(self, event: ChatMessageDLQEvent) -> None:
        """Publish unprocessable or permanently failed message to Dead Letter Queue."""
        key = event.original_key or "dlq"
        await self._send(
            topic=self.config.kafka_dlq_topic,
            key=key,
            payload=event,
        )
        self.logger.warning(
            "Published event to Dead Letter Queue",
            error_type=event.error_type,
            error_message=event.error_message,
            original_topic=event.original_topic,
        )
