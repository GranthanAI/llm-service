"""
Configuration management for LLM Service using Pydantic Settings.
Implements LLD v2.0 Section 3.3 and Section 25.
"""

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config.prompts import default_prompts_dir


class LLMServiceConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # General Service Settings
    environment: Literal["development", "staging", "production", "test"] = "development"
    service_name: str = "llm-service"
    service_version: str = "2.0.0"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_consumer_group: str = "llm-service-group"
    kafka_input_topic: str = "chat.message.created"
    kafka_output_topic: str = "chat.response.generated"
    kafka_chunk_topic: str = "chat.response.chunk"
    kafka_dlq_topic: str = "chat.message.dlq"
    kafka_max_poll_interval_ms: int = 300000
    kafka_username: str | None = None
    kafka_password: SecretStr | None = None

    # gRPC Services (Context Collector baseline providers)
    memory_service_host: str = "localhost"
    memory_service_port: int = 50051
    graph_service_host: str = "localhost"
    graph_service_port: int = 50052
    retrieval_service_host: str = "localhost"
    retrieval_service_port: int = 50060
    grpc_deadline_ms: int = Field(default=2000, ge=500, le=30000)
    # Deadline of the retrieval client only (a remote embedding model makes a query slower). Unset = grpc_deadline_ms.
    retrieval_grpc_deadline_ms: int | None = Field(default=None, ge=500, le=30000)
    # retrieval-service's QUERY_PIPELINE_DEADLINE_SECONDS, in ms. Only used to warn at startup when the deadline above is not
    # longer than it; it changes no behaviour.
    retrieval_server_deadline_ms: int = Field(default=1800, ge=100, le=60000)
    grpc_max_connections: int = 20

    # Provider API Keys & Hyperparameters
    groq_api_key: SecretStr = Field(default=SecretStr(""))
    groq_model: str = "openai/gpt-oss-20b"
    groq_timeout_ms: int = 5000
    groq_temperature: float = 0.0
    groq_max_tokens: int = 2048
    # Groq enforces tokens-per-minute per request as (prompt tokens + max_tokens). The free/on-demand tier of
    # gpt-oss-20b allows 8000, so a request must fit in it or it is rejected (HTTP 429) before generating a
    # single token. 0 disables the cap (paid tiers).
    groq_tpm_limit: int = 8000
    # Shared per-model Groq token budget (also used by memory-service): the same Redis in both. Empty = in-process window only.
    groq_budget_redis_url: str = "redis://127.0.0.1:6379/0"
    groq_output_estimate_tokens: int = 600      # expected output of a call before Groq's headers are known (never the full max_tokens)
    # The Groq model request analysis uses: Groq limits tokens per minute PER MODEL, so a helper model keeps analysis out of the
    # answers' bucket (answers default to gpt-oss-120b) and out of memory-service's (gpt-oss-20b). qwen/qwen3.8-27b: 8,000 TPM on
    # this key (checked from the x-ratelimit headers), JSON mode answers valid JSON.
    request_analysis_model: str = "qwen/qwen3.8-27b"
    request_analysis_max_tokens: int = 1024      # REQUEST_ANALYSIS_MAX_TOKENS: gpt-oss reasoning tokens count inside it
    request_analysis_retry_max_tokens: int = 2048  # cap of the one retry (cap doubled) after an empty or unparseable answer
    # Follow-up question suggestions (chat.response.suggestions). Default model: Gemini Flash-Lite when a Google key is configured,
    # else the Groq request-analysis model, so it never shares the answers' or memory-service's Groq bucket.
    followups_enabled: bool = True
    followup_model: str = ""               # empty = automatic (see above)
    followup_timeout_ms: int = 4000
    followup_max_tokens: int = 300
    # Maximum INPUT tokens sent per request; lower-priority context (graph, memory, old history, search
    # results) is trimmed to fit. Sized for the free Groq tier (8000 tokens/min per request, 7000 input
    # tokens/min on qwen): the prompt AND the answer must both fit. 0 = no cap (model's full window).
    # LEGACY / rate-limit guard, OFF by default (0): when > 0 it is an extra hard cap on the
    # INPUT tokens of one request (useful on rate-limited tiers). It is NOT the context budget (see CONTEXT_BUDGET_*
    # below) and is only ever applied as a minimum. Set to 0 on accounts whose rate limit is not the constraint.
    prompt_token_budget: int = 0

    # ---- Visualizations (Mermaid diagrams, Manim animations) ----
    # Conservative defaults: Mermaid on (rendered in the browser, no server work), Manim OFF until a worker is deployed.
    visualization_enabled: bool = True
    mermaid_enabled: bool = True
    manim_enabled: bool = False
    # Modes whose prompt may offer visualizations (comma separated mode ids). Grounded modes (ask_files, web_search,
    # deep_research) are off by default: a diagram there must reflect evidence, so enable them deliberately.
    visualization_modes: str = "default,tutor,code,smart"
    # Total attempts per visualization block: attempt 1 = the original, attempts 2..N = repairs (default 3 total).
    visualization_max_attempts: int = Field(default=3, ge=1, le=5)
    visualization_max_blocks_per_response: int = Field(default=5, ge=1, le=20)
    manim_max_jobs_per_response: int = Field(default=1, ge=1, le=5)
    mermaid_max_source_chars: int = Field(default=6000, ge=200, le=50_000)
    manim_max_spec_chars: int = Field(default=4000, ge=200, le=50_000)
    visualization_repair_enabled: bool = True
    # Manim worker / rendering
    manim_render_timeout_seconds: int = Field(default=90, ge=5, le=600)
    manim_max_output_mb: int = Field(default=20, ge=1, le=200)
    manim_max_concurrent_jobs: int = Field(default=1, ge=1, le=16)       # per worker process
    manim_max_active_jobs_per_user: int = Field(default=2, ge=1, le=20)
    visualization_jobs_per_user_per_hour: int = Field(default=20, ge=1, le=1000)
    manim_job_ttl_seconds: int = Field(default=3600, ge=60)                # status records
    manim_media_retention_hours: int = Field(default=24, ge=1)             # rendered files
    # Scratch copies of finished renders, served once to conversation-service which stores the verified MP4 in object
    # storage. Deliberately OUTSIDE the source tree (system temp) so a render can never be written into the repository.
    manim_media_dir: str = str(Path(tempfile.gettempdir()) / "granthan-viz")
    manim_python: str = ""                  # interpreter that has manim installed; empty = this interpreter
    manim_quality: Literal["l", "m", "h"] = "l"
    # True: renders run as subprocesses of this API process (single-node/dev; jobs are in memory). False: jobs go through
    # Redis to separate `python -m app.visualization.worker` processes (the isolated deployment).
    manim_inline_worker: bool = True
    visualization_redis_url: str = "redis://localhost:6379/0"
    # Shared secret the worker presents when it calls the internal repair endpoint (empty = endpoint trusts the network).
    visualization_internal_token: SecretStr = Field(default=SecretStr(""))

    # Billing (billing integration plan 4.5): Manim renders are reserved with billing-service over gRPC.
    #   off = no call (default) | shadow = call and log, never block | enforce = a deny stops the render (429/403/402)
    billing_reserve_manim: Literal["off", "shadow", "enforce"] = "off"
    billing_grpc_target: str = "127.0.0.1:50061"
    # billing-service REST base URL, for the model catalog check (GET /billing/v1/models, every 10 minutes).
    billing_service_url: str = "http://billing-api:8080"
    billing_service_token: SecretStr = Field(default=SecretStr(""))
    # Token billing-service presents (X-Service-Token) to GET /internal/models/availability. Empty = the route refuses.
    internal_service_token: SecretStr = Field(default=SecretStr(""))

    # Connectors (the user's connected apps, served by connector-service). Off by default: with it off nothing here is
    # contacted, no tool is added and every code path behaves exactly as before.
    enable_connectors: bool = False
    connector_service_url: str = "http://127.0.0.1:8011"
    connector_service_token: SecretStr = Field(default=SecretStr(""))     # the "llm:" token of connector-service's INTERNAL_SERVICE_TOKENS
    connector_list_timeout_ms: int = Field(default=5000, ge=100)
    connector_call_timeout_ms: int = Field(default=15000, ge=1000)
    connector_result_budget_chars: int = Field(default=24000, ge=1000)    # all connector text in one answer's prompt
    connector_followup_rounds: int = Field(default=2, ge=0, le=4)         # extra read rounds after the first connector results (0 = off)
    connector_followup_budget_ms: int = Field(default=25000, ge=1000)     # all follow-up rounds of one request

    # Agent tools (R2): the ANSWERING model gets the tools natively, calls them, reads the results and continues until it writes the
    # answer (app/agent/loop.py). Off = the old path (the analyzer plans tools, a follow-up loop adds more, the answer model has none).
    # Lean mode: OFF in every environment until paid API keys are available (set AGENT_TOOLS=true to switch it on; no code change).
    # Off = no agent loop, no tool_order (no Haiku / OpenAI tool turns): requests use the group's normal model order.
    agent_tools: bool = False
    agent_max_steps: int = Field(default=6, ge=1, le=20)             # model turns that may ask for tools
    agent_max_tool_calls: int = Field(default=8, ge=1, le=50)        # tool calls in one answer
    agent_wall_time_s: float = Field(default=45.0, ge=5.0, le=300.0)  # then one last call without tools answers with what it has
    agent_max_parallel_tools: int = Field(default=4, ge=1, le=16)    # calls run at once when the model supports parallel tool use

    # ---- Context budget (application policy; independent of provider rate limits) ----
    # Max tokens one request's effective context may use (system + history + memory + retrieval + tools + output
    # reserve + safety margin). The model's real window is a second, independent ceiling: both must hold.
    context_budget_enabled: bool = True          # False: only the model's window (and the legacy cap) limit a request
    context_budget_default_tokens: int = Field(default=150_000, ge=1_000)
    context_budget_groq_tokens: int | None = Field(default=150_000, ge=1_000)    # None -> default
    context_budget_gemini_tokens: int | None = Field(default=150_000, ge=1_000)  # None -> default
    # Optional per-model overrides, JSON: {"groq:openai/gpt-oss-120b": 100000, "gemini-1.5-flash": 200000}
    # (key = "<provider>:<model>" or just "<model>").
    context_budget_model_overrides: dict[str, int] = Field(default_factory=dict)
    # Real context windows of models that are NOT in the built-in table, JSON: {"qwen/qwen3.8-27b": 131072}. Verify
    # against the provider's documentation: an unregistered model uses the conservative window below (with a warning).
    context_model_windows: dict[str, int] = Field(default_factory=dict)
    context_unknown_model_window_tokens: int = Field(default=32_768, ge=2_048)
    # Prompt composition (what the model sees).
    # prompt_history_as_messages: send the conversation history as real user/assistant chat messages instead of one
    #   flattened user block. Default OFF (changes the shape of every prompt): enable per environment after a canary.
    # prompt_retrieved_history_enabled: render the older messages memory-service retrieved for the question
    #   ("Earlier Messages From This Conversation"). Default ON: it only adds a section when such messages exist.
    prompt_history_as_messages: bool = False
    # prompts_dir (PROMPTS_DIR): the folder with every prompt text, one file per prompt (default: prompts/ at the repo root).
    # prompts_hot_reload (PROMPTS_HOT_RELOAD): re-read edited prompt files without a restart. Development only: ignored in production.
    prompts_dir: Path = Field(default_factory=default_prompts_dir)
    prompts_hot_reload: bool = False
    prompt_retrieved_history_enabled: bool = True

    # ---- Document retrieval (see docs/retrieval-quality.md in retrieval-service and docs/retrieval-llm-flags.md) ----
    retrieval_top_k: int = Field(default=8, ge=1, le=50)             # chunks requested per question (was a hard-coded 5)
    retrieval_max_tokens: int = Field(default=4000, ge=0)            # retrieval-side token cap for those chunks
    retrieval_query_rewrite_enabled: bool = True                     # standalone + English rewrite of the question
    retrieval_query_rewrite_timeout_s: float = Field(default=2.0, gt=0, le=10)
    retrieval_query_rewrite_turns: int = Field(default=3, ge=0, le=6)   # earlier user/assistant exchanges given to the rewriter
    retrieval_previous_chunks_enabled: bool = True                   # send last turn's chunk ids as previous_chunk_ids
    retrieval_previous_chunks_ttl_s: int = Field(default=3600, ge=1)
    retrieval_full_text_enabled: bool = False                        # small attachments go in full (needs retrieval GetDocumentChunks)
    retrieval_full_text_share: float = Field(default=0.25, gt=0, le=1)  # of the input budget (never above the plan / model)
    retrieval_full_text_always_tokens: int = Field(default=3000, ge=0)  # all attachments together this small: always in full
    retrieval_input_budget_tokens: int = Field(default=0, ge=0)      # 0 = derive from PROMPT_TOKEN_BUDGET / CONTEXT_BUDGET_DEFAULT_TOKENS
    retrieval_coverage_prompt_enabled: bool = True                   # render WEAK/NONE coverage + document-over-pinned-facts rule
    log_query_text: bool = False                                     # OFF: only a hash of the query is logged

    # ---- Automatic compaction ----
    context_compaction_enabled: bool = True
    # Compact when the estimated input reaches this fraction of the effective input budget (or exceeds it).
    context_compaction_trigger_ratio: float = 0.85
    # ...and aim for this fraction afterwards.
    context_compaction_target_ratio: float = 0.65
    # Most recent messages that are kept verbatim whenever feasible.
    context_compaction_min_recent_messages: int = Field(default=6, ge=1, le=100)

    # ---- Token safety ----
    # Fraction of the budget held back because token counts are estimates (no provider tokenizer locally).
    context_token_safety_margin: float = 0.05
    # Output tokens reserved when the request does not state its own max_tokens.
    context_output_token_reserve: int = Field(default=8192, ge=256)
    # Order in which answer generation tries providers; the first to produce a token wins and the rest
    # are fallbacks. Entries: `groq:<model>` (same Groq key; each model has its own rate limits), `nvidia`,
    # `gemini`. Providers without credentials are skipped. NVIDIA is last because it can take 1-2 minutes.
    # The same Groq models also back up request planning and search-query rewriting. Empty = legacy
    # NVIDIA-primary behaviour (ENABLE_NVIDIA / GENERATION_FALLBACK_PROVIDER).
    generation_provider_order: str = "groq:openai/gpt-oss-120b,groq:qwen/qwen3.8-27b,gemini,groq:openai/gpt-oss-20b,nvidia"
    groq_first_token_timeout_ms: int = 12000
    # Upper bound for the last-resort NVIDIA call during request planning (it can take a minute).
    analysis_fallback_timeout_ms: int = 8000

    nvidia_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices(
            "NVIDIA_API_KEY", "NVIDIA_KEY", "nvidia_api_key", "nvidia_key"
        ),
    )
    nvidia_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_timeout_ms: int = 30000
    nvidia_temperature: float = 0.2
    nvidia_top_p: float = 0.7
    nvidia_max_tokens: int = 8192

    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_timeout_ms: int = 15000
    gemini_temperature: float = 0.7
    gemini_top_p: float = 0.95
    gemini_max_tokens: int = 8192

    tavily_api_key: SecretStr = Field(default=SecretStr(""))

    # Billing model registry (config/models.yaml, keyed by billing's catalog ids) and the providers it adds.
    # A model whose provider has no key here is skipped in group routing.
    model_registry_file: str = "config/models.yaml"
    anthropic_api_key: SecretStr = Field(default=SecretStr(""))
    openai_api_key: SecretStr = Field(default=SecretStr(""))

    # Tool Timeouts
    web_search_timeout_ms: int = 5000

    # Workflow Engine & LangGraph Loop Limits
    langgraph_max_loop_iterations_smart: int = Field(default=6, ge=1, le=10)
    langgraph_max_loop_iterations_deep_research: int = Field(default=4, ge=1, le=10)

    # Observability
    otel_endpoint: str = "http://localhost:4317"
    otel_enabled: bool = True   # false (or an empty OTEL_ENDPOINT): no exporter is created, so nothing retries a missing collector
    prometheus_port: int = 9090

    # Generation provider toggle: when true, NVIDIA NIM is the primary
    # generation provider (Gemini fallback) as per the HLD default. When
    # false, Groq is used as the generation provider instead (e.g. when
    # NVIDIA's configured model is unavailable / Gemini's key is revoked).
    enable_nvidia: bool = Field(
        default=True,
        validation_alias=AliasChoices("ENABLE_NVIDIA", "enable_nvidia"),
    )

    # Which provider answers when the primary generation provider (NVIDIA) fails:
    #   gemini (default, HLD) | groq | none  (none: fail the turn immediately).
    # Only that provider is ever contacted as the fallback.
    generation_fallback_provider: Literal["gemini", "groq", "none"] = Field(
        default="gemini",
        validation_alias=AliasChoices("GENERATION_FALLBACK_PROVIDER", "generation_fallback_provider"),
    )

    # Generation latency guards. NVIDIA's httpx timeout is a per-read timeout, so a model
    # that trickles reasoning tokens never trips it (observed: 60-180 s for "hi"). These are
    # deadlines on the *visible* token stream: if the primary produces no content token within
    # `generation_first_token_timeout_ms`, the turn is handed to the fallback provider (only
    # while nothing has been emitted, so text is never duplicated). `idle` bounds the gap
    # between tokens once streaming has started.
    generation_first_token_timeout_ms: int = Field(
        default=8000,
        validation_alias=AliasChoices("GENERATION_FIRST_TOKEN_TIMEOUT_MS", "generation_first_token_timeout_ms"),
    )
    generation_idle_timeout_ms: int = Field(
        default=20000,
        validation_alias=AliasChoices("GENERATION_IDLE_TIMEOUT_MS", "generation_idle_timeout_ms"),
    )
    generation_fallback_first_token_timeout_ms: int = Field(
        default=30000,
        validation_alias=AliasChoices(
            "GENERATION_FALLBACK_FIRST_TOKEN_TIMEOUT_MS", "generation_fallback_first_token_timeout_ms"
        ),
    )

    # Deterministic fast path for obvious greetings / small talk (skips Memory+Graph
    # collection and the Groq analysis call; generation is unchanged). See
    # app/request_analyzer/fast_path.py for the conservative matching rules.
    enable_fast_path: bool = Field(
        default=True,
        validation_alias=AliasChoices("ENABLE_FAST_PATH", "enable_fast_path"),
    )

    @property
    def generation_order_list(self) -> list[str]:
        seen: list[str] = []
        for item in self.generation_provider_order.split(","):
            item = item.strip()
            if item and item not in seen:
                seen.append(item)
        return seen

    @property
    def groq_order_models(self) -> list[str]:
        """Groq model ids named in the order, in order."""
        return [i.split(":", 1)[1] for i in self.generation_order_list if i.startswith("groq:")]

    # Feature Flags (LLD Section 25.3)
    feature_smart_mode: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "FEATURE_SMART_MODE", "feature_smart_mode", "enable_smart_mode"
        ),
    )
    # Hidden for now: not offered in the mode list, rejected when requested, and never chosen by the planner.
    # Code, prompts and graph are kept. Re-enable with FEATURE_DEEP_RESEARCH_MODE=true (restart required).
    feature_deep_research_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "FEATURE_DEEP_RESEARCH_MODE",
            "feature_deep_research_mode",
            "enable_deep_research_mode",
        ),
    )
    feature_web_search: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "FEATURE_WEB_SEARCH", "feature_web_search", "enable_web_search"
        ),
    )
    feature_vision: bool = Field(
        default=False,
        validation_alias=AliasChoices("FEATURE_VISION", "feature_vision"),
    )
    feature_grpc_keepalive: bool = Field(
        default=True,
        validation_alias=AliasChoices("FEATURE_GRPC_KEEPALIVE", "feature_grpc_keepalive"),
    )

    @field_validator("kafka_bootstrap_servers")
    @classmethod
    def validate_kafka_servers(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("kafka_bootstrap_servers cannot be empty")
        return v.strip()

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid_levels:
            raise ValueError(f"Invalid log_level: {v}. Must be one of {valid_levels}")
        return upper

    @property
    def visualization_mode_list(self) -> list[str]:
        return [m.strip().lower() for m in self.visualization_modes.split(",") if m.strip()]

    @field_validator("context_budget_model_overrides", "context_model_windows")
    @classmethod
    def _positive_token_maps(cls, v: dict[str, int]) -> dict[str, int]:
        for key, tokens in v.items():
            if not key.strip() or tokens < 1_000:
                raise ValueError(f"token budgets/windows must be >= 1000 and keyed by model (got {key!r}: {tokens})")
        return v

    @field_validator("context_token_safety_margin")
    @classmethod
    def _safety_margin(cls, v: float) -> float:
        if not 0.0 <= v < 0.5:
            raise ValueError("context_token_safety_margin must be in [0, 0.5)")
        return v

    @field_validator("retrieval_grpc_deadline_ms", mode="before")
    @classmethod
    def _blank_retrieval_deadline_is_unset(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def retrieval_deadline_ms(self) -> int:
        return self.retrieval_grpc_deadline_ms or self.grpc_deadline_ms

    def retrieval_deadline_warning(self) -> str | None:
        """The client must wait longer than retrieval-service works, or it gives up before the answer (or its status) arrives."""
        if self.retrieval_deadline_ms > self.retrieval_server_deadline_ms:
            return None
        return (
            f"the retrieval deadline ({self.retrieval_deadline_ms} ms: RETRIEVAL_GRPC_DEADLINE_MS, else GRPC_DEADLINE_MS) is not "
            f"longer than retrieval-service's query deadline (RETRIEVAL_SERVER_DEADLINE_MS={self.retrieval_server_deadline_ms})"
        )

    @model_validator(mode="after")
    def _connectors_are_safe_in_production(self):
        """Connectors on in production need a token and a URL that is not loopback."""
        if self.enable_connectors and self.environment == "production":
            if not self.connector_service_token.get_secret_value():
                raise ValueError("ENABLE_CONNECTORS in production requires CONNECTOR_SERVICE_TOKEN")
            url = self.connector_service_url.lower()
            if "127.0.0.1" in url or "localhost" in url:
                raise ValueError("ENABLE_CONNECTORS in production requires CONNECTOR_SERVICE_URL to point at connector-service, not loopback")
        return self

    @model_validator(mode="after")
    def _context_policy_is_consistent(self):
        """Fail at startup, never silently fall back to unsafe values."""
        if not 0.0 < self.context_compaction_trigger_ratio <= 1.0:
            raise ValueError("context_compaction_trigger_ratio must satisfy 0 < ratio <= 1")
        if not 0.0 < self.context_compaction_target_ratio < self.context_compaction_trigger_ratio:
            raise ValueError("context_compaction_target_ratio must satisfy 0 < target < trigger")
        if self.prompt_token_budget < 0:
            raise ValueError("prompt_token_budget must be >= 0")
        smallest = min(
            [self.context_budget_default_tokens]
            + [t for t in (self.context_budget_groq_tokens, self.context_budget_gemini_tokens) if t]
        )
        if self.context_output_token_reserve >= smallest * (1 - self.context_token_safety_margin):
            raise ValueError("context_output_token_reserve leaves no room for input within the smallest context budget")
        return self

    @property
    def enable_smart_mode(self) -> bool:
        return self.feature_smart_mode

    @property
    def enable_deep_research_mode(self) -> bool:
        return self.feature_deep_research_mode

    @property
    def enable_web_search(self) -> bool:
        return self.feature_web_search


@lru_cache(maxsize=1)
def get_settings() -> LLMServiceConfig:
    """Returns cached instance of LLMServiceConfig."""
    return LLMServiceConfig()
