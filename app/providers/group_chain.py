"""
Builds the per-request ProviderChain for a billing grant (see registry.ModelRegistry.chain_for).

The chain contains only models of the granted group, each with its own adapter, breaker and deadlines. Adapters are
created once per catalog model and reused (an adapter holds an HTTP client). A model whose provider has no adapter in
this deployment is skipped, like one without credentials, and logged once.
"""

from collections.abc import Callable
from typing import Any

from app.config.logging import get_logger
from app.context_window.fit import build_group_fitter
from app.exceptions.provider import AllProvidersFailedError
from app.models.billing import BillingGrant
from app.providers.base import BaseProviderAdapter
from app.providers.chain import ChainEntry, ProviderChain
from app.providers.registry import ModelRegistry, ModelSpec, ToolRoute
from app.providers.tool_chain import ToolChain

logger = get_logger("group_chain")

# entry-name prefix per provider family: keeps names compatible with the context-budget code ("gemini", "groq", ...)
ENTRY_PREFIX = {"groq": "groq", "google": "gemini", "anthropic": "anthropic", "openai": "openai"}


class GroupChainBuilder:
    """
    adapter_factory(spec) -> BaseProviderAdapter | None   (None = no adapter / no credentials for that model)
    breaker_factory(entry_name) -> CircuitBreaker | None
    """

    def __init__(
        self,
        registry: ModelRegistry,
        config: Any,
        context_window_manager: Any,
        adapter_factory: Callable[[ModelSpec], BaseProviderAdapter | None],
        has_credentials: Callable[[str], bool],
        breaker_factory: Callable[[str], Any] | None = None,
    ):
        self.registry = registry
        self.config = config
        self.manager = context_window_manager
        self._adapter_factory = adapter_factory
        self._has_credentials = has_credentials
        self._breaker_factory = breaker_factory
        self._adapters: dict[str, BaseProviderAdapter | None] = {}
        self._missing_logged: set[str] = set()

    def can_serve(self, spec: ModelSpec) -> bool:
        """An adapter exists for this model (credentials are checked separately)."""
        return self._adapter(spec) is not None

    def _adapter(self, spec: ModelSpec) -> BaseProviderAdapter | None:
        if spec.id not in self._adapters:
            built = self._adapter_factory(spec)
            if built is not None:
                built.think_spec = spec.think
                built.parallel_tools = spec.parallel_tools
            self._adapters[spec.id] = built
        adapter = self._adapters[spec.id]
        if adapter is None and spec.id not in self._missing_logged:
            self._missing_logged.add(spec.id)
            logger.warning("model_skipped_for_routing", model=spec.id, reason=f"no adapter for provider {spec.provider}")
        return adapter

    def build(self, grant: BillingGrant | None, think: bool = False) -> ProviderChain | None:
        """None -> legacy routing. Otherwise the group chain; raises AllProvidersFailedError when the granted group has
        no usable model at all (nothing is ever tried outside the group)."""
        specs = self.registry.chain_for(grant, self._has_credentials)
        if specs is None:
            return None
        assert grant is not None
        entries: list[ChainEntry] = []
        for spec in specs:
            adapter = self._adapter(spec)
            if adapter is None:
                continue
            name = f"{ENTRY_PREFIX[spec.provider]}:{spec.provider_model}"
            entries.append(
                ChainEntry(
                    name=name,
                    adapter=adapter,
                    breaker=self._breaker_factory(name) if self._breaker_factory else None,
                    first_token_timeout_s=self._first_token_timeout(spec),
                    spec=spec,
                    input_cap=grant.max_context_tokens,
                )
            )
        if think and not grant.granted_model:
            # Think longer on Auto: prefer the first model in the group's Auto order that can reason (stable, so the rest of
            # the order and the fallbacks are unchanged). Never leaves the granted group; none capable = answer normally.
            capable = [e for e in entries if e.spec.think.kind != "none"]
            entries = capable + [e for e in entries if e.spec.think.kind == "none"]
        net = self.safety_entry(grant)
        if net is not None and all(e.name != net.name for e in entries):
            entries.append(net)               # the last resort, whatever the plan or group
        if not entries:
            raise AllProvidersFailedError(
                f"No model of the granted group {grant.granted_group!r} is available (disabled, no credentials or no adapter)"
            )
        return ProviderChain(
            entries,
            idle_timeout_s=self.config.generation_idle_timeout_ms / 1000.0 or None,
            fitter=build_group_fitter(self.config, self.manager, logger),
        )

    def safety_entry(self, grant: BillingGrant | None = None) -> ChainEntry | None:
        """The registry's safety_net model as a chain entry (None: not configured, disabled, no credentials or no adapter)."""
        spec = self.registry.safety_net_spec(self._has_credentials)
        adapter = self._adapter(spec) if spec is not None else None
        if spec is None or adapter is None:
            return None
        name = f"{ENTRY_PREFIX[spec.provider]}:{spec.provider_model}"
        return ChainEntry(name=name, adapter=adapter, breaker=self._breaker_factory(name) if self._breaker_factory else None,
                          first_token_timeout_s=self._first_token_timeout(spec), spec=spec,
                          input_cap=grant.max_context_tokens if grant is not None else None)

    def build_safety_net(self, grant: BillingGrant | None = None) -> ProviderChain | None:
        """A chain of the safety-net model alone: it finishes an answer whose tool models all failed (no tools)."""
        entry = self.safety_entry(grant)
        if entry is None:
            return None
        return ProviderChain([entry], idle_timeout_s=self.config.generation_idle_timeout_ms / 1000.0 or None,
                             fitter=build_group_fitter(self.config, self.manager, logger))

    def build_tools(self, grant: BillingGrant | None) -> tuple[ToolChain | None, ToolRoute]:
        """The chain for a request WITH tools: the group's tool_order (see ModelRegistry.tool_route). None when no model may
        serve it with tools (the caller then answers without tools). A model whose adapter cannot take tools is never in it."""
        route = self.registry.tool_route(grant, self._has_credentials)
        entries: list[ChainEntry] = []
        for spec in route.specs:
            adapter = self._adapter(spec)
            if adapter is None or not hasattr(adapter, "generate_with_tools"):
                continue
            name = f"{ENTRY_PREFIX[spec.provider]}:{spec.provider_model}"
            entries.append(ChainEntry(
                name=name, adapter=adapter, breaker=self._breaker_factory(name) if self._breaker_factory else None,
                first_token_timeout_s=self._first_token_timeout(spec), spec=spec,
                input_cap=grant.max_context_tokens if grant is not None else None))
        if not entries:
            return None, ToolRoute([], route.group, route.promoted, route.reason or "no_usable_tool_model")
        return ToolChain(entries, idle_timeout_s=self.config.generation_idle_timeout_ms / 1000.0 or None), route

    def _first_token_timeout(self, spec: ModelSpec) -> float | None:
        c = self.config
        ms = {"groq": c.groq_first_token_timeout_ms, "google": c.gemini_timeout_ms}.get(
            spec.provider, c.generation_first_token_timeout_ms)
        return ms / 1000.0 or None


def build_group_chains(config: Any, context_window_manager: Any, breaker_registry: Any, groq_budget: Any = None) -> GroupChainBuilder:
    """Loads config/models.yaml (MODEL_REGISTRY_FILE) and wires one adapter per catalog model. Raises RegistryError on
    an invalid or missing registry: a service that cannot honour a billing grant must not start."""
    from app.providers.gemini import GeminiAdapter
    from app.providers.groq import GroqAdapter

    registry = ModelRegistry.load(config.model_registry_file)
    registry.cap_outputs({"groq": config.groq_max_tokens, "google": config.gemini_max_tokens})
    keys = {
        "groq": config.groq_api_key.get_secret_value(),
        "google": config.gemini_api_key.get_secret_value(),
        "anthropic": config.anthropic_api_key.get_secret_value(),
        "openai": config.openai_api_key.get_secret_value(),
    }

    def has_credentials(provider: str) -> bool:
        return bool(keys.get(provider))

    def make_adapter(spec: ModelSpec) -> BaseProviderAdapter | None:
        if spec.provider == "groq":
            return GroqAdapter(api_key=keys["groq"], model=spec.provider_model,
                               timeout_s=config.groq_timeout_ms / 1000.0, tpm_limit=config.groq_tpm_limit, budget=groq_budget)
        if spec.provider == "google":
            return GeminiAdapter(api_key=keys["google"], model=spec.provider_model)
        if spec.provider == "anthropic":
            from app.providers.anthropic import AnthropicAdapter
            return AnthropicAdapter(api_key=keys["anthropic"], model=spec.provider_model, max_tokens=spec.max_output_tokens)
        if spec.provider == "openai":
            from app.providers.openai import OpenAIAdapter
            return OpenAIAdapter(api_key=keys["openai"], model=spec.provider_model, max_tokens=spec.max_output_tokens)
        return None

    builder = GroupChainBuilder(
        registry, config, context_window_manager, make_adapter, has_credentials,
        breaker_factory=lambda name: breaker_registry.get_or_create(name),
    )
    logger.info("model_registry_loaded", models=len(registry.models),
                groups={g: [m.id for m in registry.group_members(g)] for g in ("fast", "smart", "best", "ultra")})
    return builder
