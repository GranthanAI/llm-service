"""R2 B2: tools / parallel_tools per model, tool_order per group, the tool route (fast promotion, gpt-oss last) and ToolChain
(fallback along tool_order before the first event, never mid-turn, never to a text-only model)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from app.agent.tool_call import Done, TextDelta, ToolCall, ToolSpec
from app.config.settings import LLMServiceConfig
from app.exceptions.provider import AllProvidersFailedError, ProviderError
from app.models.billing import BillingGrant
from app.providers.chain import ChainEntry
from app.providers.group_chain import GroupChainBuilder
from app.providers.registry import DEFAULT_TOOL_ORDER, ModelRegistry, RegistryError
from app.providers.tool_chain import ToolChain
from app.utils.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

REGISTRY_FILE = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
ALL = lambda provider: True            # noqa: E731
SPEC = ToolSpec("web_search", "d")


def shipped() -> ModelRegistry:
    return ModelRegistry.load(REGISTRY_FILE)


def ids(route):
    return [m.id for m in route.specs]


# --- registry file ---------------------------------------------------------------------------------------------

def test_the_shipped_tool_order_is_the_spec_and_fast_has_no_tools():
    reg = shipped()
    assert reg.tool_order == DEFAULT_TOOL_ORDER
    assert reg.tool_order["smart"] == ["claude-haiku-5-5", "gpt-6-luna", "gemini-3.8-flash", "openai/gpt-oss-120b"]
    assert reg.tool_order["fast"] == [] and reg.tool_order["best"] == ["claude-sonnet-5-5", "gpt-6.1-sol"]
    assert reg.tool_order["ultra"] == ["claude-opus-5-5"]
    assert all(reg.models[i].tools == "none" for i in reg.group_order["fast"])
    oss = reg.models["openai/gpt-oss-120b"]
    assert (oss.tools, oss.parallel_tools) == ("native", False)
    assert reg.models["claude-haiku-5-5"].parallel_tools is True


def test_tools_default_to_none_and_a_bad_value_or_order_is_a_startup_error():
    base = {"provider": "groq", "provider_model": "a", "group": "smart", "context_window": 8000, "max_output_tokens": 10}
    reg = ModelRegistry.from_dict({"models": {"a": base}})
    assert reg.models["a"].tools == "none" and reg.models["a"].parallel_tools is False and reg.tool_order["smart"] == []
    with pytest.raises(RegistryError, match="tools must be one of"):
        ModelRegistry.from_dict({"models": {"a": {**base, "tools": "maybe"}}})
    with pytest.raises(RegistryError, match="tools: none"):
        ModelRegistry.from_dict({"models": {"a": base}, "tool_order": {"smart": ["a"]}})
    with pytest.raises(RegistryError, match="not in `models`"):
        ModelRegistry.from_dict({"models": {"a": {**base, "tools": "native"}}, "tool_order": {"smart": ["zzz"]}})


# --- the tool route -----------------------------------------------------------------------------------------------

def test_auto_in_smart_uses_the_tool_order_with_gpt_oss_last():
    route = shipped().tool_route(BillingGrant(granted_group="smart"), ALL)
    assert ids(route) == ["claude-haiku-5-5", "gpt-6-luna", "gemini-3.8-flash", "openai/gpt-oss-120b"] and route.offered
    assert not route.promoted and route.group == "smart"


def test_best_and_ultra_routes():
    reg = shipped()
    assert ids(reg.tool_route(BillingGrant(granted_group="best"), ALL)) == ["claude-sonnet-5-5", "gpt-6.1-sol"]
    assert ids(reg.tool_route(BillingGrant(granted_group="ultra"), ALL)) == ["claude-opus-5-5"]


def test_without_a_grant_the_smart_tool_order_is_used():
    assert ids(shipped().tool_route(None, ALL)) == DEFAULT_TOOL_ORDER["smart"]
    assert ids(shipped().tool_route(BillingGrant(granted_group=None), ALL)) == DEFAULT_TOOL_ORDER["smart"]


def test_fast_is_promoted_to_smart_only_when_the_plan_allows_smart():
    reg = shipped()
    no = reg.tool_route(BillingGrant(granted_group="fast"), ALL)
    assert not no.offered and no.reason == "group_has_no_tool_models" and not no.promoted
    still_no = reg.tool_route(BillingGrant(granted_group="fast", allowed_groups=["fast"]), ALL)
    assert not still_no.offered
    yes = reg.tool_route(BillingGrant(granted_group="fast", allowed_groups=["fast", "smart"], granted_model="openai/gpt-oss-20b",
                                      allowed_models=["openai/gpt-oss-20b"]), ALL)
    assert yes.promoted and yes.group == "smart" and ids(yes) == DEFAULT_TOOL_ORDER["smart"]      # the fast model/filters do not apply


def test_allowed_models_and_a_granted_model_shape_the_route():
    reg = shipped()
    only = reg.tool_route(BillingGrant(granted_group="smart", allowed_models=["gpt-6-luna", "gemini-3.8-flash"]), ALL)
    assert ids(only) == ["gpt-6-luna", "gemini-3.8-flash"]
    first = reg.tool_route(BillingGrant(granted_group="smart", granted_model="gemini-3.8-flash"), ALL)
    assert ids(first) == ["gemini-3.8-flash", "claude-haiku-5-5", "gpt-6-luna", "openai/gpt-oss-120b"]
    lite = reg.tool_route(BillingGrant(granted_group="smart", granted_model="gemini-3.5-flash-lite"), ALL)
    assert ids(lite)[0] == "gemini-3.5-flash-lite" and len(ids(lite)) == 5
    elsewhere = reg.tool_route(BillingGrant(granted_group="smart", granted_model="claude-opus-5-5"), ALL)
    assert ids(elsewhere) == DEFAULT_TOOL_ORDER["smart"]                       # outside the group: ignored, never escalated


def test_a_granted_model_that_takes_no_tools_means_no_tools():
    raw = yaml.safe_load(REGISTRY_FILE.read_text(encoding="utf-8"))
    raw["models"]["gemini-3.5-flash-lite"]["tools"] = "none"
    route = ModelRegistry.from_dict(raw).tool_route(BillingGrant(granted_group="smart", granted_model="gemini-3.5-flash-lite"), ALL)
    assert not route.offered and route.reason == "selected_model_has_no_tools"


def test_credentials_and_disabled_models_are_skipped_and_nothing_usable_says_so():
    reg = shipped()
    route = reg.tool_route(BillingGrant(granted_group="smart"), lambda p: p == "groq")
    assert ids(route) == ["openai/gpt-oss-120b"]
    none = reg.tool_route(BillingGrant(granted_group="best"), lambda p: False)
    assert not none.offered and none.reason == "no_usable_tool_model"


def test_a_route_never_contains_a_model_outside_the_granted_group():
    reg = shipped()
    for group in ("smart", "best", "ultra"):
        assert {m.group for m in reg.tool_route(BillingGrant(granted_group=group), ALL).specs} == {group}


# --- ToolChain ---------------------------------------------------------------------------------------------------

class FakeToolModel:
    """A scripted tool-capable adapter: per call, a list of events, or an exception to raise (before or after some events)."""

    def __init__(self, name, scripts, parallel=True):
        self.provider_name, self.model_name = name, name
        self.scripts = list(scripts)
        self.parallel_tools = parallel
        self.calls = []

    async def generate_with_tools(self, messages, tools, tool_choice="auto", params=None):
        self.calls.append((messages, tool_choice))
        script = self.scripts.pop(0)
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield item


class TextOnly:
    provider_name = model_name = "text-only"
    parallel_tools = False

    async def stream(self, messages, params=None):
        yield "x"


def entry(adapter, name=None, breaker=None, group="smart"):
    return ChainEntry(name=name or adapter.provider_name, adapter=adapter, breaker=breaker, first_token_timeout_s=5.0,
                      spec=SimpleNamespace(id=name or adapter.provider_name, group=group))


def turn(text="ok", *calls):
    return [TextDelta(text), *calls, Done()]


async def run(chain, params=None, choice="auto"):
    return [e async for e in chain.generate_with_tools([{"role": "user", "content": "q"}], [SPEC], choice, params if params is not None else {})]


async def test_an_error_before_the_first_event_falls_back_along_the_order():
    a = FakeToolModel("a", [[ProviderError("boom", provider="a")]])
    b = FakeToolModel("b", [turn("from b")], parallel=False)
    params: dict = {}
    events = await run(ToolChain([entry(a), entry(b)]), params)
    assert events[0] == TextDelta("from b") and len(a.calls) == 1 and len(b.calls) == 1
    assert params["_route"]["provider"] == "b" and params["_route"]["fallback_used"] is True and params["_route"]["model_id"] == "b"


async def test_nothing_is_retried_elsewhere_once_the_turn_has_produced_an_event():
    a = FakeToolModel("a", [[TextDelta("par"), ProviderError("died", provider="a")]])
    b = FakeToolModel("b", [turn("b")])
    with pytest.raises(ProviderError):
        await run(ToolChain([entry(a), entry(b)]))
    assert b.calls == []


async def test_a_text_only_adapter_is_never_part_of_the_chain():
    a = FakeToolModel("a", [[ProviderError("boom", provider="a")]])
    chain = ToolChain([entry(a), entry(TextOnly())])
    assert [e.name for e in chain.entries] == ["a"]
    with pytest.raises(AllProvidersFailedError, match="a:"):
        await run(chain)
    with pytest.raises(ValueError):
        ToolChain([entry(TextOnly())])


async def test_a_loop_stays_on_the_model_that_served_it_and_parallel_follows_the_model():
    a = FakeToolModel("a", [[ProviderError("boom", provider="a")], turn("a again")], parallel=True)
    b = FakeToolModel("b", [turn("b 1"), turn("b 2")], parallel=False)
    chain = ToolChain([entry(a), entry(b)])
    assert chain.parallel_tools is True                       # before any turn: the first entry
    await run(chain)
    assert chain.parallel_tools is False                      # b served it
    await run(chain)
    assert len(a.calls) == 1 and len(b.calls) == 2            # the next turn starts at b


async def test_an_open_breaker_skips_the_model_and_all_failing_raises_with_the_reasons():
    breaker = CircuitBreaker(name="a", config=CircuitBreakerConfig(failure_threshold=1, recovery_timeout_seconds=300))
    await breaker.on_failure()
    a = FakeToolModel("a", [turn("never")])
    b = FakeToolModel("b", [[ProviderError("nope", provider="b")]])
    with pytest.raises(AllProvidersFailedError) as err:
        await run(ToolChain([entry(a, breaker=breaker), entry(b)]))
    assert "circuit breaker open" in str(err.value) and "nope" in str(err.value) and a.calls == []


async def test_tool_calls_pass_through_in_order():
    call = ToolCall("c1", "web_search", {"query": "q"})
    a = FakeToolModel("a", [[TextDelta("x"), call, Done(stop="tool_use")]])
    events = await run(ToolChain([entry(a)]), choice={"name": "web_search"})
    assert events[1] is call and events[-1].stop == "tool_use" and a.calls[0][1] == {"name": "web_search"}


# --- GroupChainBuilder.build_tools ----------------------------------------------------------------------------------

def make_builder(adapters, reg=None):
    return GroupChainBuilder(reg or shipped(), LLMServiceConfig(), MagicMock(), lambda s: adapters.get(s.id), ALL)


def test_build_tools_sets_the_parallel_flag_from_the_registry_and_skips_adapters_that_take_no_tools():
    adapters = {"claude-haiku-5-5": FakeToolModel("haiku", []), "openai/gpt-oss-120b": FakeToolModel("oss", []),
                "gpt-6-luna": TextOnly(), "gemini-3.8-flash": None}
    chain, route = make_builder(adapters).build_tools(BillingGrant(granted_group="smart"))
    assert [e.spec.id for e in chain.entries] == ["claude-haiku-5-5", "openai/gpt-oss-120b"] and route.offered
    assert adapters["claude-haiku-5-5"].parallel_tools is True and adapters["openai/gpt-oss-120b"].parallel_tools is False


def test_build_tools_returns_none_with_the_reason_when_no_model_can_serve_tools():
    chain, route = make_builder({}).build_tools(BillingGrant(granted_group="fast"))
    assert chain is None and route.reason == "group_has_no_tool_models"
    chain, route = make_builder({}).build_tools(BillingGrant(granted_group="best"))
    assert chain is None and route.reason == "no_usable_tool_model"
