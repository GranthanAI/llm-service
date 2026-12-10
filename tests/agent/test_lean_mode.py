"""Lean mode (no paid keys yet): AGENT_TOOLS and ENABLE_CONNECTORS are off by default and, when off, nothing of them runs.
Fakes only: no vendor, no network, no real model."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_container
from app.api.tools import router as tools_router
from app.config.settings import LLMServiceConfig
from app.models.execution_plan import UserMode
from app.prompts.repository import get_prompt_repository
from app.tools.connector_loop import ConnectorFollowUp
from app.tools.registry import ToolRegistry
from tests.agent.fakes import ScriptedModel
from tests.agent.harness import AgentHarness, event
from tests.connectors.fake_connector import USER, FakeConnectorService, tool
from tests.connectors.harness import Harness as ConnectorHarness
from tests.connectors.harness import calls, make_client
from tests.connectors.harness import event as connector_event

GRANT = {"granted_group": "smart"}
LONG = "explain the history of the Roman republic and why it fell, in detail"
GH_SEARCH = tool("github__search_repositories", app_id="github")


class NoToolsModel(ScriptedModel):
    """Answers plainly; any tool turn (the agent loop) fails the test."""

    def __init__(self, text: str = "plain answer"):
        super().__init__([])
        self.plain_text = (text,)

    async def generate_with_tools(self, messages, tools, tool_choice="auto", params=None):
        raise AssertionError("generate_with_tools was called with AGENT_TOOLS off")
        yield  # pragma: no cover - makes this an async generator like the real adapters


class ForbiddenClient:
    """A model for the connector follow-up loop: any call fails the test."""

    model = "forbidden"

    async def complete(self, *_a, **_k):
        raise AssertionError("a model was called with ENABLE_CONNECTORS off")


class PassThroughRewriter:
    """A fake search-query rewriter (the real one may call a model): the message is the query."""

    async def rewrite(self, message, history):
        return message


# --- the defaults ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("environment", ["development", "test", "staging", "production"])
def test_agent_tools_is_off_by_default_in_every_environment(environment, monkeypatch):
    monkeypatch.delenv("AGENT_TOOLS", raising=False)
    cfg = LLMServiceConfig(_env_file=None, environment=environment)  # type: ignore[call-arg]
    assert cfg.agent_tools is False and cfg.enable_connectors is False


def test_both_flags_can_be_switched_on_without_code_changes(monkeypatch):
    monkeypatch.setenv("AGENT_TOOLS", "true")
    assert LLMServiceConfig(_env_file=None).agent_tools is True  # type: ignore[call-arg]


# --- AGENT_TOOLS=false ---------------------------------------------------------------------------------------------------

async def test_with_agent_tools_off_the_group_model_order_is_used_and_no_tool_turn_runs():
    gpt_oss, haiku, luna = NoToolsModel("from gpt-oss"), NoToolsModel("from haiku"), NoToolsModel("from luna")
    adapters = {"openai/gpt-oss-120b": gpt_oss, "claude-haiku-5-5": haiku, "gpt-6-luna": luna}
    h = await AgentHarness(adapters, agent_tools=False).run(event(LONG, billing=GRANT))
    # smart group order: gpt-oss first (tool_order would have put claude-haiku first)
    assert h.errors == 0 and h.stored == "from gpt-oss"
    assert len(gpt_oss.plain_requests) == 1 and haiku.plain_requests == [] and luna.plain_requests == []
    assert not h.pipeline.agent_mode and h.analyzer.analyze.await_args.kwargs == {}      # the analyzer is the old (planning) one
    assert get_prompt_repository().render("agent.system").strip()[:40] not in "\n".join(m["content"] for m in h.composed[-1].messages)


async def test_with_agent_tools_off_the_runtime_is_not_used_even_when_wired():
    model = NoToolsModel()
    h = AgentHarness({"claude-haiku-5-5": model}, agent_tools=False)
    h.runtime.open_toolset = None      # type: ignore[assignment]  # would raise if the pipeline touched the agent runtime
    await h.run(event(LONG, billing=GRANT))
    assert h.stored == "plain answer" and model.requests == []


async def test_a_web_search_request_still_answers_through_the_old_single_call_path():
    gpt_oss = NoToolsModel("It is a web framework.")
    h = AgentHarness({"openai/gpt-oss-120b": gpt_oss, "claude-haiku-5-5": NoToolsModel()}, agent_tools=False, plan_mode=UserMode.WEB_SEARCH)
    h.pipeline.query_rewriter = PassThroughRewriter()      # type: ignore[assignment]
    await h.run(event("what is fastapi", billing=GRANT))
    assert h.errors == 0 and h.stored == "It is a web framework."
    assert h.search.queries == ["what is fastapi"]                     # the old handler ran the search once, before the answer
    (prompt,) = gpt_oss.plain_requests
    assert "https://fastapi.tiangolo.com/" in "\n".join(m["content"] for m in prompt)      # its results are in the one answer call
    assert gpt_oss.requests == []


# --- ENABLE_CONNECTORS=false ---------------------------------------------------------------------------------------------

async def test_connectors_off_runs_no_follow_up_loop_and_no_model_even_when_one_is_wired():
    fake = FakeConnectorService({USER: [GH_SEARCH]})
    h = ConnectorHarness(fake, calls(("github__search_repositories", {"query": "x"})), ["Hi"], enabled=False)
    h.pipeline.connector_followup = ConnectorFollowUp([ForbiddenClient()], h.registry, h.dispatcher, max_rounds=2)
    await h.run(connector_event("find it in github"))
    assert fake.list_calls == [] and fake.call_requests == [] and h.stored == "Hi" and h.errors == 0
    assert "connector_result" not in h.prompt_text and "connected app" not in h.prompt_text.lower()


async def test_connectors_off_with_the_agent_off_makes_zero_connector_calls_and_adds_no_apps_block():
    fake = FakeConnectorService({USER: [GH_SEARCH]})
    model = NoToolsModel()
    h = AgentHarness({"openai/gpt-oss-120b": model}, fake=fake, agent_tools=False)
    await h.run(event(LONG, billing=GRANT))
    assert fake.list_calls == [] and fake.call_requests == []
    assert h.ctx.agent_apps == "" and not h.ctx.agent_tools_active and not h.ctx.agent_tools_unavailable


def test_the_tools_route_lists_no_connector_tool_and_never_asks_connector_service_when_off():
    fake = FakeConnectorService({USER: [GH_SEARCH]})
    container = SimpleNamespace(tool_registry=ToolRegistry(), connector_client=make_client(fake),
                                config=LLMServiceConfig(_env_file=None))  # type: ignore[call-arg]
    assert container.config.enable_connectors is False
    app = FastAPI()
    app.include_router(tools_router, prefix="/api")
    app.dependency_overrides[get_container] = lambda: container
    body = TestClient(app).get("/api/v1/tools", headers={"X-User-Id": USER}).json()
    assert all("__" not in t["id"] for t in body["tools"]) and fake.list_calls == []
