"""R2 B3: WebSearchToolProvider, ConnectorToolProvider (against the fake connector-service) and the per-request RequestToolset."""

import httpx
import pytest

from app.agent.tool_call import ToolCall
from app.tools.connector import error_text
from app.tools.provider import ToolContext
from app.tools.providers.connectors import ConnectorToolProvider, source_label
from app.tools.providers.web_search import WebSearchToolProvider, format_results
from app.tools.registry import RequestToolset, ToolRegistry
from app.tools.search_providers.base import BaseSearchProvider
from app.tools.web_search import WebSearchTool
from tests.connectors.fake_connector import (
    CREATE,
    FETCH,
    OTHER_USER,
    SEARCH,
    UPDATE,
    USER,
    FakeConnectorService,
    tool,
)
from tests.connectors.harness import make_client

ACTION_ID = "5b0c1f0e-1111-4222-8333-444455556666"


def ctx(user=USER, mode="default") -> ToolContext:
    return ToolContext(user_id=user, conversation_id="conv_1", message_id="msg_1", trace_id="t-1", mode=mode)


def call(name, args=None, id="c1"):
    return ToolCall(id, name, args or {})


class FakeSearch(BaseSearchProvider):
    name = "fake"

    def __init__(self, results=None, boom=False):
        self.results, self.boom = results, boom

    async def search(self, query: str, max_results: int, client: httpx.AsyncClient):
        if self.boom:
            raise RuntimeError("down")
        return self.results if self.results is not None else [
            {"title": "FastAPI", "url": "https://fastapi.tiangolo.com/", "snippet": "A web framework", "source": "fake"}]


def web(results=None, boom=False, enabled=True) -> WebSearchToolProvider:
    return WebSearchToolProvider(WebSearchTool(providers=[FakeSearch(results, boom)], timeout_ms=2000), enabled=enabled)


# --- web search ---------------------------------------------------------------------------------------------------

async def test_web_search_is_listed_only_when_enabled_and_not_for_a_documents_question():
    (spec,) = await web().list_for(ctx())
    assert spec.name == "web_search" and "query" in spec.parameters["properties"] and "Use when" in spec.description
    assert await web(enabled=False).list_for(ctx()) == []
    assert await web().list_for(ctx(mode="ask_files")) == []


async def test_web_search_call_returns_text_for_the_model_and_the_raw_results_for_the_service():
    out = await web().call(ctx(), call("web_search", {"query": "fastapi"}))
    assert not out.is_error and out.call_id == "c1" and "FastAPI" in out.content and "https://fastapi.tiangolo.com" in out.content
    assert out.data["results"][0]["url"].startswith("https://fastapi") and out.data["query"] == "fastapi"


async def test_web_search_failures_are_results_the_model_reads():
    bad = await web().call(ctx(), call("web_search", {"query": ""}))
    assert bad.is_error and "empty" in bad.content.lower()
    down = await web(boom=True).call(ctx(), call("web_search", {"query": "x"}))
    assert down.is_error and "unavailable" in down.content
    none = await web(results=[]).call(ctx(), call("web_search", {"query": "x"}))
    assert not none.is_error and none.content.startswith("No results")
    assert (await web().call(ctx(), call("other"))).is_error
    assert format_results([], ["a", "b"]).endswith("(2 search sources did not answer.)")


# --- connectors ---------------------------------------------------------------------------------------------------

async def test_connector_tools_are_listed_per_user_with_their_guidance_and_write_marked():
    fake = FakeConnectorService({USER: [SEARCH, CREATE], OTHER_USER: [FETCH]})
    provider = ConnectorToolProvider(make_client(fake))
    specs = {s.name: s for s in await provider.list_for(ctx())}
    assert set(specs) == {SEARCH["name"], CREATE["name"]}
    assert "Use when: use notion__notion-search" in specs[SEARCH["name"]].description
    assert "asks the user for approval" in specs[CREATE["name"]].description and "approval" not in specs[SEARCH["name"]].description
    assert specs[SEARCH["name"]].parameters["required"] == ["query"]
    assert [s.name for s in await provider.list_for(ctx(OTHER_USER))] == [FETCH["name"]]
    assert await provider.list_for(ctx("33333333-3333-4333-8333-333333333333")) == []


async def test_a_call_goes_through_the_internal_api_with_ids_and_returns_content_and_a_source():
    fake = FakeConnectorService()
    fake.ok("notion__notion-fetch", "# Roadmap\nQ3 goals")
    provider = ConnectorToolProvider(make_client(fake))
    c = ctx()
    await provider.list_for(c)
    out = await provider.call(c, call("notion__notion-fetch", {"id": "Roadmap page"}))
    assert not out.is_error and out.content == "# Roadmap\nQ3 goals" and out.call_id == "c1"
    assert out.data["source"] == {"app": "Notion", "label": "Roadmap page", "kind": "read"}
    assert out.data["connector"]["app_id"] == "notion"
    body = fake.call_requests[-1]
    assert body["user_id"] == USER and body["tool"] == "notion__notion-fetch" and body["args"] == {"id": "Roadmap page"}
    assert body["request_message_id"] == "msg_1" and body["conversation_id"] == "conv_1" and body["trace_id"] == "t-1"


async def test_a_tool_the_user_does_not_have_is_never_forwarded():
    fake = FakeConnectorService({USER: [SEARCH]})
    provider = ConnectorToolProvider(make_client(fake))
    c = ctx()
    await provider.list_for(c)
    out = await provider.call(c, call("notion__notion-create-pages", {"title": "x"}))
    assert out.is_error and fake.call_requests == []
    assert (await provider.call(ctx(), call(SEARCH["name"], {"query": "q"}))).is_error      # never listed for this request


@pytest.mark.parametrize("code,detail,expect", [
    ("NEEDS_REAUTH", "", "needs to be reconnected"), ("TOOL_ERROR", "repo not found", "repo not found"),
    ("RATE_LIMITED", "", "busy"), ("APP_UNAVAILABLE", "", "did not respond"), ("WRITE_NOT_IN_PLAN", "", "plan"),
])
async def test_error_codes_become_the_short_texts_that_already_exist(code, detail, expect):
    fake = FakeConnectorService()
    fake.problem("notion__notion-search", code, status=409, detail=detail)
    provider = ConnectorToolProvider(make_client(fake))
    c = ctx()
    await provider.list_for(c)
    out = await provider.call(c, call("notion__notion-search", {"query": "q"}))
    assert out.is_error and out.content == error_text(code, detail, "notion") and expect in out.content
    assert out.data["code"] == code


async def test_a_write_returns_the_pending_action_and_only_one_waits_per_request():
    fake = FakeConnectorService()
    fake.confirm("notion__notion-create-pages", ACTION_ID, "Create the page 'Plan'")
    provider = ConnectorToolProvider(make_client(fake))
    c = ctx()
    await provider.list_for(c)
    first = await provider.call(c, call("notion__notion-create-pages", {"title": "Plan"}, "w1"))
    assert not first.is_error and first.data["connector_action"]["action_id"] == ACTION_ID
    assert "Create the page 'Plan'" in first.content and "Allow / Deny" in first.content
    second = await provider.call(c, call("notion__notion-update-page", {"title": "Plan"}, "w2"))
    assert second.is_error and "One action at a time" in second.content and len(fake.call_requests) == 1
    # a new request starts clean
    c2 = ctx()
    await provider.list_for(c2)
    assert not (await provider.call(c2, call("notion__notion-create-pages", {"title": "again"}))).is_error


async def test_a_failed_write_releases_the_one_action_slot():
    fake = FakeConnectorService()
    fake.problem("notion__notion-create-pages", "TOOL_ERROR", detail="bad title")
    provider = ConnectorToolProvider(make_client(fake))
    c = ctx()
    await provider.list_for(c)
    assert (await provider.call(c, call("notion__notion-create-pages", {"title": "x"}))).is_error
    fake.confirm("notion__notion-update-page", ACTION_ID)
    assert "connector_action" in (await provider.call(c, call("notion__notion-update-page", {"title": "x"}))).data


def test_source_labels_come_from_the_call_arguments():
    assert source_label({"owner": "GranthanAI", "repo": "connector-service-mcp", "path": "config/catalog.yaml"}) == \
        "GranthanAI/connector-service-mcp: config/catalog.yaml"
    assert source_label({"owner": "o", "repo": "r"}) == "o/r"
    assert source_label({"query": "org:Acme billing"}) == "search: org:Acme billing"
    assert source_label({"id": "5b0c1f0e-1111-4222-8333-444455556666"}) == ""        # opaque ids say nothing
    assert source_label({"title": "x" * 300}).endswith("…")


async def test_search_tools_are_marked_as_searches():
    fake = FakeConnectorService({USER: [tool("github__search_repositories", "github"), tool("github__get_file_contents", "github")]})
    provider = ConnectorToolProvider(make_client(fake))
    c = ctx()
    await provider.list_for(c)
    assert (await provider.call(c, call("github__search_repositories", {"query": "q"}))).data["source"]["kind"] == "search"
    assert (await provider.call(c, call("github__get_file_contents", {"query": "q"}))).data["source"]["kind"] == "read"


# --- RequestToolset ----------------------------------------------------------------------------------------------------

async def test_the_toolset_is_the_per_request_composite_and_never_touches_the_global_registry():
    registry = ToolRegistry()
    before = [s.name for s in registry.list_tools()]
    fake = FakeConnectorService()
    c = ctx()
    toolset = await RequestToolset([web(), ConnectorToolProvider(make_client(fake))], c).prepare()
    assert toolset.names == sorted(["web_search", SEARCH["name"], FETCH["name"], CREATE["name"], UPDATE["name"]])
    assert [s.name for s in toolset.specs] == toolset.names and toolset.has("web_search") and not toolset.has("nope")
    assert [s.name for s in registry.list_tools()] == before and not registry.has_request_tools()
    other = await RequestToolset([web(), ConnectorToolProvider(make_client(fake))], ctx(OTHER_USER)).prepare()
    assert other.names == ["web_search"]                      # another user, another toolset


async def test_the_toolset_routes_each_call_to_the_provider_that_listed_it():
    fake = FakeConnectorService()
    fake.ok("notion__notion-search", "found")
    toolset = await RequestToolset([web(), ConnectorToolProvider(make_client(fake))], ctx()).prepare()
    assert "FastAPI" in (await toolset.call(call("web_search", {"query": "x"}))).content
    assert (await toolset.call(call("notion__notion-search", {"query": "x"}))).content == "found"
    unknown = await toolset.call(call("made_up"))
    assert unknown.is_error and "Unknown tool" in unknown.content


async def test_connector_service_down_means_no_connector_tools_and_the_rest_still_work():
    def refuse(request):
        raise httpx.ConnectError("down")

    from app.tools.connector_client import ConnectorClient
    client = ConnectorClient("http://connector.test", "tok", transport=httpx.MockTransport(refuse))
    toolset = await RequestToolset([web(), ConnectorToolProvider(client)], ctx()).prepare()
    assert toolset.names == ["web_search"]
    assert bool(await RequestToolset([ConnectorToolProvider(client)], ctx()).prepare()) is False


async def test_a_provider_that_raises_while_listing_or_calling_never_breaks_the_toolset():
    class Broken:
        async def list_for(self, c):
            raise RuntimeError("x")

        async def call(self, c, tc):
            raise RuntimeError("x")

    class Crashy:
        async def list_for(self, c):
            from app.agent.tool_call import ToolSpec
            return [ToolSpec("crashy", "d")]

        async def call(self, c, tc):
            raise RuntimeError("secret detail")

    toolset = await RequestToolset([Broken(), Crashy(), web()], ctx()).prepare()
    assert toolset.names == ["crashy", "web_search"]
    out = await toolset.call(call("crashy"))
    assert out.is_error and "secret detail" not in out.content
