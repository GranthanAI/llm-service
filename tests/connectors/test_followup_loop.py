"""The bounded follow-up loop over connected apps. Fake model and fake dispatcher: no model call, no network."""

import asyncio
import json
from types import SimpleNamespace

from app.models.tool import ToolResult
from app.tools.connector_loop import ConnectorFollowUp, ExecuteAdapterAsComplete

CTX = SimpleNamespace(user_message="what connectors does our connector-service use?", user_id="u", conversation_id="c", message_id="m", trace_id="t")

SCHEMAS = [
    {"name": "github__search_code", "description": "Search code.", "parameters": {"type": "object"}, "risk": "read"},
    {"name": "github__get_file_contents", "description": "Read a file.", "parameters": {"type": "object"}, "risk": "read"},
    {"name": "github__issue_write", "description": "Create an issue.", "parameters": {"type": "object"}, "risk": "write"},
    {"name": "web_search", "description": "Web.", "parameters": {"type": "object"}, "risk": "read"},
]


def ok(tool: str, content: str, params: dict) -> ToolResult:
    return ToolResult(tool_name=tool, success=True, data={"connector": {"app_id": "github", "tool": tool, "content": content, "truncated": False, "params": params}})


class FakeClient:
    model = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.prompts: list[str] = []

    async def complete(self, messages, **_):
        self.calls += 1
        self.prompts.append(messages[-1]["content"])
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


class FakeDispatcher:
    def __init__(self):
        self.batches: list[list] = []

    async def dispatch(self, calls, **_):
        self.batches.append([(c.tool_name, c.params) for c in calls])
        return [ok(c.tool_name, f"result of {c.tool_name} {c.params}", c.params) for c in calls]


def loop(client, dispatcher=None, rounds=2, budget_ms=5000):
    registry = SimpleNamespace(get_all_schemas=lambda: SCHEMAS)
    return ConnectorFollowUp([client], registry, dispatcher or FakeDispatcher(), max_rounds=rounds, budget_ms=budget_ms)


FIRST = [ok("github__search_code", "no results", {"q": "connectors our connector-service"})]


async def test_done_adds_nothing() -> None:
    client, disp = FakeClient({"done": True}), FakeDispatcher()
    assert await loop(client, disp).run(CTX, FIRST) == []
    assert client.calls == 1 and disp.batches == []


async def test_refines_then_stops_when_done() -> None:
    client = FakeClient({"done": False, "tools": [{"tool_name": "github__search_code", "params": {"q": "org:GranthanAI connector"}}]}, {"done": True})
    disp = FakeDispatcher()
    extra = await loop(client, disp).run(CTX, FIRST)
    assert disp.batches == [[("github__search_code", {"q": "org:GranthanAI connector"})]]
    assert [r.tool_name for r in extra] == ["github__search_code"]
    assert "connectors our connector-service" in client.prompts[0]          # the model sees what was already tried


async def test_never_more_rounds_than_the_cap() -> None:
    always = {"done": False, "tools": [{"tool_name": "github__get_file_contents", "params": {"path": "a"}}]}
    client = FakeClient(always)
    disp = FakeDispatcher()
    await loop(client, disp, rounds=2).run(CTX, FIRST)
    # round 1 runs it; round 2 proposes the same call again, which is dropped as a repeat -> loop ends
    assert len(disp.batches) == 1 and client.calls == 2


async def test_two_distinct_rounds_run_and_stop_at_the_cap() -> None:
    client = FakeClient(
        {"done": False, "tools": [{"tool_name": "github__search_code", "params": {"q": "a"}}]},
        {"done": False, "tools": [{"tool_name": "github__get_file_contents", "params": {"path": "b"}}]},
        {"done": False, "tools": [{"tool_name": "github__get_file_contents", "params": {"path": "c"}}]},
    )
    disp = FakeDispatcher()
    await loop(client, disp, rounds=2).run(CTX, FIRST)
    assert len(disp.batches) == 2 and client.calls == 2


async def test_only_listed_read_tools_run() -> None:
    client = FakeClient({"done": False, "tools": [
        {"tool_name": "github__issue_write", "params": {"title": "x"}},        # write: never from the loop
        {"tool_name": "web_search", "params": {"query": "x"}},                 # not a connector tool
        {"tool_name": "github__nope", "params": {}},                           # invented
        {"tool_name": "github__search_code", "params": "not a dict"},         # malformed
    ]})
    disp = FakeDispatcher()
    assert await loop(client, disp).run(CTX, FIRST) == [] and disp.batches == []


async def test_a_call_the_planner_already_made_is_not_repeated() -> None:
    client = FakeClient({"done": False, "tools": [{"tool_name": "github__search_code", "params": {"q": "connectors our connector-service"}}]})
    disp = FakeDispatcher()
    assert await loop(client, disp).run(CTX, FIRST) == [] and disp.batches == []


async def test_at_most_two_calls_in_a_round() -> None:
    tools = [{"tool_name": "github__search_code", "params": {"q": str(i)}} for i in range(5)]
    disp = FakeDispatcher()
    await loop(FakeClient({"done": False, "tools": tools}, {"done": True}), disp).run(CTX, FIRST)
    assert len(disp.batches[0]) == 2


async def test_no_connector_result_means_no_model_call() -> None:
    client = FakeClient({"done": True})
    assert await loop(client).run(CTX, [ToolResult(tool_name="web_search", success=True, data={})]) == []
    assert client.calls == 0


async def test_rounds_zero_is_off() -> None:
    client = FakeClient({"done": True})
    assert await loop(client, rounds=0).run(CTX, FIRST) == [] and client.calls == 0


async def test_model_failure_or_garbage_ends_quietly() -> None:
    assert await loop(FakeClient(RuntimeError("429"))).run(CTX, FIRST) == []
    assert await loop(FakeClient("not json at all")).run(CTX, FIRST) == []
    assert await loop(FakeClient(["done"])).run(CTX, FIRST) == []


async def test_time_budget_ends_the_loop() -> None:
    class Slow(FakeClient):
        async def complete(self, messages, **_):
            await asyncio.sleep(5)
            return "{}"

    assert await loop(Slow({"done": True}), budget_ms=50).run(CTX, FIRST) == []


async def test_pipeline_runs_the_follow_up_and_the_answer_sees_both_results() -> None:
    from tests.connectors.fake_connector import FETCH, SEARCH, FakeConnectorService
    from tests.connectors.harness import Harness, calls

    fake = FakeConnectorService()
    fake.ok(SEARCH["name"], "found page id=42 titled Roadmap")
    fake.ok(FETCH["name"], "Roadmap body: ship connectors")
    model = FakeClient({"done": False, "tools": [{"tool_name": FETCH["name"], "params": {"id": "42"}}]}, {"done": True})
    h = await Harness(
        fake, calls((SEARCH["name"], {"query": "roadmap"})), ["ok"],
        followup=lambda reg, disp: ConnectorFollowUp([model], reg, disp, max_rounds=2)).run()
    assert [r["tool"] for r in fake.call_requests] == [SEARCH["name"], FETCH["name"]]
    assert "found page id=42" in h.prompt_text and "Roadmap body: ship connectors" in h.prompt_text
    assert h.errors == 0


async def test_pipeline_without_a_follow_up_behaves_as_before() -> None:
    from tests.connectors.fake_connector import SEARCH, FakeConnectorService
    from tests.connectors.harness import Harness, calls

    fake = FakeConnectorService()
    fake.ok(SEARCH["name"], "found")
    await Harness(fake, calls((SEARCH["name"], {"query": "roadmap"})), ["ok"]).run()
    assert len(fake.call_requests) == 1


async def test_execute_adapter_as_complete_wraps_a_generation_response() -> None:
    class FakeGeminiAdapter:
        model_name = "gemini-3.5-flash-lite"

        async def execute(self, messages):
            return SimpleNamespace(content='{"done": true}', model="gemini-3.5-flash-lite")

    wrapped = ExecuteAdapterAsComplete(FakeGeminiAdapter())
    assert wrapped.model == "gemini-3.5-flash-lite"
    assert await wrapped.complete(messages=[{"role": "user", "content": "hi"}]) == '{"done": true}'


async def test_gemini_adapter_catches_the_loop_when_every_groq_model_fails() -> None:
    groq_a = FakeClient(RuntimeError("429"))
    groq_b = FakeClient(RuntimeError("tool_use_failed"))

    class FakeGeminiAdapter:
        async def execute(self, messages):
            return SimpleNamespace(content=json.dumps({"done": False, "tools": [
                {"tool_name": "github__get_file_contents", "params": {"owner": "GranthanAI", "repo": "r", "path": "config/catalog.yaml"}}]}))

    gemini = ExecuteAdapterAsComplete(FakeGeminiAdapter(), model="gemini:flash")
    disp = FakeDispatcher()
    registry = SimpleNamespace(get_all_schemas=lambda: SCHEMAS)
    fu = ConnectorFollowUp([groq_a, groq_b, gemini], registry, disp, max_rounds=2)
    extra = await fu.run(CTX, FIRST)
    assert [r.tool_name for r in extra] == ["github__get_file_contents"]
    assert disp.batches == [[("github__get_file_contents", {"owner": "GranthanAI", "repo": "r", "path": "config/catalog.yaml"})]]
