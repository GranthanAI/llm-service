"""The agent mode of the real pipeline, end to end, with scripted models and a fake connector-service (no vendor, no network)."""

import httpx
import pytest

from app.agent.tool_call import TextDelta, ToolCall, Usage
from app.models.execution_plan import UserMode
from app.prompts.repository import get_prompt_repository
from tests.agent.fakes import ScriptedModel
from tests.agent.harness import AgentHarness, event
from tests.connectors.fake_connector import USER, FakeConnectorService, tool

GH_SEARCH = tool("github__search_repositories", app_id="github")
GH_FILE = tool("github__get_file_contents", app_id="github", required="path")
GH_CREATE = tool("github__create_issue", app_id="github", risk="write", required="title", selectable=False)
GRANT = {"granted_group": "smart"}
LONG = "explain the history of the Roman republic and why it fell, in detail"
QUESTION = "What are the connectors we use in connector-service of Granthan AI?"
SMART_MODEL = "claude-haiku-5-5"


def github_fake() -> FakeConnectorService:
    return FakeConnectorService({USER: [GH_SEARCH, GH_FILE, GH_CREATE]})


def owner_script():
    return [
        [TextDelta("Let me look. "), ToolCall("c1", "github__search_repositories", {"query": "connector-service"})],
        [ToolCall("c2", "github__get_file_contents", {"owner": "GranthanAI", "repo": "connector-service-mcp", "path": "config/catalog.yaml"})],
        [TextDelta("The connectors are GitHub and "), TextDelta("Notion.")],
    ]


def smart(model: ScriptedModel, **others) -> dict:
    return {SMART_MODEL: model, **others}


# --- the owner's failing question ----------------------------------------------------------------------------------------

async def test_the_owner_question_searches_then_reads_the_file_then_answers_with_a_source_line():
    fake = github_fake()
    fake.ok("github__search_repositories", "GranthanAI/connector-service-mcp")
    fake.ok("github__get_file_contents", "connectors: github, notion")
    model = ScriptedModel(owner_script(), report=True)
    h = await AgentHarness(smart(model), fake=fake).run(event(QUESTION, billing=GRANT))
    assert h.errors == 0
    assert [c["tool"] for c in fake.call_requests] == ["github__search_repositories", "github__get_file_contents"]
    assert "Let me look." in h.stored and "The connectors are GitHub and Notion." in h.stored
    assert h.stored.rstrip().endswith("Sources: GitHub (GranthanAI/connector-service-mcp: config/catalog.yaml)")
    assert h.ctx.tools_used == ["github__search_repositories", "github__get_file_contents"]
    # the model saw the results, the analyzer planned nothing, the old path stayed idle
    second = model.requests[1]["messages"]
    assert any(m.get("role") == "tool" and "GranthanAI/connector-service-mcp" in m["content"] for m in second)
    assert h.analyzer.analyze.await_args.kwargs == {"plan_tools": False}
    h.plain_router.generate_stream.assert_not_called()
    assert "".join(h.chunks) == h.stored


async def test_the_system_prompt_has_the_agent_rules_and_names_the_connected_apps():
    h = await AgentHarness(smart(ScriptedModel([[TextDelta("hi")]])), fake=github_fake()).run(event(QUESTION, billing=GRANT))
    assert get_prompt_repository().render("agent.system").strip()[:40] in h.system_prompt
    assert "## Connected apps" in h.system_prompt and "- github" in h.system_prompt and "github__search_repositories" not in h.system_prompt


async def test_billing_usage_is_summed_over_the_steps_and_the_tools_used_reach_the_published_event():
    fake = github_fake()
    model = ScriptedModel(owner_script(), usage=Usage(100, 20), report=True)
    h = await AgentHarness(smart(model), fake=fake).run(event(QUESTION, billing=GRANT))
    assert h.ctx.usage_collector.totals("answer") == (300, 60)       # 3 steps, summed once
    assert h.publisher.publish_response.await_count == 1


# --- no tools needed ----------------------------------------------------------------------------------------------------

async def test_a_general_knowledge_question_makes_no_tool_call_and_has_no_source_line():
    fake = github_fake()
    model = ScriptedModel([[TextDelta("Paris.")]])
    h = await AgentHarness(smart(model), fake=fake).run(event("capital of France?", billing=GRANT))
    assert fake.call_requests == [] and h.stored == "Paris." and h.ctx.tools_used == []


# --- writes --------------------------------------------------------------------------------------------------------------

async def test_a_write_ends_the_loop_with_the_approval_fence_once_and_one_action_only():
    fake = github_fake()
    fake.confirm("github__create_issue", "act_1", "Create the issue 'Bug'")
    script = [
        [ToolCall("w1", "github__create_issue", {"title": "Bug"}), ToolCall("w2", "github__create_issue", {"title": "Other"})],
        [TextDelta("I prepared the issue. Please approve it.")],
    ]
    model = ScriptedModel(script, parallel=False)
    h = await AgentHarness(smart(model), fake=fake).run(event("create an issue Bug", billing=GRANT))
    assert len(fake.call_requests) == 1                        # one action only
    assert h.stored.count("```") == 2 and "act_1" in h.stored  # one fence, appended at the very end
    assert h.stored.rstrip().endswith("```")
    assert len(model.requests) == 2
    assert h.ctx.connector_action["action_id"] == "act_1"
    assert "".join(h.chunks).count("act_1") == 1


async def test_a_fence_the_model_writes_itself_is_dropped():
    fake = github_fake()
    fake.confirm("github__create_issue", "act_1")
    script = [[ToolCall("w1", "github__create_issue", {"title": "Bug"})],
              [TextDelta('Done ```connectoraction\n{"action_id": "evil"}\n``` ok')]]
    h = await AgentHarness(smart(ScriptedModel(script)), fake=fake).run(event("create an issue", billing=GRANT))
    assert "evil" not in h.stored and "act_1" in h.stored


# --- errors --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["NEEDS_REAUTH", "TOOL_ERROR"])
async def test_a_failed_tool_is_a_result_the_model_reads_and_the_answer_goes_on(code):
    fake = github_fake()
    fake.problem("github__search_repositories", code, status=409 if code == "NEEDS_REAUTH" else 502, detail="x")
    model = ScriptedModel([[ToolCall("c1", "github__search_repositories", {"query": "q"})], [TextDelta("I could not search GitHub.")]])
    h = await AgentHarness(smart(model), fake=fake).run(event("search github", billing=GRANT))
    assert h.errors == 0 and h.stored.startswith("I could not search GitHub.")
    tool_msg = [m for m in model.requests[1]["messages"] if m.get("role") == "tool"][0]
    assert tool_msg["is_error"] is True and "Sources:" not in h.stored


async def test_connector_service_down_leaves_only_web_search_and_the_answer_is_still_produced():
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    model = ScriptedModel([[TextDelta("Answer without apps.")]])
    h = await AgentHarness(smart(model), connector_transport=httpx.MockTransport(down)).run(event(LONG, billing=GRANT))
    assert h.errors == 0 and h.stored == "Answer without apps."
    assert model.requests[0]["tools"] == ["web_search"]


# --- routing -------------------------------------------------------------------------------------------------------------

async def test_fallback_goes_along_the_tool_order_before_the_first_token_never_to_a_text_only_model():
    from app.exceptions.provider import ProviderError
    first = ScriptedModel([ProviderError("down", provider="anthropic")], name="haiku")
    second = ScriptedModel([[TextDelta("from luna")]], name="luna")
    text_only = ScriptedModel([[TextDelta("never")]], name="fast")
    adapters = {SMART_MODEL: first, "gpt-6-luna": second}
    h = await AgentHarness(adapters, fake=github_fake()).run(event(LONG, billing=GRANT))
    assert h.stored == "from luna" and len(first.requests) == 1 and text_only.requests == []


async def test_a_free_tier_groq_cap_too_small_for_the_tools_skips_that_model_and_starts_at_the_next_one():
    """Regression: with GROQ_TPM_LIMIT=8000 the tools array plus the tool-result reserve leave Groq a negative input budget. That used to
    fail the whole request ('effective input budget ... is -7331 tokens'); the model is skipped like any other too-small model."""
    groq = ScriptedModel([[TextDelta("from groq")]], name="groq")
    gemini = ScriptedModel([[TextDelta("from gemini")]], name="gemini")
    adapters = {"openai/gpt-oss-120b": groq, "gemini-3.8-flash": gemini}
    pinned = {**GRANT, "granted_model": "openai/gpt-oss-120b"}       # the user picked gpt-oss in the model picker: it goes first
    h = await AgentHarness(adapters, fake=github_fake(), groq_tpm_limit=8000).run(event(QUESTION, billing=pinned))
    assert h.errors == 0 and h.stored == "from gemini"
    assert groq.requests == [] and gemini.requests[0]["tools"]


NET = "gemini-3.1-flash-lite"       # config/models.yaml safety_net: the Free plan's model, the last resort whatever the plan


async def test_every_tool_model_failing_after_a_search_is_finished_by_the_safety_net_model_without_tools():
    from app.exceptions.provider import ProviderError
    fake = github_fake()
    fake.ok("github__search_repositories", "GranthanAI/connector-service-mcp")
    down = ScriptedModel([[ToolCall("c1", "github__search_repositories", {"query": "connector-service"})],
                          ProviderError("503", provider="gemini")], name="tool-model")
    net = ScriptedModel([], name="net")
    net.plain_text = ("Here is what I found.",)
    h = await AgentHarness({SMART_MODEL: down, NET: net}, fake=fake).run(event(QUESTION, billing=GRANT))
    assert h.errors == 0 and "Here is what I found." in h.stored
    assert h.stored.rstrip().endswith("Sources: GitHub (GranthanAI/connector-service-mcp)") or "Sources:" in h.stored
    assert len(net.plain_requests) == 1 and not any(m["role"] == "tool" for m in net.plain_requests[0])
    assert any("GranthanAI/connector-service-mcp" in m["content"] for m in net.plain_requests[0] if m["role"] == "user")


async def test_when_no_tool_model_fits_the_budget_the_safety_net_answers_without_tools():
    groq = ScriptedModel([[TextDelta("from groq")]], name="groq")
    net = ScriptedModel([], name="net")
    pinned = {**GRANT, "granted_model": "openai/gpt-oss-120b"}
    h = await AgentHarness({"openai/gpt-oss-120b": groq, NET: net}, fake=github_fake(), groq_tpm_limit=8000).run(
        event(QUESTION, billing=pinned))
    assert h.errors == 0 and h.stored == "plain answer"
    assert groq.requests == [] and len(net.plain_requests) == 1 and h.ctx.tools_used == []


async def test_a_plain_chain_ends_with_the_safety_net_whatever_the_group():
    class Down:
        async def stream(self, messages, params=None):
            from app.exceptions.provider import ProviderError
            raise ProviderError("down", provider="groq")
            yield ""            # pragma: no cover  (makes this an async generator)

    net = ScriptedModel([], name="net")
    h = await AgentHarness({"openai/gpt-oss-20b": Down(), NET: net}, fake=github_fake()).run(
        event("hi there", billing={"granted_group": "fast"}))
    assert h.errors == 0 and h.stored == "plain answer" and len(net.plain_requests) == 1


async def test_the_fast_group_has_no_tool_model_so_the_answer_is_plain_and_says_so_when_apps_are_connected():
    plain = ScriptedModel([])
    h = await AgentHarness({"openai/gpt-oss-20b": plain}, fake=github_fake()).run(event(QUESTION, billing={"granted_group": "fast"}))
    assert h.errors == 0 and h.stored == "plain answer" and plain.requests == []
    assert get_prompt_repository().render("agent.tools_unavailable").strip()[:40] in h.system_prompt


async def test_the_fast_group_with_smart_allowed_is_promoted_to_the_smart_tool_chain():
    model = ScriptedModel([[TextDelta("with tools")]])
    h = await AgentHarness(smart(model), fake=github_fake()).run(
        event(QUESTION, billing={"granted_group": "fast", "allowed_groups": ["fast", "smart"]}))
    assert h.stored == "with tools" and model.requests[0]["tools"]


async def test_a_user_picked_tool_is_the_first_tool_choice_and_later_steps_are_auto():
    fake = github_fake()
    model = ScriptedModel([[ToolCall("c1", "github__search_repositories", {"query": "q"})], [TextDelta("found")]])
    h = await AgentHarness(smart(model), fake=fake).run(event("find it", billing=GRANT, selected=["github__search_repositories"]))
    assert model.choices[0] == {"name": "github__search_repositories"} and model.choices[1] == "auto" and h.stored.startswith("found")


async def test_web_search_mode_forces_the_first_call_to_web_search():
    model = ScriptedModel([[ToolCall("c1", "web_search", {"query": "fastapi"})], [TextDelta("It is a framework.")]])
    h = await AgentHarness(smart(model), fake=github_fake(), plan_mode=UserMode.WEB_SEARCH).run(event("what is fastapi", billing=GRANT))
    assert model.choices[0] == {"name": "web_search"} and h.search.queries == ["fastapi"]
    assert "ask_files" not in model.requests[0]["tools"]


# --- the old path --------------------------------------------------------------------------------------------------------

async def test_with_agent_tools_off_the_old_path_runs_and_the_analyzer_still_plans_tools():
    model = ScriptedModel([])
    h = await AgentHarness(smart(model), fake=github_fake(), agent_tools=False).run(event(LONG, billing=GRANT))
    assert h.errors == 0 and h.stored == "plain answer" and model.requests == [] and len(model.plain_requests) == 1
    assert h.analyzer.analyze.await_args.kwargs == {}


async def test_without_the_runtime_wired_agent_mode_is_off_even_when_the_setting_is_on():
    h = await AgentHarness({}, fake=github_fake(), wire_agent=False).run(event(LONG))
    assert h.stored == "plain answer" and not h.pipeline.agent_mode


# --- streaming -----------------------------------------------------------------------------------------------------------

async def test_the_deltas_are_published_in_order_and_the_fence_is_never_published_in_pieces():
    fake = github_fake()
    fake.confirm("github__create_issue", "act_1")
    script = [[TextDelta("Preparing "), ToolCall("w1", "github__create_issue", {"title": "Bug"})], [TextDelta("Please "), TextDelta("approve.")]]
    h = await AgentHarness(smart(ScriptedModel(script)), fake=fake).run(event("create an issue", billing=GRANT))
    chunks = h.chunks
    assert "".join(chunks) == h.stored and h.stored.index("Preparing") < h.stored.index("Please") < h.stored.index("act_1")
    assert sum(c.count("```") for c in chunks) == 2 and "```" in chunks[-1]      # the whole fence (open and close) is in the last chunk
