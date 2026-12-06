"""R2 B5/B6 pieces: the connected-apps block, the toolset selection check, the graph bridge and the analyzer without tool planning."""

import pytest

from app.agent.apps import connected_app_lines, connected_apps_block
from app.agent.tool_call import ToolOutcome, ToolSpec
from app.exceptions.tool import RequiredToolFailedError
from app.exceptions.user_facing import InvalidToolSelectionError
from app.models.execution_plan import ToolCall
from app.models.pipeline_context import PipelineContext
from app.request_analyzer.prompt_template import AnalysisPromptBuilder
from app.tools.bridge import outcome_to_result, run_tool_calls
from app.tools.selection import select_from_toolset
from tests.agent.fakes import FakeToolset, Prompts


def spec(name, description="d", selectable=True):
    return ToolSpec(name, description, {"type": "object"}, user_selectable=selectable)


class Specs:
    def __init__(self, *specs):
        self._s = {s.name: s for s in specs}

    def has(self, name):
        return name in self._s

    def spec(self, name):
        return self._s[name]


# --- the connected apps block -----------------------------------------------------------------------------------------------

def test_one_line_per_app_with_the_account_from_the_tool_descriptions():
    lines = connected_app_lines([
        spec("github__search", "Search. Connected GitHub account: octo-cat."),
        spec("github__get", "Get."),
        spec("notion__search", "Search. Connected Notion account: a@b.com."),
        spec("web_search", "Search the web."),
    ])
    assert lines == ["- github (account: octo-cat)", "- notion (account: a@b.com)"]


def test_no_connected_app_means_no_block():
    assert connected_apps_block([spec("web_search")], Prompts()) == ""
    assert connected_apps_block([spec("github__x")], Prompts()) == "[agent.connected_apps]"


# --- selection ----------------------------------------------------------------------------------------------------------------

def test_picks_are_checked_against_the_request_toolset():
    ts = Specs(spec("github__search"), spec("github__create", selectable=False), spec("web_search"))
    assert select_from_toolset(["github__search", "web_search"], ts, strict=True) == (["github__search", "web_search"], [])
    with pytest.raises(InvalidToolSelectionError):
        select_from_toolset(["github__create"], ts, strict=True)          # a write is never user-selectable
    with pytest.raises(InvalidToolSelectionError):
        select_from_toolset(["nope"], ts, strict=True)
    assert select_from_toolset(["nope", "web_search"], ts, strict=False) == (["web_search"], ["nope"])     # saved defaults are dropped


# --- the graph bridge ---------------------------------------------------------------------------------------------------------

def test_outcomes_become_results_in_the_shape_the_prompt_builder_reads():
    ok = outcome_to_result(ToolOutcome("c", "notion__search", "page text", data={"connector": {"app_id": "notion"}}))
    assert ok.success and ok.data["connector"]["content"] == "page text"
    bad = outcome_to_result(ToolOutcome("c", "notion__search", "needs reauth", is_error=True, data={"code": "NEEDS_REAUTH"}))
    assert not bad.success and bad.error == "needs reauth" and bad.metadata["code"] == "NEEDS_REAUTH"


class Dispatcher:
    def __init__(self):
        self.calls = []

    async def dispatch(self, calls, **kw):
        self.calls.extend(c.tool_name for c in calls)
        return []


async def test_a_graph_node_uses_the_toolset_for_its_tools_and_the_dispatcher_for_the_rest():
    ts = FakeToolset({"github__search": lambda c: "found"})
    disp = Dispatcher()
    calls = [ToolCall(tool_name="github__search", params={"query": "q"}, parallel=False, required=False),
             ToolCall(tool_name="calculator", params={}, parallel=False, required=False)]
    results = await run_tool_calls(ts, disp, calls)
    assert [r.tool_name for r in results] == ["github__search"] and [c.name for c in ts.called] == ["github__search"]
    assert disp.calls == ["calculator"]


async def test_a_required_tool_that_fails_in_a_graph_node_raises():
    ts = FakeToolset({"github__search": lambda c: ToolOutcome(c.id, c.name, "boom", is_error=True)})
    call = ToolCall(tool_name="github__search", params={}, parallel=False, required=True)
    with pytest.raises(RequiredToolFailedError):
        await run_tool_calls(ts, Dispatcher(), [call])


async def test_without_a_toolset_the_dispatcher_runs_everything():
    disp = Dispatcher()
    await run_tool_calls(None, disp, [ToolCall(tool_name="web_search", params={"query": "q"}, parallel=False, required=False)])
    assert disp.calls == ["web_search"]


# --- the analyzer ---------------------------------------------------------------------------------------------------------------

def test_the_analyzer_prompt_without_tool_planning_has_no_tool_sections_and_is_shorter():
    ctx = PipelineContext(user_message="What connectors do we use?", user_id="u", conversation_id="c", message_id="m", request_id="r")
    tools = [{"name": "github__search", "description": "Search repos. Connected GitHub account: x.", "parameters": {"type": "object"}, "risk": "read"}]
    builder = AnalysisPromptBuilder()
    with_tools = builder.build_prompt(ctx, tools)[0]["content"]
    without = builder.build_prompt(ctx, tools, plan_tools=False)[0]["content"]
    assert "github__search" not in without and "Connected Apps" not in without and '"tools"' not in without
    assert len(without) < len(with_tools)
