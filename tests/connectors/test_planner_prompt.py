"""The planner is told which apps the user connected, so "our repo" questions are not answered with no tool. No model call."""

from app.models.pipeline_context import PipelineContext
from app.request_analyzer.prompt_template import AnalysisPromptBuilder, connected_apps_block

_GITHUB = [
    {"name": "github__search_repositories", "description": "Search repositories. Connected GitHub account: octocat.", "risk": "read"},
    {"name": "github__issue_write", "description": "Create an issue. Connected GitHub account: octocat.", "risk": "write"},
    {"name": "web_search", "description": "Search the web."},
]


def test_block_lists_the_app_account_and_tools() -> None:
    block = connected_apps_block(_GITHUB)
    assert "## Connected Apps" in block
    assert "github (account: octocat): read search_repositories; actions issue_write" in block
    assert "web_search" not in block


def test_email_style_account_is_kept_whole() -> None:
    block = connected_apps_block([{"name": "notion__search", "description": "d. Connected Notion account: x@y.com.", "risk": "read"}])
    assert "account: x@y.com)" in block


def test_no_connected_apps_adds_nothing() -> None:
    assert connected_apps_block([{"name": "web_search", "description": "Search the web."}]) == ""
    assert connected_apps_block(None) == ""


def test_prompt_carries_block_and_the_name_free_rule() -> None:
    ctx = PipelineContext(user_message="What connectors do we use in our connector-service?", user_id="u", conversation_id="c", message_id="m", request_id="r")
    system = AnalysisPromptBuilder().build_prompt(ctx, _GITHUB)[0]["content"]
    assert "## Connected Apps" in system
    assert "does not have to name the app" in system


def test_prompt_without_connected_apps_is_unchanged() -> None:
    ctx = PipelineContext(user_message="hi", user_id="u", conversation_id="c", message_id="m", request_id="r")
    system = AnalysisPromptBuilder().build_prompt(ctx, [_GITHUB[2]])[0]["content"]
    assert "Connected Apps" not in system and "does not have to name the app" not in system


def test_planner_tool_json_is_compact_and_drops_ui_fields() -> None:
    import json

    from app.request_analyzer.prompt_template import slim_tools_json

    tool = {"name": "a__b", "description": "d", "version": "1", "user_description": "u", "user_selectable": True, "examples": [], "risk": "read", "parameters": {"type": "object"}}
    out = slim_tools_json([tool])
    assert ": " not in out and "\n" not in out
    assert json.loads(out) == [{"name": "a__b", "description": "d", "risk": "read", "parameters": {"type": "object"}}]
    assert slim_tools_json(None) == "[]"
