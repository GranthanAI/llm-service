"""Runs the tool calls of a LangGraph node (Smart / Deep research) through the request's toolset when it has the tool, else through
the dispatcher. One path to the user's connected apps: the graphs do not talk to connector-service on their own."""

from typing import Any

from app.agent.tool_call import ToolCall as AgentToolCall
from app.agent.tool_call import ToolOutcome
from app.exceptions.tool import RequiredToolFailedError
from app.models.execution_plan import ToolCall
from app.models.tool import ToolResult


def outcome_to_result(outcome: ToolOutcome) -> ToolResult:
    """A ToolOutcome in the shape the prompt builder already formats (web results keep data["results"]; a connected-app result
    keeps its text under data["connector"]["content"]; a pending write keeps data["connector_action"])."""
    if outcome.is_error:
        return ToolResult(tool_name=outcome.name, success=False, error=outcome.content, metadata=dict(outcome.data))
    data: dict[str, Any] = dict(outcome.data)
    conn = data.get("connector")
    if isinstance(conn, dict):
        data["connector"] = {**conn, "content": outcome.content}
    return ToolResult(tool_name=outcome.name, success=True, data=data)


async def run_tool_calls(
    toolset: Any, dispatcher: Any, calls: list[ToolCall], *, trace_id: str = "", user_id: str = "",
    conversation_id: str = "", request_message_id: str = "",
) -> list[ToolResult]:
    results: list[ToolResult] = []
    for n, call in enumerate(calls):
        if toolset is not None and toolset.has(call.tool_name):
            outcome = await toolset.call(AgentToolCall(id=f"graph_{n}", name=call.tool_name, args=dict(call.params)))
            result = outcome_to_result(outcome)
            if not result.success and call.required:
                raise RequiredToolFailedError(f"Required tool '{call.tool_name}' failed: {result.error}", tool_name=call.tool_name)
            results.append(result)
        else:
            results.extend(await dispatcher.dispatch(
                [call], trace_id=trace_id, user_id=user_id, conversation_id=conversation_id,
                request_message_id=request_message_id))
    return results
