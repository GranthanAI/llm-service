"""WebSearchToolProvider: today's web search tool, offered to the model as a native tool when web search is enabled."""

from typing import Any

from app.agent.tool_call import ToolCall, ToolOutcome, ToolSpec
from app.models.tool import ToolParams
from app.tools.executor import ToolExecutor
from app.tools.provider import ToolContext
from app.tools.web_search import WebSearchTool

NO_WEB_MODES = frozenset({"ask_files"})        # a question about the user's own documents is not answered from the web


def _clean(value: object, limit: int) -> str:
    text = "".join(ch if ch.isprintable() else " " for ch in str(value))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def format_results(results: list[dict[str, Any]], failed: list[str]) -> str:
    """The search results as the text the model reads: one line per result with title, link and snippet."""
    note = f" ({len(failed)} search sources did not answer.)" if failed else ""
    if not results:
        return f"No results were found for this query.{note}"
    lines = [f"{len(results)} results.{note}"]
    for r in results:
        title = _clean(r.get("title", "Result"), 160) or "Result"
        published = f" ({_clean(r['published'], 30)})" if r.get("published") else ""
        lines.append(f"- [{str(r.get('source', 'web')).upper()}] {title} - {str(r.get('url', '')).strip()}{published}: "
                     f"{_clean(r.get('snippet', ''), 500)}")
    return "\n".join(lines)


class WebSearchToolProvider:
    def __init__(self, tool: WebSearchTool, executor: ToolExecutor | None = None, enabled: bool = True):
        self.tool = tool
        self.executor = executor or ToolExecutor()
        self.enabled = enabled

    async def list_for(self, ctx: ToolContext) -> list[ToolSpec]:
        if not self.enabled or ctx.mode in NO_WEB_MODES:
            return []
        schema = self.tool.get_schema()
        description = schema.description
        if schema.when_to_use:
            description += f" Use when: {schema.when_to_use}"
        if schema.when_not_to_use:
            description += f" Do not use when: {schema.when_not_to_use}"
        return [ToolSpec(schema.name, description, schema.parameters)]

    async def call(self, ctx: ToolContext, call: ToolCall) -> ToolOutcome:
        if call.name != self.tool.name:
            return ToolOutcome(call.id, call.name, f"Unknown tool '{call.name}'.", is_error=True)
        result = await self.executor.execute(
            tool=self.tool,
            params=ToolParams(tool_name=call.name, params=dict(call.args), trace_id=ctx.trace_id, user_id=ctx.user_id,
                              conversation_id=ctx.conversation_id, request_message_id=ctx.message_id or None))
        if not result.success:
            return ToolOutcome(call.id, call.name, _clean(result.error or "web search failed", 300), is_error=True)
        data = result.data or {}
        results = list(data.get("results") or [])
        failed = list((result.metadata or {}).get("providers_failed") or [])
        return ToolOutcome(call.id, call.name, format_results(results, failed), data={"results": results, "query": data.get("query", "")})
