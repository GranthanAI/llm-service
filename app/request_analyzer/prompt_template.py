"""
Request Analyzer Prompt Template and Builder.
Implements LLD v2.0 Section 10.2.
"""

import json
import re
from typing import Any

from app.models.pipeline_context import PipelineContext
from app.prompts.repository import render_prompt

_ACCOUNT = re.compile(r"Connected [\w .-]+? account: ([^.]+(?:\.[\w-]+)*)\.")

# Fields the planner never reads (they are for the UI / versioning); every one costs input tokens on every request.
_PLANNER_SKIPS = ("user_description", "user_selectable", "version")


def slim_tools_json(tools_schema: list[dict[str, Any]] | None) -> str:
    """The tool list as compact JSON without the fields the planner does not use (about a third fewer input tokens)."""
    slim = [
        {k: v for k, v in t.items() if k not in _PLANNER_SKIPS and not (k == "examples" and not v)}
        for t in tools_schema or []
    ]
    return json.dumps(slim, separators=(",", ":"))


def connected_apps_block(tools_schema: list[dict[str, Any]] | None) -> str:
    """A short "Connected Apps" section: which apps the user has connected, as which account, and what the tools can do."""
    apps: dict[str, dict[str, Any]] = {}
    for t in tools_schema or []:
        name = str(t.get("name", ""))
        if "__" not in name:
            continue
        app_id, tool = name.split("__", 1)
        entry = apps.setdefault(app_id, {"account": "", "read": [], "write": []})
        match = _ACCOUNT.search(str(t.get("description", "")))
        if match and not entry["account"]:
            entry["account"] = match.group(1).strip()[:64]
        entry["write" if t.get("risk") == "write" else "read"].append(tool)
    if not apps:
        return ""
    lines = ["\n" + render_prompt("analyzer.connected_apps_header")]
    for app_id, e in sorted(apps.items()):
        who = f" (account: {e['account']})" if e["account"] else ""
        lines.append(f"- {app_id}{who}: read {', '.join(e['read']) or 'none'}" + (f"; actions {', '.join(e['write'])}" if e["write"] else ""))
    return "\n".join(lines) + "\n"


class AnalysisPromptBuilder:
    """
    Assembles the structured analysis system prompt and user payload for Groq (Call 1).
    """

    def build_prompt(
        self,
        ctx: PipelineContext,
        tools_schema: list[dict[str, Any]] | None = None,
        plan_tools: bool = True,
    ) -> list[dict[str, str]]:
        """Construct system and user messages for Groq JSON planning inference. With plan_tools False (AGENT_TOOLS: the
        answering model chooses its tools) the prompt has no tool sections and the plan has no tools."""
        # 1. Format memory
        formatted_memory = render_prompt("analyzer.no_memory")
        if ctx.context_bundle and ctx.context_bundle.memory:
            mem = ctx.context_bundle.memory
            lines = []
            if mem.long_term_facts:
                lines.append("Long-Term User Facts:")
                for fact in mem.long_term_facts:
                    lines.append(f"- {fact.statement}")
            if mem.short_term_messages:
                lines.append("\nRecent Conversation History:")
                for msg in mem.short_term_messages[-5:]:  # Last 5 messages
                    lines.append(f"[{msg.role.upper()}]: {msg.content}")
            if lines:
                formatted_memory = "\n".join(lines)

        # 2. Format knowledge graph
        formatted_graph = render_prompt("analyzer.no_graph")
        if ctx.context_bundle and ctx.context_bundle.graph:
            graph = ctx.context_bundle.graph
            lines = []
            if graph.subgraph_summary:
                lines.append(f"Summary: {graph.subgraph_summary}")
            if graph.entities:
                lines.append("Entities: " + ", ".join(e.name for e in graph.entities[:10]))
            if lines:
                formatted_graph = "\n".join(lines)

        # 3. Format retrieval documents
        formatted_retrieval = render_prompt("analyzer.no_retrieval")
        if ctx.context_bundle and ctx.context_bundle.retrieval:
            retrieval = ctx.context_bundle.retrieval
            if retrieval.chunks:
                lines = []
                for i, chunk in enumerate(retrieval.chunks[:3], start=1):
                    snippet = chunk.content[:200].replace("\n", " ")
                    lines.append(f"[{i}] (Score: {chunk.score:.2f}): {snippet}...")
                formatted_retrieval = "\n".join(lines)

        # 5. Format mode hint
        mode_hint_str = ctx.mode_hint.value if ctx.mode_hint else "none"

        if not plan_tools:
            return [
                {"role": "system", "content": render_prompt(
                    "analyzer.system_no_tools", formatted_memory=formatted_memory, formatted_graph=formatted_graph,
                    formatted_retrieval=formatted_retrieval, mode_hint=mode_hint_str)},
                {"role": "user", "content": ctx.user_message},
            ]

        # 4. Format tools
        tools_json = slim_tools_json(tools_schema)

        # Build populated system prompt
        has_connector_tools = any("__" in str(t.get("name", "")) for t in (tools_schema or []))
        system_content = render_prompt(
            "analyzer.system",
            formatted_memory=formatted_memory,
            formatted_graph=formatted_graph,
            formatted_retrieval=formatted_retrieval,
            tools_json_schema=tools_json,
            connected_apps=connected_apps_block(tools_schema),
            connector_rules=("\n" + render_prompt("analyzer.connector_rules")) if has_connector_tools else "",
            mode_hint=mode_hint_str,
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": ctx.user_message},
        ]
