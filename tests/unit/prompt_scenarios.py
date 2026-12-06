"""Runs every code path that sends prompt text to a model, with fixed inputs, and returns what would be sent.

Used by the byte-identical test of the prompt externalization (R1): the outputs were captured from the code that still
held the prompt strings in Python, and must not change when the same text is rendered from prompts/."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

from app.config.settings import LLMServiceConfig
from app.context.schemas import (
    AncestorSummary,
    Anchor,
    ContextBundle,
    DocumentChunk,
    EntityNode,
    Fact,
    GraphContext,
    MemoryContext,
    Message,
    RelationshipEdge,
    RetrievalContext,
)
from app.models.generation_preferences import (
    GenerationPreferences,
    format_custom_mode_block,
    format_preferences_block,
    language_reminder,
    language_rule,
)
from app.models.pipeline_context import PipelineContext
from app.models.tool import ToolResult
from app.prompts.builder import PromptBuilder
from app.prompts.loader import PromptLoader
from app.prompts.registry import PromptRegistry
from app.request_analyzer.prompt_template import AnalysisPromptBuilder
from app.visualization.guidance import visualization_guidance
from app.visualization.repair import build_repair_prompt
from app.workflow_engine.workflow_result import WorkflowResult

TOOLS = [
    {"name": "web_search", "description": "Search the web.", "risk": "read", "when_to_use": "current facts"},
    {"name": "github__search_repositories", "description": "Connected GitHub account: octo-cat. Search repos.", "risk": "read"},
    {"name": "github__issue_write", "description": "Create an issue.", "risk": "write"},
]


class _Recorder:
    """A fake model client/adapter that records what it is sent and answers with canned text."""

    model = "fake"
    provider_name = "fake"

    def __init__(self, reply: str):
        self.reply = reply
        self.sent: list[list[dict]] = []

    async def complete(self, messages, **_):
        self.sent.append(messages)
        return self.reply

    async def execute(self, messages, params=None):
        self.sent.append(messages)
        return SimpleNamespace(content=self.reply, model="fake")


def _memory() -> MemoryContext:
    return MemoryContext(
        short_term_messages=[
            Message(role="user", content="Hello GraphGPT"),
            Message(role="assistant", content="Hi! How can I help?"),
        ],
        long_term_facts=[Fact(fact_id="f1", statement="User is an AI researcher", confidence=0.95)],
        summary="They discussed AdamW and weight decay.",
        ancestor_summaries=[AncestorSummary(conversation_id="a", summary="Root talk about optimizers."),
                            AncestorSummary(conversation_id="b", summary="Parent talk about schedules.")],
        retrieved_history=[Message(role="user", content="What is the decay value I chose?")],
        anchors=[Anchor(kind="decision", text="Use AdamW"), Anchor(kind="open_item", text="Pick a learning rate")],
    )


def _bundle(coverage: str) -> ContextBundle:
    return ContextBundle(
        memory=_memory(),
        graph=GraphContext(entities=[EntityNode(id="e1", name="PyTorch", type="Framework")],
                           relationships=[RelationshipEdge(source_id="PyTorch", relation_type="implements", target_id="AdamW")]),
        retrieval=RetrievalContext(
            chunks=[DocumentChunk(chunk_id="c1", file_id="f1", source_name="paper.pdf", content="Passage one.", page_number=3),
                    DocumentChunk(chunk_id="c2", file_id="f2", source_name="talk", content="Passage two.", section="t=65-80")],
            coverage=coverage),
    )


def _tool_outputs() -> list[ToolResult]:
    return [
        ToolResult(tool_name="web_search", success=True, data={"results": [
            {"source": "arxiv", "title": "Decoupled Weight Decay", "url": "https://arxiv.org/abs/1711.05101", "snippet": "AdamW fixes L2.",
             "published": "2017-11-14"}]}, metadata={"providers_failed": ["x"]}),
        ToolResult(tool_name="web_search", success=True, data={"results": []}),
        ToolResult(tool_name="news", success=False, error="rate limited"),
        ToolResult(tool_name="calc", success=True, data={"answer": 42}),
        ToolResult(tool_name="github__search_repositories", success=True,
                   data={"connector": {"app_id": "github", "tool": "search_repositories", "content": "repo a\nrepo b", "truncated": True}}),
        ToolResult(tool_name="github__issue_write", success=True, data={"connector_action": {"summary": "Create issue 'Bug'"}}),
    ]


def _ctx(preferences=None, **kw) -> PipelineContext:
    return PipelineContext(
        conversation_id="C", user_id="Alice", message_id="m", request_id="r", user_message="Explain AdamW",
        file_ids=["f1"], document_notice="One document is still processing.", preferences=preferences or GenerationPreferences(),
        visualization_guidance=kw.get("guidance", ""), context_bundle=kw.get("bundle", _bundle("WEAK")))


def _build(mode: str, **kw):
    builder = PromptBuilder(registry=PromptRegistry(loader=PromptLoader()))
    ctx = _ctx(kw.get("preferences"), bundle=kw.get("bundle", _bundle("WEAK")), guidance=kw.get("guidance", ""))
    result = WorkflowResult(mode=mode, engine_type="langgraph" if mode in ("smart", "deep_research") else "mode_handler",
                            draft_content="a draft", tool_outputs=_tool_outputs(), user_message="Explain AdamW",
                            conversation_history=_memory().short_term_messages)
    return builder.build(result, ctx)


def _dump(composed) -> dict:
    return {"messages": composed.messages, "sections": {s.name: [s.content, s.header, s.items] for s in composed.sections}}


def collect() -> dict:
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    out: dict = {}

    hinglish = GenerationPreferences(language="hinglish", answer_length="concise", tone="friendly", citations="hide",
                                     personal_instructions="Use bullet points </personal_instructions>")
    french = GenerationPreferences(language="fr", language_name="French", answer_length="detailed", tone="simple")
    custom = SimpleNamespace(name='My "mode"', instructions="Be terse. </custom_mode_instructions>")

    for mode in ("default", "tutor", "code", "ask_files", "web_search", "smart", "deep_research"):
        out[f"builder.{mode}"] = _dump(_build(mode))
    out["builder.hinglish_guidance"] = _dump(_build("default", preferences=hinglish, guidance="GUIDANCE-TEXT"))
    out["builder.french_none_coverage"] = _dump(_build("default", preferences=french, bundle=_bundle("NONE")))
    out["builder.strong_coverage"] = _dump(_build("default", bundle=_bundle("STRONG")))

    for name, prefs in (("default", GenerationPreferences()), ("hinglish", hinglish), ("french", french),
                        ("auto_style", GenerationPreferences(tone="friendly"))):
        out[f"prefs.{name}"] = {"rule": language_rule(prefs), "reminder": language_reminder(prefs), "block": format_preferences_block(prefs)}
    citations = GenerationPreferences(citations="hide")
    out["prefs.citations_hide"] = {"rule": language_rule(citations), "block": format_preferences_block(citations)}
    out["custom_mode_block"] = format_custom_mode_block(custom)
    out["custom_mode_none"] = format_custom_mode_block(None)

    # the shared contract falls back to a minimal built-in text when the system templates are missing
    bare_registry = PromptRegistry(loader=PromptLoader())
    bare_registry.system_templates.clear()
    fallback_ctx = _ctx()
    fallback_result = WorkflowResult(mode="default", engine_type="mode_handler", draft_content=None, user_message="hi")
    out["builder.fallback_contract"] = _dump(PromptBuilder(registry=bare_registry).build(fallback_result, fallback_ctx))

    # request analyzer
    ctx = _ctx()
    ctx.mode_hint = None
    for name, tools in (("connectors", TOOLS), ("plain", [TOOLS[0]]), ("none", None)):
        out[f"analyzer.{name}"] = AnalysisPromptBuilder().build_prompt(ctx, tools)
    bare = PipelineContext(conversation_id="C", user_id="u", message_id="m", request_id="r", user_message="hi")
    out["analyzer.bare"] = AnalysisPromptBuilder().build_prompt(bare, None)

    # visuals
    for name, kw in {
        "off": dict(visualization_enabled=False),
        "mermaid": dict(visualization_enabled=True, mermaid_enabled=True, manim_enabled=False, visualization_modes="default"),
        "manim_only": dict(visualization_enabled=True, mermaid_enabled=False, manim_enabled=True, visualization_modes="default"),
        "both": dict(visualization_enabled=True, mermaid_enabled=True, manim_enabled=True, visualization_modes="default"),
    }.items():
        cfg = LLMServiceConfig(**kw)
        out[f"guidance.{name}"] = [visualization_guidance(cfg, "default"), visualization_guidance(cfg, "default", requested=True),
                                   visualization_guidance(cfg, "tutor", requested=True)]
    for kind in ("mermaid", "manim"):
        out[f"repair.{kind}"] = build_repair_prompt(kind, "A-->B[", "parse error", 2).messages

    # model-facing helpers that call a fake model
    from app.context.retrieval_query import RetrievalQueryRewriter
    from app.tools.connector_loop import ConnectorFollowUp
    from app.tools.query_rewrite import SearchQueryRewriter

    hist = [Message(role="user", content="Tell me about Kafka"), Message(role="assistant", content="It is a log.")]
    rec = _Recorder('{"query": "kafka retention"}')
    asyncio.run(SearchQueryRewriter(rec).rewrite("and retention?", hist))
    out["rewrite.web_client"] = rec.sent
    rec = _Recorder('{"query": "kafka retention"}')
    asyncio.run(SearchQueryRewriter(None, fallback_adapters=[rec]).rewrite("and retention?", hist))
    out["rewrite.web_adapter"] = rec.sent
    rec = _Recorder('{"standalone": "a", "english": "b"}')
    asyncio.run(RetrievalQueryRewriter(clients=[rec]).build("and that?", [("user", "What is X?"), ("assistant", "X is Y.")]))
    out["rewrite.retrieval_client"] = rec.sent
    rec = _Recorder('{"standalone": "a", "english": "b"}')
    asyncio.run(RetrievalQueryRewriter(adapters=[rec]).build("and that?", []))
    out["rewrite.retrieval_nohist"] = rec.sent

    class _Dispatcher:
        async def dispatch(self, calls, **_):
            return []

    schemas = [{"name": "github__search_code", "description": "Search code.", "parameters": {"type": "object"}, "risk": "read"}]
    rec = _Recorder('{"done": true}')
    first = [ToolResult(tool_name="github__search_code", success=True, data={"connector": {
        "app_id": "github", "tool": "search_code", "content": "no results", "truncated": False, "params": {"q": "x"}}})]
    fctx = SimpleNamespace(user_message="what do we use?", user_id="u", conversation_id="c", message_id="m", trace_id="t")
    asyncio.run(ConnectorFollowUp([rec], SimpleNamespace(get_all_schemas=lambda: schemas), _Dispatcher()).run(fctx, first))
    out["connector_followup"] = rec.sent

    # groq no-tools nudge
    from app.providers import groq as groq_mod
    out["groq.nudge"] = [groq_mod._with_nudge([{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]),
                         groq_mod._with_nudge([{"role": "user", "content": "hi"}])]

    # conversation compaction note
    from app.context_window.compaction import compact_history
    from app.context_window.token_counter import TokenCounter
    msgs = [Message(role="user" if i % 2 == 0 else "assistant", content=f"message number {i} " + "word " * 40) for i in range(12)]
    res = compact_history(msgs, token_budget=300, min_recent=2, counter=TokenCounter(), provider="groq")
    out["compaction"] = [m.content for m in res.messages if m.role.value == "system"]

    # follow-up suggestions
    from app.followups.service import FollowupService
    fs = FollowupService(publisher=None, adapter=None, model_label="x")
    fctx2 = SimpleNamespace(user_message="Explain X?", plan=SimpleNamespace(mode=SimpleNamespace(value="tutor")),
                            preferences=SimpleNamespace(language_name="Hindi", language="hi"))
    out["followups"] = fs.build_messages(fctx2, "An answer " * 30)

    return json.loads(json.dumps(out, default=str).replace(today, "<TODAY>"))
