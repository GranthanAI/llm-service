"""R2 B1: every tool-capable adapter turns its vendor's stream into the SAME neutral events (TextDelta | ToolCall | Done), and
sends its vendor's native tool format. SDK clients are faked: no network, no keys, no real model."""

from types import SimpleNamespace as NS

import pytest

from app.agent.tool_call import (
    Done,
    TextDelta,
    ToolCall,
    ToolSpec,
    Usage,
    assistant_turn,
    tool_turn,
)
from app.providers.anthropic import AnthropicAdapter
from app.providers.base import TRUNCATION_NOTICE
from app.providers.gemini import GeminiAdapter
from app.providers.groq import GroqAdapter
from app.providers.openai import OpenAIAdapter

SEARCH = ToolSpec("web_search", "Search the web", {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "what is new?"}]
EXPECTED_CALL = ToolCall("call_x", "web_search", {"query": "news"})


class Stream:
    def __init__(self, items):
        self.items = items

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for item in self.items:
            yield item


class Sink:
    def __init__(self):
        self.calls = []

    def record_provider_usage(self, **kw):
        self.calls.append(kw)


async def collect(agen):
    return [e async for e in agen]


# --- fake vendors ---------------------------------------------------------------------------------------------

def anthropic_adapter(stop="tool_use", with_call=True):
    seen = []
    events = [NS(type="message_start", message=NS(usage=NS(input_tokens=100, cache_creation_input_tokens=10, cache_read_input_tokens=40, output_tokens=1))),
              NS(type="content_block_start", index=0, content_block=NS(type="text")),
              NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text="Let me ")),
              NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text="check.")),
              NS(type="content_block_stop", index=0)]
    if with_call:
        events += [NS(type="content_block_start", index=1, content_block=NS(type="tool_use", id="call_x", name="web_search")),
                   NS(type="content_block_delta", index=1, delta=NS(type="input_json_delta", partial_json='{"query": "ne')),
                   NS(type="content_block_delta", index=1, delta=NS(type="input_json_delta", partial_json='ws"}')),
                   NS(type="content_block_stop", index=1)]
    events.append(NS(type="message_delta", delta=NS(stop_reason=stop), usage=NS(output_tokens=25)))

    async def create(**kw):
        seen.append(kw)
        return Stream(events)

    return AnthropicAdapter(api_key="k", model="claude-haiku-5-5", client=NS(messages=NS(create=create))), seen


def openai_like_chunks(with_call=True, finish="tool_calls"):
    delta = lambda content=None, tool_calls=None: NS(content=content, tool_calls=tool_calls)   # noqa: E731
    chunks = [NS(usage=None, choices=[NS(delta=delta("Let me "), finish_reason=None)]),
              NS(usage=None, choices=[NS(delta=delta("check."), finish_reason=None)])]
    if with_call:
        chunks += [NS(usage=None, choices=[NS(delta=delta(tool_calls=[NS(index=0, id="call_x", function=NS(name="web_search", arguments='{"query": "ne'))]), finish_reason=None)]),
                   NS(usage=None, choices=[NS(delta=delta(tool_calls=[NS(index=0, id=None, function=NS(name=None, arguments='ws"}'))]), finish_reason=None)])]
    chunks.append(NS(usage=None, choices=[NS(delta=delta(), finish_reason=finish if with_call else "stop")]))
    chunks.append(NS(usage=NS(prompt_tokens=140, completion_tokens=25, total_tokens=165, prompt_tokens_details=NS(cached_tokens=40)), choices=[]))
    return chunks


def chat_client(chunks):
    seen = []

    async def create(**kw):
        seen.append(kw)
        return Stream(chunks)

    return NS(chat=NS(completions=NS(create=create))), seen


def openai_adapter(chunks=None):
    client, seen = chat_client(chunks or openai_like_chunks())
    return OpenAIAdapter(api_key="k", model="gpt-6-luna", client=client), seen


def groq_adapter(chunks=None, model="openai/gpt-oss-120b"):
    client, seen = chat_client(chunks or openai_like_chunks())
    return GroqAdapter(api_key="k", model=model, client=client), seen


def gemini_adapter(with_call=True):
    seen = []
    parts_1 = [NS(text="thought", thought=True, function_call=None), NS(text="Let me check.", thought=False, function_call=None)]
    parts_2 = [NS(function_call=NS(id="call_x", name="web_search", args={"query": "news"}), thought_signature=b"sig", text=None)] if with_call else []
    meta = NS(prompt_token_count=140, candidates_token_count=20, thoughts_token_count=5, cached_content_token_count=40)
    chunks = [NS(candidates=[NS(content=NS(parts=parts_1))], usage_metadata=None),
              NS(candidates=[NS(content=NS(parts=parts_2))], usage_metadata=meta)]

    async def generate_content_stream(**kw):
        seen.append(kw)
        return Stream(chunks)

    client = NS(aio=NS(models=NS(generate_content_stream=generate_content_stream)))
    return GeminiAdapter(api_key="k", model="gemini-3.8-flash", client=client), seen


FACTORIES = {"anthropic": anthropic_adapter, "openai": openai_adapter, "groq": groq_adapter, "gemini": gemini_adapter}


# --- the same neutral stream from every vendor ------------------------------------------------------------------

@pytest.mark.parametrize("vendor", sorted(FACTORIES))
async def test_every_adapter_yields_the_same_neutral_events_and_reports_usage_once(vendor):
    adapter, seen = FACTORIES[vendor]()
    sink = Sink()
    events = await collect(adapter.generate_with_tools(MESSAGES, [SEARCH], "auto", {"_usage": sink}))
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Let me check."
    (call,) = [e for e in events if isinstance(e, ToolCall)]
    assert (call.id, call.name, call.args) == ("call_x", "web_search", {"query": "news"})
    assert isinstance(events[-1], Done) and events[-1].stop == "tool_use"
    assert [type(e) for e in events].index(ToolCall) > max(i for i, e in enumerate(events) if isinstance(e, TextDelta))  # text first, then calls
    assert len(sink.calls) == 1                                  # one provider call = one usage record
    u = sink.calls[0]
    assert u["input_tokens"] == (150 if vendor == "anthropic" else 140) and u["output_tokens"] is not None
    assert events[-1].usage.input_tokens == u["input_tokens"] and events[-1].usage.cached_tokens == 40
    assert len(seen) == 1


@pytest.mark.parametrize("vendor", sorted(FACTORIES))
async def test_a_plain_answer_has_no_calls_and_ends_with_stop_end(vendor):
    factory = {"anthropic": lambda: anthropic_adapter("end_turn", with_call=False),
               "openai": lambda: openai_adapter(openai_like_chunks(with_call=False)),
               "groq": lambda: groq_adapter(openai_like_chunks(with_call=False)),
               "gemini": lambda: gemini_adapter(with_call=False)}[vendor]
    adapter, _ = factory()
    events = await collect(adapter.generate_with_tools(MESSAGES, [SEARCH], "auto", {}))
    assert not [e for e in events if isinstance(e, ToolCall)]
    assert isinstance(events[-1], Done) and events[-1].stop == "end" and isinstance(events[-1].usage, Usage)


# --- native request format --------------------------------------------------------------------------------------

async def test_anthropic_request_has_tools_choice_cache_breakpoints_and_no_thinking():
    adapter, seen = anthropic_adapter()
    adapter.parallel_tools = False
    adapter.think_spec = NS(kind="budget", budget_tokens=4096)
    history = MESSAGES + [assistant_turn("", [EXPECTED_CALL]), tool_turn(EXPECTED_CALL, "result")]
    await collect(adapter.generate_with_tools(history, [SEARCH], {"name": "web_search"}, {"think": True}))
    (kw,) = seen
    assert kw["tools"][0]["name"] == "web_search" and kw["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert kw["tool_choice"] == {"type": "tool", "name": "web_search", "disable_parallel_tool_use": True}
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"} and "thinking" not in kw and kw["stream"] is True
    assert kw["messages"][-1]["content"][0]["type"] == "tool_result" and kw["messages"][-1]["content"][0]["cache_control"]


async def test_openai_request_has_tools_choice_and_parallel_flag():
    adapter, seen = openai_adapter()
    adapter.parallel_tools = True
    await collect(adapter.generate_with_tools(MESSAGES + [assistant_turn("", [EXPECTED_CALL]), tool_turn(EXPECTED_CALL, "r")], [SEARCH], "none", {}))
    (kw,) = seen
    assert kw["tools"][0]["function"]["name"] == "web_search" and kw["tool_choice"] == "none" and kw["parallel_tool_calls"] is True
    assert kw["messages"][-1] == {"role": "tool", "tool_call_id": "call_x", "content": "r"} and kw["stream_options"] == {"include_usage": True}


async def test_groq_gpt_oss_is_sequential_and_a_final_answer_call_leaves_the_tools_out():
    adapter, seen = groq_adapter()
    assert adapter.parallel_tools is False
    await collect(adapter.generate_with_tools(MESSAGES, [SEARCH], "auto", {}))
    await collect(adapter.generate_with_tools(MESSAGES + [assistant_turn("", [EXPECTED_CALL]), tool_turn(EXPECTED_CALL, "r")], [SEARCH], "none", {}))
    first, last = seen
    assert first["parallel_tool_calls"] is False and first["tool_choice"] == "auto" and first["tools"][0]["function"]["name"] == "web_search"
    assert "tools" not in last and "tool_choice" not in last and last["messages"][-1]["role"] == "tool"   # no tool_choice=none crash


async def test_gemini_request_has_function_declarations_and_config():
    adapter, seen = gemini_adapter()
    await collect(adapter.generate_with_tools(MESSAGES, [SEARCH], "required", {}))
    (kw,) = seen
    cfg = kw["config"]
    assert cfg.tools[0].function_declarations[0].name == "web_search"
    assert cfg.tool_config.function_calling_config.mode.value == "ANY" and cfg.system_instruction == "sys"
    assert cfg.automatic_function_calling.disable is True


async def test_gemini_call_keeps_its_signature_for_the_way_back():
    adapter, _ = gemini_adapter()
    events = await collect(adapter.generate_with_tools(MESSAGES, [SEARCH], "auto", {}))
    (call,) = [e for e in events if isinstance(e, ToolCall)]
    assert call.meta["thought_signature"] == b"sig"


async def test_cut_off_text_answer_gets_the_notice_but_a_cut_off_call_does_not():
    adapter, _ = openai_adapter(openai_like_chunks(with_call=False)[:-2] + [
        NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="length")])])
    events = await collect(adapter.generate_with_tools(MESSAGES, [SEARCH], "auto", {}))
    assert events[-2] == TextDelta(TRUNCATION_NOTICE) and events[-1].stop == "length"
