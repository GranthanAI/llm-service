"""R2 B1: every translator round-trips ToolSpec -> vendor definition, a vendor tool call -> ToolCall, and a ToolOutcome ->
the vendor's tool result, ids included. Pure conversion: no model, no network."""

import json
from types import SimpleNamespace as NS

from app.agent.tool_call import ToolCall, ToolSpec, assistant_turn, tool_turn
from app.providers.tool_formats import error_prefixed, parse_json_args
from app.providers.tool_formats.anthropic import (
    ToolUseAssembler,
    messages_to_anthropic,
    parse_content,
    tool_choice_to_anthropic,
    tools_to_anthropic,
)
from app.providers.tool_formats.gemini import (
    SKIP_SIGNATURE,
    messages_to_gemini,
    parse_parts,
    tool_config_to_gemini,
    tools_to_gemini,
)
from app.providers.tool_formats.groq import messages_to_groq, tool_choice_to_groq, tools_to_groq
from app.providers.tool_formats.openai import (
    ToolCallAccumulator,
    messages_to_openai,
    parse_tool_calls,
    tool_choice_to_openai,
    tools_to_openai,
)

SPEC = ToolSpec("github__get_file_contents", "Read a file", {
    "type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}, "path": {"type": "string"}},
    "required": ["owner", "repo", "path"]})
SPEC2 = ToolSpec("web_search", "Search the web", {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
CALL = ToolCall("call_1", "github__get_file_contents", {"owner": "O", "repo": "r", "path": "a/b.yaml"})
CONVO = [
    {"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
    assistant_turn("Let me look.", [CALL, ToolCall("call_2", "web_search", {"query": "x"})]),
    tool_turn(CALL, "file text"), tool_turn(ToolCall("call_2", "web_search"), "boom", is_error=True),
]


def test_json_args_helpers():
    assert parse_json_args('{"a": 1}') == ({"a": 1}, None)
    assert parse_json_args("") == ({}, None) and parse_json_args({"a": 2}) == ({"a": 2}, None)
    assert parse_json_args("{nope")[1] is not None and parse_json_args("[1]")[1] is not None
    assert error_prefixed("bad", True) == "Error: bad" and error_prefixed("error: x", True) == "error: x"
    assert error_prefixed("fine", False) == "fine"


# --- OpenAI -------------------------------------------------------------------------------------------------

def test_openai_tools_choice_and_messages_round_trip():
    (tool,) = tools_to_openai([SPEC])
    assert tool == {"type": "function", "function": {"name": SPEC.name, "description": "Read a file", "parameters": SPEC.parameters}}
    assert tool_choice_to_openai("auto") == "auto" and tool_choice_to_openai("none") == "none"
    assert tool_choice_to_openai("required") == "required"
    assert tool_choice_to_openai({"name": "web_search"}) == {"type": "function", "function": {"name": "web_search"}}
    msgs = messages_to_openai(CONVO)
    assistant = msgs[2]
    assert assistant["content"] == "Let me look." and [c["id"] for c in assistant["tool_calls"]] == ["call_1", "call_2"]
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == CALL.args
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_1", "content": "file text"}
    assert msgs[4] == {"role": "tool", "tool_call_id": "call_2", "content": "Error: boom"}       # no error flag in this format
    # the model's tool-call answer comes back as the same ToolCall (id, name, args)
    back = parse_tool_calls(assistant["tool_calls"])
    assert [(c.id, c.name, c.args) for c in back] == [("call_1", CALL.name, CALL.args), ("call_2", "web_search", {"query": "x"})]


def test_openai_streamed_fragments_assemble_into_calls_and_bad_json_is_flagged():
    acc = ToolCallAccumulator()
    frag = lambda i, id=None, name=None, args=None: NS(index=i, id=id, function=NS(name=name, arguments=args))   # noqa: E731
    acc.add([frag(0, "call_a", "web_search", '{"que')])
    acc.add([frag(0, None, None, 'ry": "q"}'), frag(1, "call_b", "web_search", "{broken")])
    a, b = acc.finish()
    assert (a.id, a.name, a.args) == ("call_a", "web_search", {"query": "q"})
    assert b.args == {} and b.meta["args_error"]


# --- Groq (OpenAI format) -----------------------------------------------------------------------------------

def test_groq_uses_the_openai_format():
    assert tools_to_groq([SPEC, SPEC2]) == tools_to_openai([SPEC, SPEC2])
    assert tool_choice_to_groq({"name": "x"}) == tool_choice_to_openai({"name": "x"})
    assert messages_to_groq(CONVO) == messages_to_openai(CONVO)


# --- Anthropic ----------------------------------------------------------------------------------------------

def test_anthropic_tools_carry_a_cache_breakpoint_on_the_last_one_only():
    tools = tools_to_anthropic([SPEC, SPEC2])
    assert tools[0] == {"name": SPEC.name, "description": "Read a file", "input_schema": SPEC.parameters}
    assert tools[1]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in tools[0]
    assert "cache_control" not in tools_to_anthropic([SPEC], cache=False)[0]
    assert tools_to_anthropic([]) == []


def test_anthropic_tool_choice_and_parallel_switch():
    assert tool_choice_to_anthropic("auto") == {"type": "auto"}
    assert tool_choice_to_anthropic("auto", parallel=False) == {"type": "auto", "disable_parallel_tool_use": True}
    assert tool_choice_to_anthropic("none", parallel=False) == {"type": "none"}
    assert tool_choice_to_anthropic("required") == {"type": "any"}
    assert tool_choice_to_anthropic({"name": "web_search"}) == {"type": "tool", "name": "web_search"}


def test_anthropic_messages_use_tool_use_and_tool_result_blocks_with_ids():
    system, msgs = messages_to_anthropic(CONVO)
    assert system == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    use = msgs[1]["content"]
    assert use[0] == {"type": "text", "text": "Let me look."}
    assert [(b["type"], b["id"], b["name"], b["input"]) for b in use[1:]] == [
        ("tool_use", "call_1", CALL.name, CALL.args), ("tool_use", "call_2", "web_search", {"query": "x"})]
    results = msgs[2]["content"]                        # both results in ONE user message, tool_result blocks
    assert [(b["type"], b["tool_use_id"]) for b in results] == [("tool_result", "call_1"), ("tool_result", "call_2")]
    assert "is_error" not in results[0] and results[1]["is_error"] is True
    # a vendor message parses back to the same calls
    text, calls = parse_content([NS(type="text", text="Let me look."), *[NS(type="tool_use", id=b["id"], name=b["name"], input=b["input"]) for b in use[1:]]])
    assert text == "Let me look." and [(c.id, c.name, c.args) for c in calls] == [("call_1", CALL.name, CALL.args), ("call_2", "web_search", {"query": "x"})]


def test_anthropic_tail_breakpoint_only_when_asked():
    _, plain = messages_to_anthropic(CONVO)
    assert "cache_control" not in plain[-1]["content"][-1]
    _, cached = messages_to_anthropic(CONVO, cache_tail=True)
    assert cached[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert messages_to_anthropic([{"role": "system", "content": "s"}], cache_system=False)[0] == "s"


def test_anthropic_streamed_tool_use_assembles_from_json_deltas():
    asm = ToolUseAssembler()
    asm.feed(NS(type="content_block_start", index=0, content_block=NS(type="text")))
    asm.feed(NS(type="content_block_start", index=1, content_block=NS(type="tool_use", id="toolu_1", name="web_search")))
    asm.feed(NS(type="content_block_delta", index=1, delta=NS(type="input_json_delta", partial_json='{"query": ')))
    asm.feed(NS(type="content_block_delta", index=1, delta=NS(type="input_json_delta", partial_json='"abc"}')))
    assert asm.finish() == []                                   # not complete until its block stops
    asm.feed(NS(type="content_block_stop", index=1))
    (call,) = asm.finish()
    assert (call.id, call.name, call.args) == ("toolu_1", "web_search", {"query": "abc"})


# --- Gemini -------------------------------------------------------------------------------------------------

def test_gemini_declarations_and_tool_config():
    (tool,) = tools_to_gemini([SPEC, SPEC2])
    decls = tool.function_declarations
    assert [d.name for d in decls] == [SPEC.name, "web_search"] and decls[0].parameters_json_schema == SPEC.parameters
    assert tools_to_gemini([]) == []
    cfg = lambda c: tool_config_to_gemini(c).function_calling_config   # noqa: E731
    assert cfg("auto").mode.value == "AUTO" and cfg("none").mode.value == "NONE" and cfg("required").mode.value == "ANY"
    forced = cfg({"name": "web_search"})
    assert forced.mode.value == "ANY" and forced.allowed_function_names == ["web_search"]


def test_gemini_function_call_and_response_parts_keep_ids_and_signatures():
    sig = b"sig-bytes"
    call = ToolCall("fc_9", "web_search", {"query": "x"}, meta={"thought_signature": sig})
    system, contents = messages_to_gemini([
        {"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
        assistant_turn("hmm", [call]), tool_turn(call, "found it"), tool_turn(ToolCall("fc_10", "web_search"), "bad", is_error=True),
    ])
    assert system == "sys" and [c.role for c in contents] == ["user", "model", "user"]
    fc = contents[1].parts[1]
    assert fc.function_call.name == "web_search" and fc.function_call.id == "fc_9" and fc.thought_signature == sig
    responses = [p.function_response for p in contents[2].parts]
    assert [(r.name, r.id, r.response) for r in responses] == [
        ("web_search", "fc_9", {"output": "found it"}), ("web_search", "fc_10", {"error": "bad"})]


def test_gemini_parse_parts_and_ids_made_up_when_the_vendor_sends_none():
    parts = [NS(text="thinking...", thought=True, function_call=None), NS(text="Hello", thought=False, function_call=None),
             NS(function_call=NS(id=None, name="web_search", args={"query": "q"}), thought_signature=b"s", text=None)]
    text, (call,) = parse_parts(parts)
    assert text == "Hello" and call.name == "web_search" and call.args == {"query": "q"}
    assert call.id.startswith("call_") and call.meta["synth_id"] and call.meta["thought_signature"] == b"s"
    # a made-up id is not sent back (the API never issued it)
    _, contents = messages_to_gemini([{"role": "user", "content": "q"}, assistant_turn("", [call]), tool_turn(call, "r")])
    assert contents[1].parts[0].function_call.id is None and contents[2].parts[0].function_response.id is None


def test_gemini_3_gets_a_placeholder_signature_for_a_call_from_another_vendor():
    foreign = ToolCall("toolu_1", "web_search", {"query": "q"})
    _, plain = messages_to_gemini([{"role": "user", "content": "q"}, assistant_turn("", [foreign])])
    assert plain[1].parts[0].thought_signature is None
    _, gem3 = messages_to_gemini([{"role": "user", "content": "q"}, assistant_turn("", [foreign])], dummy_signature=True)
    assert gem3[1].parts[0].thought_signature == SKIP_SIGNATURE
