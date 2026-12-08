"""The last resort: when every tool model fails, the safety-net model (Gemini 3.1 Flash-Lite, the Free plan's) finishes the answer without
tools from what the turn already gathered. Fakes only: no vendor, no network."""

from app.agent.budgets import AgentBudgets
from app.agent.last_resort import plain_view
from app.agent.loop import AgentLoop
from app.agent.tool_call import TextDelta
from app.exceptions.provider import AllProvidersFailedError, ProviderError
from tests.agent.fakes import FakeToolset, Prompts, ScriptedModel, call, collect

MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]


class FakeNet:
    """The last-resort answerer: records what it was given and streams a fixed text."""

    def __init__(self, text=("from ", "the safety net"), fail: Exception | None = None):
        self.text, self.fail, self.seen = text, fail, []

    async def answer(self, messages, params):
        self.seen.append([dict(m) for m in messages])
        if self.fail:
            raise self.fail
        for t in self.text:
            yield t


def loop_of(model, toolset, net):
    return AgentLoop(model, toolset, Prompts(), AgentBudgets(), last_resort=net)


def test_plain_view_drops_tool_turns_keeps_results_and_adds_the_note_to_the_system_message():
    convo = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"},
             {"role": "assistant", "content": "looking", "tool_calls": [call("search")]},
             {"role": "tool", "tool_call_id": "c_search", "name": "search", "content": "found X", "is_error": False},
             {"role": "tool", "tool_call_id": "c_read", "name": "read", "content": "denied", "is_error": True}]
    out = plain_view(convo, "NOTE")
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]       # no tool role, neighbours merged
    assert out[0]["content"] == "sys\n\nNOTE"
    assert "[Result of search]\nfound X" in out[3]["content"] and "[Result of read (failed)]\ndenied" in out[3]["content"]
    assert all("tool_calls" not in m for m in out)


def test_plain_view_without_a_system_message_adds_one():
    out = plain_view([{"role": "user", "content": "q"}], "NOTE")
    assert out[0] == {"role": "system", "content": "NOTE"} and out[1]["role"] == "user"


async def test_every_tool_model_failing_after_a_search_is_finished_by_the_safety_net_with_the_result_in_hand():
    model = ScriptedModel([[TextDelta("Let me look. "), call("lookup")], AllProvidersFailedError("all down")])
    net, toolset = FakeNet(), FakeToolset({"lookup": lambda c: "the value is 42"})
    loop = loop_of(model, toolset, net)
    text = "".join(await collect(loop.run(MESSAGES)))
    assert text == "Let me look. \n\nfrom the safety net"
    assert loop.stop_reason == "last_resort" and loop.tools_used == ["lookup"] and len(net.seen) == 1
    # the loop hands over the conversation it kept, results included (SafetyNetAnswer flattens it: see plain_view and the pipeline test)
    assert any(m["role"] == "tool" and "the value is 42" in m["content"] for m in net.seen[0])


async def test_a_failure_on_the_very_first_step_also_goes_to_the_safety_net():
    loop = loop_of(ScriptedModel([AllProvidersFailedError("all down")]), FakeToolset({"lookup": lambda c: "x"}), FakeNet())
    assert "".join(await collect(loop.run(MESSAGES))) == "from the safety net" and loop.tools_used == []


async def test_without_a_safety_net_the_failure_is_raised_as_before():
    loop = loop_of(ScriptedModel([AllProvidersFailedError("all down")]), FakeToolset({"lookup": lambda c: "x"}), None)
    try:
        await collect(loop.run(MESSAGES))
    except AllProvidersFailedError:
        return
    raise AssertionError("expected AllProvidersFailedError")


async def test_when_the_safety_net_fails_too_the_error_is_raised():
    loop = loop_of(ScriptedModel([AllProvidersFailedError("all down")]), FakeToolset({"lookup": lambda c: "x"}),
                   FakeNet(fail=ProviderError("net down", provider="gemini")))
    try:
        await collect(loop.run(MESSAGES))
    except ProviderError:
        return
    raise AssertionError("expected the safety net's error")


async def test_only_last_resort_skips_the_tool_models_entirely():
    model = ScriptedModel([[TextDelta("never")]])
    net = FakeNet()
    loop = AgentLoop(model, FakeToolset({"lookup": lambda c: "x"}), Prompts(), AgentBudgets(), last_resort=net, only_last_resort=True)
    assert "".join(await collect(loop.run(MESSAGES))) == "from the safety net"
    assert model.requests == [] and loop.stop_reason == "last_resort"
