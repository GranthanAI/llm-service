"""gpt-oss on Groq can emit a native tool call from prompt text alone, even with no "tools" declared, which Groq then
rejects with 400. tool_choice="none" must be sent for every gpt-oss model call so this cannot happen. No network: the
Groq SDK client is replaced with a fake that only records kwargs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.request_analyzer.groq_client import GroqAnalysisClient


def _fake_client(content: str = '{"a": 1}'):
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5, total_tokens=10),
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=resp))))
    return client


async def test_gpt_oss_calls_set_tool_choice_none() -> None:
    client = _fake_client()
    c = GroqAnalysisClient(api_key="x", model="openai/gpt-oss-120b", client=client)
    await c.complete(messages=[{"role": "user", "content": "hi"}])
    kwargs = client.chat.completions.create.await_args.kwargs
    assert kwargs["tool_choice"] == "none"
    assert kwargs["reasoning_effort"] == "low"


async def test_non_gpt_oss_models_do_not_get_the_param() -> None:
    client = _fake_client()
    c = GroqAnalysisClient(api_key="x", model="qwen/qwen3.8-27b", client=client)
    await c.complete(messages=[{"role": "user", "content": "hi"}])
    kwargs = client.chat.completions.create.await_args.kwargs
    assert "tool_choice" not in kwargs and "reasoning_effort" not in kwargs
