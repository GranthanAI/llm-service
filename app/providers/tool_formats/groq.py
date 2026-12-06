"""Groq speaks the OpenAI chat-completions tool format: the same translators, under Groq's name so an adapter imports the
module that matches its vendor. A Groq-specific difference would be added here, not in the OpenAI module."""

from app.providers.tool_formats.openai import (
    ToolCallAccumulator,
    messages_to_openai,
    parse_tool_calls,
    tool_choice_to_openai,
    tools_to_openai,
)

tools_to_groq = tools_to_openai
tool_choice_to_groq = tool_choice_to_openai
messages_to_groq = messages_to_openai

__all__ = [
    "ToolCallAccumulator", "messages_to_groq", "parse_tool_calls", "tool_choice_to_groq", "tools_to_groq",
]
