"""
User generation preferences (answer length, tone, language, personal instructions,
citations), as carried on chat.message.created by Conversation Service (the owner).

They only shape HOW an answer is written. They are rendered into a delimited block of
the system prompt AFTER the base system instructions, and the block itself states that
it cannot override those instructions, safety rules, tool permissions or access
controls. Authorization never depends on this text: tools, documents and memory are
enforced in code before generation.
"""

from typing import Literal

from pydantic import BaseModel

from app.prompts.repository import render_prompt

PERSONAL_INSTRUCTIONS_MAX = 1000

AnswerLength = Literal["concise", "balanced", "detailed"]
Tone = Literal["professional", "friendly", "simple"]
Citations = Literal["show", "hide"]


class GenerationPreferences(BaseModel):
    answer_length: AnswerLength = "balanced"
    tone: Tone = "professional"
    language: str = "auto"
    language_name: str = ""
    personal_instructions: str = ""
    citations: Citations = "show"
    # Not a prompt setting: whether to publish follow-up questions after the answer (chat.response.suggestions).
    suggest_followups: bool = True

    @property
    def is_default(self) -> bool:
        return self == GenerationPreferences()


def normalize_preferences(raw: dict | None) -> GenerationPreferences:
    """Field-by-field: an unknown/invalid value falls back to its default instead of
    failing the request (a bad preference must never block an answer)."""
    if not raw:
        return GenerationPreferences()
    valid: dict = {}
    for field in GenerationPreferences.model_fields:
        value = raw.get(field)
        if value is None:
            continue
        if field == "personal_instructions" and isinstance(value, str):
            value = value.strip()[:PERSONAL_INSTRUCTIONS_MAX]
        if field in ("language", "language_name") and isinstance(value, str):
            value = value.strip()[:64]
        try:
            GenerationPreferences.model_validate({field: value})
        except Exception:
            continue
        valid[field] = value
    return GenerationPreferences.model_validate(valid)


def language_rule(prefs: GenerationPreferences) -> str | None:
    """The language instruction, or None for Auto (answer in the language of the message)."""
    if not prefs.language or prefs.language == "auto":
        return None
    if prefs.language == "hinglish":
        return render_prompt("language.rule_hinglish") + " " + render_prompt("language.hinglish_rules")
    return render_prompt("language.rule_named", name=prefs.language_name or prefs.language)


def language_reminder(prefs: GenerationPreferences) -> str | None:
    """A short reminder placed right before the user's message. Retrieved passages and search results
    are often in another language or script and can otherwise pull the answer away from the preference."""
    if not prefs.language or prefs.language == "auto":
        return None
    if prefs.language == "hinglish":
        return render_prompt("language.reminder_hinglish")
    return render_prompt("language.reminder_named", name=prefs.language_name or prefs.language)


def format_preferences_block(prefs: GenerationPreferences) -> str:
    """The system-prompt block. Empty string when everything is at its default and there
    are no personal instructions (no change to the prompt at all)."""
    if prefs.is_default:
        return ""
    lines = [
        render_prompt("sections.preferences_header"),
        f"- Length: {render_prompt('sections.preference_length_' + prefs.answer_length)}",
        f"- Tone: {render_prompt('sections.preference_tone_' + prefs.tone)}",
    ]
    rule = language_rule(prefs)
    if rule:
        lines.append(f"- Language: {rule}")
    else:
        lines.append("- Language: " + render_prompt("language.rule_auto"))
    if prefs.citations == "hide":
        lines.append("- Sources: " + render_prompt("sections.preference_citations_hide"))
    if prefs.personal_instructions:
        lines.append("- " + render_prompt("sections.preference_personal_instructions"))
        lines.append("<personal_instructions>")
        lines.append(prefs.personal_instructions.replace("</personal_instructions>", ""))
        lines.append("</personal_instructions>")
    return "\n".join(lines)


def format_custom_mode_block(snapshot) -> str:
    """The user's custom-mode instructions as a delimited, explicitly SUBORDINATE block of the system prompt
    (after the shared contract, safety and mode instructions). It is user-provided configuration, not privileged
    policy: it shapes focus, style and format, and cannot change safety rules, tool permissions or access
    controls. Empty string when no custom mode is active."""
    if snapshot is None:
        return ""
    name = " ".join("".join(ch for ch in snapshot.name if ch.isprintable()).split())[:120]
    instructions = snapshot.instructions.replace("</custom_mode_instructions>", "").replace("<custom_mode_instructions>", "")
    return "\n".join([
        render_prompt("sections.custom_mode_intro", name=name),
        "<custom_mode_instructions>",
        instructions,
        "</custom_mode_instructions>",
    ])
