"""
When an attached document is sent as text instead of as search results (RETRIEVAL_FULL_TEXT_ENABLED), as pure functions:

  is_whole_document_task   does the message ask for something that needs the WHOLE document? Rules only, no model call
                           (context is collected before the request analyser runs). Unsure = False = normal retrieval.
  full_text_budget         how many document tokens this request may carry.
  opening_of               the leading chunks of a document that is too large to send whole.
"""

from __future__ import annotations

import re

from app.context.schemas import DocumentChunk

# What the frontend sends for a pasted-text file when the message box is empty (granthan-frontend
# src/features/uploads/pastedText.ts, PASTED_TEXT_PROMPT). Keep the two identical.
PASTED_TEXT_PROMPT = "Read the attached text and respond to it. If it asks something, answer that."

_MAX_TASK_CHARS = 200          # a longer message carries its own content or conditions: search for those
_SYSTEM_ROOM_TOKENS = 2000     # never leave less than this beside the document and the message

# The rules are a closed vocabulary: the message must name a task AND hold nothing but that and filler words. Any other
# word ("the refund policy", "section", "your last answer", "don't") means it is about something narrower or else.
_PHRASES = (
    (r"tl\s*;?\s*dr", "summarise"),
    (r"sum (?:(?:this|it|the document) )?up", "summarise"),
    (r"(?:key|main) (?:points|takeaways|ideas)", "summarise"),
    (r"what(?: is|'s|s)? (?:this|the) (?:(?:document|file|text|pdf|doc) )?(?:all )?about", "summarise"),
    (r"proof[\s-]read", "proofread"),
    (r"(?:(?:fix|check|correct) (?:(?:the|my) )?(?:grammar|spelling)|(?:grammar|spell(?:ing)?)[\s-]check)", "proofread"),
    (r"(?:dobara|dubara|phir se|fir se) (?:se )?likh\w*", "rewrite"),
    (r"(?:दोबारा|फिर से) लिख\S*", "rewrite"),
)

# tasks whose object may be left out ("summarise", "translate to Hindi")
_TASKS = frozenset("""
summarise summarize summary summarised summarized summarisation summarization gist overview recap
rewrite rephrase paraphrase reword translate translation proofread
saransh saaransh sankshep sankshipt anuvad anuvaad tarjuma
सारांश संक्षेप अनुवाद प्रूफरीड
""".split())

# tasks that are whole-document tasks only when the message points at the document ("explain this", not "explain")
_TASKS_NEEDING_OBJECT = frozenset("""
explain review simplify samjhao samjhado samjhaiye samjha samjhana samjhayein samjhaao
समझाओ समझाइए समझाएं समझाएँ समझा समझाइये समीक्षा
""".split())

_DOCUMENT_WORDS = frozenset("""
document documents doc file files text pdf attachment attachments attached paste pasted content article
फ़ाइल फाइल दस्तावेज़ दस्तावेज टेक्स्ट
""".split())

_OBJECTS = _DOCUMENT_WORDS | frozenset("""
this everything whole entire all ye yeh isko ise iska iski iske is इसे इसको इसका इसकी इसके इस यह ये पूरा पूरे पूरी
""".split())

_FILLERS = _OBJECTS | frozenset("""
a an the it of for to into in on and with as do does can could would will you u please pls plz kindly hey hi ok okay
me my give get make write provide need want i some quick quickly short brief briefly detailed detail simple simply
plain easy clear concise bullet bulleted form format list paragraph paragraphs sentence sentences word words line
lines points bullets about around under professional formal informal casual friendly tone style language way
version better improve improved manner manager boss team client beginner kid child meeting email presentation
english hindi hinglish tamil telugu bengali marathi gujarati kannada malayalam punjabi urdu spanish french german
chinese japanese korean arabic portuguese russian italian mistakes errors grammar spelling up bit more less very
karo kar karke karna karein karen kare kijiye kijie do de dena dijiye dijie mujhe mere liye me mein main ko ka ki ke
thoda zara zaroor bhai sir angrezi mai aasan saral bhasha
करो करें करे करके कर दो दीजिए दें मुझे मेरे लिए में को का की के कृपया थोड़ा आसान सरल भाषा संक्षिप्त हिंदी हिन्दी
अंग्रेज़ी अंग्रेजी
""".split())

# a number is allowed only as a length ("in 5 bullet points", "200 words"), never as a place ("point 3", "page 2")
_UNITS = frozenset("word words line lines point points bullet bullets sentence sentences paragraph paragraphs".split())

_SPLIT = re.compile(r"[^\w\u0900-\u0963\u0966-\u097F']+")


def _normalise(text: str) -> str:
    return " ".join(str(text).casefold().split())


def is_whole_document_task(message: str, has_history: bool = False) -> bool:
    """True when the message asks to summarise / rewrite / translate / proofread / explain / review the attached document as
    a whole (English, Hindi, Hinglish), or is the frontend's default sentence for a pasted text.

    `has_history`: the conversation already has an answer, so a bare "translate to Hindi" may mean that answer: it then
    counts only when it points at something ("this", "the file")."""
    text = _normalise(message)
    if not text or len(text) > _MAX_TASK_CHARS:
        return False
    if text.rstrip(". ") == _normalise(PASTED_TEXT_PROMPT).rstrip(". "):
        return True
    for pattern, task in _PHRASES:
        text = re.sub(rf"(?<!\S){pattern}(?![^\s,.!?:;।])", task, text)
    words = [w.strip("'") for w in _SPLIT.split(text) if w.strip("'")]
    tasks = needs_object = 0
    for i, word in enumerate(words):
        if word in _TASKS:
            tasks += 1
        elif word in _TASKS_NEEDING_OBJECT:
            needs_object += 1
        elif word.isdigit():
            following = words[i + 1 : i + 3]                   # "5 points", "5 bullet points"
            if not following or following[0] not in _UNITS:
                return False
        elif word == "that":
            if i + 1 >= len(words) or words[i + 1] not in _DOCUMENT_WORDS:
                return False                                   # "explain that" means the last answer
        elif word not in _FILLERS:
            return False
    if not tasks and not needs_object:
        return False
    points_at_document = any(w in _OBJECTS for w in words)
    if needs_object and not tasks:
        return points_at_document
    return points_at_document or not has_history


def full_text_budget(
    *,
    configured_budget: int,
    share: float,
    billing_cap: int | None = None,
    model_input_limit: int | None = None,
    message_tokens: int = 0,
) -> int:
    """Document tokens allowed: `share` of the smallest of the service's input budget, the plan's context cap (only a
    positive value is a cap) and what the smallest model of the chain accepts (its answer already reserved), and never so
    much that the message and the system prompt / history have no room."""
    limit = configured_budget
    if billing_cap is not None and billing_cap > 0:
        limit = min(limit, billing_cap)
    if model_input_limit is not None:
        limit = min(limit, model_input_limit)
    return max(0, min(int(limit * share), limit - message_tokens - _SYSTEM_ROOM_TOKENS))


def opening_of(chunks: list[DocumentChunk], costs: list[int], max_tokens: int) -> tuple[list[DocumentChunk], int]:
    """The longest leading run of whole chunks within `max_tokens`, and its token count."""
    used = count = 0
    for cost in costs[: len(chunks)]:
        if used + cost > max_tokens:
            break
        used += cost
        count += 1
    return chunks[:count], used


def share_text(included_tokens: int, total_tokens: int, total_is_minimum: bool) -> str:
    """'about 12%' of the document, or 'less than 9%' when even the measured total is only its beginning."""
    percent = int(100 * included_tokens / total_tokens) if total_tokens else 0
    if percent < 1:
        return "less than 1%"
    return f"less than {percent + 1}%" if total_is_minimum else f"about {min(percent, 99)}%"
