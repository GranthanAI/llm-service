"""Short prompt addendum that teaches the model when and how to emit visual blocks. Empty (zero tokens) when the feature is
off for the active mode. Kept to a few hundred tokens: the account is token-per-minute limited."""

from app.config.settings import LLMServiceConfig
from app.prompts.repository import render_prompt
from app.visualization.manim_templates import TEMPLATES

_HINTS = {
    "binary_search": '{"array":[sorted ints],"target":int}',
    "sorting": '{"algorithm":"bubble|insertion|selection","array":[ints 1-99, max 10]}',
    "recursion_stack": '{"function":"factorial|fibonacci","n":1-6}',
    "graph_traversal": '{"algorithm":"bfs|dfs","nodes":["A","B"],"edges":[["A","B"]],"start":"A"}',
    "message_flow": '{"actors":["Client","Server"],"messages":[{"from":"Client","to":"Server","label":"request"}]}',
    "state_machine": '{"states":["Idle","Run"],"transitions":[{"from":"Idle","to":"Run","label":"start"}],"path":["Idle","Run"]}',
    "text_steps": '{"steps":["line 1","line 2"]}',
}


def _manim() -> str:
    hints = "; ".join(f"{name} params {_HINTS[name]}" for name in TEMPLATES if name in _HINTS)
    return render_prompt("visual.guidance_manim", hints=hints)


def visualization_guidance(config: LLMServiceConfig, mode: str, requested: bool = False) -> str:
    """`requested` is the user's per-message opt-in: it offers the visual blocks in every mode (the mode list only
    decides what is offered by default) and tells the model the user wants one when it helps. The feature flags still apply."""
    if not config.visualization_enabled or (not requested and str(mode).lower() not in config.visualization_mode_list):
        return ""
    text = render_prompt("visual.guidance_mermaid") if config.mermaid_enabled else ""
    if config.manim_enabled:
        text = (text or render_prompt("visual.guidance_visuals_optional")) + " " + _manim()
    return text + " " + render_prompt("visual.guidance_requested") if requested and text else text
