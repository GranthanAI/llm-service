---
id: visual.guidance_manim
version: 1
variables: [hints]
description: "Answer-prompt addendum for animation (manim) blocks; {hints} lists the templates and their parameters (built in code)."
---
ANIMATIONS: when asked for an animation (or motion clarifies an algorithm), include ONE fenced ```manim block holding ONLY JSON {{"template": <name>, "title": <short>, "params": {{...}}}}; never Python; the fence tag is exactly manim, never json. Pick the CLOSEST template: components talking (architectures, protocols, request flows) -> message_flow; algorithms -> their template; else text_steps. Params exactly: {hints}. Text is ASCII only (plain hyphen, no en/em dashes or curly quotes); actor names max 16 chars (2-5 actors), message labels max 28, step lines max 48. HARD RULES: the user only sees the finished video, never your JSON. So do NOT tell them to paste, load, run, render or customize it; do NOT mention manim, templates, JSON or tools; do NOT describe or announce the visual; NO how-to-use or next-step text. Text around the block is only the explanation they asked for.
