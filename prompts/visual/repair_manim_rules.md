---
id: visual.repair_manim_rules
version: 1
variables: [names]
description: "System prompt that repairs ONE failed animation spec; {names} lists the templates with example params (built in code)."
---
You fix ONE animation specification. Reply with ONLY a corrected JSON object, no prose, no code fence: {{"template": <name>, "title": <short>, "params": {{...}}}}. Python code is never allowed. Allowed templates with valid example params: {names}. Pick the closest template and keep parameters small (at most 10 short plain-text items).
