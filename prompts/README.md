# Prompts

Every prompt text the llm-service sends to a model lives in this folder, one file per prompt. You can edit a prompt
here without touching any Python. The code reads them through one interface, `app/prompts/repository.py`
(`render_prompt("<id>", **variables)`), and checks the whole folder when the service starts: a broken or missing prompt
stops the start with a list of the problems instead of failing on the first chat message.

## Folder map

```
prompts/
  README.md            this file
  analyzer/            request analyzer (planner) prompts                  .md
  agent/               the answering model's tools: when to use them, connected apps, refusals     .md
  connectors/          connected apps: follow-up loop, trust header, pending action   .md
  retrieval/           document and web search: query rewriting, passage header, coverage notes   .md
  followups/           follow-up question suggestions                      .yaml
  modes/               the instructions of each mode                       .yaml
  smart/               SmartGraph node prompts                             .yaml
  deep_research/       DeepResearchGraph node prompts                      .yaml
  sections/            parts of the answer prompt (headings, tool-result lines, preferences, ...)   .md and .yaml
  language/            language rules and reminders                        .md
  visual/              diagram / animation guidance and repair prompts     .md
  system/              shared contract, safety rules, Groq nudge, fallback contract   .md and .yaml
```

A prompt file sits directly in an area folder (`prompts/<area>/<file>`). Nothing else is read: this README and
files that are not `.md`, `.yaml` or `.yml` (such as `.gitkeep`) are ignored.

## File formats

### `.md`: a plain-text prompt with front matter

```
---
id: analyzer.no_memory
version: 1
variables: []
description: Analyzer text when there is no memory or history.
format: plain
---
No previous conversation context available.
```

| front matter key | meaning |
|---|---|
| `id` | required. `<area>.<file name without .md>`: it must match the path (`analyzer/no_memory.md` is `analyzer.no_memory`). Ids are unique. |
| `version` | required. A number you raise when you change the meaning of the prompt (see "Versions"). |
| `variables` | the names the body uses, e.g. `[today, count]`. Every declared name must be used in the body and every name used in the body must be declared, otherwise the service does not start. |
| `description` | required. One line: what the prompt is and when it is sent. |
| `format` | optional. `format` (default): the body is a Python `str.format` template, `{name}` is replaced by a variable and a literal brace is written `{{` or `}}`. `plain`: the body is sent exactly as written, braces included (use it for JSON examples); a `plain` prompt has no variables. |

The body is everything after the closing `---` line, exactly as written (blank lines, indentation and trailing spaces
are kept). Only the one final newline of the file is not part of the prompt. When a body ends with a newline of its own,
leave one blank line at the end of the file (`analyzer/system.md` does).

Rules for `format` bodies: use named variables only (`{name}`, not `{}` or `{0}`), and write every literal brace twice
(`{{"intent": "..."}}`). If you need many braces, make the prompt `format: plain` and pass the variable parts in from the code
instead, or ask for the split to be made.

### `.yaml`: the original mode / system / graph-node templates

These are the files that used to live in `app/prompts/` and keep their schema (`name`, `version`, `mode` or
`graph` + `node`, `engine`, `variables`, `system`, optional `user_template`). The id is `<area>.<file name without _vN>`
(`modes/default_v1.yaml` is `modes.default`). `{name}` placeholders are replaced and every other brace is left alone, so
JSON examples need no escaping. A placeholder that is not listed in `variables` is an error; a listed variable the text
does not use is only noted in the debug log (the mode files list the context sections the builder fills in).

## Adding or editing a prompt

* Edit: change the file, restart the service (or use hot reload, below). Check `git diff`: the text is what is sent.
* Add a new text the code will send: create `prompts/<area>/<name>.md` with the front matter above, add its id to
  `REQUIRED_PROMPT_IDS` in `app/prompts/repository.py`, call `render_prompt("<area>.<name>", var=value)` where it is used,
  and add a row to the tables below (a test checks that every id is listed here).
* Rename or delete a prompt: change the code first; a missing required prompt stops the service at startup.
* Never put a secret or user data in a prompt file. Variable values come from the code at run time.

### Versions

`version` is a label for you and for logs: raise it when the meaning of a prompt changes. Old versions are not kept side
by side; `git log -p prompts/<file>` is the history. (The YAML templates carry the same `version` field; `ComposedPrompt`
reports the version of the mode template it used.) Two files with the same id are an error, so a new version replaces the
old one rather than sitting next to it.

### Hot reload (development only)

Set `PROMPTS_HOT_RELOAD=true` and edited, added or removed prompt files are picked up on the next request without a
restart, including the mode templates. An edit that fails validation is rejected, logged, and the previous text stays in
use. The setting is ignored when `ENVIRONMENT=production`. `PROMPTS_DIR` points the service at another folder (default:
`prompts/` at the repository root, `/app/prompts` in the Docker image).

## What is not in this folder

Section labels that carry no instruction stay in the code (`## Knowledge Graph Relationships`, `Entities:`,
`## Current User Message`, `## Attached Document Notice`, `## Synthesized Evidence & Analysis`, `[more results omitted]`,
the `<connector_result ...>` wrapper and the cut / shortened notes inside it, the `- Length:` / `- Tone:` labels of the
preferences block, and the `Long-Term User Facts:` labels of the analyzer prompt). Two LangGraph nodes build their draft text
in code and send it to the answer model as evidence (`smart/nodes.py` generation, `deep_research/nodes.py`
generate_report); that text is a report skeleton filled with search results, not an instruction.

## Prompts

Variables of `.md` prompts are listed; for `.yaml` prompts open the file.

### `analyzer/`

Request analyzer (planner call): decides intent, mode and tools.

| id | file | variables | used by |
|---|---|---|---|
| `analyzer.connected_apps_header` | `analyzer/connected_apps_header.md` | none | request_analyzer/prompt_template.py (connected_apps_block) |
| `analyzer.connector_rules` | `analyzer/connector_rules.md` | none | same; passed to analyzer.system as connector_rules only when connected-app tools exist (code adds a leading newline) |
| `analyzer.no_graph` | `analyzer/no_graph.md` | none | same; value of formatted_graph when there is none |
| `analyzer.no_memory` | `analyzer/no_memory.md` | none | same; value of formatted_memory when there is none |
| `analyzer.no_retrieval` | `analyzer/no_retrieval.md` | none | same; value of formatted_retrieval when there is none |
| `analyzer.system_no_tools` | `analyzer/system_no_tools.md` | `formatted_memory`, `formatted_graph`, `formatted_retrieval`, `mode_hint` | request_analyzer/prompt_template.py (AnalysisPromptBuilder.build_prompt) when AGENT_TOOLS is on: the planner picks intent and mode, not tools |
| `analyzer.system` | `analyzer/system.md` | `formatted_memory`, `formatted_graph`, `formatted_retrieval`, `tools_json_schema`, `connected_apps`, `connector_rules`, `mode_hint` | request_analyzer/prompt_template.py (AnalysisPromptBuilder.build_prompt) |

### `connectors/`

Connected apps (GitHub, Notion, ...): follow-up loop, trust header, pending-action text.

| id | file | variables | used by |
|---|---|---|---|
| `connectors.action_pending` | `connectors/action_pending.md` | `summary` | prompts/builder.py (_format_tool_results) |
| `connectors.followup_system` | `connectors/followup_system.md` | none | tools/connector_loop.py (ConnectorFollowUp._decide) |
| `connectors.followup_user` | `connectors/followup_user.md` | `user_message`, `tools_json`, `gathered` | same |
| `connectors.result_header` | `connectors/result_header.md` | none | prompts/builder.py (_format_tool_results) |

### `retrieval/`

Document and web search: query rewriting, retrieved-passage header, coverage notes.

| id | file | variables | used by |
|---|---|---|---|
| `retrieval.query_rewrite_system` | `retrieval/query_rewrite_system.md` | none | context/retrieval_query.py (RetrievalQueryRewriter) |
| `retrieval.rewrite_user` | `retrieval/rewrite_user.md` | `conversation`, `message` | both query rewriters |
| `retrieval.section_header` | `retrieval/section_header.md` | none | prompts/builder.py (_format_retrieval) |
| `retrieval.weak_coverage_none` | `retrieval/weak_coverage_none.md` | none | prompts/builder.py (_format_retrieval), coverage NONE |
| `retrieval.weak_coverage_weak` | `retrieval/weak_coverage_weak.md` | none | prompts/builder.py (_format_retrieval), coverage WEAK |
| `retrieval.web_query_rewrite_system` | `retrieval/web_query_rewrite_system.md` | none | tools/query_rewrite.py (SearchQueryRewriter) |

### `sections/`

Parts of the answer prompt: context headings, tool-result lines, preferences, custom mode, compaction note. Also the original section partials (`*_section_v1.yaml`).

| id | file | variables | used by |
|---|---|---|---|
| `sections.anchors_header` | `sections/anchors_header.md` | none | prompts/builder.py (_format_anchors) |
| `sections.compaction_note_header` | `sections/compaction_note_header.md` | none | context_window/compaction.py (compact_history) |
| `sections.custom_mode_intro` | `sections/custom_mode_intro.md` | `name` | models/generation_preferences.py (format_custom_mode_block) |
| `sections.graph_section` | `sections/graph_section_v1.yaml` | see file | PromptRegistry section partial (registered; the builder writes this section in code) |
| `sections.history_header` | `sections/history_header.md` | none | prompts/builder.py (history section) |
| `sections.history_section` | `sections/history_section_v1.yaml` | see file | same |
| `sections.inherited_header` | `sections/inherited_header.md` | none | prompts/builder.py (_format_inherited) |
| `sections.long_term_memory_header` | `sections/long_term_memory_header.md` | none | prompts/builder.py (_format_memory_long_term) |
| `sections.memory_section` | `sections/memory_section_v1.yaml` | see file | same |
| `sections.preference_citations_hide` | `sections/preference_citations_hide.md` | none | same; only when the user hides citations |
| `sections.preference_length_balanced` | `sections/preference_length_balanced.md` | none | same |
| `sections.preference_length_concise` | `sections/preference_length_concise.md` | none | same; chosen by the user's answer length |
| `sections.preference_length_detailed` | `sections/preference_length_detailed.md` | none | same |
| `sections.preference_personal_instructions` | `sections/preference_personal_instructions.md` | none | same; only when the user wrote personal instructions |
| `sections.preference_tone_friendly` | `sections/preference_tone_friendly.md` | none | same |
| `sections.preference_tone_professional` | `sections/preference_tone_professional.md` | none | same; chosen by the user's tone |
| `sections.preference_tone_simple` | `sections/preference_tone_simple.md` | none | same |
| `sections.preferences_header` | `sections/preferences_header.md` | none | models/generation_preferences.py (format_preferences_block) |
| `sections.retrieval_section` | `sections/retrieval_section_v1.yaml` | see file | same |
| `sections.retrieved_history_header` | `sections/retrieved_history_header.md` | none | prompts/builder.py (_format_retrieved_history) |
| `sections.summary_header` | `sections/summary_header.md` | none | prompts/builder.py (_format_summary) |
| `sections.tool_failed` | `sections/tool_failed.md` | `tool_name`, `error` | same |
| `sections.tool_no_results` | `sections/tool_no_results.md` | `tool_name`, `note` | same |
| `sections.tool_results_found` | `sections/tool_results_found.md` | `tool_name`, `count`, `note` | same |
| `sections.tool_results_header` | `sections/tool_results_header.md` | `today` | prompts/builder.py (_format_tool_results) |
| `sections.tool_results_section` | `sections/tool_results_section_v1.yaml` | see file | same |
| `sections.tool_sources_missing` | `sections/tool_sources_missing.md` | `count` | same; becomes {note} of the two lines above |

### `language/`

Language rules and reminders (Hinglish and named languages).

| id | file | variables | used by |
|---|---|---|---|
| `language.hinglish_rules` | `language/hinglish_rules.md` | none | models/generation_preferences.py (language_rule); follows language.rule_hinglish |
| `language.reminder_hinglish` | `language/reminder_hinglish.md` | none | models/generation_preferences.py (language_reminder) |
| `language.reminder_named` | `language/reminder_named.md` | `name` | same |
| `language.rule_auto` | `language/rule_auto.md` | none | same (format_preferences_block, language Auto) |
| `language.rule_hinglish` | `language/rule_hinglish.md` | none | same |
| `language.rule_named` | `language/rule_named.md` | `name` | same |

### `visual/`

Diagram / animation guidance added to the answer prompt, and the repair prompts for failed diagrams.

| id | file | variables | used by |
|---|---|---|---|
| `visual.guidance_manim` | `visual/guidance_manim.md` | `hints` | same; {hints} is built in code from the animation templates |
| `visual.guidance_mermaid` | `visual/guidance_mermaid.md` | none | visualization/guidance.py (visualization_guidance) |
| `visual.guidance_requested` | `visual/guidance_requested.md` | none | same (code adds a leading space) |
| `visual.guidance_visuals_optional` | `visual/guidance_visuals_optional.md` | none | same |
| `visual.repair_manim_rules` | `visual/repair_manim_rules.md` | `names` | same; {names} is built in code |
| `visual.repair_mermaid_rules` | `visual/repair_mermaid_rules.md` | none | visualization/repair.py (build_repair_prompt) |
| `visual.repair_request` | `visual/repair_request.md` | `attempt`, `kind`, `noun`, `error`, `failed` | same |

### `system/`

Shared contract and safety rules of every mode, the Groq no-tools nudge, the minimal fallback contract.

| id | file | variables | used by |
|---|---|---|---|
| `system.base_system` | `system/base_system_v1.yaml` | none | prompts/builder.py (_shared_contract), via PromptRegistry; first block of every system prompt |
| `system.fallback_base_system` | `system/fallback_base_system.md` | none | prompts/builder.py (_shared_contract), only if system.base_system is missing from the registry |
| `system.fallback_safety_guardrail` | `system/fallback_safety_guardrail.md` | none | same, for system.safety_guardrail |
| `system.groq_no_tools_nudge` | `system/groq_no_tools_nudge.md` | none | providers/groq.py (_with_nudge; code adds the leading blank line) |
| `system.json_schema_format` | `system/json_schema_format_v1.yaml` | see file | PromptRegistry system template (registered, not currently added to a prompt) |
| `system.safety_guardrail` | `system/safety_guardrail_v1.yaml` | none | same; second block |

### `modes/`

Mode instructions: default, tutor, code, ask_files, web_search, smart, deep_research (YAML).

| id | file | variables | used by |
|---|---|---|---|
| `modes.ask_files` | `modes/ask_files_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |
| `modes.code` | `modes/code_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |
| `modes.deep_research` | `modes/deep_research_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |
| `modes.default` | `modes/default_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |
| `modes.smart` | `modes/smart_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |
| `modes.tutor` | `modes/tutor_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |
| `modes.web_search` | `modes/web_search_v1.yaml` | see file | prompts/builder.py (_format_system), via PromptRegistry.get_mode_template; the mode's own instructions after the shared contract and safety rules |

### `smart/`

SmartGraph node prompts (YAML).

| id | file | variables | used by |
|---|---|---|---|
| `smart.generation` | `smart/generation_v1.yaml` | see file | PromptRegistry graph node smart/generation (registered; no runtime code renders it today) |
| `smart.planner` | `smart/planner_v1.yaml` | see file | PromptRegistry graph node smart/planner (registered; no runtime code renders it today) |

### `deep_research/`

DeepResearchGraph node prompts (YAML).

| id | file | variables | used by |
|---|---|---|---|
| `deep_research.analyze` | `deep_research/analyze_v1.yaml` | see file | PromptRegistry graph node (registered; no runtime code renders it today) |
| `deep_research.compare_sources` | `deep_research/compare_sources_v1.yaml` | see file | same |
| `deep_research.generate_report` | `deep_research/generate_report_v1.yaml` | see file | same |
| `deep_research.summarize` | `deep_research/summarize_v1.yaml` | see file | same |

### `followups/`

Follow-up question suggestions after an answer (YAML).

| id | file | variables | used by |
|---|---|---|---|
| `followups.followups` | `followups/followups_v1.yaml` | see file | followups/service.py (FollowupService.build_messages): `system` and `user_template` |

### `agent/`

The answering model gets the tools itself (AGENT_TOOLS): its system block and the short results of calls the loop refuses.

| id | file | variables | used by |
|---|---|---|---|
| `agent.connected_apps` | `agent/connected_apps.md` | `apps` | prompts/builder.py (_format_system) when the answering model has tools; one line per connected app, built from the tool descriptions |
| `agent.refused_bad_args` | `agent/refused_bad_args.md` | none | agent/loop.py (AgentLoop._refusal): tool result for a call whose arguments were not valid JSON |
| `agent.refused_duplicate` | `agent/refused_duplicate.md` | none | same; tool result for a call identical to an earlier one |
| `agent.refused_limit` | `agent/refused_limit.md` | none | same; tool result for a call over the tool-call budget |
| `agent.system` | `agent/system.md` | none | prompts/builder.py (_format_system) when the answering model has tools: when to use them, how to treat results |
| `agent.last_resort` | `agent/last_resort.md` | none | agent/last_resort.py when every tool model failed and the safety-net model finishes the answer without tools |
| `agent.tools_unavailable` | `agent/tools_unavailable.md` | none | prompts/builder.py (_format_system) when the user has tools but the chosen model or plan cannot use them |


### Deletable once AGENT_TOOLS is permanent

These prompts (and the code that renders them) serve only the planner-based path that runs with `AGENT_TOOLS=false`; nothing else uses them.
Delete them together, then remove their ids from `REQUIRED_PROMPT_IDS` and their rows above:

- `analyzer.connector_rules`, `analyzer.connected_apps_header`, and the `tools_json_schema`, `connected_apps`, `connector_rules` variables of `analyzer.system` (the analyzer then always uses `analyzer.system_no_tools`, renamed back to `analyzer.system`);
- `connectors.followup_system`, `connectors.followup_user` (tools/connector_loop.py, ConnectorFollowUp). `connectors.result_header` and `connectors.action_pending` stay: the prompt builder and the agent's connector provider use them.
