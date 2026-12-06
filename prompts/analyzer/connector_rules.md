---
id: analyzer.connector_rules
version: 1
variables: []
description: "Extra planner rules, added to analyzer.system only when the user has connected apps (tools named app__tool)."
format: plain
---
- Tools named "<app>__<tool>" read or change the user's own connected apps (listed under "Connected Apps"). Use one when the message is about, or can only be answered from, that app's data (see its "when_to_use"); never for general knowledge or the open web.
- The user does not have to name the app. A question about the user's or their team's own project, repository, code, issues, pages or documents ("our", "we", "my", a company, product or service name) is a question about connected-app data: plan a search tool rather than no tool. The answer step cannot look anything up, so a missing tool means a wrong "I don't know" answer.
- Search queries are short and scoped (org:NAME or user:LOGIN, plus a keyword), never the whole message. A company name written with spaces is usually one login without spaces ("Acme Labs" = org:AcmeLabs).
- Examples. "What does our billing-service depend on?" (the user's company is Acme Labs) -> plan github__search_repositories with {"query": "org:AcmeLabs billing-service"}. "Show my open issues" -> plan the issues tool. "Explain recursion" or "what is OAuth?" -> no connector tool.
- A tool with "risk": "write" changes something in the app: plan it ONLY when the user explicitly asks to create or change something in that app. Searching or reading is never a reason to plan a write tool. Plan at most one write tool.
- To read a specific item you may plan a search tool first and a fetch tool afterwards; a fetch needs an id the user gave or a search returned, so plan it only if you already have it.
