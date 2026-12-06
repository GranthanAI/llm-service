# connectors-1: connector tools and write approval in llm-service

Behind `ENABLE_CONNECTORS` (default false). With it off nothing is contacted and no code path changes (958 existing tests still pass).

## What was added
- C1 settings: `ENABLE_CONNECTORS`, `CONNECTOR_SERVICE_URL` (dev http://127.0.0.1:8011), `CONNECTOR_SERVICE_TOKEN`, `CONNECTOR_LIST_TIMEOUT_MS=1500`, `CONNECTOR_CALL_TIMEOUT_MS=15000`, `CONNECTOR_RESULT_BUDGET_CHARS=24000`; production refuses an empty token or a loopback URL; `.env.example` updated; local `.env` enabled (token never printed or committed).
- C2 `app/tools/connector_client.py`: one httpx client, per-user list cache ([] 60 s, non-empty 300 s, LRU 10,000), any list failure -> [] + `connectors_unavailable`, typed call outcomes (ok / confirmation / error with code, detail, retry_after). Args and content are never logged.
- C3 `app/tools/connector.py`: `ConnectorTool`, `ConnectorToolset`, error texts per code, one-write-per-answer gate.
- C4 `ToolRegistry.request_tools(extra)` overlay (ContextVar; get, is_enabled, list_tools, get_all_schemas); pipeline runs the whole request inside it. A test proves LangGraph nodes see it and fail without it.
- C5 user_id, conversation_id, trace_id and request_message_id passed at all seven dispatch sites (the SmartGraph/DeepResearch initial state now carries them).
- C6 analyzer reads the overlay (connector when_to_use/when_not_to_use reach the planner; extra rules only appear when connector tools exist), drops planned calls to unavailable `<app>__` tools and write tools the message did not ask for (verb heuristic). SmartGraph already ran the planned tool name; planned search then fetch run across iterations.
- C7 prompt: `<connector_result app tool untrusted="true">` branch before the generic one, header line, whole-results budget with `[more results omitted]`, wrapper close tag neutralised, action wording.
- C8 `app/tools/action_fence.py`: model-written fences stripped from the stream (even with no action); the exact fence is appended as one final token after generation. `blocks.py` has a `connectoraction` block type (not a visual); history shows `[an action card was shown to the user]`.
- C9 `GET /v1/tools` adds the user's selectable connector tools when `X-User-Id` (a UUID) is present; a connector tool with one required string parameter is filled with the user's message.
- C10 metrics `llm_tool_calls_total` / `llm_tool_duration_seconds` gained a `kind` label (builtin | connector), recorded by the executor. Contract copy in `tests/contracts/` (connector commit 24c63ca) with README.

## Tests
`tests/connectors/` (50 tests, fake connector-service via ASGI transport, no network, no LLM): flag off, overlay isolation, LangGraph proof, outage, ids reaching the service, budget, every error code, search-then-fetch, fence rules, two writes -> one action, history, /v1/tools with and without user id, contract.
Lint: `ruff check app tests` clean, `mypy app` clean. Full suite: 1008 passed, 3 skipped.

## Limits and decisions to know
- Search-then-fetch in SmartGraph only works when the analyzer plans both calls up front; a fetch whose id comes from the search result is not planned dynamically (no extra LLM step was added).
- The analyzer now receives the registry schemas (including web_search) only when the user has connector tools; with none, its prompt is unchanged.
- Planned write tools are filtered by a keyword heuristic on the user message; connector-service remains the authority (plan limits, approval).
- Not live-tested against the real connector-service or any LLM.

## Follow-up loop (added after live testing)

A one-shot planner often picks a poor first search or none. After the first connector results `ConnectorFollowUp`
(`app/tools/connector_loop.py`) asks the analysis model, at most `CONNECTOR_FOLLOWUP_ROUNDS` (default 2, 0 = off) times within
`CONNECTOR_FOLLOWUP_BUDGET_MS` (default 12000), whether the results answer the message; if not it runs up to 2 further READ
tools (refined query, fetch of an id a result named). Never writes, never repeats a call, never raises: any failure ends the
loop and the answer is written from what was gathered. It adds model calls only to requests that already ran a connector tool.
The planner prompt also lists the connected apps and plans a search for name-free "our repo / my docs" questions.
