# llm-service retrieval flags (settings class: `app/config/settings.py`)

| Env var | Default | Effect |
|---|---|---|
| `RETRIEVAL_TOP_K` | 8 | chunks requested per question (was hard-coded 5; decision recorded in retrieval-service docs) |
| `RETRIEVAL_MAX_TOKENS` | 4000 | token cap sent to retrieval for those chunks |
| `RETRIEVAL_QUERY_REWRITE_ENABLED` | true | standalone + English rewrite of the question (fast models, heuristic fallback) |
| `RETRIEVAL_QUERY_REWRITE_TIMEOUT_S` | 2.0 | per-model timeout of the rewrite call |
| `RETRIEVAL_QUERY_REWRITE_TURNS` | 3 | earlier user/assistant exchanges given to the rewriter (0 = none) |
| `RETRIEVAL_PREVIOUS_CHUNKS_ENABLED` | true | send last turn's chunk ids as `previous_chunk_ids` (process-local store, in memory) |
| `RETRIEVAL_PREVIOUS_CHUNKS_TTL_S` | 3600 | how long a conversation's previous chunk ids are kept |
| `RETRIEVAL_FULL_TEXT_ENABLED` | **false** (code; `.env.example` sets true) | attached documents as text via `GetDocumentChunks`: see below |
| `RETRIEVAL_FULL_TEXT_ALWAYS_TOKENS` | 3000 | all attachments together at most this: sent in full on every turn |
| `RETRIEVAL_FULL_TEXT_SHARE` | 0.25 | share of the smallest of: the input budget, the grant's `max_context_tokens` (when > 0) and the smallest model of the chain |
| `RETRIEVAL_INPUT_BUDGET_TOKENS` | 0 | input budget used for that share; 0 = min(`PROMPT_TOKEN_BUDGET` if set, `CONTEXT_BUDGET_DEFAULT_TOKENS`) |
| `RETRIEVAL_COVERAGE_PROMPT_ENABLED` | true | WEAK/NONE coverage rendered in the prompt (no change for UNSPECIFIED/STRONG) |
| `LOG_QUERY_TEXT` | false | include query text in the `retrieval_feedback` log line |

Choice per request (`choice` in the `retrieval_result` log and `llm_retrieval_context_choice_total`):
`small` (all the text, small), `whole_document` (all the text, for a whole-document task that fits), `partial` (whole-document
task that does not fit: opening of the document plus search results, and the model must say it has part of it),
`retrieval` (everything else). Whole-document tasks are recognised by rules (`app/context/full_text.py`), with no model call.

Every feature degrades to the previous behaviour when the retrieval server ignores the new fields: no `coverage` signal means
no prompt change, UNIMPLEMENTED `GetDocumentChunks` means normal top-k retrieval.
