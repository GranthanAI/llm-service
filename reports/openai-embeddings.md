# OpenAI embeddings for production: llm-service

llm-service has no embedding-service client, no vector threshold and publishes no embedding usage, so only deadlines change.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `RETRIEVAL_GRPC_DEADLINE_MS` | unset | deadline of the retrieval client only; unset = `GRPC_DEADLINE_MS`. Production: `4000` |
| `RETRIEVAL_SERVER_DEADLINE_MS` | `1800` | retrieval-service's `QUERY_PIPELINE_DEADLINE_SECONDS`, for the startup warning only. Production: `3000` |

A startup warning ("Retrieval deadlines do not nest") appears when the retrieval deadline is not longer than the server's.
Nothing else changes in development. retrieval-service warns from its side with `RETRIEVAL_CALLER_DEADLINE_SECONDS`.

## Open

1. `GetMemoryContext` still uses `GRPC_DEADLINE_MS` (2 s), and memory-service now embeds the query remotely in production.
   Not measured. If lookups time out, the turn goes on without memory; raise `GRPC_DEADLINE_MS` after measuring.
2. A transient retrieval answer (`TIMEOUT`, `UNAVAILABLE`) is retried once, so retrieval can take two deadlines in a bad case.
   `GetDocumentChunks` allows itself twice the pipeline deadline on the server (6 s in production), above the 4 s here; a slower
   full-text read falls back to search, as today.
3. Nothing was run against a real remote model.

## Tests

The relevant files only, not the full suite (about 29 minutes here): `test_retrieval_deadline` (new), `test_config`,
`test_retrieval_status_client`, `test_retrieval_contract`, `test_retrieval_query_rewrite`, `test_full_text_auto`,
`test_health`, `test_context_compaction` and `tests/grpc`: **210 passed** (19 minutes). `ruff check` passes on the changed
files.
