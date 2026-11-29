# cleanup-1: pre-existing test failures

- `test_provider_429::test_the_analysis_client_raises_a_429_not_a_type_error`: the test built `GroqAnalysisClient` with `__new__`, skipping `__init__`, so the attributes added later (`budget`, `max_tokens`) were missing and `complete()` raised AttributeError. The test was wrong about the current product; it now uses the constructor. No product change.
- `test_visualization_core::test_guidance_pins_the_fence_language_and_limits`: depended on `LLMServiceConfig()` defaults, which are read from the developer's `.env` (`MANIM_ENABLED`, modes), and only asserted when the text was non-empty. It now sets the flags explicitly and always asserts.
- `test_tools::test_web_search_tool_deduplication_and_caching` (found in the full run, flaky): calls the real search providers over the network. Marked skipped unless `LLM_LIVE_SEARCH=1`.

Run: `pytest tests --ignore=tests/integration --ignore=tests/grpc`: green except the item above before it was marked (921 passed, 1 failed); after: 922 counted, 1 skipped (the test_tools file re-run: 5 passed, 1 skipped). Excluded: tests/integration and tests/grpc (live services).
