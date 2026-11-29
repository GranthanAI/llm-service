# ops-1: CI and Sentry (llm-service)

| Item | Status |
|---|---|
| CI (`.github/workflows/ci.yml`) | New. push + pull_request, concurrency cancel-in-progress per ref, setup-uv, Python 3.12, `uv sync --all-extras`, lint (`ruff check app tests`, `mypy app` = `make lint`), unit tests, docker build. Later steps run even if an earlier one failed (`if: success() || failure()`), so red is not hidden. |
| Lint | RED on main, pre-existing: ruff reports 174 errors in app/tests (109 auto-fixable; mostly import order/E402 etc.), mypy reports 103 errors in 25 files (e.g. `Container` has no attribute `billing_client`). My new files are ruff- and mypy-clean. I did not mass-fix them. |
| Tests in CI | `pytest tests --ignore=tests/integration --ignore=tests/grpc` (integration needs a real Manim render, grpc needs live services). Result locally: 924 passed, 1 skipped; `test_manim_billing::test_allowed_reserve...` failed once inside the full run but passes alone and on re-run (order-dependent flake, not related to this change). |
| Dockerfile | Existing; added `ARG GIT_SHA` -> `ENV SENTRY_RELEASE`. | `docker build` succeeded locally.
| Metrics | Unchanged. |
| Sentry | `app/utils/sentry.py`; initialised in the FastAPI lifespan (API + the Kafka consumer loop in the same process) and in `app/visualization/worker.py` (separate process). Error logs are captured via a structlog processor; Kafka messages routed to the DLQ are captured once at the DLQ publish (consumer retries only log warnings). traces_sample_rate 0.05. No DSN = no-op. |

Env vars for the owner: `SENTRY_DSN`, `SENTRY_ENVIRONMENT` (default `environment` setting), `SENTRY_RELEASE` (git sha; or build with `--build-arg GIT_SHA=...`).

Redaction: same as conversation-service (request data/headers/cookies removed; sensitive key names blanked; JWT, bearer, email, Razorpay ids, API keys, share/invite URL tokens masked). Tested with a fake event in `tests/unit/test_sentry_redaction.py`.

Still red: lint (ruff 174, mypy 103), see above. Not pushed.
