# deploy-1: llm-service

| Item | Done |
|---|---|
| F6 dependencies | The image installs from `uv.lock` with `--frozen`, without dev dependencies (two-stage build, venv in `/opt/venv`). `PYTHONPATH=/app` replaces the old editable install. `build-essential` is no longer in the image. |
| F6 non-root | Runs as `app` (uid 10001). Runtime writes are under `/tmp` (checked writable). |
| F6 `.dockerignore` | `.git`, `.github`, `.venv`, `tests`, `reports`, `.env*`, caches, `.media`, `.coverage`. |
| CI | After the build: launcher check and `import app.main` inside the image. |

Checked locally: image `llm-service:deploy1`, 517 MB (the earlier `llm-service:ci` image was 1.11 GB). Both checks pass. A container started with no
services boots and answers HTTP 200 on `/openapi.json`, as the old image does.

Unit tests (clean export of the repo, no `.env`, provider keys blank): 1161 passed, 1 failed, 1 skipped. The failure is
`test_manim_billing::test_enforced_deny_...[DENY_REASON_DAILY_LIMIT-429-daily_limit]`; that file passes alone (18 passed). ops-1 already noted this
order-dependent flake.

Open (not changed, same as before): the `redis` package is not in the dependencies, so a separate Manim worker (`MANIM_INLINE_WORKER=false`) cannot
run from this image.
