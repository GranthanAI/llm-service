# --- Build stage: the locked, non-dev dependencies ---
FROM python:3.12-slim-bookworm AS builder
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv \
    && UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 uv sync --frozen --no-dev --no-install-project

# --- Runtime stage ---
FROM python:3.12-slim-bookworm

ARG GIT_SHA=""
ENV SENTRY_RELEASE=${GIT_SHA} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Not root. The only runtime writes are under /tmp (MANIM_MEDIA_DIR, tiktoken cache).
RUN useradd --system --uid 10001 --create-home app

COPY --from=builder /opt/venv /opt/venv

# Copy application source code
COPY app/ ./app/
# Every prompt text the service sends to a model (one file per prompt); PROMPTS_DIR defaults to /app/prompts
COPY prompts/ ./prompts/
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY docs/ ./docs/

USER app

EXPOSE 8000 9090

# Default entrypoint runs FastAPI application with uvicorn
# FORWARDED_ALLOW_IPS: comma-separated proxy IPs/CIDRs whose X-Forwarded-* headers are trusted (the gateway / LB).
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips ${FORWARDED_ALLOW_IPS:-127.0.0.1}"]
