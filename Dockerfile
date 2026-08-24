FROM ghcr.io/astral-sh/uv:0.11.25 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /uvx /bin/

ENV MODELSCOPE_CACHE=/models \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    SENSEVOICE_DEVICE=cpu \
    SENSEVOICE_HOST=0.0.0.0 \
    SENSEVOICE_PORT=50000 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . ./
RUN useradd --create-home --uid 10001 sensevoice \
    && mkdir -p /models \
    && chown -R sensevoice:sensevoice /models

USER sensevoice
EXPOSE 50000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:50000/health', timeout=3)"]

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "50000"]
