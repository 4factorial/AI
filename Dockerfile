FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

WORKDIR /srv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    PATH="/srv/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache --group local --group morphology

# The app only reads cached models, so the image has to contain them.
RUN hf download Qwen/Qwen3-Embedding-0.6B \
    && hf download BAAI/bge-reranker-v2-m3 --include '*.json' '*.model' 'model.safetensors'
ENV HF_HUB_OFFLINE=1

COPY app ./app

RUN useradd --system app
USER app

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001} --no-access-log"]
