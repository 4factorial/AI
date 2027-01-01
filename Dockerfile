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
# Pinned commits keep rebuilds identical. Downloading by commit does not write
# refs/main, and offline loading by model name fails without it.
ENV QWEN_REVISION=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
    BGE_REVISION=953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
RUN hf download Qwen/Qwen3-Embedding-0.6B --revision "$QWEN_REVISION" \
    && hf download BAAI/bge-reranker-v2-m3 --revision "$BGE_REVISION" \
        --include '*.json' '*.model' 'model.safetensors' \
    && cd "$HF_HOME/hub" \
    && mkdir -p models--Qwen--Qwen3-Embedding-0.6B/refs models--BAAI--bge-reranker-v2-m3/refs \
    && printf %s "$QWEN_REVISION" > models--Qwen--Qwen3-Embedding-0.6B/refs/main \
    && printf %s "$BGE_REVISION" > models--BAAI--bge-reranker-v2-m3/refs/main
ENV HF_HUB_OFFLINE=1

COPY app ./app

RUN useradd --system app
USER app

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001} --no-access-log"]
