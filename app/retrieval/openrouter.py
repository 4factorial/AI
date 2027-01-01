"""Synchronous OpenRouter adapters used from the existing inference threads."""

import logging
import math
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep
from typing import Literal

import httpx

from app.config import Settings
from app.generation.openrouter import RETRYABLE, retry_after
from app.privacy import mask_text, mask_texts
from app.schemas import DIMENSIONS, Vector

logger = logging.getLogger("uvicorn.error")
BASE = "https://openrouter.ai/api/v1"
RERANK_MODEL = "qwen/qwen3-reranker-0.6b"


class RetrievalError(RuntimeError):
    """Remote failure with no provider response, credentials or document text."""


def _number(x: object) -> bool:
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except OverflowError:
        return False


def _ordered(data: object, size: int) -> list[dict]:
    if not isinstance(data, list) or len(data) != size:
        raise RetrievalError
    rows = {}
    for row in data:
        if not isinstance(row, dict) or type(row.get("index")) is not int:
            raise RetrievalError
        i = row["index"]
        if not 0 <= i < size or i in rows:
            raise RetrievalError
        rows[i] = row
    return [rows[i] for i in range(size)]


class RetrievalClient:
    def __init__(self, client: httpx.Client, settings: Settings):
        self.client = client
        self.settings = settings
        self.slots = BoundedSemaphore(settings.openrouter_concurrency)
        self.lock = Lock()
        self.cooldown: dict[str, float] = {}

    def request(self, kind: Literal["embeddings", "rerank"], body: dict) -> dict:
        deadline = monotonic() + self.settings.retrieval_timeout_seconds
        if not self.slots.acquire(timeout=self.settings.retrieval_timeout_seconds):
            raise RetrievalError
        try:
            return self._post(kind, body, deadline)
        except (ValueError, RecursionError, OverflowError, httpx.HTTPError):
            raise RetrievalError from None
        finally:
            self.slots.release()

    def _post(self, kind: str, body: dict, deadline: float) -> dict:
        key = self.settings.openrouter_api_key
        if not key:
            raise RetrievalError
        retries = self.settings.openrouter_max_retries
        for attempt in range(retries + 1):
            with self.lock:
                if monotonic() < self.cooldown.get(kind, 0):
                    raise RetrievalError
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RetrievalError
            delay = 0.25 * 2**attempt
            try:
                result = self.client.post(
                    f"{BASE}/{kind}",
                    headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                    json={**body, "provider": {"data_collection": "deny"}},
                    follow_redirects=False,
                    timeout=remaining,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                pass
            else:
                if result.status_code == 200:
                    data = result.json()
                    if not isinstance(data, dict) or data.get("error") is not None:
                        raise RetrievalError
                    usage = data.get("usage") or {}
                    if isinstance(usage, dict):
                        tokens = usage.get("total_tokens", usage.get("prompt_tokens"))
                        cost = usage.get("cost")
                        logger.info(
                            "retrieval_provider=openrouter endpoint=%s tokens=%s cost_usd=%s",
                            kind,
                            tokens
                            if type(tokens) is int and tokens >= 0
                            else "unknown",
                            cost if _number(cost) and cost >= 0 else "unknown",
                        )
                    if monotonic() > deadline:
                        raise RetrievalError
                    return data
                if result.status_code not in RETRYABLE:
                    raise RetrievalError
                delay = retry_after(result.headers.get("Retry-After"), delay)
                if result.status_code == 429:
                    with self.lock:
                        self.cooldown[kind] = max(
                            self.cooldown.get(kind, 0), monotonic() + delay
                        )
            if attempt == retries or monotonic() + delay >= deadline:
                raise RetrievalError
            sleep(delay)
        raise RetrievalError


class OpenRouterEncoder:
    def __init__(self, api: RetrievalClient):
        self.api = api

    def encode(self, texts: list[str]) -> list[Vector]:
        if not texts:
            return []
        data = self.api.request(
            "embeddings",
            {
                "model": self.api.settings.active_embedding_model,
                "input": mask_texts(texts),
                "encoding_format": "float",
            },
        )
        model = data.get("model", self.api.settings.active_embedding_model)
        if not isinstance(model, str) or model.lower() not in {
            self.api.settings.active_embedding_model,
            "bge-m3",
            "baai/bge-m3-20251117",
            "parasail-bge-m3",
        }:
            raise RetrievalError
        output = []
        for row in _ordered(data.get("data"), len(texts)):
            v = row.get("embedding")
            if (
                not isinstance(v, list)
                or len(v) != DIMENSIONS
                or not all(_number(x) for x in v)
            ):
                raise RetrievalError
            norm = math.hypot(*v)
            if not 1e-18 <= norm <= 1e18:
                raise RetrievalError
            output.append([x / norm for x in v])
        return output


class OpenRouterReranker:
    def __init__(self, api: RetrievalClient):
        self.api = api

    def score(self, question: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        limit = self.api.settings.openrouter_rerank_chars
        data = self.api.request(
            "rerank",
            {
                "model": RERANK_MODEL,
                "query": mask_text(question),
                "documents": [d[:limit] for d in mask_texts(documents)],
                "top_n": len(documents),
            },
        )
        scores = []
        for row in _ordered(data.get("results"), len(documents)):
            value = row.get("relevance_score")
            if not _number(value):
                raise RetrievalError
            scores.append(float(value))
        return scores
