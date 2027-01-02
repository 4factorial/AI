"""Exercise cancellation through callers without using a network or a model."""

import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app import worker
from app.config import Settings
from app.generation.service import AnswerService
from app.retrieval.openrouter import (
    OpenRouterEncoder,
    OpenRouterReranker,
    RetrievalClient,
    RetrievalError,
)
from app.retrieval.policy import SearchRequest
from app.retrieval.service import Retriever
from app.retrieval.understanding import QueryAnalyzer
from app.schemas import DIMENSIONS

pytestmark = pytest.mark.anyio


def settings(timeout=2):
    return Settings(
        _env_file=None,
        answer_mode="hybrid",
        answer_timeout_seconds=0.1,
        embedding_provider="openrouter",
        openrouter_api_key="fake-external",
        openrouter_concurrency=1,
        openrouter_max_retries=1,
        retrieval_timeout_seconds=timeout,
    )


class Trickle(httpx.AsyncByteStream):
    closed = False
    count = 0

    async def __aiter__(self):
        for _ in range(200):
            self.count += 1
            yield b" "
            await asyncio.sleep(0.01)
        yield b"{}"

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("kind", ["embeddings", "rerank"])
async def test_trickle_is_closed_at_total_deadline_and_next_request_runs(kind):
    stream = Trickle()

    def respond(request):
        if stream.closed:
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        api = RetrievalClient(client, settings(0.1))
        async with asyncio.timeout(1):
            with pytest.raises(RetrievalError):
                await api.request(kind, {})
        assert 0 < stream.count < 200 and stream.closed
        assert await api.request(kind, {}) == {"ok": True}


@pytest.mark.parametrize("queued", [True, False])
async def test_answer_timeout_stops_queued_call_and_scheduled_retry(queued):
    calls = []

    def respond(request):
        calls.append(request.url.path)
        return httpx.Response(503)

    cfg = settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        api = RetrievalClient(client, cfg)
        retriever = Retriever(Mock(), OpenRouterEncoder(api))
        retriever._keywords = AsyncMock(return_value=Mock())
        if queued:
            await api.slots.acquire()
        try:
            with pytest.raises(TimeoutError):
                await AnswerService(retriever, cfg, None).answer(
                    "행사 장소는?", date(2027, 1, 1)
                )
        finally:
            if queued:
                api.slots.release()
        await asyncio.sleep(0.3)
        assert calls == ([] if queued else ["/api/v1/embeddings"])
        assert not api.slots.locked()


@pytest.mark.parametrize("path", ["worker", "examples", "rerank"])
async def test_cancel_in_flight_releases_slots_and_does_not_save(path):
    started = asyncio.Event()
    stopped = asyncio.Event()
    repo = Mock()

    async def respond(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        api = RetrievalClient(client, settings())
        enc = OpenRouterEncoder(api)
        retriever = Retriever(Mock(), enc, reranker=OpenRouterReranker(api))
        analyzer = QueryAnalyzer("embedding", enc)
        if path == "worker":
            job = worker.process_batch(
                repo, enc, [Mock(body="본문")], 2, worker.Stats()
            )
        elif path == "examples":
            job = analyzer.analyze_async(
                SearchRequest(question="졸업 요건"), [1.0] * DIMENSIONS
            )
        else:
            job = retriever._score_candidates("질문", [Mock(body="본문")])
        task = asyncio.create_task(job)
        async with asyncio.timeout(1):
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert stopped.is_set() and not api.slots.locked()
        assert not retriever._rerank_slot.locked()
        assert not analyzer._remote_lock.locked()
        repo.put_embedding.assert_not_called()


async def test_example_embeddings_recover_and_share_one_batch():
    calls = 0

    async def respond(req):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(402)
        await asyncio.sleep(0)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1.0] * DIMENSIONS}
                    for i, _ in enumerate(json.loads(req.content)["input"])
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        enc = OpenRouterEncoder(RetrievalClient(client, settings()))
        analyzer = QueryAnalyzer("embedding", enc)
        request = SearchRequest(question="등록 기간")
        vector = [1.0] * DIMENSIONS
        assert (await analyzer.analyze_async(request, vector)).rules_fallback
        results = await asyncio.gather(
            *(analyzer.analyze_async(request, vector) for _ in range(3))
        )
        assert not any(r.rules_fallback for r in results)
        assert calls == 2


async def test_remote_rerank_queue_uses_provider_deadline():
    def fail(request):
        pytest.fail("queued reranker should not submit")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        model = OpenRouterReranker(RetrievalClient(client, settings(0.02)))
        retriever = Retriever(Mock(), None, reranker=model)
        async with asyncio.timeout(1), retriever._rerank_slot:
            with pytest.raises(TimeoutError):
                await retriever._score_candidates("질문", [Mock(body="본문")])
