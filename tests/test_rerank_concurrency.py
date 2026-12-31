"""Exercise both search paths with only two shared worker threads."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from app.retrieval.policy import SearchRequest
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence


@pytest.mark.parametrize("cancel_running", [False, True])
def test_waiting_reranks_leave_a_worker_for_normal_search(monkeypatch, cancel_running):
    # A private event loop keeps the small executor local to this test.
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        started = asyncio.Event()
        release = Event()
        ranked = asyncio.Queue()
        calls = []

        def score(question, documents):
            calls.append(question)
            loop.call_soon_threadsafe(started.set)
            if not release.wait(10):
                raise TimeoutError
            return [0.1, 0.9]

        async def rank(*args):
            ranked.put_nowait(True)
            return [
                Evidence.model_construct(body="가상", analysis_id=i) for i in (1, 2)
            ]

        monkeypatch.setattr("app.retrieval.service.rank", rank)
        db = Mock()
        db.repository.return_value = nullcontext()
        service = Retriever(db, None, mode="adaptive", reranker=Mock(score=score))
        monkeypatch.setattr(service, "_keywords", AsyncMock(return_value=Mock()))

        async def enqueue(question):
            task = asyncio.create_task(service.search(SearchRequest(question=question)))
            # rank() signals without yielding; the search reaches its next await first.
            await asyncio.wait_for(ranked.get(), timeout=2)
            return task

        try:
            first = await enqueue("장학금 목록")
            await asyncio.wait_for(started.wait(), timeout=2)
            if cancel_running:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(first, timeout=2)
            waiting = await enqueue("공모전 비교")
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            pending = [await enqueue(f"행사 목록 {i}") for i in range(4)]
            normal = await asyncio.wait_for(
                service.search(SearchRequest(question="장학금 신청")), timeout=2
            )
            assert normal.rerank_status == "skipped"
            assert calls == ["장학금 목록"]
            assert not any(t.done() for t in pending)
        finally:
            release.set()

        if not cancel_running:
            pending.append(first)
        results = await asyncio.wait_for(asyncio.gather(*pending), timeout=3)
        assert all(r.rerank_status == "applied" for r in results)
        assert all(r.hits[0].analysis_id == 2 for r in results)
        assert len(calls) == 5
        assert "공모전 비교" not in calls

    asyncio.run(run())


@pytest.mark.anyio
async def test_rerank_slot_recovers_from_submission_and_inference_errors(monkeypatch):
    model = Mock()
    model.score.side_effect = [RuntimeError("inference"), [0.2, 0.8]]
    service = Retriever(Mock(), None, mode="fixed", reranker=model)
    hits = [Evidence.model_construct(body="가상", analysis_id=i) for i in (1, 2)]
    with monkeypatch.context() as patch:
        patch.setattr(
            asyncio.get_running_loop(),
            "run_in_executor",
            Mock(side_effect=RuntimeError("submission")),
        )
        with pytest.raises(RuntimeError, match="submission"):
            await service._score_candidates("공지", hits)
    async with asyncio.timeout(3):
        with pytest.raises(RuntimeError, match="inference"):
            await service._score_candidates("공지", hits)
        assert await service._score_candidates("공지", hits) == [0.2, 0.8]
