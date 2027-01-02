import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from app.retrieval.policy import SearchRequest
from app.retrieval.service import Retriever
from app.schemas import DIMENSIONS


def service(encoder=None):
    db = Mock()
    db.repository.return_value = nullcontext()
    return Retriever(db, encoder)


def test_cancelled_encoder_keeps_slot_but_waiters_do_not_use_workers(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        gate, started = Event(), asyncio.Event()
        calls = []

        def encode(texts):
            calls.extend(texts)
            loop.call_soon_threadsafe(started.set)
            if not gate.wait(5):
                raise TimeoutError
            return [[1.0] * DIMENSIONS]

        retr = service(Mock(encode=encode))
        monkeypatch.setattr(retr, "_keywords", AsyncMock(return_value=Mock()))
        monkeypatch.setattr("app.retrieval.service.rank", AsyncMock(return_value=[]))

        def search(text):
            return asyncio.create_task(retr.search(SearchRequest(question=text)))

        try:
            first = search("시작")
            await asyncio.wait_for(started.wait(), 2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            queued = search("취소")
            last = search("계속")
            await asyncio.sleep(0)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: True), 1)
            assert calls == ["시작"]
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
        finally:
            gate.set()
        assert (await asyncio.wait_for(last, 2)).query_embedded
        assert calls == ["시작", "계속"]

    asyncio.run(run())


@pytest.mark.anyio
async def test_encoder_failure_releases_slot(monkeypatch):
    encoder = Mock()
    encoder.encode.side_effect = [OSError(), [[1.0] * DIMENSIONS]]
    retr = service(encoder)
    monkeypatch.setattr(retr, "_keywords", AsyncMock(return_value=Mock()))
    monkeypatch.setattr("app.retrieval.service.rank", AsyncMock(return_value=[]))
    req = SearchRequest(question="일정")
    with pytest.raises(OSError):
        await retr.search(req)
    assert (await asyncio.wait_for(retr.search(req), 2)).query_embedded


@pytest.mark.anyio
@pytest.mark.parametrize("join_during_build", [False, True])
async def test_bm25_survives_request_cancellation(monkeypatch, join_during_build):
    loop = asyncio.get_running_loop()
    gate, started = Event(), asyncio.Event()
    index = object()

    def build(chunks):
        loop.call_soon_threadsafe(started.set)
        if not gate.wait(5):
            raise TimeoutError
        return index

    retr = service()
    loader = AsyncMock(return_value=[])
    factory = Mock(side_effect=build)
    monkeypatch.setattr("app.retrieval.service.index_chunks", loader)
    monkeypatch.setattr("app.retrieval.service.BM25", factory)
    try:
        first = asyncio.create_task(retr._keywords())
        await asyncio.wait_for(started.wait(), 2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        pending = retr._building
        assert pending and not pending.done()
        if join_during_build:
            other = asyncio.create_task(retr._keywords())
            await asyncio.sleep(0)
    finally:
        gate.set()
    assert await asyncio.wait_for(pending, 2) is index
    if join_during_build:
        assert await other is index
    assert await retr._keywords() is index
    factory.assert_called_once()
    loader.assert_awaited_once()


@pytest.mark.anyio
async def test_failed_refresh_is_retryable_and_does_not_extend_ttl(monkeypatch):
    retr = service()
    old, new = object(), object()
    loader = AsyncMock(return_value=[])
    build = Mock(side_effect=[old, ValueError("invalid"), new])
    monkeypatch.setattr("app.retrieval.service.index_chunks", loader)
    monkeypatch.setattr("app.retrieval.service.BM25", build)
    assert await retr._keywords() is old
    retr._expires = 0
    errors = await asyncio.gather(
        retr._keywords(), retr._keywords(), return_exceptions=True
    )
    assert all(isinstance(e, ValueError) for e in errors)
    assert retr._index is old and retr._expires == 0
    assert await retr._keywords() is new
    assert await retr._keywords() is new
    assert loader.await_count == build.call_count == 3
