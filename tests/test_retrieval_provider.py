"""Exercise hosted retrieval with synthetic inputs and a mock HTTP transport."""

import json
import logging
import math
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import psycopg
import pytest
from pydantic import ValidationError

from app import worker
from app.config import Settings
from app.main import create_app
from app.retrieval.openrouter import (
    OpenRouterEncoder,
    OpenRouterReranker,
    RetrievalClient,
    RetrievalError,
)
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.service import Retriever
from app.schemas import DIMENSIONS


def config(**changes):
    return Settings(
        _env_file=None,
        **(
            {
                "embedding_provider": "openrouter",
                "reranker_provider": "openrouter",
                "openrouter_api_key": "fake-external",
                "ai_api_key": "fake-internal",
                "reranker_mode": "adaptive",
                "openrouter_max_retries": 0,
            }
            | changes
        ),
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"openrouter_api_key": None},
        {"openrouter_api_key": "fake-internal"},
        {"local_embeddings": True},
        {"embedding_provider": "unknown"},
        {"reranker_provider": "unknown"},
        {"embedding_model": "openrouter:baai/bge-m3"},
        {"adaptive_candidates": 0},
        {"openrouter_rerank_chars": 5},
        {"retrieval_timeout_seconds": 0},
        {"embedding_provider": "local", "openrouter_api_key": None},
    ],
)
def test_reject_bad_config(bad):
    with pytest.raises(ValidationError):
        config(**bad)


def vector(i):
    return [0.0] * i + [3.0] + [0.0] * (DIMENSIONS - i - 1)


def reply(count=2, model="BAAI/bge-m3"):
    return {
        "model": model,
        "data": [{"index": i, "embedding": vector(i)} for i in reversed(range(count))],
        "usage": {"total_tokens": 32, "cost": 0.0001},
    }


@pytest.mark.parametrize(
    "alias", ["BAAI/bge-m3", "baai/bge-m3", "parasail-bge-m3", "bge-m3"]
)
@pytest.mark.anyio
async def test_normalize_reorder_redact_and_bill(alias, caplog):
    def respond(req):
        assert str(req.url) == "https://openrouter.ai/api/v1/embeddings"
        body = json.loads(req.content)
        assert body["input"] == ["전화 [비공개]", "학번 [비공개]"]
        assert body["provider"] == {"data_collection": "deny"}
        assert req.headers["Authorization"] == "Bearer fake-external"
        return httpx.Response(200, json=reply(model=alias))

    caplog.set_level(logging.INFO, logger="uvicorn.error")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        enc = OpenRouterEncoder(RetrievalClient(client, config()))
        out = await enc.encode(["전화 +82 10-0000-0000", "학번 2029-000012"])
    assert out[0][0] == out[1][1] == 1
    assert "tokens=32" in caplog.text and "cost_usd=0.0001" in caplog.text
    assert "fake-external" not in caplog.text and "2029-" not in caplog.text


@pytest.mark.parametrize(
    "bad",
    [
        {"data": []},
        {"data": [{}, {}]},
        {"model": "other"},
        {"data": [{"index": 0, "embedding": vector(0)}] * 2},
        {
            "data": [
                {"index": 0, "embedding": vector(0)},
                {"index": 2, "embedding": vector(0)},
            ]
        },
        {"error": {"message": "hidden"}},
    ],
)
@pytest.mark.anyio
async def test_reject_bad_batch(bad):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply() | bad))
    ) as client:
        with pytest.raises(RetrievalError):
            await OpenRouterEncoder(RetrievalClient(client, config())).encode(
                ["a", "b"]
            )


@pytest.mark.parametrize(
    "v",
    [
        [0] * DIMENSIONS,
        [1],
        [True] * DIMENSIONS,
        ["1"] * DIMENSIONS,
        [math.inf] * DIMENSIONS,
        [math.nan] * DIMENSIONS,
    ],
)
@pytest.mark.anyio
async def test_malformed_vectors(v):
    data = reply(1)
    data["data"][0]["embedding"] = v
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, content=json.dumps(data))
        )
    ) as client:
        with pytest.raises(RetrievalError):
            await OpenRouterEncoder(RetrievalClient(client, config())).encode(["one"])


@pytest.mark.anyio
async def test_rerank_indices_and_excerpt_boundaries():
    def respond(req):
        assert req.url.path == "/api/v1/rerank"
        body = json.loads(req.content)
        assert body["query"] == "[비공개]"
        assert body["top_n"] == 2
        assert body["documents"] == ["가" * 58 + " [비공개]", "[비공개]"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        model = OpenRouterReranker(
            RetrievalClient(c, config(openrouter_rerank_chars=64))
        )
        assert await model.score(
            "2029-000012", ["가" * 58 + " +82 10-0000-0000", "demo@example.org"]
        ) == [0.1, 0.9]


@pytest.mark.parametrize("bad", [None, True, math.nan, "0.95", math.inf])
@pytest.mark.anyio
async def test_invalid_rerank_score(bad):
    def respond(_):
        return httpx.Response(
            200, content=json.dumps({"results": [{"index": 0, "relevance_score": bad}]})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(RetrievalError):
            await OpenRouterReranker(RetrievalClient(client, config())).score(
                "q", ["doc"]
            )


@pytest.mark.parametrize(
    "code,count", [(301, 1), (401, 1), (402, 1), (429, 2), (503, 2)]
)
@pytest.mark.anyio
async def test_bounded_retry_and_no_redirects(code, count):
    calls = []

    def respond(req):
        calls.append(req.url.host)
        return httpx.Response(
            code, headers={"Retry-After": "0", "Location": "https://example.org/other"}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=True
    ) as c:
        with pytest.raises(RetrievalError):
            await OpenRouterEncoder(
                RetrievalClient(c, config(openrouter_max_retries=1))
            ).encode(["q"])
    assert calls == ["openrouter.ai"] * count


@pytest.mark.anyio
async def test_rate_limit_does_not_block_other_endpoint():
    calls = []

    def respond(req):
        calls.append(req.url.path)
        if req.url.path.endswith("embeddings"):
            return httpx.Response(200, json=reply(1))
        return httpx.Response(429, headers={"Retry-After": "60"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        api = RetrievalClient(c, config(openrouter_max_retries=2))
        for _ in range(2):
            with pytest.raises(RetrievalError):
                await OpenRouterReranker(api).score("q", ["doc"])
        assert (await OpenRouterEncoder(api).encode(["doc"]))[0][0] == 1
    assert len(calls) == 2


@pytest.mark.parametrize(
    "question,depth", [("행사 목록", 10), ("지원금 비교", 10), ("학점", 3)]
)
def test_adaptive_cap(question, depth):
    service = Retriever(Mock(), None, mode="adaptive", adaptive_candidates=10)
    assert service.candidate_limit(plan_for(SearchRequest(question=question))) == depth


@pytest.mark.anyio
async def test_real_lifespan_remote_embeddings_no_local_preload(monkeypatch):
    def fail(*args):
        pytest.fail("must not construct a local model")

    monkeypatch.setattr("app.main.LocalEncoder", fail)
    monkeypatch.setattr("app.main.LocalReranker", fail)
    monkeypatch.setattr(RetrievalClient, "request", AsyncMock(return_value=reply(1)))
    app = create_app(config())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer fake-internal"},
        ) as c,
    ):
        payload = {"input": ["공지"], "model": "baai/bge-m3"}
        r = await c.post("/v1/embeddings", json=payload)
        assert r.status_code == 200 and r.json()["data"][0]["embedding"][0] == 1
        payload["model"] = "Qwen/Qwen3-Embedding-0.6B"
        assert (await c.post("/v1/embeddings", json=payload)).status_code == 400


@pytest.mark.anyio
@pytest.mark.integration
async def test_worker_separates_vectors_and_fails_closed(test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())
    cfg = config(database_url=test_url)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply()))
    ) as c:
        model = OpenRouterEncoder(RetrievalClient(c, cfg))
        assert (await worker.run_once(cfg, model)).saved == 2
        assert (await worker.run_once(cfg, model)).pending == 0
        local = Settings(
            _env_file=None, database_url=test_url, embedding_model="baai/bge-m3"
        )
        assert (await worker.run_once(local, None, dry_run=True)).pending == 2
    with psycopg.connect(test_url) as db:
        assert db.execute("SELECT DISTINCT model FROM crawl.embeddings").fetchall() == [
            ("openrouter:baai/bge-m3",)
        ]
        db.execute("UPDATE crawl.chunks SET content_hash='new'")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(402))
    ) as c:
        stats = await worker.run_once(cfg, OpenRouterEncoder(RetrievalClient(c, cfg)))
        assert (stats.failed, stats.saved) == (2, 0)


@pytest.mark.anyio
@pytest.mark.integration
async def test_fallback_keeps_board_and_first_stage(test_url, monkeypatch):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())

    async def fail(*args):
        raise RetrievalError

    monkeypatch.setattr(RetrievalClient, "request", fail)
    app = create_app(config(database_url=test_url, reranker_mode="fixed"))
    async with app.router.lifespan_context(app):
        retr = app.state.retriever
        result = await retr.search(SearchRequest(question="가상 첨부", board="general"))
        assert not result.query_embedded and result.rerank_status == "fallback"
        assert {x.analysis_id for x in result.hits} == {71, 82}
        assert not (
            await retr.search(SearchRequest(question="가상 첨부", board="academic"))
        ).hits


@pytest.mark.anyio
async def test_no_logit_vote_or_unrequested_remote_call():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected call"))
    ) as c:
        rr = OpenRouterReranker(RetrievalClient(c, config()))
        retr = Retriever(Mock(), None, reranker=rr, mode="adaptive")
        assert await retr.link_scores("문의", [Mock(rerank_score=None)]) == []
    with pytest.raises(ValidationError):
        config(entity_linking="reranker")


@pytest.mark.parametrize("code", [401, 402, 403, 400, 500])
@pytest.mark.anyio
async def test_no_raw_provider_errors_or_tokens_in_logs(code, caplog):
    def respond(_):
        return httpx.Response(code, json={"error": "fake-external sensitive text"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        model = OpenRouterEncoder(RetrievalClient(c, config()))
        with pytest.raises(RetrievalError) as exc:
            await model.encode(["sensitive text"])
        assert all(
            v not in str(exc.value) + caplog.text
            for v in ("fake-external", "sensitive text")
        )


@pytest.mark.anyio
async def test_read_timeout_no_duplicate_bill():
    count = 0

    def respond(_):
        nonlocal count
        count += 1
        raise httpx.ReadTimeout("sensitive text")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
        api = RetrievalClient(c, config(openrouter_max_retries=2))
        with pytest.raises(RetrievalError):
            await OpenRouterEncoder(api).encode(["q"])
        assert count == 1
        assert not api.slots.locked()
        await api.slots.acquire()
        api.slots.release()


@pytest.mark.anyio
async def test_slot_queue_timeout_prevents_submission():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected call"))
    ) as c:
        api = RetrievalClient(
            c, config(openrouter_concurrency=1, retrieval_timeout_seconds=0.01)
        )
        async with api.slots:
            with pytest.raises(RetrievalError):
                await OpenRouterEncoder(api).encode(["q"])


@pytest.mark.anyio
@pytest.mark.integration
async def test_api_worker_roundtrip(test_url, monkeypatch):
    cfg = config(database_url=test_url, reranker_mode="fixed")
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())
    calls = []

    async def respond(self, kind, body):
        calls.append(kind)
        if kind == "embeddings":
            return reply(len(body["input"]))
        return {
            "results": [
                {"index": 1, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.05},
            ]
        }

    monkeypatch.setattr(worker, "Settings", lambda: cfg)
    monkeypatch.setattr(RetrievalClient, "request", respond)
    assert await worker.main(worker.parse_args(["--dry-run"])) == 0
    assert not calls
    assert await worker.main(worker.parse_args([])) == 0
    assert calls == ["embeddings"]
    api = create_app(cfg)
    async with api.router.lifespan_context(api):
        result = await api.state.retriever.search(SearchRequest(question="가상 첨부"))
        assert result.query_embedded and result.rerank_status == "applied"
        assert [x.analysis_id for x in result.hits] == [82, 71]
        assert result.hits[1].similarity == pytest.approx(1)
    assert calls == ["embeddings", "embeddings", "rerank"]
