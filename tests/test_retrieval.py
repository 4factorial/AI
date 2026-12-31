from pathlib import Path
from unittest.mock import Mock

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config import Settings
from app.db.pool import Database
from app.db.repository import Chunk
from app.main import create_app
from app.retrieval.bm25 import BM25, terms
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.service import Retriever
from app.schemas import DIMENSIONS

AUTH = {"Authorization": "Bearer test-only"}
URL = "/v1/search"
X = [1.0] + [0.0] * (DIMENSIONS - 1)
Y = [0.0, 1.0] + [0.0] * (DIMENSIONS - 2)


@pytest.mark.parametrize(
    ("question", "strategy", "weight", "count"),
    [
        ("장학금 신청 방법", "general", 0.12, 3),
        ("2027년 1학기", "specific", 0.25, 3),
        ("KAU 신청 방법", "specific", 0.25, 3),
        ("모집 중인 행사 모두", "list", 0.05, 7),
        ("A대와 B대 각각 비교", "compare", 0.05, 5),
        ("비교과 학점", "general", 0.12, 3),
        ("첨부파일에서 찾아 줘", "document", 0.12, 5),
        ("PDF 신청서", "document", 0.25, 5),
    ],
)
def test_policy(question, strategy, weight, count):
    plan = plan_for(SearchRequest(question=question))
    assert (plan.strategy, plan.bm25_weight, plan.limit) == (strategy, weight, count)


@pytest.mark.parametrize(
    "data",
    [
        {"question": "  "},
        {"question": "!?"},
        {"question": "가" * 1001},
        {"question": "공지", "board": "other"},
        {"question": "공지", "origin": "none"},
        {"question": "공지", "origin": "pdf"},
        {"question": "공지", "limit": 0},
        {"question": "공지", "limit": 21},
        {"question": "공지", "limit": True},
        {"question": "공지", "source_id": "other"},
    ],
)
def test_query_validation(data):
    with pytest.raises(ValidationError):
        SearchRequest(**data)


def test_normalize_and_override():
    query = SearchRequest(question="  ＫＡＵ  \n 공지  ", limit=9, origin="notice")
    assert query.question == "KAU 공지"
    assert plan_for(query).limit == 9
    assert not plan_for(
        SearchRequest(question="PDF 알려줘", origin="notice")
    ).prefer_attachment
    assert set(terms("수강 신청")) == set(terms("수강신청"))


def test_keyword_rank():
    index = BM25(
        [
            Chunk("s", "a", "1", "h1", "수강신청 수강신청"),
            Chunk("s", "b", "1", "h2", "수강 신청 안내입니다"),
        ]
    )
    scores = index.scores("수강신청")
    assert scores["a", "1", "h1"] > scores["b", "1", "h2"] > 0
    assert not index.scores("우주")
    assert not BM25([]).scores("과목")


@pytest.fixture
def indexed(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())
        db.execute("UPDATE crawl.notices SET category='academic' WHERE notice_id='b'")
        db.execute("""UPDATE crawl.chunks SET body='가상 장학금',origin='notice',
            source_url='https://example.org/notice',locator='body' WHERE notice_id='a'""")
        db.execute("""INSERT INTO crawl.chunks VALUES
        ('kau-main','a','extra','attachment','https://example.org/file','3','가상 장학금','second')""")
        db.execute(
            """INSERT INTO public.notice_analyses(id,source_id,notice_id) VALUES(100,'kau-main','c')"""
        )
        db.execute(
            "UPDATE crawl.chunks SET body='공개금지' WHERE notice_id='c' OR source_id='secondary'"
        )
    return Database(settings)


@pytest.mark.integration
@pytest.mark.anyio
async def test_keyword_only_and_live_filters(indexed, test_url):
    async with indexed.pool:
        service = Retriever(indexed, None)
        result = await service.search(SearchRequest(question="장학금"))
        assert not result.query_embedded and result.plan.bm25_weight == 1
        assert [h.analysis_id for h in result.hits] == [71]
        assert not (await service.search(SearchRequest(question="공개금지"))).hits
        assert not (
            await service.search(SearchRequest(question="장학금", board="academic"))
        ).hits
        with psycopg.connect(test_url) as db:
            db.execute(
                "UPDATE crawl.notices SET status='privacy_review' WHERE notice_id='a'"
            )
        assert not (await service.search(SearchRequest(question="장학금"))).hits


@pytest.mark.integration
@pytest.mark.anyio
async def test_cache_does_not_reuse_stale_text(indexed, test_url):
    async with indexed.pool:
        service = Retriever(indexed, None)
        request = SearchRequest(question="장학금")
        assert (await service.search(request)).hits
        with psycopg.connect(test_url) as db:
            db.execute(
                "UPDATE crawl.chunks SET body='학사일정',content_hash='updated' WHERE notice_id='a'"
            )
        assert not (await service.search(request)).hits
        new = Retriever(indexed, None, ttl=0)
        assert (await new.search(SearchRequest(question="학사일정"))).hits
        with psycopg.connect(test_url) as db:
            db.execute("DELETE FROM public.notice_analyses WHERE id=71")
        assert not (await new.search(SearchRequest(question="학사일정"))).hits


@pytest.mark.integration
@pytest.mark.anyio
async def test_hybrid_scoring_and_distinct_notices(indexed):
    encoder = Mock()
    encoder.encode.return_value = [X]
    async with indexed.pool:
        async with indexed.repository() as repo:
            for chunk in await repo.pending_chunks():
                assert await repo.put_embedding(chunk, X)
        service = Retriever(indexed, encoder)
        r = await service.search(SearchRequest(question="장학금", limit=2))
        assert [h.analysis_id for h in r.hits] == [71, 82]
        assert r.hits[0].score == pytest.approx(1.12)
        assert r.hits[1].score == pytest.approx(1.0)
        encoder.encode.assert_called_once_with(["장학금"])
        doc = await service.search(SearchRequest(question="장학금 첨부", limit=1))
        assert doc.hits[0].origin == "attachment"
        assert doc.hits[0].source_url.endswith("/file")
        assert doc.hits[0].locator == "3"
        body = await service.search(
            SearchRequest(question="장학금 첨부", origin="notice")
        )
        assert [h.origin for h in body.hits] == ["notice"]


@pytest.mark.integration
@pytest.mark.anyio
async def test_model_hash_dimension_and_source_isolation(indexed, test_url):
    encoder = Mock()
    encoder.encode.return_value = [X]
    with psycopg.connect(test_url) as db:
        for model, version, vec in [
            ("another", "original", X),
            ("qwen-test", "old", X),
            ("qwen-test", "original", [1, 0]),
        ]:
            db.execute(
                """INSERT INTO crawl.embeddings
              (source_id,notice_id,chunk_id,model,dimension,content_hash,embedding)
              VALUES ('kau-main','b','part',%s,%s,%s,%s::vector)""",
                (model, len(vec), version, str(vec)),
            )
    async with indexed.pool:
        service = Retriever(indexed, encoder)
        assert not (await service.search(SearchRequest(question="천문대"))).hits
        r = await service.search(SearchRequest(question="장학금"))
        assert r.hits[0].similarity is None
        async with indexed.repository() as repo:
            b = next(c for c in await repo.pending_chunks() if c.notice_id == "b")
            assert await repo.put_embedding(b, X)
        assert (await service.search(SearchRequest(question="천문대"))).hits[
            0
        ].analysis_id == 82


@pytest.mark.integration
@pytest.mark.anyio
async def test_internal_route(indexed, settings):
    encoder = Mock()
    encoder.encode.return_value = [X]
    app = create_app(settings, encoder=encoder)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        q = {"question": "장학금"}
        assert (await client.post(URL, json=q)).status_code == 401
        encoder.encode.assert_not_called()
        response = await client.post(URL, json=q, headers=AUTH)
        assert response.status_code == 200
        assert response.json()["hits"][0]["analysis_id"] == 71
        for bad in [
            [],
            [X, Y],
            [Y[:-1]],
            [[float("nan")] * DIMENSIONS],
            [[0.0] * DIMENSIONS],
        ]:
            encoder.encode.return_value = bad
            assert (await client.post(URL, json=q, headers=AUTH)).status_code == 502


@pytest.mark.anyio
async def test_missing_database():
    app = create_app(
        Settings(_env_file=None, database_url=None, ai_api_key="test-only")
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.post(URL, json={"question": "장학금"}, headers=AUTH)
        assert response.status_code == 503
        assert response.json() == {"detail": "database_not_configured"}


def test_explicit_board_scope():
    query = "일반공지에서 현재 신청 가능한 교내 공모전 알려줘"
    plan = plan_for(SearchRequest(question=query))
    assert plan.board == "general" and plan.strategy == "list"
    assert plan_for(SearchRequest(question=query, board="academic")).board == "academic"
    assert plan_for(SearchRequest(question="학사 공지만 조회")).board == "academic"
    assert (
        plan_for(SearchRequest(question="일반공지와 학사공지에서 찾아줘")).board is None
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_attachment_preference_is_applied_to_tied_candidates(indexed, test_url):
    with psycopg.connect(test_url) as db:
        db.execute("UPDATE crawl.chunks SET chunk_id='zzz' WHERE chunk_id='extra'")
    async with indexed.pool:
        service = Retriever(indexed, None)
        plain = await service.search(SearchRequest(question="장학금"))
        assert plain.hits[0].origin == "notice"
        doc = await service.search(SearchRequest(question="장학금 PDF"))
        assert doc.hits[0].origin == "attachment"


@pytest.mark.integration
@pytest.mark.anyio
async def test_hybrid_combines_semantic_and_keyword_evidence(indexed):
    encoder = Mock()
    encoder.encode.return_value = [X]
    async with indexed.pool:
        async with indexed.repository() as repo:
            for chunk in await repo.pending_chunks():
                vector = (
                    X
                    if chunk.notice_id == "b"
                    else [0.9, 0.43589] + [0.0] * (DIMENSIONS - 2)
                )
                assert await repo.put_embedding(chunk, vector)
        service = Retriever(indexed, encoder)
        general = await service.search(SearchRequest(question="장학금"))
        assert [h.analysis_id for h in general.hits] == [71, 82]
        listing = await service.search(SearchRequest(question="장학금 목록"))
        assert [h.analysis_id for h in listing.hits] == [82, 71]


@pytest.mark.integration
@pytest.mark.anyio
async def test_attachment_filter_preserves_pdf_evidence(indexed, test_url):
    async with indexed.pool:
        service = Retriever(indexed, None)
        result = await service.search(
            SearchRequest(question="가상", origin="attachment")
        )
        hits = {h.analysis_id: h for h in result.hits}
        assert set(hits) == {71, 82}
        assert {h.origin for h in hits.values()} == {"attachment"}
        assert hits[71].chunk_id == "extra"
        assert hits[82].source_url == "https://example.org/example.pdf"
        assert hits[82].locator == "2"
        body = await service.search(SearchRequest(question="가상", origin="notice"))
        assert [(h.analysis_id, h.origin) for h in body.hits] == [(71, "notice")]
    with psycopg.connect(test_url) as db:
        assert db.execute(
            "SELECT origin FROM crawl.chunks WHERE source_id='kau-main' AND notice_id='b'"
        ).fetchone() == ("pdf",)


@pytest.mark.integration
@pytest.mark.anyio
async def test_attachment_bonus_for_both_storage_formats(indexed):
    encoder = Mock()
    encoder.encode.return_value = [X]
    async with indexed.pool:
        async with indexed.repository() as repo:
            for chunk in await repo.pending_chunks():
                assert await repo.put_embedding(chunk, X)
        service = Retriever(indexed, encoder)
        # Equal cosine similarity and no keyword overlap isolate the attachment bonus.
        for question, origin, expected in [
            ("PDF", None, 1.05),
            ("PDF", "attachment", 1.0),
            ("천문대", None, 1.0),
        ]:
            result = await service.search(
                SearchRequest(question=question, origin=origin)
            )
            assert [h.analysis_id for h in result.hits] == [71, 82]
            assert [h.score for h in result.hits] == pytest.approx([expected, expected])
            if question == "PDF":
                assert all(h.origin == "attachment" for h in result.hits)


@pytest.mark.integration
@pytest.mark.anyio
async def test_rerank_expands_before_limit_and_preserves_evidence(indexed):
    model = Mock()
    model.score.return_value = [-3.0, -1.0]
    async with indexed.pool:
        query = SearchRequest(question="가상", origin="attachment")
        original = await Retriever(indexed, None).search(query)
        assert len(original.hits) == 2
        service = Retriever(indexed, None, reranker=model, mode="fixed")
        result = await service.search(query.model_copy(update={"limit": 1}))
        model.score.assert_called_once_with("가상", [h.body for h in original.hits])
        assert result.plan.limit == 1
        assert result.rerank_status == "applied"
        assert result.hits == [
            original.hits[1].model_copy(update={"rerank_score": -1.0})
        ]
        model.score.return_value = [0.0, 0.0]
        tied = await service.search(query)
        assert [h.analysis_id for h in tied.hits] == [
            h.analysis_id for h in original.hits
        ]


@pytest.mark.integration
@pytest.mark.anyio
async def test_adaptive_rerank_skips_small_and_general_queries(indexed):
    model = Mock()
    model.score.return_value = [1.0, 2.0]
    async with indexed.pool:
        service = Retriever(indexed, None, reranker=model, mode="adaptive")
        for query in [
            SearchRequest(question="가상"),
            SearchRequest(question="천문대 목록"),
            SearchRequest(question="가상 목록", board="academic"),
        ]:
            assert (await service.search(query)).rerank_status == "skipped"
        model.score.assert_not_called()
        for question in ["가상 목록", "가상 비교"]:
            result = await service.search(SearchRequest(question=question))
            assert result.rerank_status == "applied"
            assert len({h.analysis_id for h in result.hits}) == 2


@pytest.mark.integration
@pytest.mark.anyio
async def test_bad_reranker_falls_back_to_original_order(indexed, caplog):
    model = Mock()
    async with indexed.pool:
        service = Retriever(indexed, None, reranker=model, mode="fixed")
        query = SearchRequest(question="가상", limit=1)
        original = await Retriever(indexed, None).search(query)
        bad = [
            None,
            [],
            [1.0],
            [1, 2, 3],
            [None, 1],
            [False, True],
            [float("inf"), 1],
            [1, float("nan")],
            RuntimeError("private-text"),
        ]
        model.score.side_effect = bad
        for _ in bad:
            result = await service.search(query)
            assert result.hits == original.hits
            assert result.rerank_status == "fallback"
        assert "private-text" not in caplog.text


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["off", "fixed"])
async def test_rerank_api_contract(indexed, settings, mode):
    model = Mock()
    model.score.return_value = [0.1, 0.8]
    app = create_app(
        settings.model_copy(update={"reranker_mode": mode}), reranker=model
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        q = {"question": "가상", "limit": 1}
        response = await client.post(URL, json=q, headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert len(body["hits"]) == 1
        hit = body["hits"][0]
        assert hit["similarity"] is None
        if mode == "off":
            model.score.assert_not_called()
            assert "rerank_status" not in body and "rerank_score" not in hit
        else:
            assert body["rerank_status"] == "applied"
            assert hit["rerank_score"] == 0.8


@pytest.mark.integration
@pytest.mark.anyio
async def test_vector_rerank_after_release_and_live_filters(indexed, test_url):
    encoder = Mock()
    encoder.encode.return_value = [X]
    async with indexed.pool:
        async with indexed.repository() as repo:
            for chunk in await repo.pending_chunks():
                assert await repo.put_embedding(chunk, X)

        class CheckPool:
            def score(self, question, documents):
                stats = indexed.pool.get_stats()
                assert stats["pool_available"] == stats["pool_size"]
                assert documents == ["가상 장학금", "가상 첨부 본문"]
                return [-10.0, 1.0]

        service = Retriever(indexed, encoder, reranker=CheckPool(), mode="fixed")
        request = SearchRequest(question="PDF", limit=1)
        result = await service.search(request)
        assert result.rerank_status == "applied"
        assert result.hits[0].analysis_id == 82
        assert result.hits[0].score == pytest.approx(1.05)
        assert result.hits[0].rerank_score == 1.0
        with psycopg.connect(test_url) as db:
            db.execute(
                "UPDATE crawl.notices SET status='privacy_review' WHERE notice_id='b'"
            )
        filtered = await service.search(request)
        assert filtered.rerank_status == "skipped"
        assert [h.analysis_id for h in filtered.hits] == [71]


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["off", "multi"])
async def test_query_api_conditions_and_conflict_order(
    indexed, settings, test_url, mode
):
    with psycopg.connect(test_url) as db:
        db.execute(
            "UPDATE crawl.notices SET title='2023년 1학기 장학금' WHERE notice_id='a'"
        )
        db.execute(
            "UPDATE crawl.notices SET title='2027년 1학기 장학금' WHERE notice_id='b'"
        )
    model = Mock()
    model.score.return_value = [-2.0, -2.0]
    app = create_app(
        settings.model_copy(update={"query_mode": mode, "reranker_mode": "adaptive"}),
        reranker=model,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        payload = {
            "question": "2027년 가상 장학금 목록과 지원 자격",
            "origin": "attachment",
        }
        r = (
            (await client.post(URL, json=payload, headers=AUTH))
            .raise_for_status()
            .json()
        )
        assert r["rerank_status"] == "applied"
        assert all(x["origin"] == "attachment" for x in r["hits"])
        if mode == "off":
            assert "understanding" not in r
            assert "condition_checks" not in r["hits"][0]
            assert r["hits"][0]["analysis_id"] == 71
        else:
            assert r["understanding"]["years"] == [2027]
            assert [x["analysis_id"] for x in r["hits"]] == [82, 71]
            assert [x["condition_checks"]["years"] for x in r["hits"]] == [True, False]
            payload["limit"] = 1
            model.score.side_effect = RuntimeError()
            r = (
                (await client.post(URL, json=payload, headers=AUTH))
                .raise_for_status()
                .json()
            )
            assert r["rerank_status"] == "fallback"
            assert [x["analysis_id"] for x in r["hits"]] == [82]


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["conditions", "multi"])
@pytest.mark.parametrize(
    ("question", "first", "second", "key"),
    [
        ("1~4학년 대상 가상 행사 목록", "2학년", "5학년", "grades"),
        ("휴학생 제외 가상 행사 목록", "재학생", "휴학생", "enrollment"),
        ("2학년 가상 행사 목록", "2학년", "2학년 지원 금지", "grades"),
    ],
)
async def test_eligibility_before_final_limit(
    indexed, test_url, mode, question, first, second, key
):
    with psycopg.connect(test_url) as db:
        for notice, target in [("a", first), ("b", second)]:
            db.execute(
                "UPDATE crawl.chunks SET body=%s WHERE notice_id=%s AND source_id='kau-main'",
                ("가상 행사\n신청 대상: " + target, notice),
            )
    model = Mock()
    # Force the conflicting notice ahead of the eligible one before condition checks.
    model.score.side_effect = lambda _, docs: [
        float(doc.endswith(second)) for doc in docs
    ]
    async with indexed.pool:
        service = Retriever(
            indexed, None, reranker=model, mode="adaptive", query_mode=mode
        )
        request = SearchRequest(question=question, limit=1)
        result = await service.search(request)
        assert result.rerank_status == "applied"
        assert [h.analysis_id for h in result.hits] == [71]
        assert result.hits[0].condition_checks[key] is True
        both = await service.search(request.model_copy(update={"limit": 2}))
        assert both.hits[1].condition_checks[key] is False


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["conditions", "multi"])
async def test_explanation_keeps_negative_evidence_but_list_prefers_matches(
    indexed, test_url, mode
):
    with psycopg.connect(test_url) as db:
        db.execute("""UPDATE crawl.chunks SET body='가상 장학금 신청 대상: 3학년 이상'
                        WHERE notice_id='a'""")
        db.execute("""UPDATE crawl.chunks SET body='가상 신청 대상: 2학년'
                        WHERE notice_id='b'""")
    async with indexed.pool:
        service = Retriever(indexed, None, query_mode=mode)
        explanation = await service.search(
            SearchRequest(question="가상 장학금 2학년도 되나요?")
        )
        assert explanation.understanding.verify_eligibility
        assert explanation.hits[0].analysis_id == 71
        assert explanation.hits[0].condition_checks["grades"] is False
        listing = await service.search(
            SearchRequest(question="2학년 대상 가상 장학금 목록")
        )
        assert not listing.understanding.verify_eligibility
        assert listing.hits[0].analysis_id == 82
        # A relative clause is not an eligibility question. Verify that
        # applying limit=1 keeps the matching notice, including after BGE.
        query = SearchRequest(
            question="2학년이 신청할 수 있는 가상 장학금 알려줘", limit=1
        )
        model = Mock()
        model.score.side_effect = lambda _, docs: [
            float("3학년" in doc) for doc in docs
        ]
        reranked = Retriever(
            indexed, None, mode="adaptive", reranker=model, query_mode=mode
        )
        for engine in [service, reranked]:
            result = await engine.search(query)
            assert result.plan.strategy == "list"
            assert not result.understanding.verify_eligibility
            assert [h.analysis_id for h in result.hits] == [82]
        assert result.rerank_status == "applied"
        fixed = Retriever(indexed, None, mode="fixed", reranker=model, query_mode=mode)
        for engine in [service, fixed]:
            result = await engine.search(
                SearchRequest(question="가상 장학금 2학년도 신청 가능한가요?")
            )
            assert result.understanding.verify_eligibility
            assert result.hits[0].analysis_id == 71
            assert result.hits[0].condition_checks["grades"] is False
