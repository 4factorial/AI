from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app
from app.reasoning.engine import ReasonRequest, operation
from app.reasoning.linking import winner
from app.reasoning.service import reason
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence

TODAY = date(2028, 4, 1)
QUESTION = "별빛 천체 관측 신청 마감까지 며칠?"


def notice(n, title="별빛 천체 관측 참가자 모집", **kw):
    return Evidence(
        analysis_id=n,
        notice_id=str(n),
        title=title,
        notice_url="https://example.org/notice",
        source_url="https://example.org",
        origin="notice",
        chunk_id="c",
        locator="body",
        board="general",
        body=f"신청 마감: 2028-04-{n + 1:02}",
        score=1,
        bm25=1,
        similarity=kw.get("similarity"),
        rerank_score=kw.get("logit"),
    )


def service():
    svc = Retriever(Mock(), None)
    svc.analyzer.nouns = Mock(side_effect=lambda text: set(text.split()))
    return svc


async def ask(hits, mode="adaptive", question=QUESTION, svc=None, **fields):
    req = ReasonRequest(question=question, today=TODAY, **fields)
    return await reason(svc or service(), req, initial=hits, linking=mode)


def test_config_and_word_boundary():
    assert (
        Settings(_env_file=None, entity_linking="adaptive").entity_linking == "adaptive"
    )
    with pytest.raises(ValidationError):
        Settings(_env_file=None, entity_linking="unknown")
    assert operation("기초과정마감까지며칠") == "date"
    assert operation("수강한도몇학점초과") == "number"


@pytest.mark.anyio
async def test_off_preserves_payload_and_original_exact_title():
    r = await ask([notice(1)], "off")
    assert r.status == "insufficient" and "link_method" not in r.model_dump()
    svc = service()
    svc.link_scores = AsyncMock()
    r = await ask([notice(1, "별빛 천체 관측")], svc=svc)
    assert r.value == 1 and r.link_method is None
    svc.link_scores.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "mode", ["keywords", "fuzzy", "semantic", "reranker", "metadata", "adaptive"]
)
async def test_links_one_notice_in_either_order(mode):
    candidates = [
        notice(1, similarity=0.8, logit=2),
        notice(2, "행복 문화 산책", similarity=0.5, logit=-1),
    ]
    for hits in (candidates, candidates[::-1]):
        r = await ask(hits, mode)
        assert r.link_method == mode and r.selected_ids == [1]
        assert r.value == 1 and r.unit == "일" and r.evidence == [candidates[0]]


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["semantic", "reranker"])
async def test_no_substitute_for_missing_model_scores(mode):
    r = await ask([notice(1)], mode)
    assert r.status == "insufficient" and not r.evidence


@pytest.mark.parametrize(
    "scores", [[], [0.9, 0.9], [0.51, 0.50], [0.4], [0.9, float("nan")]]
)
def test_threshold_margin_and_nonfinite(scores):
    assert winner(scores, 0.5, 0.05) is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "prefix", ["2027학년도 1학기", "2028학년도 2학기", "2028학년도 동계"]
)
async def test_term_conflict_even_if_top_ranked(prefix):
    a = notice(1, prefix + " 별빛 천체 관측 안내", similarity=0.99, logit=4)
    r = await ask([a], question="2028년 1학기 " + QUESTION)
    assert not r.evidence


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["metadata", "adaptive"])
async def test_ambiguous_year_and_department(mode):
    a = notice(1, "[과학관] 별빛 천체 관측 모집", similarity=0.95, logit=4)
    b = notice(2, "[박물관] 별빛 천체 관측 안내", similarity=0.4, logit=-1)
    assert not (await ask([a, b], mode)).evidence
    r = await ask([a, b], mode, "박물관 " + QUESTION)
    assert r.selected_ids == [2]
    assert not (
        await ask(
            [notice(1, "2027년 별빛 천체 관측"), notice(2, "2028년 별빛 천체 관측")],
            mode,
        )
    ).evidence


@pytest.mark.anyio
async def test_unsupported_missing_and_multi_subject():
    a, b = notice(1), notice(2, "우주 비행 훈련 안내")
    assert not (await ask([])).evidence
    assert not (await ask([a], question="신청 마감까지 며칠?")).evidence
    r = await ask([a, b], question=QUESTION + " 또 우주 비행 훈련 마감까지 며칠?")
    assert r.status == "insufficient" and not r.selected_ids and r.evidence == [a, b]
    assert not (await ask([a], question=QUESTION + " 또 다른 과정은?")).evidence


@pytest.mark.anyio
async def test_legacy_inputs_respect_board_and_origin():
    a = notice(1)
    assert not (await ask([a], board="academic")).evidence
    assert not (await ask([a], origin="attachment")).evidence
    assert not (await ask([a], question="학사공지에서 " + QUESTION)).evidence


@pytest.mark.anyio
@pytest.mark.parametrize(
    "output", [[0.5, 0.3], [float("inf")], RuntimeError("offline")]
)
async def test_optional_providers_fail_without_guessing(output):
    svc = service()
    svc.reranker = Mock()
    svc._score_candidates = AsyncMock(return_value=output)
    if isinstance(output, Exception):
        svc._score_candidates.side_effect = output
    svc.analyzer.nouns.side_effect = ImportError
    assert not (await ask([notice(1)], "reranker", svc=svc)).evidence
    assert not (await ask([notice(1)], "keywords", svc=svc)).evidence
    assert (await ask([notice(1)], svc=svc)).selected_ids == [1]


@pytest.mark.anyio
async def test_bge_reuses_scores_and_rescores_incomplete_batches():
    svc = service()
    svc.reranker = Mock()
    svc._score_candidates = AsyncMock(return_value=[-3, 4])
    assert (await ask([notice(1, logit=3)], "reranker", svc=svc)).selected_ids == [1]
    svc._score_candidates.assert_not_awaited()
    r = await ask([notice(1, logit=3), notice(2)], "reranker", svc=svc)
    assert r.selected_ids == [2]
    svc._score_candidates.assert_awaited_once()


@pytest.mark.integration
@pytest.mark.anyio
async def test_api_uses_only_selected_board_and_eligible_notices(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())
        db.execute("UPDATE crawl.notices SET title='별빛 천체 관측 모집 안내'")
        db.execute("UPDATE crawl.notices SET category='academic' WHERE notice_id='b'")
        db.execute("""UPDATE crawl.chunks SET body='별빛 천체 관측 신청 마감: ' ||
          CASE WHEN notice_id='b' THEN '2028-04-03' ELSE '2028-04-02' END""")
    app = create_app(settings.model_copy(update={"entity_linking": "adaptive"}))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer test-only"},
        ) as api,
    ):
        for board, ids, val in [
            (None, [], None),
            ("academic", [82], 2),
            ("general", [71], 1),
        ]:
            r = (
                (
                    await api.post(
                        "/v1/reason",
                        json={
                            "question": QUESTION,
                            "today": str(TODAY),
                            "board": board,
                        },
                    )
                )
                .raise_for_status()
                .json()
            )
            assert r["selected_ids"] == ids and r["value"] == val
            if ids:
                assert r["link_method"] == "adaptive" and r["candidate_ids"] == ids


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q",
    [
        "2028년 1학기 신청 마감까지 며칠?",
        "별빛 천체 관측 말고 다른 행사의 신청 마감은?",
    ],
)
async def test_adaptive_avoids_generic_or_excluded_subjects(q):
    result = await ask([notice(1, similarity=0.98, logit=3)], question=q)
    assert not result.evidence and not result.selected_ids
