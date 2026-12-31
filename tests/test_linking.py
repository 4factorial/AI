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


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["metadata", "adaptive"])
@pytest.mark.parametrize(
    ("requested", "actual"),
    [
        ("박물관", "과학관"),
        ("[문화원]", "박물관"),
        ("도서관", "중앙도서관"),
        ("학생지원센터에서", "취업지원센터"),
    ],
)
async def test_missing_agency_does_not_select_a_different_one(mode, requested, actual):
    a = notice(1, f"[{actual}] 별빛 천체 관측 모집", similarity=0.99, logit=9)
    result = await ask([a], mode, requested + " " + QUESTION)
    assert result.status == "insufficient" and not result.evidence
    assert result.selected_ids == [] and result.value is None


@pytest.mark.anyio
@pytest.mark.parametrize("join", ["그리고", "또", "또한", "및"])
@pytest.mark.parametrize("first", ["별빛 천체 관측", "「별빛 천체 관측」"])
async def test_joined_deadlines_do_not_drop_second_request(first, join):
    a = notice(1, "별빛 천체 관측")
    b = notice(2, "우주 비행 훈련 안내")
    q = f"{first} 신청 마감까지 며칠 남았고 {join} 우주 비행 훈련 마감까지 며칠 남았어?"
    r = await ask([a, b], question=q)
    assert r.evidence == [a, b]
    assert r.status == "insufficient" and not r.selected_ids and r.value is None
    partial = await ask([a], question=q)
    assert partial.status == "insufficient" and not partial.selected_ids
    assert partial.value is None


@pytest.mark.anyio
async def test_joined_fallback_does_not_reintroduce_wrong_agency():
    a = notice(1, "[과학관] 별빛 천체 관측 신청 안내")
    b = notice(2, "우주 비행 훈련 모집 안내")
    r = await ask(
        [a, b],
        question="박물관 별빛 천체 관측 신청 마감은 언제야 그리고 우주 비행 훈련 마감은 언제야?",
    )
    assert a not in r.evidence
    assert not r.selected_ids and r.status == "insufficient"


@pytest.mark.anyio
async def test_follow_up_is_not_an_independent_deadline():
    a = notice(1, "별빛 천체 관측").model_copy(
        update={"body": "신청 마감: 2028-04-02 10:00"}
    )
    q = "「별빛 천체 관측」 신청을 2028-04-02 09:30에 마치면 시한을 지킨 거야? 몇 분 차이지?"
    r = await ask([a], question=q)
    assert r.status == "computed" and r.value == 30 and r.unit == "분"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("query", "right", "wrong"),
    [
        ("2028 1학기", "2028학년도 1학기", "2027학년도 2학기"),
        ("28년 1학기", "2028 1학기", "2027학년도 1학기"),
        ("28학년도 겨울", "2028학년도 동계", "2028학년도 하계"),
        ("2028 2학기", "28년 2학기", "2028 1학기"),
        ("제 2차 모집", "2차", "12차"),
        ("2차", "제2차", "1차"),
        ("추가모집", "추가 모집", "재모집"),
        ("재모집", "재 모집", "추가모집"),
    ],
)
async def test_constraints_override_rank(query, right, wrong):
    other = notice(1, f"{wrong} 별빛 천체 관측 참가자 모집", similarity=0.99, logit=8)
    wanted = notice(2, f"{right} 별빛 천체 관측 참여자 모집", similarity=0.3, logit=-3)
    q = f"{query} {QUESTION}"
    r = await ask([other], question=q)
    assert not r.evidence and r.status == "insufficient"
    r = await ask([other, wanted], question=q)
    assert r.selected_ids == [2] and r.value == 2


@pytest.mark.anyio
@pytest.mark.parametrize("marker", ["2차", "추가 모집", "재모집"])
async def test_required_round_cannot_be_inferred_from_generic_title(marker):
    r = await ask(
        [notice(1, "별빛 천체 관측")],
        question=f"별빛 천체 관측 {marker} 마감까지 며칠?",
    )
    assert r.status == "insufficient" and not r.evidence


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["metadata", "adaptive"])
@pytest.mark.parametrize("quoted", [True, False])
async def test_calculation_clock_is_not_notice_year(mode, quoted):
    title = "2028학년도 별빛 천체 관측"
    a = notice(1, title if quoted else title + " 참가자 모집").model_copy(
        update={"body": "신청 마감: 2028-01-01 09:00"}
    )
    name = f"「{title}」" if quoted else title
    r = await ask([a], mode, f"{name} 신청 마감까지 2027-12-31 09:00 기준 몇 분?")
    assert r.status == "computed" and r.value == 1440 and r.unit == "분"
    assert r.selected_ids == [1]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("title", "question"),
    [
        ("별빛, 천체 관측", "「별빛, 천체 관측」 신청 마감까지 며칠?"),
        ("별빛 천체 관측", "「별빛 천체 관측」, 신청 마감까지 며칠?"),
        ("별빛 천체 관측", "별빛 천체 관측, 신청 마감까지 며칠?"),
        ("별빛 천체 관측", "「별빛 천체 관측」 신청 마감까지, 며칠 남았어?"),
        ("별빛, 천체 관측", "“별빛, 천체 관측”, 접수 마감까지 며칠?"),
        ("별빛, 천체 관측", '"별빛, 천체 관측" 신청 마감까지 며칠?'),
        ("별빛 신청 및 접수", "「별빛 신청 및 접수」 마감까지 며칠?"),
    ],
)
async def test_punctuation_does_not_split_one_subject(title, question):
    r = await ask([notice(1, title)], question=question)
    assert r.value == 1 and r.selected_ids == [1]


@pytest.mark.anyio
async def test_comma_between_two_requests_remains_a_boundary():
    a, b = notice(1, "별빛 천체 관측"), notice(2, "우주 비행 훈련")
    r = await ask(
        [a, b],
        question="「별빛 천체 관측」 신청 마감까지 며칠, 「우주 비행 훈련」 마감까지 며칠?",
    )
    assert r.status == "insufficient" and not r.selected_ids
    assert r.evidence == [a, b]


@pytest.mark.anyio
@pytest.mark.parametrize("join", ["그리고", "또", "또한", "및", ","])
@pytest.mark.parametrize(
    "first", ["신청 방법 알려줘", "접수처가 어디야", "준비 서류가 궁금해"]
)
async def test_mixed_requests_cannot_apply_second_deadline_to_first_notice(first, join):
    a = notice(1, "별빛 천체 관측")
    b = notice(2, "우주 비행 훈련")
    question = f"「별빛 천체 관측」 {first} {join} 우주 비행 훈련 신청 마감까지 며칠?"
    for hits in ([a, b], [a]):
        r = await ask(hits, question=question)
        assert r.status == "insufficient" and r.value is None and not r.selected_ids
        if len(hits) == 2:
            assert {h.analysis_id for h in r.evidence} == {1, 2}


@pytest.mark.anyio
async def test_join_within_quoted_title_is_not_a_separate_request():
    a = notice(1, "미래 그리고 우주")
    r = await ask([a], question="「미래 그리고 우주」, 신청 마감까지 며칠?")
    assert r.status == "computed" and r.selected_ids == [1]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "title,question",
    [
        ("미래 그리고 우주", "미래 그리고 우주 신청 마감까지 며칠?"),
        ("미래 그리고 우주", "미래  그리고   우주 신청 마감까지 며칠?"),
        ("우주 탐사 방법", "우주 탐사 방법, 신청 마감까지 며칠?"),
        ("기후, 그리고 미래", "기후, 그리고 미래 신청 마감까지 며칠?"),
        ("항공 기술 및 접수 방법", "항공 기술 및 접수 방법, 신청 마감까지 며칠?"),
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
async def test_unquoted_title_is_a_single_subject(title, question, explicit):
    a = notice(1, title)
    r = await ask([a], question=question, targets=[title] if explicit else [])
    assert r.status == "computed" and r.selected_ids == [1] and r.value == 1


@pytest.mark.anyio
async def test_join_after_full_title_still_splits():
    a = notice(1, "미래 그리고 우주")
    b = notice(2, "로봇 체험")
    r = await ask(
        [a, b],
        question="미래 그리고 우주 신청 방법 알려줘 그리고 로봇 체험 마감까지 며칠?",
    )
    assert r.status == "insufficient" and not r.selected_ids and r.value is None
    assert r.evidence == [a, b]
