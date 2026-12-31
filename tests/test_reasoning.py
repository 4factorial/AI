from datetime import date, time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app
from app.reasoning.engine import ReasonRequest
from app.reasoning.service import reason, targets
from app.retrieval.store import Evidence

TODAY = date(2028, 2, 29)
WINDOW = "접수 기간: 2028-02-28 09:00 ~ 2028-03-01 15:30"


def hit(body=WINDOW, title="초록 캠프", n=1):
    return Evidence(
        analysis_id=n,
        notice_id=str(n + 100),
        title=title,
        board="general",
        notice_url="https://example.org",
        chunk_id="x",
        origin="notice",
        source_url="https://example.org",
        locator="body",
        body=body,
        similarity=None,
        bm25=1,
        score=1,
    )


async def solve(question, body=WINDOW, **kwargs):
    req = ReasonRequest(question=question, today=TODAY, targets=["초록 캠프"], **kwargs)
    return await reason(Mock(), req, initial=[hit(body)])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "question,value,unit",
    [
        ("마감까지 며칠 남았어?", 1, "일"),
        ("접수 기간은 총 며칠?", 3, "일"),
        ("신청 기간 양끝 제외 며칠?", 1, "일"),
        ("마감까지 몇 분 남았어?", 1650, "분"),
        ("지금 신청 가능해?", "open", None),
        ("내일 마감 맞아?", True, None),
        ("다음 주 마감 맞아?", False, None),
        ("2028-03-01 15:33에 제출하면 시한과 몇 분 차이?", -3, "분"),
        ("신청 마감은 언제?", "2028-03-01T15:30:00+09:00", None),
    ],
)
async def test_dates(question, value, unit):
    result = await solve(question, at=time(12))
    assert (result.status, result.value, result.unit) == ("computed", value, unit)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "clock,expected",
    [
        ("08:59", "upcoming"),
        ("09:00", "open"),
        ("15:00", "open"),
        ("15:01", "closed"),
        (None, None),
    ],
)
async def test_boundaries(clock, expected):
    result = await solve(
        "지금 신청 가능해?", "접수 기간: 2028-02-29 09:00 ~ 2028-02-29 15:00", at=clock
    )
    assert result.value == expected
    if expected is None:
        assert result.status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,body,value,unit",
    [
        ("장학금 총액", "월 장학금: 12만원\n지급 기간: 6개월", 720000, "원"),
        ("전체 지원금 합계", "1인당 지원금: 5,000원\n선발 인원: 15명", 75000, "원"),
        ("3시간 총 비용", "시간당 요금: 8천원", 24000, "원"),
        ("21학점 신청하면 몇 학점 초과?", "수강 한도: 18학점", 3, "학점"),
        ("11학점 신청하고 잔여 학점은?", "최대 학점: 16학점", 5, "학점"),
        ("모집 남은 인원", "모집 인원: 10명\n신청 인원: 12명", 0, "명"),
        ("활동 시간은 총 몇 분?", "활동 시간: 1시간 15분", 75, "분"),
        ("실습과 강의 합계는 몇 분?", "실습 시간: 45분\n강의 시간: 2시간", 165, "분"),
    ],
)
async def test_units(q, body, value, unit):
    result = await solve(q, body)
    assert (result.value, result.unit) == (value, unit)
    assert result.selected_ids == [1]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,body",
    [
        ("신청 마감까지 며칠?", "신청 기간: 2월 1일 ~ 3월 1일"),
        ("신청 마감까지 몇 분?", "신청 마감: 2028-03-01"),
        ("신청 마감까지 며칠?", "신청 마감: 2028-02-30"),
        ("지원금 총액", "월 지원금: 2만원\n월 지원금: 5만원\n지원 기간: 4개월"),
        ("장학금 총액", "월 장학금: 10만원"),
        ("총 몇 분?", "활동 시간: 3시간 99분"),
        ("1.5시간 총 비용", "시간당 요금: 8천원"),
        ("남은 인원", "정원: 20명\n참가비: 10만원"),
    ],
)
async def test_no_invention(q, body):
    r = await solve(q, body, at=time(13))
    assert r.status == "insufficient" and r.value is None and not r.selected_ids


@pytest.mark.anyio
async def test_names_and_ties():
    req = ReasonRequest(
        question="「초록 캠프」와 「가을 연수」 중 마감이 더 빠른 곳은?", today=TODAY
    )
    r = await reason(Mock(), req, initial=[hit(), hit(title="가을 연수", n=2)])
    assert r.selected_ids == [1, 2]
    assert r.operands[1] == r.operands[2]
    r = await reason(
        Mock(), req, initial=[hit(), hit("신청 마감: 2028-03-01", "가을 연수", 2)]
    )
    assert r.status == "insufficient"


@pytest.mark.anyio
async def test_supplement_and_day_scope():
    req = ReasonRequest(
        question="일반공지에서 「초록 캠프」와 「가을 연수」 지원금 차이",
        origin="notice",
        limit=1,
        today=TODAY,
    )
    svc = Mock()
    svc.search = AsyncMock(
        side_effect=[
            Mock(hits=[hit("지원금: 10만원")]),
            Mock(hits=[hit("지원금: 7만원", "가을 연수", 2)]),
        ]
    )
    result = await reason(svc, req)
    assert result.value == 30000 and result.unit == "원"
    assert result.candidate_ids == [1, 2] and result.added_ids == [2]
    assert result.operands == {1: 100000, 2: 70000}
    assert all(c.kwargs["today"] == TODAY for c in svc.search.call_args_list)
    query = svc.search.call_args.args[0]
    assert (query.board, query.origin, query.question) == (
        "general",
        "notice",
        "가을 연수",
    )


@pytest.mark.anyio
async def test_ambiguous_and_missing_must_not_win():
    req = ReasonRequest(question="마감일 비교", targets=["캠프", "연수"], today=TODAY)
    svc = Mock(search=AsyncMock(return_value=Mock(hits=[])))
    r = await reason(svc, req, initial=[hit(), hit(title="푸른 캠프", n=2)])
    assert r.status == "insufficient" and set(r.missing) == {"캠프", "연수"}


@pytest.mark.anyio
async def test_list_tracks_partial_and_empty():
    req = ReasonRequest(question="모집 인원 10명 이상인 곳만 목록", today=TODAY)
    r = await reason(Mock(), req, initial=[hit("정원: 10명"), hit("정원: 미정", n=2)])
    assert r.status == "partial" and r.unresolved_ids == [2] and r.selected_ids == [1]
    r = await reason(Mock(), req, initial=[hit("정원: 9명")])
    assert r.status == "computed" and r.selected_ids == []


def test_school_year_and_term():
    req = ReasonRequest(
        question="2027학년도 하계 하늘대와 2028학년도 1학기 하늘대 교류 마감 비교",
        today=TODAY,
    )
    assert targets(req) == ["2027 하계 하늘대", "2028 1학기 하늘대"]


@pytest.mark.parametrize(
    "bad",
    [
        {"targets": ["이름"] * 7},
        {"at": "13:00Z"},
        {"today": "2027-02-29"},
        {"limit": 0},
    ],
)
def test_validation(bad):
    with pytest.raises(ValidationError):
        ReasonRequest(**({"question": "신청 마감", "today": TODAY} | bad))


@pytest.mark.integration
@pytest.mark.anyio
async def test_local_endpoint_and_clock(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures" / "database.sql").read_text())
        for notice, title, count in [
            ("a", "초록 캠프", 10),
            ("b", "가을 연수", 20),
            ("c", "가을 연수", 100),
        ]:
            db.execute(
                "UPDATE crawl.notices SET title=%s WHERE notice_id=%s", (title, notice)
            )
            db.execute(
                "UPDATE crawl.chunks SET body=%s WHERE notice_id=%s",
                (f"{title}\n모집 인원: {count}명\n{WINDOW}", notice),
            )
    app = create_app(settings.model_copy(update={"query_mode": "multi"}))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        payload = {
            "question": "「초록 캠프」와 「가을 연수」 중 모집 인원이 더 많은 곳은?",
            "today": str(TODAY),
            "limit": 1,
        }
        assert (await client.post("/v1/reason", json=payload)).status_code == 401
        client.headers.update({"Authorization": "Bearer test-only"})
        data = (await client.post("/v1/reason", json=payload)).raise_for_status().json()
        assert data["selected_ids"] == [82] and len(data["added_ids"]) == 1
        assert set(data["candidate_ids"]) == {71, 82}
        payload["question"] = "「초록 캠프」 현재 신청 가능해?"
        data = (await client.post("/v1/reason", json=payload)).raise_for_status().json()
        assert data["value"] == "open"
        assert data["evidence"][0]["condition_checks"]["open"] is True


@pytest.mark.anyio
async def test_ambiguous_topic_and_unsupported_query():
    result = await reason(
        Mock(), ReasonRequest(question="마감까지 며칠?", today=TODAY), initial=[hit()]
    )
    assert result.status == "insufficient" and result.candidate_ids == [1]
    other = await solve("주차장 위치는?")
    assert other.status == "unsupported"
    eligibility = await solve("2학년도 신청 가능해?")
    assert eligibility.status == "insufficient"


@pytest.mark.anyio
async def test_comparison_partial_coverage_is_not_a_winner():
    service = Mock(search=AsyncMock(return_value=Mock(hits=[])))
    req = ReasonRequest(
        question="마감이 더 빠른 곳은?", targets=["초록 캠프", "봄 행사"], today=TODAY
    )
    r = await reason(service, req, initial=[hit()])
    assert r.missing == ["봄 행사"] and not r.selected_ids
    assert r.status == "insufficient"


@pytest.mark.anyio
async def test_per_subject_schedule_and_explicit_deadline():
    req = ReasonRequest(
        question="「초록 캠프」와 「봄 행사」 수업 시작일을 나란히 알려줘", today=TODAY
    )
    a = hit("수업 기간: 2028.03.01 ~ 2028.06.10")
    b = hit("강의 기간: 2028-03-07 ~ 2028-05-21", "봄 행사", 2)
    r = await reason(Mock(), req, initial=[a, b])
    assert r.operands == {1: "2028-03-01", 2: "2028-03-07"}
    assert r.status == "computed"
    result = await solve(
        "마감 다음 날부터 개강 전날까지 며칠?",
        WINDOW + "\n수업 기간: 2028.03.07 ~ 2028.05.20",
    )
    assert result.value == 5


@pytest.mark.anyio
async def test_tie_and_incompatible_measurements():
    req = ReasonRequest(
        question="「초록 캠프」와 「봄 행사」 중 정원이 더 많은 곳은?", today=TODAY
    )
    first = hit("모집 인원: 20명")
    other = hit("정원: 20명", "봄 행사", 2)
    r = await reason(Mock(), req, initial=[first, other])
    assert r.selected_ids == [1, 2]
    other.body = "정원: 15학점"
    r = await reason(Mock(), req, initial=[first, other])
    assert r.status == "insufficient" and not r.selected_ids


@pytest.mark.anyio
async def test_no_target_fanout_over_six():
    svc = Mock(search=AsyncMock())
    req = ReasonRequest(
        question=" ".join(f"「행사{i}」" for i in range(7)) + " 마감 비교", today=TODAY
    )
    result = await reason(svc, req, initial=[])
    assert result.status == "insufficient"
    svc.search.assert_not_called()


@pytest.mark.anyio
async def test_next_week_list_across_year_and_undecided():
    req = ReasonRequest(
        question="다음 주 마감되는 곳만 알려줘", today=date(2027, 12, 31)
    )
    hits = [
        hit("신청 마감: 2028-01-03"),
        hit("신청 마감: 2028-01-01", n=2),
        hit("미정", n=3),
    ]
    r = await reason(Mock(), req, initial=hits)
    assert r.selected_ids == [1] and r.unresolved_ids == [3] and r.status == "partial"


@pytest.mark.anyio
async def test_eligibility_list_does_not_promote_ineligible():
    req = ReasonRequest(question="2학년 대상 프로그램 목록", today=TODAY)
    r = await reason(
        Mock(),
        req,
        initial=[
            hit("신청 대상: 3학년 이상"),
            hit("신청 대상: 1~3학년", n=2),
            hit("대상 미정", n=3),
        ],
    )
    assert r.status == "partial" and r.selected_ids == [2] and r.unresolved_ids == [3]


@pytest.mark.anyio
async def test_no_config_and_invalid_date():
    app = create_app(
        Settings(_env_file=None, ai_api_key="test-only", database_url=None)
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer test-only"},
        ) as client,
    ):
        assert (
            await client.post(
                "/v1/reason", json={"question": "지원금 총액", "today": "2027-01-01"}
            )
        ).status_code == 503
        assert (
            await client.post(
                "/v1/reason", json={"question": "지원금 총액", "today": "invalid"}
            )
        ).status_code == 422


def test_last_school_before_period():
    req = ReasonRequest(
        question="2027학년도 하계 학점교류 후보는 하늘대, 바다대. 마감일 비교",
        today=TODAY,
    )
    assert targets(req) == ["2027 하계 하늘대", "2027 하계 바다대"]


@pytest.mark.anyio
async def test_unrelated_question_does_not_become_a_list():
    r = await solve("2027년 프로그램 참여자 중 만족도는 몇 점이야?")
    assert r.status == "unsupported" and not r.selected_ids


@pytest.mark.anyio
async def test_multiple_opening_day_ties():
    req = ReasonRequest(
        question="개강일이 가장 빠른 곳은?",
        targets=["가을 연수", "초록 캠프", "구름 교류"],
        today=TODAY,
    )
    hits = [
        hit(f"수업 기간: 2028-03-0{day} ~ 2028-04-10", name, i)
        for i, (name, day) in enumerate(zip(req.targets, [4, 1, 1], strict=True), 1)
    ]
    result = await reason(Mock(), req, initial=hits)
    assert result.selected_ids == [2, 3]
    assert result.operands[1] == "2028-03-04"


@pytest.mark.anyio
async def test_invalid_time_filter_is_unresolved():
    result = await solve("마감 시각이 25:30인 곳 목록")
    assert result.status == "partial" and result.unresolved_ids == [1]
