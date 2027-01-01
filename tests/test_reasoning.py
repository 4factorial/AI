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
        ("접수 기간은 양끝 포함 총 며칠이야?", 3, "일"),
        ("신청 기간 양끝을 포함하면 며칠?", 3, "일"),
        ("신청 기간 양끝을 제외하면 며칠?", 1, "일"),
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
        ("1.5시간 10분 총 비용", "시간당 요금: 8천원"),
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
async def test_selected_board_limits_reused_and_supplemental_hits():
    req = ReasonRequest(
        question="일반공지에서 「초록 캠프」와 「가을 연수」 지원금 차이",
        board="academic",
        today=TODAY,
    )
    general = hit("지원금: 2만원")
    academic = hit("지원금: 9만원", "가을 연수", 2).model_copy(
        update={"board": "academic"}
    )
    svc = Mock(search=AsyncMock(return_value=Mock(hits=[])))
    result = await reason(svc, req, initial=[general, academic])
    assert result.status == "insufficient" and result.missing == ["초록 캠프"]
    assert result.candidate_ids == [2] and result.evidence == [academic]
    svc.search.assert_awaited_once()
    assert svc.search.call_args.args[0].board == "academic"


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


@pytest.mark.anyio
async def test_open_filter_composes_with_grades():
    req = ReasonRequest(question="2학년이 신청 가능한 프로그램 목록", today=TODAY)
    target = "신청 대상: 1~3학년 재학생\n"
    result = await reason(
        Mock(),
        req,
        initial=[
            hit(target + "신청 기간: 2028-02-01 ~ 2028-02-20"),
            hit(target + WINDOW, n=2),
            hit(target + "신청 기간: 미정", n=3),
            hit("신청 대상: 4학년\n" + WINDOW, n=4),
        ],
    )
    assert result.selected_ids == [2]
    assert result.unresolved_ids == [3] and result.status == "partial"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,body,expected",
    [
        (
            "1인당 지원금은 얼마씩 받게 돼?",
            "1인당 지원금: 5,000원\n선발 인원: 15명",
            5000,
        ),
        ("한 명당 지원금은 얼마야?", "1인당 지원금: 2만원", 20000),
        ("전체 지원금 총액은?", "1인당 지원금: 5,000원\n선발 인원: 15명", 75000),
        ("월 장학금 얼마씩 받아?", "월 장학금: 8만원\n지급 기간: 3개월", 80000),
        ("장학금 총액은?", "월 장학금: 8만원\n지급 기간: 3개월", 240000),
        ("1인당 지원금은 얼마야?", "월 지원금: 8만원\n지급 기간: 3개월", None),
        ("전체 지원금 총액은?", "1인당 지원금: 5만원", None),
    ],
)
async def test_payment_scope(q, body, expected):
    r = await solve(q, body)
    assert r.value == expected
    assert r.status == ("computed" if expected is not None else "insufficient")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "duration,expected",
    [
        ("3시간 30분", 28000),
        ("1.5시간", 12000),
        ("90분", 12000),
        ("2시간", 16000),
        ("3시간 60분", None),
        ("1.5시간 30분", None),
        ("1시간 30분 10초", None),
        ("1시간 반", None),
        ("-3시간", None),
        ("1분", None),
        ("1시간 또는 2시간", None),
    ],
)
async def test_complete_duration(duration, expected):
    r = await solve(duration + " 이용하면 총 비용은?", "시간당 요금: 8,000원")
    assert r.value == expected
    assert r.status == ("computed" if expected is not None else "insufficient")


@pytest.mark.anyio
async def test_unhandled_billing_rule_does_not_assume_prorating():
    r = await solve("1시간 30분 총 요금", "시간당 요금: 8천원\n1시간 단위 올림 과금")
    assert r.status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "anchor,days",
    [
        ("신청 시작", 9),
        ("접수 시작", 9),
        ("신청 마감", 19),
        ("개강", 21),
        ("종강", 25),
    ],
)
async def test_countdown_uses_requested_endpoint(anchor, days):
    req = ReasonRequest(
        question=anchor + "까지 며칠 남았어?", targets=["초록 캠프"], today="2027-03-01"
    )
    evidence = hit(
        "신청 기간: 2027-03-10 ~ 2027-03-20\n수업 기간: 2027-03-22 ~ 2027-03-26"
    )
    r = await reason(Mock(), req, initial=[evidence])
    assert (r.value, r.unit) == (days, "일")


@pytest.mark.anyio
async def test_start_time_countdown():
    r = await solve(
        "접수 시작까지 몇 분 남았어?",
        "신청 기간: 2028-02-29 14:00 ~ 2028-03-02 16:00",
        at="13:20",
    )
    assert (r.value, r.unit) == (40, "분")
    assert (
        await solve("신청 시작까지 며칠?", "신청 마감: 2028-03-01")
    ).status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q",
    ["수업 기간 차이는 며칠이야?", "강의 기간이 며칠 차이나?", "두 수업의 일수 차이"],
)
async def test_compare_inclusive_course_lengths(q):
    req = ReasonRequest(question=q, targets=["초록 캠프", "나무 교실"], today=TODAY)
    r = await reason(
        Mock(),
        req,
        initial=[
            hit("수업 기간: 2028-03-01 ~ 2028-03-10"),
            hit("강의 기간: 2028-06-01 ~ 2028-06-15", "나무 교실", 2),
        ],
    )
    assert (r.value, r.unit) == (5, "일")
    assert r.operands == {1: 10, 2: 15}


@pytest.mark.anyio
async def test_unresolved_candidates_are_preserved_but_not_cited():
    req = ReasonRequest(
        question="마감일 비교", targets=["초록 캠프", "여름"], today=TODAY
    )
    one = hit()
    a = hit(title="여름 학교", n=2)
    b = hit(title="여름 행사", n=3)
    svc = Mock(search=AsyncMock(return_value=Mock(hits=[one, b, a, b])))
    r = await reason(svc, req, initial=[one])
    assert r.candidate_ids == [1, 3, 2] and r.added_ids == [3, 2]
    assert r.evidence == [one] and r.missing == ["여름"]
    assert not r.selected_ids and r.status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,value",
    [
        ("내일 신청 가능해?", "closed"),
        ("모레 접수 가능해?", "closed"),
        ("어제 신청 가능해?", None),
        ("어제 오전 10시에 신청 가능해?", "open"),
        ("어제 8시에 신청 가능해?", "upcoming"),
        ("어제 25시에 신청 가능해?", None),
        ("어제와 내일 신청 가능해?", None),
    ],
)
async def test_availability_relative_to_requested_day(q, value):
    r = await solve(q, "신청 기간: 2028-02-28 09:00 ~ 2028-02-29 17:00", at="12:00")
    assert r.value == value
    assert r.status == ("insufficient" if value is None else "computed")


@pytest.mark.anyio
async def test_relative_list_across_year():
    req = ReasonRequest(
        question="내일 오후 5시 신청 가능한 행사 목록", today="2027-12-31", at="12:00"
    )
    result = await reason(
        Mock(),
        req,
        initial=[
            hit("접수 기간: 2027-12-30 ~ 2027-12-31"),
            hit("접수 기간: 2028-01-01 13:00 ~ 2028-01-01 17:00", n=2),
        ],
    )
    assert result.selected_ids == [2]


@pytest.mark.anyio
async def test_course_duration_takes_precedence_over_mentioned_endpoints():
    req = ReasonRequest(
        question="수업 시작부터 끝까지 더 긴 과정은? 일수를 비교해줘.",
        targets=["한빛 연수", "달빛 연수"],
        today=TODAY,
    )
    r = await reason(
        Mock(),
        req,
        initial=[
            hit("수업 기간: 2028-04-01 ~ 2028-04-22", "한빛 연수", 1),
            hit("수업 기간: 2028-04-01 ~ 2028-04-26", "달빛 연수", 2),
        ],
    )
    assert (r.selected_ids, r.operands, r.unit) == ([2], {1: 22, 2: 26}, "일")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "clock,expected",
    [
        ("오후 5시 반", []),
        ("17시 15분", [1]),
        ("오후 5시 16분", []),
        ("17:15", [1]),
        ("오후 5시", [1]),
        ("오후 5시 20분 3초", None),
        ("17:15:30", None),
        ("오후 5시 60분", None),
        ("오후 5시 10분 반", None),
    ],
)
async def test_compound_clock_not_truncated(clock, expected):
    req = ReasonRequest(
        question=f"내일 {clock}에 신청 가능한 행사 목록", today="2027-12-31"
    )
    r = await reason(
        Mock(), req, initial=[hit("신청 기간: 2027-12-01 ~ 2028-01-01 17:15")]
    )
    if expected is None:
        assert r.status == "partial" and r.unresolved_ids == [1]
    else:
        assert r.status == "computed" and r.selected_ids == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,days",
    [
        ("신청 시작부터 마감까지 기간은 총 며칠?", 11),
        ("접수 시작부터 종료까지 며칠이야?", 11),
        ("신청 시작일부터 마감일까지 양끝 제외 며칠?", 9),
        ("개강일부터 종강일까지 며칠이야?", 6),
        ("수업 시작부터 끝까지 총 며칠?", 6),
        ("신청 기간 시작까지 며칠 남았어?", 9),
        ("신청 기간 마감까지 며칠 남았어?", 19),
    ],
)
async def test_full_period_is_not_a_countdown(q, days):
    req = ReasonRequest(question=q, today="2027-03-01", targets=["초록 캠프"])
    r = await reason(
        Mock(),
        req,
        initial=[
            hit(
                "신청 기간: 2027-03-10 ~ 2027-03-20\n수업 기간: 2027-04-01 ~ 2027-04-06"
            )
        ],
    )
    assert (r.status, r.value, r.unit) == ("computed", days, "일")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,expected",
    [
        ("신청 시작부터 수업 종료까지 며칠?", 28),
        ("접수 시작일부터 종강일까지 기간은 총 며칠?", 28),
        ("접수 시작일부터 개강일까지 며칠?", 23),
        ("신청 마감부터 개강까지 며칠?", 13),
        ("신청 마감 다음 날부터 개강 전날까지 며칠?", 11),
        ("수업 시작일부터 종료일까지 총 며칠?", 6),
        ("개강부터 신청 마감까지 며칠?", None),
    ],
)
async def test_cross_period_endpoints(q, expected):
    req = ReasonRequest(question=q, today="2027-03-01", targets=["초록 캠프"])
    a = hit("신청 기간: 2027-03-10 ~ 2027-03-20\n수업 기간: 2027-04-01 ~ 2027-04-06")
    r = await reason(Mock(), req, initial=[a])
    assert r.value == expected
    assert r.status == ("computed" if expected is not None else "insufficient")


@pytest.mark.anyio
async def test_missing_course_end_cannot_use_application_end():
    r = await solve("신청 시작부터 수업 종료까지 며칠?")
    assert r.status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q,expected",
    [
        ("교육 프로그램 지원 마감까지 며칠 남았어?", 19),
        ("교육 프로그램 접수 시작까지 며칠?", 9),
        ("교육 종료까지 며칠?", 36),
        ("교육 프로그램 신청 기간은 며칠?", 11),
        ("오늘부터 신청 마감까지 며칠?", 19),
        ("오늘부터 개강까지 며칠이야?", 31),
        ("오늘부터 종강까지 며칠 남았어?", 36),
        ("신청 마감 다음 날과 개강 전날 사이 며칠?", 11),
        ("신청 마감일과 개강일 사이 며칠?", 11),
        ("교육 프로그램 지원 시작부터 교육 종료까지 총 며칠?", 28),
    ],
)
async def test_countdown_and_between_schedules(q, expected):
    req = ReasonRequest(question=q, today="2027-03-01", targets=["초록 캠프"])
    r = await reason(
        Mock(),
        req,
        initial=[
            hit(
                "지원 기간: 2027-03-10 ~ 2027-03-20\n교육 기간: 2027-04-01 ~ 2027-04-06"
            )
        ],
    )
    assert (r.status, r.value, r.unit) == ("computed", expected, "일")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "subject,expected",
    [("수업", 6), ("강의", 6), ("교육", 6), ("신청", 11), ("교육 프로그램 지원", 11)],
)
async def test_duration_with_intervening_words(subject, expected):
    body = "신청 기간: 2027-03-10 ~ 2027-03-20\n수업 기간: 2027-04-01 ~ 2027-04-06"
    for qualifier in ["", "전체", "의 전체", "총", "실제 진행"]:
        result = await solve(f"{subject} {qualifier} 기간은 총 며칠?", body)
        assert (result.value, result.unit) == (expected, "일")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "expression,default",
    [
        ("신청 마감일과 개강일 사이", 11),
        ("신청 마감부터 개강까지", 13),
        ("신청 마감 날짜와 개강 날짜 사이", 11),
    ],
)
async def test_explicit_inclusion_overrides_between_default(expression, default):
    body = "신청 기간: 2027-03-10 ~ 2027-03-20\n수업 기간: 2027-04-01 ~ 2027-04-06"
    for rule, count in [
        ("", default),
        ("양끝을 포함해", 13),
        ("양끝 포함", 13),
        ("양끝 제외", 11),
    ]:
        result = await solve(f"{expression} {rule} 며칠?", body)
        assert result.value == count


@pytest.mark.anyio
async def test_ambiguous_inclusion_does_not_compute():
    assert (
        await solve(
            "수업 기간은 양끝 포함 또는 양끝 제외 며칠?",
            "수업 기간: 2027-04-01 ~ 2027-04-06",
        )
    ).status == "insufficient"


@pytest.mark.anyio
async def test_explicit_count_from_today():
    assert (await solve("오늘부터 신청 마감까지 양끝 포함 며칠?")).value == 2
    assert (await solve("오늘부터 신청 마감까지 양끝 제외 며칠?")).value == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tail", ["또는 2028-03-03", "혹은 3월 4일", "변경 예정", "또는 17:00"]
)
async def test_alternative_deadline_does_not_become_a_fact(tail):
    res = await solve("접수 마감은 언제?", f"{WINDOW} {tail}")
    assert res.status == "insufficient"
    assert res.value is None and not res.selected_ids


@pytest.mark.anyio
@pytest.mark.parametrize("heading", ["신청방법", "제출처", "신청양식"])
async def test_bullet_after_deadline_starts_another_field(heading):
    result = await solve("접수 마감은 언제?", f"{WINDOW}까지\n- {heading}: 별첨 참고")
    assert result.value == "2028-03-01T15:30:00+09:00"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("question", "value", "unit"),
    [
        ("마감은 언제야?", "2028-03-01T15:30:00+09:00", None),
        ("마감은 몇 시야?", "2028-03-01T15:30:00+09:00", None),
        ("신청 시작은 언제야?", "2028-02-28T09:00:00+09:00", None),
        ("마감까지 며칠 남았어?", 2, "일"),
        ("마감까지 몇 시간 남았어?", 48, "시간"),
        ("마감까지 몇 분 남았어?", 2880, "분"),
        ("접수 시작까지 몇 분?", -390, "분"),
        ("접수 시작까지 몇 시간?", None, None),
    ],
)
async def test_explicit_reference_keeps_question_intent(question, value, unit):
    result = await solve(f"2028-02-28 15:30 기준 {question}", at=time(8))
    assert (result.value, result.unit) == (value, unit)
    assert result.status == ("insufficient" if value is None else "computed")


@pytest.mark.anyio
async def test_explicit_start_of_countdown():
    result = await solve("2028-02-28 15:30부터 마감까지 몇 시간?")
    assert (result.value, result.unit) == (48, "시간")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tail", ["또는 2028-03-02 15:30", "(혹은 3월 2일)", " / 2일", "변경 예정"]
)
@pytest.mark.parametrize("unit", ["며칠", "몇 시간", "몇 분"])
async def test_ambiguous_course_does_not_supply_duration(tail, unit):
    result = await solve(
        f"수업 시작부터 종료까지 {unit}?",
        f"수업 기간: 2028-02-28 09:00 ~ 2028-03-01 15:00 {tail}",
    )
    assert result.status == "insufficient" and result.value is None


@pytest.mark.anyio
async def test_course_minutes_before_separate_interview():
    result = await solve(
        "수업 시작부터 종료까지 몇 분?",
        "수업 기간: 2028-02-28 09:00 ~ 2028-03-01 15:30 (면접: 2028-02-25)",
    )
    assert (result.value, result.unit) == (3270, "분")


@pytest.mark.anyio
async def test_teaching_day_count_before_numbered_field_is_not_an_end_date():
    schedule = "수업 기간: 2028-02-28(월) ~ 2028-03-03(금)"
    q = "수업 종료는 언제야?"
    known = await solve(q, schedule + "/ 4일 3. 학번부여: 2028-02-15")
    assert known.value == "2028-03-03"
    assert (await solve(q, schedule + "/ 4일")).status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "field",
    [
        "담당교수: 가상교수",
        "강의실: 본관",
        "교재: 별도 안내",
        "수강료: 5만원",
        "실습장소: 미정",
    ],
)
async def test_course_end_before_unrelated_bullet(field):
    result = await solve(
        "수업 종료는 언제야?", f"수업 기간: 2028-02-28 ~ 2028-03-01\n- {field}"
    )
    assert result.value == "2028-03-01"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tail", ["- 변경: 3월 4일", "- 2028-03-03", "- 연장 예정", "- 또는: 3월 5일"]
)
async def test_course_bullet_cannot_hide_other_end_dates(tail):
    result = await solve(
        "수업 종료는 언제야?", f"수업 기간: 2028-02-28 ~ 2028-03-01\n{tail}"
    )
    assert result.status == "insufficient"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "field", ["- 종료일", "종강", "· 수업 종료일", "강의 종료 시각", "- 개강일"]
)
@pytest.mark.parametrize(
    "question", ["수업 종료는 언제야?", "수업 시작부터 종료까지 며칠?"]
)
async def test_course_schedule_rejects_conflicting_endpoint_fields(field, question):
    result = await solve(
        question, f"수업 기간: 2028-02-28 ~ 2028-03-01\n{field}: 2028-03-04"
    )
    assert result.status == "insufficient" and result.value is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("종료일: 2028-03-01", "2028-03-01"),
        ("종강: 3월 1일", "2028-03-01"),
        ("신청 종료일: 2028-02-25", "2028-03-01"),
        ("담당교수: 가상교수\n- 종료일: 2028-03-04", None),
        ("시작일: 2028-02-28\n- 종강일: 2028-03-04", None),
    ],
)
async def test_repeated_course_end_must_agree_even_after_metadata(extra, expected):
    result = await solve(
        "수업 종료는 언제야?", f"수업 기간: 2028-02-28 ~ 2028-03-01\n- {extra}"
    )
    assert result.value == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            "수업 기간: 2028-02-28 ~ 2028-03-01\n- 종강: 2028-03-01 15:30",
            "2028-03-01T15:30:00+09:00",
        ),
        (
            "수업 기간: 2028-02-28 ~ 2028-03-01 15:30\n- 종강일: 2028-03-01",
            "2028-03-01T15:30:00+09:00",
        ),
        ("수업 기간: 2028-02-28 ~ 2028-03-01 15:30\n- 종강일: 2028-03-01 16:00", None),
        (
            "수업 기간: 2028-02-28 ~ 2028-03-01\n- 종강: 2028-03-01 15:30\n- 종료일: 2028-03-01 16:30",
            None,
        ),
        (
            "신청기간: 2028-02-01~2028-02-05\n- 종료일: 2028-02-05\n수업 기간: 2028-02-28 ~ 2028-03-01",
            "2028-03-01",
        ),
        (
            "수업 기간: 2028-02-28 ~ 2028-03-01\n등록 안내 가. 기간: 2028-02-01~2028-02-03",
            "2028-03-01",
        ),
    ],
)
async def test_course_dates_merge_only_consistent_fields(body, expected):
    result = await solve("수업 종료는 언제야?", body)
    assert result.value == expected


@pytest.mark.anyio
async def test_pending_course_event_cannot_confirm_a_deadline():
    result = await solve(
        "신청 마감은 언제야?",
        "신청기간: 2028-02-23~2028-02-28 (연장: 2028-03-03) (수업 종료 후 확정 예정)",
    )
    assert result.status == "insufficient" and result.value is None
