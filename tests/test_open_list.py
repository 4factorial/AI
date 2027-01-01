from datetime import date, datetime, time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import psycopg
import pytest

from app.analysis.dates import KST
from app.config import Settings
from app.generation.service import AnswerService
from app.main import create_app
from app.reasoning.engine import ReasonRequest, ReasonResult
from app.reasoning.facts import Uncertain
from app.reasoning.list_query import parse_list
from app.reasoning.open_list import batch, render, resolve
from app.retrieval.catalog import Listing

DAY = date(2028, 3, 2)
ASK = "일반공지에서 현재 신청 가능한 교내 공모전 알려줘"
PERIOD = "접수 기간: 2028.03.01 09:00 ~ 2028.03.02 16:00"


def question(q=ASK, at=time(13), **kwargs):
    return ReasonRequest(question=q, today=DAY, at=at, **kwargs)


def listing(
    body=PERIOD, *, title="교내 별빛 공모전", n=1, posted="2028-02-20", attachment=None
):
    return Listing(n, "general", title, posted, body, attachment)


def decide(*rows, q=ASK, at=time(13)):
    query = parse_list(question(q, at))
    assert query
    parsed = batch(rows, query)
    assert len({k for k, v in parsed}) == 1
    return resolve([v for k, v in parsed], query)


@pytest.mark.parametrize(
    "text",
    [
        "「우주 공모전」 신청 가능해?",
        "교내 공모전과 장학금 중 접수 중인 것",
        "일반공지에서 지금 신청 가능한 장학금 중 3학년만 알려줘",
        "현재 접수 중인 공모전에서 교외 제외해 줘",
        "내년 모집 중인 특강",
        "마감일이 가장 가까운 공모전은?",
        "다음 주 접수 중인 행사",
        "접수 중인 공모전 중 항공 분야만",
    ],
)
def test_keep_other_questions_on_existing_route(text):
    assert parse_list(question(text)) is None


@pytest.mark.parametrize(
    "text,day,clock",
    [
        ("학사공지에서 오늘 오후 3시 반에 접수 중인 장학금", 2, time(15, 30)),
        ("내일 정오에 지원할 수 있는 장학금 목록", 3, time(12)),
        ("2028년 3월 1일 기준 모집 중인 장학금", 1, None),
        ("2028-03-01 17:00에 신청 가능한 장학금", 1, time(17)),
        ("3월 2일 14시 기준 신청할 수 있는 장학금 모두 알려줘", 2, time(14)),
        ("지금 신청 가능한 장학금 뭐가 있어?", 2, time(13)),
    ],
)
def test_reference(text, day, clock):
    q = parse_list(question(text))
    assert (q.day, q.at) == (date(2028, 3, day), clock)


@pytest.mark.parametrize("text", ["2028-02-31", "25:00", "오늘 내일", "14시 17시"])
def test_reject_invalid_reference(text):
    with pytest.raises(Uncertain):
        parse_list(question(text + " 기준 접수 중인 특강"))


def test_explicit_board_conflict():
    with pytest.raises(Uncertain):
        parse_list(question(board="academic"))
    assert (
        parse_list(question("현재 신청 가능한 특강", board="academic")).board
        == "academic"
    )


@pytest.mark.parametrize(
    "clock,expected", [(time(15, 59), True), (time(16), True), (time(16, 1), False)]
)
def test_closing_time(clock, expected):
    assert bool(decide(listing(), at=clock)) is expected


@pytest.mark.parametrize(
    "row",
    [
        listing(posted=None),
        listing(n=None),
        listing("접수 마감: 3월 6일"),
        listing("접수 기간: 3월 1일 ~ 3월 2일"),
        listing(PERIOD + " 선착순 30명"),
        listing(PERIOD + " 또는 2028.3.5"),
        listing(title="별빛 공모전"),
        listing("행사 기간: 3월 1일 ~ 3월 7일"),
    ],
)
def test_unverified_conditions(row):
    with pytest.raises(Uncertain):
        decide(row)


def test_application_is_not_a_gift_or_external_promotion():
    assert decide(listing(PERIOD + " 선착순 10명 커피쿠폰 증정"))
    assert decide(listing("주최: 외부기관\n" + PERIOD)) is None
    assert decide(listing("", attachment=PERIOD))
    with pytest.raises(Uncertain):
        decide(listing(), at=None)


def test_only_explicit_open_ended_invitation():
    row = listing("신청기간: ~ 3월 6일까지\n신청방법: 홈페이지 접수")
    q = ASK + " 마감일과 신청 방법도 알려줘"
    item = decide(row, q=q)
    answer = render([item], 0, parse_list(question(q)))
    assert "시작일 미기재" in answer.answer and "홈페이지" in answer.answer
    assert "시각 미기재" in answer.answer and answer.notice_ids == [1]


def test_versions_dates_conflicts_and_cancellation():
    old = listing()
    new = listing(
        "접수 마감: 2028.3.5 12:00",
        title="[기간연장] 교내 별빛 공모전",
        n=2,
        posted="2028-03-01",
    )
    cancelled = listing(
        "취소", title="[취소] 교내 별빛 공모전", n=3, posted="2028-03-02"
    )
    assert decide(new, old, at=time(17)).ids == (1, 2)
    assert decide(cancelled, new, old) is None
    assert decide(new, old, q="2028-02-27 12:00 기준 접수 중인 공모전") is None
    with pytest.raises(Uncertain):
        decide(
            old,
            new,
            listing(
                "접수 마감: 2028.3.6 18:00", title=new.title, posted=new.published, n=4
            ),
        )
    with pytest.raises(Uncertain):
        decide(
            old,
            listing(
                "새 일정 미정",
                title="[정정] 교내 별빛 공모전",
                posted="2028-03-01",
                n=5,
            ),
        )


def test_distinct_rounds_and_duplicates():
    q = parse_list(question())
    assert decide(listing(), listing(n=2)).ids == (1,)
    rows = [listing(title=f"제{i}회 별빛 공모전", n=i) for i in (1, 2)]
    rows += [
        listing(title="별빛 공모전 참관자 모집"),
        listing(title="별빛 공모전 결과 발표"),
    ]
    assert len({k for k, v in batch(rows, q)}) == 2


@pytest.mark.anyio
async def test_clock_snapshot_only_for_today(monkeypatch):
    svc = AnswerService(Mock(), Settings(_env_file=None, answer_mode="hybrid"), Mock())
    svc.gather = AsyncMock(
        return_value=ReasonResult(
            operation="unsupported", scope="retrieved", status="insufficient"
        )
    )
    now = Mock()
    now.now.return_value = datetime(2028, 3, 2, 11, 12, 13, 400, tzinfo=KST)
    monkeypatch.setattr("app.generation.service.datetime", now)
    await svc.answer("별빛 이름", DAY)
    now.now.assert_called_once_with(KST)
    assert svc.gather.call_args.args[0].at == time(11, 12, 13)
    await svc.answer("별빛 이름", date(2028, 3, 3))
    assert svc.gather.call_args.args[0].at is None


@pytest.mark.integration
@pytest.mark.anyio
async def test_catalog_pages_filters_and_be_contract(settings, test_url):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())
        db.execute("""INSERT INTO crawl.notices
           SELECT 'kau-main', i::text, CASE WHEN i=72 THEN 'academic' ELSE 'general' END,
             '교내 제'||i||'회 별빛 공모전','url','2028-02-19',
             CASE WHEN i=71 THEN 'review_required' ELSE 'ok' END,'hash','{}', now(),now()
           FROM generate_series(1,73) i""")
        db.execute("""INSERT INTO public.notice_analyses
            SELECT 1000+i,'kau-main',i::text FROM generate_series(1,72) i""")
        db.execute(
            """INSERT INTO crawl.chunks
            SELECT 'kau-main',i::text, 'k', CASE WHEN i=70 THEN 'pdf' ELSE 'notice' END,
                    'url','1',%s,'hash' FROM generate_series(1,73) i""",
            (PERIOD,),
        )
    api = create_app(settings.model_copy(update={"answer_mode": "hybrid"}))
    async with (
        api.router.lifespan_context(api),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api),
            base_url="http://test",
            headers={"Authorization": "Bearer test-only"},
        ) as client,
    ):
        payload = {
            "question": ASK.replace("현재", "오후 3시에"),
            "today": DAY.isoformat(),
        }
        response = await client.post("/v1/answer", json=payload)
        assert response.status_code == 200
        assert set(response.json()) == {"answer", "notice_ids"}
        assert sorted(response.json()["notice_ids"]) == list(range(1001, 1071))
        assert "후보 1건" in response.json()["answer"]
        with psycopg.connect(test_url) as db:
            db.execute(
                "UPDATE crawl.notices SET status='review_required' WHERE notice_id='1'"
            )
        updated = await client.post("/v1/answer", json=payload)
        assert sorted(updated.json()["notice_ids"]) == list(range(1002, 1071))
        payload.update(board="academic", question="오늘 15시 신청 가능한 교내 공모전")
        assert (await client.post("/v1/answer", json=payload)).json()["notice_ids"] == [
            1072
        ]


def test_explicit_deadline_filter_not_widened_to_all_open():
    assert (
        parse_list(question("지금 신청 가능한 공모전 중에 오늘 마감하는 것들")) is None
    )


def test_unresolved_postponement_and_revision_mapping():
    with pytest.raises(Uncertain):
        decide(listing(PERIOD + " 접수 기간 잠정 연기"))
    with pytest.raises(Uncertain):
        decide(
            listing(),
            listing(
                "접수 마감: 3월 6일",
                title="[정정] 교내 별빛 공모전",
                posted="2028-03-01",
                n=None,
            ),
        )


def test_dont_disclose_contacts_and_omit_unrelated_events():
    query = parse_list(question())
    item = decide(listing(title="교내 별빛 공모전 문의 010-0000-0000"))
    assert "010-" not in render([item], 0, query).answer
    assert batch([listing(posted="2028-03-03")], query) == []


@pytest.mark.parametrize("hour,opened", [(8, False), (9, True), (10, True)])
def test_same_day_opening(hour, opened):
    assert (
        bool(decide(listing("접수 기간: 3월 2일 09:00 ~ 3월 3일 11:00"), at=time(hour)))
        is opened
    )
