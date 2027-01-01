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


@pytest.mark.parametrize(
    "restriction",
    [
        "선착순 30명",
        "예산 소진 시 마감",
        "접수 잠정 중단",
        "모집 일정 추후 공지",
    ],
)
@pytest.mark.parametrize("body", ["자세한 사항은 첨부파일 참조", PERIOD])
def test_restrictions_apply_even_when_dates_and_notes_are_split(body, restriction):
    with pytest.raises(Uncertain):
        decide(listing(body, attachment=PERIOD + "\n" + restriction))


def test_attachment_scope_and_method_even_with_body():
    assert decide(listing("첨부 참고", attachment=PERIOD + " 주최: 외부기관")) is None
    item = decide(
        listing(PERIOD, attachment="신청 방법: 온라인 접수\n선착순 20명 쿠폰 지급"),
        q=ASK + " 신청 방법도",
    )
    assert item.method == "온라인 접수"
    assert decide(listing(PERIOD, attachment="모집을 취소합니다.")) is None


@pytest.mark.parametrize(
    "schedule",
    ["09:00~16:00", "매일 09시~16시", "(매일 오전 9시~오후 4시)", "09:00∼16:00"],
)
def test_daily_hours_are_not_one_continuous_interval(schedule):
    row = listing("접수기간: 2028.03.01~2028.03.05 " + schedule)
    assert decide(row, at=time(8, 59)) is None
    assert decide(row, at=time(9))
    assert decide(row, at=time(16))
    assert decide(row, at=time(16, 1)) is None
    assert decide(row, at=time(20)) is None
    with pytest.raises(Uncertain):
        decide(row, at=None)


def test_continuous_range_can_span_nights():
    assert decide(listing("접수기간: 2028.03.01 09:00~2028.03.05 16:00"), at=time(20))


@pytest.mark.parametrize(
    "heading", ["[취소 안내]", "[모집취소 공지]", "(접수 취소 안내)", "[취소]"]
)
def test_cancel_tag_followed_by_notice_noun(heading):
    update = listing(
        "모집을 취소합니다.",
        title=heading + " 교내 별빛 공모전",
        n=4,
        posted="2028-03-02",
    )
    assert decide(listing(), update) is None


@pytest.mark.parametrize(
    "marker", ["[정정 공지]", "[접수 기간 연장 안내]", "(수정 공고)"]
)
def test_revision_tag_and_inherited_hours(marker):
    row = listing("접수기간: 2028.02.28~2028.03.01 09:00~16:00")
    later = listing(
        "접수 마감: 2028.03.06 16:00",
        title=marker + " 교내 별빛 공모전",
        n=3,
        posted="2028-03-01",
    )
    assert decide(row, later, at=time(10)).ids == (1, 3)
    assert decide(row, later, at=time(17)) is None


@pytest.mark.parametrize(
    "instruction",
    [
        "신청 취소는 마이페이지에서 가능합니다.",
        "신청 취소 방법: 포털에서 취소 버튼을 선택하세요.",
        "신청 취소 및 변경은 신청자가 직접 진행합니다.",
        "신청을 취소하려면 담당자에게 연락하세요.",
        "신청 취소 기한은 마감 전날입니다.",
        "신청 취소를 원하시면 문의하세요.",
    ],
)
def test_withdrawal_instructions_do_not_stop_recruitment(instruction):
    assert decide(listing(PERIOD + "\n" + instruction))
    assert decide(listing(PERIOD, attachment=instruction))


def test_withdrawal_does_not_hide_an_actual_stop():
    with pytest.raises(Uncertain):
        decide(listing(PERIOD + " 신청 취소 방법은 포털 참고. 모집 잠정 중단"))
    assert (
        decide(listing(PERIOD + " 신청 취소는 포털에서 가능합니다. 모집을 취소합니다."))
        is None
    )


def test_daily_attachment_narrows_body_dates_and_disallows_conflict():
    body = "접수 기간: 2028.03.01~2028.03.05"
    row = listing(body, attachment=body + " 09:00~16:00")
    assert decide(row, at=time(16))
    assert decide(row, at=time(20)) is None
    with pytest.raises(Uncertain):
        decide(listing(body, attachment="접수 기간: 2028.03.01~2028.03.03"))


@pytest.mark.integration
@pytest.mark.anyio
async def test_over_budget_attachment_is_not_interpreted_as_no_restriction(
    settings, test_url
):
    with psycopg.connect(test_url) as db:
        db.execute((Path(__file__).parent / "fixtures/database.sql").read_text())
        db.execute(
            """UPDATE crawl.notices SET title='교내 별빛 공모전',published_at='2028-02-19',
                    payload=jsonb_build_object('content',%s::text)
                    WHERE source_id='kau-main' AND notice_id='a'""",
            (PERIOD,),
        )
        db.execute("""UPDATE crawl.chunks SET body=repeat('가',32001)||' 선착순 20명'
                   WHERE source_id='kau-main' AND notice_id='a'""")
    api = create_app(settings.model_copy(update={"answer_mode": "hybrid"}))
    async with api.router.lifespan_context(api):
        result = await api.state.answers.answer("오늘 10시 접수 중인 교내 공모전", DAY)
    assert not result.notice_ids and "후보 1건" in result.answer


@pytest.mark.parametrize("swap", [True, False])
@pytest.mark.parametrize(
    "partial",
    [
        "신청 시작일: 2028-03-01 09:00",
        "신청 기간: 2028-03-01 09:00 ~ 2028-03-05 16:00",
        "접수시간: 매일 09:00~16:00",
    ],
)
def test_daily_hours_preserved_in_either_source(swap, partial):
    a, b = "접수기간: 2028-03-01~2028-03-05 매일 09:00~16:00", partial
    if swap:
        a, b = b, a
    row = listing(a, attachment=b)
    assert decide(row, at=time(9))
    assert decide(row, at=time(16))
    assert decide(row, at=time(16, 0, 1)) is None


@pytest.mark.parametrize(
    "body",
    [
        "접수기간: 2028-03-01 09:00 ~ 2028-03-05 매일 09:00~16:00",
        "접수기간: 2028-03-01 ~ 2028-03-05 16:00 매일 09:00~16:00",
        "접수기간: 2028-03-01 09:00 ~ 2028-03-05 16:00 매일 09:00~16:00",
    ],
)
def test_explicit_daily_label_narrows_matching_timestamps(body):
    row = listing(body)
    assert decide(row, at=time(11))
    assert decide(row, at=time(20)) is None


@pytest.mark.parametrize(
    "attachment",
    [
        "신청 시작일: 2028-03-01 08:00",
        "접수기간: 2028-03-01~2028-03-05 매일 09:00~17:00",
        "첨부 안내\n접수시간: 10:00~16:00",
    ],
)
def test_conflicting_attachment_does_not_widen_daily_hours(attachment):
    with pytest.raises(Uncertain):
        decide(
            listing(
                "접수기간: 2028-03-01~2028-03-05 매일 09:00~16:00",
                attachment=attachment,
            )
        )


def test_standalone_application_hours_but_not_interview_hours_restrict_listing():
    body = "신청기간: 2028-03-01~2028-03-05"
    row = listing(body, attachment="접수시간: 09:00~16:00\n면접시간: 18:00~19:00")
    assert decide(row, at=time(9))
    assert decide(row, at=time(18)) is None
    assert decide(listing(body, attachment="면접시간: 18:00~19:00"), at=time(9))


@pytest.mark.parametrize(
    "note",
    ["접수시간: 평일 09:00~16:00", "접수시간: 09:00~16:00 (주말 제외)"],
)
def test_weekday_schedule_checks_the_requested_day(note):
    row = listing("접수기간: 2028.03.01~2028.03.05", attachment=note)
    assert decide(row, at=time(12, 30))  # Thursday
    assert decide(row, q="2028-03-04 12:30 기준 접수 중인 공모전") is None


def test_explicit_break_closes_then_reopens():
    row = listing(
        "접수기간: 2028.03.01~2028.03.05",
        attachment="신청시간: 매일 09:00~16:00 (점심시간 12:00~13:00 제외)",
    )
    assert decide(row, at=time(12, 30)) is None
    assert decide(row, at=time(13))
    with pytest.raises(Uncertain):
        decide(row, at=None)


@pytest.mark.parametrize("swap", [True, False])
@pytest.mark.parametrize(
    "partial", ["신청 시작일: 2028-03-01", "접수 마감일: 2028-03-05"]
)
def test_partial_date_source_still_supplies_its_opening_hours(swap, partial):
    body, extra = "접수기간: 2028-03-01~2028-03-05", partial + "\n접수시간: 09:00~16:00"
    if swap:
        body, extra = extra, body
    row = listing(body, attachment=extra)
    assert decide(row, at=time(8, 59)) is None
    assert decide(row, at=time(9)).end.at.time() == time(16)
    assert decide(row, at=time(16))
    assert decide(row, at=time(20)) is None


def test_split_date_bounds_share_hours_and_keep_conflicts_unknown():
    body = "신청 시작일: 2028-03-01\n접수시간: 09:00~16:00"
    closing = "신청 마감: 2028-03-05"
    assert decide(listing(body, attachment=closing), at=time(20)) is None
    with pytest.raises(Uncertain):
        decide(listing(body, attachment=closing + "\n접수시간: 10:00~16:00"))


def test_lunch_in_parentheses_and_whole_notice_suspension():
    body = "신청 기간: 2028-03-01~2028-03-05 매일 09:00~16:00\n(점심시간 12:00~13:00 접수 중단)"
    assert decide(listing(body), at=time(12, 30)) is None
    assert decide(listing(body), at=time(13))
    with pytest.raises(Uncertain):
        decide(listing(body + "\n신청 잠정 중단"), at=time(14))


def test_split_clock_gap_and_end_of_day():
    row = listing(
        "접수기간: 2028-03-01~2028-03-05",
        attachment="접수시간: 09:00~12:00 / 13:00~16:00",
    )
    assert decide(row, at=time(12))
    assert decide(row, at=time(12, 30)) is None
    assert decide(row, at=time(13))
    assert decide(row, at=time(16, 1)) is None


def test_end_only_revision_inherits_weekdays_and_breaks():
    old = listing(
        "신청기간: 2028-02-28~2028-03-01 매일 09:00~16:00 (평일 한정)\n(점심시간 12:00~13:00 제외)"
    )
    extension = listing(
        "접수마감: 2028-03-06 16:00",
        n=2,
        title="[연장] 교내 별빛 공모전",
        posted="2028-03-01",
    )
    assert decide(old, extension, at=time(12, 30)) is None
    assert decide(old, extension, at=time(14)).ids == (1, 2)
    assert decide(old, extension, q="2028-03-04 10:00 기준 접수 중인 공모전") is None


@pytest.mark.parametrize(
    "formatted",
    [
        "평일만 (09:00~16:00)",
        "평일에만 [09:00~16:00]",
        "(평일) 09:00~16:00",
        "평일 한정（09:00~16:00）",
    ],
)
def test_parenthesized_weekday_clocks_limit_evenings(formatted):
    row = listing(
        "접수기간: 2028-03-01~2028-03-05", attachment="접수시간: " + formatted
    )
    assert decide(row, at=time(12))
    assert decide(row, at=time(20)) is None
    assert decide(row, q="2028-03-04 11:00 기준 접수 중인 공모전") is None


def test_attachment_with_two_breaks_and_weekend_closure():
    row = listing(
        "접수기간: 2028-03-01~2028-03-05",
        attachment="접수시간: 매일 09:00~16:00\n휴게시간 10:00~10:30, 15:00~15:30 제외\n토요일은 휴무",
    )
    assert decide(row, at=time(15, 15)) is None
    assert decide(row, at=time(15, 30))
    assert decide(row, q="2028-03-04 11:00 기준 접수 중인 공모전") is None


def test_unreadable_labelled_hours_do_not_mean_all_day():
    with pytest.raises(Uncertain):
        decide(
            listing(
                "접수기간: 2028-03-01~2028-03-05", attachment="접수시간: 별도 안내"
            ),
            at=time(20),
        )


def test_end_only_invitation_obeys_hours_without_inventing_start_date():
    row = listing(
        "신청기간: ~ 2028-03-05\n신청방법: 온라인 접수",
        attachment="접수시간: 09:00~16:00",
    )
    item = decide(row, at=time(13))
    assert item.until_only and item.end.at.time() == time(16)
    assert decide(row, at=time(20)) is None


def test_standalone_closure_in_attachment():
    row = listing(
        "신청기간: 2028-03-01~2028-03-05 매일 09:00~16:00", attachment="토요일은 휴무"
    )
    assert decide(row, at=time(10))
    assert decide(row, q="2028-03-04 11:00 기준 접수 중인 공모전") is None


@pytest.mark.parametrize(
    "original",
    [
        "신청기간: ~ 2028-03-05\n신청방법: 홈페이지 접수\n접수시간: 09:00~16:00",
        "접수기간: 2028-03-01~2028-03-05 매일 09:00~16:00",
    ],
)
def test_revised_hours_replace_the_old_clock_and_survive_later_extensions(original):
    original_row = listing(original)
    extension = listing(
        "신청 마감: 2028-03-08\n접수시간: 10:00~18:00",
        n=2,
        title="[연장] 교내 별빛 공모전",
        posted="2028-03-02",
    )
    later = listing(
        "신청 마감: 2028-03-09 18:00",
        n=3,
        title="[연장] 교내 별빛 공모전",
        posted="2028-03-07",
    )

    def at(day, clock):
        return decide(
            original_row,
            extension,
            later,
            q=f"2028-03-0{day} {clock} 기준 접수 중인 공모전",
        )

    assert at(6, "09:30") is None
    assert at(6, "17:00").ids == (1, 2)
    assert at(6, "18:01") is None
    assert at(8, "17:00").ids == (1, 2, 3)


@pytest.mark.parametrize(
    "extra",
    ["면접시간 14:00~15:00", "시험 일시: 토요일 14:00~15:00", "상담시간: 14:00~15:00"],
)
def test_lunch_does_not_consume_another_appointments_hours(extra):
    row = listing(
        "신청기간: 2028-03-01~2028-03-05 매일 09:00~16:00\n점심시간 12:00~13:00 제외 / "
        + extra
    )
    assert decide(row, at=time(12, 30)) is None
    assert decide(row, at=time(14, 30))


def test_extended_deadline_can_explicitly_replace_a_weekday_rule():
    old = listing("신청기간: 2028-03-01~2028-03-05\n접수시간: 평일만 09:00~16:00")
    new = listing(
        "신청 마감: 2028-03-08\n접수시간: 매일 09:00~18:00",
        n=2,
        title="[연장] 교내 별빛 공모전",
        posted="2028-03-02",
    )
    q = "2028-03-04 17:00 기준 접수 중인 공모전"
    assert decide(old, q=q) is None
    assert decide(old, new, q=q).ids == (1, 2)


@pytest.mark.parametrize(
    "note",
    [
        "(월~금 09:00~16:00)",
        "월~금 09:00~16:00",
        "【평일 09:00~16:00】",
        "• 월요일~금요일 (09:00~16:00)",
    ],
)
@pytest.mark.parametrize("source", ["attachment", "body", "inline"])
def test_standalone_weekday_clock_limits_both_day_and_time(note, source):
    body = "접수기간: 2028-03-01~2028-03-05"
    if source == "attachment":
        row = listing(body + " 매일 09:00~16:00", attachment=note)
    elif source == "body":
        row = listing(note, attachment=body)
    else:
        row = listing(body + " " + note)
    assert decide(row, at=time(10))
    assert decide(row, at=time(20)) is None
    assert decide(row, q="2028-03-04 10:00 기준 접수 중인 공모전") is None


def test_separate_interview_weekday_schedule_is_not_an_application_limit():
    row = listing(
        "신청기간: 2028-03-01~2028-03-05",
        attachment="면접시간 안내\n(월~금 09:00~16:00)",
    )
    assert decide(row, q="2028-03-04 10:00 기준 접수 중인 공모전")


def test_conflicting_weekday_hours_do_not_override_body():
    row = listing(
        "신청기간: 2028-03-01~2028-03-05 매일 09:00~16:00",
        attachment="(월~금 11:00~18:00)",
    )
    with pytest.raises(Uncertain):
        decide(row, at=time(10))
