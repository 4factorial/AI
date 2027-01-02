"""Calendar exceptions must not become daily breaks or application deadlines."""

from datetime import date, time

import pytest

from app.analysis.availability import availability
from app.analysis.notice import analyze_notice
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain, deadline, status
from app.reasoning.list_query import parse_list
from app.reasoning.open_list import batch, resolve
from app.retrieval.catalog import Listing
from app.retrieval.store import Evidence
from app.schemas import NoticeText

PERIOD = "신청기간: 2028-03-01~2028-03-12"
DAILY = PERIOD + " 매일 09:00~16:00"
THU = date(2028, 3, 2)
SAT = date(2028, 3, 4)
NEXT_SAT = date(2028, 3, 11)
POSTED = date(2028, 2, 14)


def listed(body, day, at, attachment=None):
    query = parse_list(
        ReasonRequest(question="현재 접수 중인 공모전", today=day, at=at)
    )
    assert query
    row = Listing(
        41, "general", "교내 모형 공모전", POSTED.isoformat(), body, attachment
    )
    return resolve([v for _, v in batch([row], query)], query)


@pytest.mark.parametrize(
    "note",
    [
        "유의사항: 2028-03-04 10:00~14:00 접수 불가",
        "3월 4일(토) 10시~14시 신청 불가",
        "2028.03.04.(토요일) 10:00~14:00 접수 중단",
        "3/4 10:00~14:00 제외",
        "3.4. 접수 불가 시간: 10:00~14:00",
        "2028년 3월 4일 10:00~14:00 미운영",
        "2028-03-04: 10:00~14:00 휴게시간",
        "2028-03-04\n\n10:00~14:00 접수 불가",
        "3월 4일 서버 점검으로 10:00~14:00 접수 금지",
        "10:00~14:00 접수 불가(3월 4일만)",
    ],
)
def test_exception_keeps_date_and_deadline(note):
    body = DAILY + "\n" + note
    assert listed(body, THU, time(11)).ids == (41,)
    assert listed(body, SAT, time(9, 59))
    assert not listed(body, SAT, time(10))
    assert not listed(body, SAT, time(13, 59, 59))
    assert listed(body, SAT, time(14))
    assert listed(body, NEXT_SAT, time(11))
    hit = Evidence.model_construct(body=body)
    assert status(hit, THU, time(11)) == "open"
    with pytest.raises(Uncertain):
        status(hit, SAT, time(11))
    end = deadline(hit, THU).at
    assert end.date() == date(2028, 3, 12) and end.time() == time(16)
    assert (
        analyze_notice(
            NoticeText(title="교내 공모전", body=body, posted_date=POSTED)
        ).application_end_at
        == end
    )


def test_attachment_uses_period_from_body_and_preserves_weekly_hours():
    body = PERIOD + "\n평일 09:00~18:00 / 주말 10:00~15:00"
    att = "유의사항: 3월 4일 11:00~13:00 접수 불가"
    assert listed(body, THU, time(12), att)
    assert not listed(body, SAT, time(12), att)
    assert listed(body, NEXT_SAT, time(12), att).end.at.time() == time(15)
    assert not listed(body, NEXT_SAT, time(15, 1), att)


@pytest.mark.parametrize("join", ["~", " - ", ", ", " 및 "])
def test_multiple_dates_and_ranges(join):
    row = "2028-03-02" + join + "2028-03-04 10:00~11:00, 13:00~14:00 접수 불가"
    body = DAILY + "\n" + row
    for day in [THU, SAT]:
        assert not listed(body, day, time(10))
        assert listed(body, day, time(11))
        assert not listed(body, day, time(13))
    assert bool(listed(body, date(2028, 3, 3), time(10))) == (join in (", ", " 및 "))
    assert listed(body, NEXT_SAT, time(10))


def test_clocks_do_not_leak_into_the_next_date():
    body = (
        DAILY
        + "\n3월 2일 10:00~11:00 접수 불가, 13:00~14:00 접수 불가 / 3월 4일 15:00~16:00 접수 불가"
    )
    assert not listed(body, THU, time(13))
    assert listed(body, THU, time(15))
    assert listed(body, SAT, time(13))
    assert not listed(body, SAT, time(15))


def test_all_day_exception_is_decisive_without_clock():
    body = (
        PERIOD
        + "\n평일 09:00~18:00 / 주말 10:00~15:00\n점심시간 12:00~13:00\n2028-03-04 휴무"
    )
    assert availability(body).allows(SAT, None) is False
    assert not listed(body, SAT, time(14))
    assert listed(body, NEXT_SAT, time(14))
    assert not listed(body, NEXT_SAT, time(12))


@pytest.mark.parametrize(
    "bad",
    [
        "2028-02-30 10:00~14:00 접수 불가",
        "2028-03-04(월) 10:00~14:00 접수 불가",
        "2028-03-04~2028-03-02 10:00~14:00 접수 불가",
        "2028-03-04 10:00~14:00 접수 불가(변경 예정)",
        "2028-03-04 10:00~14:00 접수 불가 → 2028-03-05 10:00~14:00 접수 불가",
        "2028-03-04 10:00~ 접수 불가",
        "4일 10:00~14:00 접수 불가",
        "2028-03-04 10:00~14:00 접수 불가 / 2028-03-04 11:00~13:00 접수 가능",
    ],
)
def test_ambiguous_exception_is_withheld(bad):
    with pytest.raises(Uncertain):
        listed(DAILY + "\n" + bad, SAT, time(11))


def test_yearless_closure_uses_period_across_new_year():
    body = "신청기간: 2027-12-29~2028-01-05 매일 09:00~16:00\n1월 2일 10:00~12:00 접수 불가"
    hit = Evidence.model_construct(body=body)
    assert status(hit, date(2027, 12, 30), time(11)) == "open"
    with pytest.raises(Uncertain):
        status(hit, date(2028, 1, 2), time(11))
    assert availability("1월 2일 10:00~12:00 접수 불가").unknown


def test_partial_update_preserves_other_dates_and_regular_lunch():
    old = availability(
        "점심시간 12:00~13:00\n2028-03-02 10:00~11:00 제외\n2028-03-04 13:00~14:00 제외"
    )
    rule = old.revised(availability("2028-03-04 14:00~15:00 접수 불가"))
    assert rule.allows(THU, time(10)) is False
    assert rule.allows(THU, time(12)) is False
    assert rule.allows(SAT, time(13)) is True
    assert rule.allows(SAT, time(14)) is False


@pytest.mark.parametrize(
    "other",
    [
        "다른 학교 동일 과목은 수강 불가",
        "환불 가. 지급 계좌 안내",
        "휴학자는 지원 대상에서 제외",
    ],
)
def test_unrelated_text_after_a_separate_event_is_not_a_closure(other):
    body = (
        DAILY
        + "\n학번 발급: 2028.03.02(목) 15:00 이후 안내. 지원 자격은 별도로 공지한다. "
        + other
    )
    assert listed(body, THU, time(15))
    assert status(Evidence.model_construct(body=body), THU, time(15)) == "open"


@pytest.mark.parametrize("heading", ["일시: 2028-03-04", "점검일: 2028-03-04(토)"])
def test_date_heading_and_separate_hours(heading):
    note = heading + "\n점검시간: 10:00~14:00 접수 중단"
    assert listed(DAILY, THU, time(11), note)
    assert not listed(DAILY, SAT, time(11), note)
    assert listed(DAILY, NEXT_SAT, time(11), note)


def test_explicit_closure_cannot_hide_independent_full_stop():
    body = DAILY + "\n2028-03-04 10:00~14:00 접수 불가\n접수 중단"
    with pytest.raises(Uncertain):
        listed(body, THU, time(11))


def test_exception_and_regular_break_do_not_share_dates():
    body = DAILY + "\n2028-03-04 10:00~11:00 접수 불가 / 평일 12:00~13:00 점심시간"
    assert listed(body, THU, time(10))
    assert not listed(body, THU, time(12))
    assert listed(body, SAT, time(12))
    assert not listed(body, SAT, time(10))


@pytest.mark.parametrize("heading", ["휴무일", "휴관일", "접수 불가일", "신청 중단일"])
def test_all_day_heading_in_attachment(heading):
    note = heading + ": 2028-03-04"
    assert listed(DAILY, THU, time(11), note)
    assert not listed(DAILY, SAT, time(11), note)
    assert listed(DAILY, NEXT_SAT, time(11), note)


def test_explicit_application_closure_after_interview():
    body = (
        DAILY
        + "\n면접시간: 2028-03-08 16:00\n유의사항: 2028-03-04 10:00~14:00 접수 불가"
    )
    assert listed(body, THU, time(11))
    assert not listed(body, SAT, time(11))


@pytest.mark.parametrize(
    "detail", ["10~14시 접수 불가", "10:00~14:00 접수 불가 (취소)"]
)
def test_incomplete_or_withdrawn_exception_requires_confirmation(detail):
    with pytest.raises(Uncertain):
        listed(DAILY + "\n2028-03-04 " + detail, SAT, time(11))


@pytest.mark.parametrize("separator", [" / ", "; ", ", ", " | ", " · "])
@pytest.mark.parametrize("field", ["상담시간", "면접일정"])
def test_other_office_hours_on_application_line(separator, field):
    body = DAILY + separator + field + ": 2028-03-04 10:00~14:00 운영 중단"
    assert listed(body, SAT, time(11)).ids == (41,)
    assert status(Evidence.model_construct(body=body), SAT, time(11)) == "open"
    assert not listed(body, SAT, time(17))


def test_application_restriction_after_other_field():
    body = (
        DAILY
        + " / 상담시간: 2028-03-04 10:00~14:00 운영 중단 / 접수 불가 시간: 2028-03-02 10:00~12:00"
    )
    assert listed(body, SAT, time(11))
    assert not listed(body, THU, time(11))


@pytest.mark.parametrize(
    "connector", [" 그리고 ", "와 ", " 및 ", " / ", "·", ", 그리고 "]
)
def test_dates_share_one_restriction(connector):
    note = f"유의사항: 2028-03-02{connector}2028-03-04 10:00~14:00 접수 불가"
    for day in (THU, SAT):
        assert not listed(DAILY, day, time(11), note)
        assert listed(DAILY, day, time(14), note)
    assert listed(DAILY, NEXT_SAT, time(11), note)


def test_slash_separates_full_dates_and_month_day():
    note = "휴무일: 2028-03-04(토) / 2028-03-11(토)"
    assert not listed(DAILY, NEXT_SAT, time(11), note)
    assert not listed(DAILY, SAT, time(11), note)
    assert listed(DAILY, THU, time(11), note)
    assert not listed(DAILY, SAT, time(11), "3/4 10:00~14:00 신청 불가")


@pytest.mark.parametrize(
    "note",
    [
        "유의사항: 2028-03-04 휴무, 미확정",
        "2028-03-04 10:00~14:00 접수 불가 / 변경 예정",
        "휴무일: 2028-03-04; (미정)",
        "유의사항: 3월 2일 또는 3월 4일 10:00~14:00 접수 불가",
        "3월 4일 접수 불가 시간: 미정",
        "3월 4일 접수 불가 시간: 10:00~",
        "접수 불가 시간: 2028-03-04 10:00",
        "접수 불가 시간: 2028-03-04 추후 공지",
        "신청 금지 시간: 2028-03-04 14:00~10:00",
    ],
)
def test_incomplete_or_uncertain_restrictions_are_not_definitive(note):
    with pytest.raises(Uncertain):
        listed(DAILY, SAT, time(11), note)
    with pytest.raises(Uncertain):
        status(Evidence.model_construct(body=DAILY + "\n" + note), SAT, time(11))


@pytest.mark.parametrize(
    "label",
    ["접수 불가 시간: ", "접수 불가 시간:\n", "신청 금지 시간: ", "접수 중단: "],
)
def test_restriction_label_before_date(label):
    note = label + "2028-03-04 10:00~14:00"
    assert not listed(DAILY, SAT, time(11), note)
    assert listed(DAILY, THU, time(11), note)
    assert listed(DAILY, SAT, time(14), note)
    with pytest.raises(Uncertain):
        status(Evidence.model_construct(body=DAILY + "\n" + note), SAT, time(11))


@pytest.mark.parametrize("heading", ["2028-03-04", "점검일: 3월 4일", "일시: 3/4(토)"])
def test_date_heading_covers_multiple_rows_until_next_rule(heading):
    note = heading + "\n10:00~11:00 접수 불가\n14:00~16:00 접수 불가"
    assert not listed(DAILY, SAT, time(10), note)
    assert not listed(DAILY, SAT, time(15), note)
    assert listed(DAILY, THU, time(15), note)
    assert listed(DAILY, NEXT_SAT, time(15), note)
    assert not listed(DAILY, THU, time(12), note + "\n매일 12:00~13:00 접수 불가")
    assert not listed(
        DAILY, THU, time(12), note + "\n2028-03-02\n12:00~13:00 접수 불가"
    )
    with pytest.raises(Uncertain):
        listed(DAILY, THU, time(11), note + "\n접수 중단")


@pytest.mark.parametrize("label", ["접수 불가 시간: ", "신청 금지 시간:\n"])
def test_ban_header_covers_dates_after_clock_separator(label):
    note = label + "3월 4일 10:00~14:00 / 3월 11일 11:00~15:00"
    assert listed(DAILY, THU, time(11), note)
    assert not listed(DAILY, SAT, time(10), note)
    assert listed(DAILY, NEXT_SAT, time(10), note)
    assert not listed(DAILY, NEXT_SAT, time(11), note)


@pytest.mark.parametrize(
    "note",
    [
        "3월 4일 10:00~11:00 접수 불가\n14:00~16:00 접수 불가",
        "접수 불가 시간:\n2028-03-04\n10:00~11:00\n14:00~16:00",
    ],
)
def test_continuation_with_inline_date_or_shared_ban(note):
    assert listed(DAILY, THU, time(15), note)
    assert not listed(DAILY, SAT, time(10), note)
    assert not listed(DAILY, SAT, time(15), note)
    assert listed(DAILY, NEXT_SAT, time(15), note)


def test_unknown_followup_clock_is_not_ignored():
    with pytest.raises(Uncertain):
        listed(DAILY, SAT, time(15), "3월 4일\n10:00~11:00 접수 불가\n14:00~16:00")


@pytest.mark.parametrize(
    "note",
    [
        "운영 중단: 2028-03-04 종일 휴무",
        "접수 불가: 2028-03-04 휴무",
        "신청 중단: 3월 4일 하루 종일 신청 불가",
        "운영 중단: 3월 4일 종일",
        "접수 금지: 3월 4일 하루 종일",
    ],
)
def test_prefixed_all_day_closure_does_not_require_clocks(note):
    body = DAILY + "\n" + note
    assert listed(body, THU, time(11))
    assert not listed(body, SAT, time(11))
    assert listed(body, NEXT_SAT, time(11))
    assert not listed(DAILY, SAT, time(15), note)
    assert status(Evidence.model_construct(body=body), THU, time(11)) == "open"


@pytest.mark.parametrize(
    "tail", ["종일 휴무, 미확정", "종일(예정)", "접수 불가 시간: 미정", "10:00~"]
)
def test_prefixed_ambiguous_closure_is_not_all_day(tail):
    with pytest.raises(Uncertain):
        listed(DAILY, SAT, time(10), "운영 중단: 2028-03-04 " + tail)
