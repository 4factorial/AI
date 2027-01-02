"""Synthetic schedules exercise both notice analysis and answer selection."""

from datetime import date, time

import pytest

from app.analysis.availability import availability
from app.analysis.dates import application_window
from app.analysis.notice import analyze_notice
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain, deadline, status
from app.reasoning.list_query import parse_list
from app.reasoning.open_list import batch, resolve
from app.retrieval.catalog import Listing
from app.retrieval.store import Evidence
from app.schemas import NoticeText

PERIOD = "신청기간: 2028-03-01~2028-03-05"
DAILY = PERIOD + " 매일 09:00~16:00"
THU = date(2028, 3, 2)
SAT = date(2028, 3, 4)
POSTED = date(2028, 2, 20)


def listed(body, day, at, attachment=None):
    query = parse_list(
        ReasonRequest(question="현재 접수 중인 공모전", today=day, at=at)
    )
    assert query
    row = Listing(
        71, "general", "교내 별빛 공모전", POSTED.isoformat(), body, attachment
    )
    return resolve([v for _, v in batch([row], query)], query)


@pytest.mark.parametrize(
    "pause",
    [
        "평일 점심시간 12:00~13:00 제외",
        "월~금 휴식시간 12:00~13:00",
        "(평일에만 휴게시간 12:00~13:00 제외)",
        "점심시간(평일) 12:00~13:00 제외",
        "평일 12:00~13:00 점심시간 제외",
        "점심시간 12:00~13:00 제외 (평일만)",
    ],
)
def test_weekday_break_does_not_close_the_weekend(pause):
    body = DAILY + "\n" + pause
    hit = Evidence.model_construct(body=body)
    assert listed(body, SAT, time(10)).ids == (71,)
    assert listed(body, SAT, time(12, 30))
    assert status(hit, SAT, time(12, 30)) == "open"
    assert listed(body, THU, time(12)) is None
    assert listed(body, THU, time(13))
    with pytest.raises(Uncertain):
        status(hit, THU, time(12, 30))


def test_scope_stays_with_each_break_and_source():
    body = DAILY + "\n평일 휴게시간 10:00~10:30, 14:00~14:30"
    attachment = "주말 점심시간 11:00~12:00 제외"
    assert listed(body, SAT, time(10), attachment)
    assert not listed(body, THU, time(14, 15), attachment)
    assert listed(body, THU, time(11, 30), attachment)
    assert not listed(body, SAT, time(11, 30), attachment)
    assert listed(body, SAT, time(12), attachment)


def test_time_is_only_needed_on_the_restricted_day():
    rules = availability(DAILY + "\n평일 점심시간 12:00~13:00 제외")
    assert rules.allows(THU, None) is None
    assert rules.allows(SAT, None) is True
    assert not availability(
        DAILY + "\n주말 제외\n평일 점심시간 12:00~13:00 제외"
    ).allows(SAT, time(10))


@pytest.mark.parametrize(
    "tail",
    [
        "(점심시간 12:00~13:00 제외, 마감일 변경 예정)",
        "(점심시간 12:00~13:00 제외) (신청 기한 미정)",
        "(평일 휴게시간: 12:00~13:00 제외, 마감일은 변경 예정)",
        "(점심시간 12:00~13:00 제외) 또는 2028-03-06",
        "(점심시간 12:00~13:00 제외) (마감일 미확정)",
        "(12:00~13:00 점심시간 제외 / 기한 미정)",
    ],
)
def test_break_does_not_hide_a_deadline_warning(tail):
    body = DAILY + " " + tail
    notice = analyze_notice(
        NoticeText(title="별빛 공모전", body=body, posted_date=POSTED)
    )
    assert notice.application_end_at is None
    with pytest.raises(Uncertain):
        deadline(Evidence.model_construct(body=body), THU)
    with pytest.raises(Uncertain):
        listed(body, THU, time(10))


def test_other_appointments_are_independent_of_the_deadline():
    body = DAILY + " (점심시간 12:00~13:00 제외, 면접일: 2028-03-07)"
    assert listed(body, THU, time(10)).end.at.date() == date(2028, 3, 5)
    assert listed(body, THU, time(12, 30)) is None


@pytest.mark.parametrize(
    "body,extra",
    [
        (PERIOD + "\n평일 09:00~18:00\n주말 10:00~14:00", None),
        (PERIOD + "\n접수시간: 월~금 09:00~18:00 / 토·일 10:00~14:00", None),
        (PERIOD + "\n주말 10:00~14:00", "평일 09:00~18:00"),
    ],
)
def test_week_clock_controls_both_bounds_and_membership(body, extra):
    assert listed(body, THU, time(18), extra).end.at.time() == time(14)
    assert listed(body, THU, time(18, 0, 1), extra) is None
    assert listed(body, SAT, time(9, 59), extra) is None
    assert listed(body, SAT, time(10), extra)
    assert listed(body, SAT, time(14, 0, 1), extra) is None
    assert listed(body, date(2028, 3, 5), time(14), extra)
    if not extra:
        start, end = application_window(body, POSTED, strict=True)
        assert start.at.time() == time(9) and end.at.time() == time(14)
        assert status(Evidence.model_construct(body=body), THU, time(17)) == "open"
        with pytest.raises(Uncertain):
            status(Evidence.model_construct(body=body), SAT, time(17))


def test_competing_sources_for_one_weekday_are_not_merged():
    with pytest.raises(Uncertain):
        listed(PERIOD + "\n평일 09:00~18:00", THU, time(11), "목요일 10:00~12:00")


def test_following_interview_cannot_create_weekend_application_hours():
    body = PERIOD + "\n평일 09:00~18:00 / 면접시간: 주말 10:00~14:00"
    assert not listed(body, SAT, time(11))


@pytest.mark.parametrize(
    "warning",
    [
        "신청 마감일은 변경 예정",
        "단, 접수 마감일은 변동 가능",
        "신청 기한이 변경될 수 있음",
        "접수 마감일시 미정",
        "신청기간 연장 검토",
    ],
)
def test_deadline_qualifiers_with_particles(warning):
    body = DAILY + f" (점심시간 12:00~13:00 제외, {warning})"
    assert not any(application_window(body, POSTED, strict=True))
    with pytest.raises(Uncertain):
        deadline(Evidence.model_construct(body=body), THU)


def test_weekday_row_specific_break_and_weekend_hours():
    body = (
        PERIOD
        + "\n평일 접수시간: 09:00~18:00 (점심시간 12:00~13:00 제외)\n주말 접수시간: 10:00~14:00"
    )
    assert listed(body, THU, time(12, 30)) is None
    assert listed(body, THU, time(17, 30))
    assert listed(body, SAT, time(12, 30))
    assert listed(body, SAT, time(14, 1)) is None
