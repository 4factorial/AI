"""Application eligibility across independent date, clock and restriction fields."""

from datetime import date, time

import pytest

from app.analysis.availability import availability
from app.analysis.dates import EMPTY, application_window
from app.reasoning.facts import Uncertain, status
from app.retrieval.store import Evidence

WED = date(2028, 3, 1)
THU = date(2028, 3, 2)
SAT = date(2028, 3, 4)
PERIOD = "신청 기간: 2028-03-01~2028-03-05 매일 09:00~16:00"


@pytest.mark.parametrize(
    "note",
    [
        "(점심시간 12:00~13:00 제외)",
        "※ [휴게 시간: 12:00~13:00]",
        "•（12:00~13:00 점심시간 접수 불가）",
        "- (휴식시간 12:00~13:00 접수 중단)",
        "【점심시간 오후 12시~오후 1시 제외】",
    ],
)
def test_break_is_half_open_in_single_notice_and_list_rules(note):
    body = PERIOD + "\n" + note
    rules = availability(body)
    hit = Evidence.model_construct(body=body)
    assert rules.allows(THU, time(11, 59, 59))
    assert rules.allows(THU, time(12)) is False
    assert rules.allows(THU, time(12, 59, 59)) is False
    assert rules.allows(THU, time(13))
    assert rules.allows(THU, None) is None
    with pytest.raises(Uncertain):
        status(hit, THU, time(12, 30))
    assert status(hit, THU, time(13)) == "open"


@pytest.mark.parametrize(
    "note",
    [
        "평일 한정",
        "평일에만 가능",
        "토·일 제외",
        "토요일 및 일요일 제외",
        "주말 제외",
        "월~금",
        "월요일~금요일",
    ],
)
def test_weekday_rules_use_the_query_date(note):
    rules = availability(PERIOD + f" ({note})")
    assert rules.allows(THU, time(10))
    assert rules.allows(SAT, time(10)) is False
    with pytest.raises(Uncertain):
        status(
            Evidence.model_construct(body=PERIOD + "\n(" + note + ")"), SAT, time(11)
        )


def test_calendar_annotations_are_not_weekday_restrictions():
    rules = availability(
        "접수기간: 2028년 3월 1일(수요일) ~ 3월 5일(일요일) (주말 포함)"
    )
    assert rules.allows(THU, time(12))
    assert rules.allows(SAT, time(12))


def test_multiple_days_and_hours():
    line = "접수시간: 월·수·금 09:00~12:00, 13:00~16:00"
    rules = availability(line)
    assert rules.allows(WED, time(9))
    assert rules.allows(THU, time(9)) is False
    start, end = application_window(
        "신청기간: 2028-03-01~2028-03-05\n" + line, WED, strict=True
    )
    assert end.at.time() == time(16)
    assert start.within_hours(time(12))
    assert not start.within_hours(time(12, 0, 1))
    assert start.within_hours(time(13))
    assert start.within_hours(time(16))
    assert start.within_hours(None) is None


@pytest.mark.parametrize(
    "note",
    [
        "점심시간 제외",
        "점심시간 13:00~12:00",
        "휴게시간 미정",
        "점심시간 12:30~25:00",
        "공휴일 제외",
    ],
)
def test_unspecified_or_invalid_rules_are_not_an_open_window(note):
    assert availability(PERIOD + "\n(" + note + ")").allows(THU, time(12)) is None


@pytest.mark.parametrize(
    "times",
    [
        "09:00~12:00, 11:00~16:00",
        "09:00~12:00, 13:00~",
        "09:00~12:00 또는 13:00~16:00",
        "22:00~02:00",
    ],
)
def test_ambiguous_intervals_do_not_become_one_long_range(times):
    assert (
        application_window(
            "접수기간: 2028-03-01~2028-03-05\n접수시간: " + times, WED, strict=True
        )
        == EMPTY
    )


def test_interview_does_not_restrict_application_hours():
    rules = availability(
        PERIOD + "\n면접시간: 토요일 10:00~16:00\n(점심 12:00~13:00 제외)"
    )
    assert rules.allows(THU, time(12))


@pytest.mark.parametrize("suffix", ["평일 한정", "월~금", "토·일 제외", "(화요일)"])
def test_weekday_after_a_numeric_clock_is_not_a_calendar_annotation(suffix):
    rules = availability("접수시간: 09:00~16:00 " + suffix)
    assert rules.allows(SAT, time(11)) is False


def test_separate_attachment_can_supply_only_the_break():
    rules = availability(PERIOD, "첨부 안내\n(점심시간 12:00~13:00 제외)")
    assert not rules.allows(THU, time(12, 30))
    assert rules.allows(THU, time(13))


@pytest.mark.parametrize(
    "rule",
    [
        "토요일은 휴무",
        "토요일에는 접수 불가",
        "토요일을 제외",
        "토요일: 미운영",
        "토요일은 운영하지 않음",
        "토요일은 쉽니다",
    ],
)
def test_closure_particles_do_not_reverse_allowed_days(rule):
    schedule = availability(PERIOD + "\n" + rule)
    assert schedule.allows(THU, time(11)) is True
    assert schedule.allows(SAT, time(11)) is False


@pytest.mark.parametrize(
    "note",
    [
        "휴게시간 10:00~10:30, 15:00~15:30 제외",
        "휴게시간: 10:00~10:30 / 15:00~15:30",
        "10:00~10:30 및 15:00~15:30 휴게시간",
        "휴게시간 10:00~10:30, 점심시간 15:00~15:30",
    ],
)
def test_each_break_range_is_retained(note):
    rules = availability(PERIOD + "\n" + note)
    assert rules.allows(THU, time(10, 15)) is False
    assert rules.allows(THU, time(10, 30)) is True
    assert rules.allows(THU, time(15, 15)) is False
    assert rules.allows(THU, time(15, 30)) is True


@pytest.mark.parametrize("suffix", ["15:00~", "25:00~26:00", "09:50~10:20"])
def test_uncertain_later_break_does_not_silently_disappear(suffix):
    rules = availability(PERIOD + "\n휴게시간 10:00~10:30, " + suffix)
    assert rules.allows(THU, time(15, 15)) is None
