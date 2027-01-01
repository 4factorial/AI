"""Daily hours must survive matching evidence without concealing conflicts."""

from datetime import date, datetime, time

import pytest

from app.analysis.dates import EMPTY, KST, Point, application_window, resolve
from app.analysis.notice import analyze_notice
from app.reasoning.facts import Uncertain, status
from app.retrieval.store import Evidence
from app.schemas import NoticeText

POSTED = date(2027, 1, 1)
DAYS = "신청 기간: 2027-01-10 ~ 2027-01-14"
DAILY = DAYS + " 매일 09:00~16:00"
OPENING = datetime(2027, 1, 10, 9, tzinfo=KST)
CLOSING = datetime(2027, 1, 14, 16, tzinfo=KST)


@pytest.mark.parametrize(
    "extra",
    [
        "시작일: 2027-01-10 09:00",
        "시작 시간: 오전 9시",
        "신청 시작: 1월 10일 09:00",
        "접수 시작일: 2027-01-10 09:00\n- 종료일: 2027-01-14 16:00",
        "시작일: 2027-01-10\n- 시작시각: 09:00",
        "접수시간: 매일 09:00~16:00",
        "접수기간: 2027-01-10 09:00 ~ 2027-01-14 16:00",
    ],
)
def test_consistent_repeated_bounds_preserve_daily_close(extra):
    body = DAILY + "\n" + extra
    assert application_window(body, POSTED, strict=True) == (
        Point(OPENING, True, time(16)),
        Point(CLOSING, True),
    )
    result = analyze_notice(
        NoticeText(title="교내 프로그램", body=body, posted_date=POSTED)
    )
    assert result.application_start_at == OPENING
    assert result.application_end_at == CLOSING
    assert result.application_start_has_time and result.application_end_has_time


@pytest.mark.parametrize(
    "extra",
    [
        "시작일: 2027-01-10 08:00",
        "시작일: 2027-01-11 09:00",
        "종료일: 2027-01-14 16:01",
        "접수 시작일: 2027-01-10 09:00\n- 종료일: 2027-01-15 16:00",
        "접수시간: 09:00~17:00",
        "(매일 09:30~16:00)",
        "매일 09:00~16:00 또는 17:00",
    ],
)
def test_conflicting_daily_schedule_withholds_dates(extra):
    assert application_window(DAILY + "\n" + extra, POSTED, strict=True) == EMPTY


def test_distinct_daily_closings_conflict_even_if_clock_is_repeated():
    partial = Point(OPENING, True)
    full = Point(OPENING, True, time(16))
    assert resolve({partial, full, Point(OPENING.replace(hour=0), False)}) == full
    with pytest.raises(ValueError):
        resolve({partial, full, Point(OPENING, True, time(17))})


@pytest.mark.parametrize("suffix", ["", "\n시작일: 2027-01-10 09:00"])
def test_reasoning_never_turns_off_hours_into_expiration(suffix):
    hit = Evidence.model_construct(body=DAILY + suffix)
    middle = date(2027, 1, 12)
    assert status(hit, middle, time(9)) == "open"
    assert status(hit, middle, time(16)) == "open"
    assert status(hit, OPENING.date(), time(8)) == "upcoming"
    assert status(hit, CLOSING.date(), time(17)) == "closed"
    for at in (None, time(8, 59, 59), time(16, 0, 1)):
        with pytest.raises(Uncertain):
            status(hit, middle, at)


def test_daily_break_keeps_dates_but_does_not_confirm_open_status():
    body = DAILY + " (점심시간 12:00~13:00 제외)"
    start, end = application_window(body, POSTED, strict=True)
    assert start.at == OPENING and end.at == CLOSING
    with pytest.raises(Uncertain):
        status(Evidence.model_construct(body=body), date(2027, 1, 12), time(12, 30))


@pytest.mark.parametrize(
    "line", ["- 접수시간: 09:00~16:00", "• 신청시간: 매일 09:00~16:00"]
)
def test_bullet_before_matching_hours_is_not_a_date_separator(line):
    assert application_window(DAILY + "\n" + line, POSTED, strict=True) == (
        Point(OPENING, True, time(16)),
        Point(CLOSING, True),
    )


@pytest.mark.parametrize("line", ["신청 시작시간: 10:00", "접수 종료시각: 20:00"])
def test_repeated_labelled_clock_must_also_agree(line):
    assert application_window(DAILY + "\n" + line, POSTED, strict=True) == EMPTY


def test_break_on_following_line_does_not_claim_open():
    hit = Evidence.model_construct(body=DAILY + "\n점심시간 12:00~13:00 제외")
    with pytest.raises(Uncertain):
        status(hit, date(2027, 1, 12), time(12, 30))
