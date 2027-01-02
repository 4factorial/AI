"""Regression checks for timetable replacement, inline scopes and event notices."""

from datetime import date, time

import pytest

from app.analysis.availability import availability
from app.analysis.notice import analyze_notice
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain, deadline
from app.reasoning.list_query import parse_list
from app.reasoning.open_list import batch, resolve
from app.retrieval.catalog import Listing
from app.retrieval.store import Evidence
from app.schemas import NoticeText

POSTED = date(2028, 2, 24)
THU = date(2028, 3, 2)
SAT = date(2028, 3, 4)
PERIOD = "신청기간: 2028-03-01~2028-03-05"
WEEKLY = PERIOD + "\n평일 09:00~18:00\n주말 10:00~14:00"
TITLE = "교내 바람 공모전"


def select(body, day, at, changes=(), attachment=None):
    query = parse_list(
        ReasonRequest(question="현재 접수 중인 공모전", today=day, at=at)
    )
    assert query
    rows = [Listing(71, "general", TITLE, POSTED.isoformat(), body, attachment)]
    for i, change in enumerate(changes):
        rows.append(
            Listing(
                72 + i, "general", "[수정] " + TITLE, f"2028-03-0{i + 1}", change, None
            )
        )
    return resolve([v for _, v in batch(rows, query)], query)


@pytest.mark.parametrize(
    "clock", ["접수시간: 10:00~18:00", "신청시간: 매일 10:00~18:00"]
)
def test_daily_clock_replaces_old_weekly_schedule(clock):
    revision = "신청 마감: 2028-03-08\n" + clock
    assert not select(WEEKLY, SAT, time(17))
    assert select(WEEKLY, SAT, time(17), [revision]).ids == (71, 72)
    assert not select(WEEKLY, THU, time(9, 30), [revision])
    assert select(WEEKLY, SAT, time(18), [revision])
    assert not select(WEEKLY, SAT, time(18, 0, 1), [revision])


def test_date_only_change_inherits_last_clock():
    later = "신청 마감: 2028-03-09 18:00"
    assert not select(WEEKLY, SAT, time(17), [later])
    first = "신청 마감: 2028-03-08\n접수시간: 10:00~18:00"
    assert select(WEEKLY, SAT, time(17), [first, later]).ids == (71, 72, 73)


def test_clock_only_change_needs_prior_date_and_cannot_extend_it():
    change = "접수시간: 10:00~18:00"
    match = select(WEEKLY, SAT, time(17), [change])
    assert match.end.at.date() == date(2028, 3, 5) and match.end.at.time() == time(18)
    assert not select(WEEKLY, date(2028, 3, 6), time(11), [change])
    with pytest.raises(Uncertain):
        select("접수 일정 미정", SAT, time(17), [change])


@pytest.mark.parametrize(
    "warning", ["신청 마감일 미정", "신청 기간 변경 예정", "신청 마감: 2028-02-31"]
)
def test_unclear_revision_cannot_reuse_old_date(warning):
    with pytest.raises(Uncertain):
        select(WEEKLY, SAT, time(12), ["접수시간: 10:00~18:00\n" + warning])


@pytest.mark.parametrize("separator", [" / ", ", ", "; ", " | ", "\n"])
@pytest.mark.parametrize("reverse", [True, False])
def test_each_segment_owns_its_break(separator, reverse):
    rows = [
        "평일 09:00~18:00 (점심시간 12:00~13:00 제외)",
        "주말 10:00~14:00 (휴게시간 11:00~11:30 제외)",
    ]
    schedule = separator.join(reversed(rows) if reverse else rows)
    assert select(PERIOD, THU, time(11), attachment=schedule)
    assert not select(PERIOD, THU, time(12), attachment=schedule)
    assert not select(PERIOD, SAT, time(11), attachment=schedule)
    assert select(PERIOD, SAT, time(12), attachment=schedule)
    assert select(PERIOD, THU, time(13), attachment=schedule)


def test_explicit_scope_is_not_overwritten():
    rules = availability(
        "평일 09:00~18:00 (매일 점심시간 12:00~13:00 제외) / 주말 10:00~14:00"
    )
    assert not rules.allows(THU, time(12, 30))
    assert not rules.allows(SAT, time(12, 30))


@pytest.mark.parametrize(
    "field",
    [
        "면접기간 미정",
        "면접기간: 미정",
        "발표기간 추후 공지",
        "시험기간이 변경 예정",
        "심사기간 미확정",
    ],
)
def test_independent_event_does_not_hide_application_dates(field):
    body = PERIOD + f" 매일 09:00~16:00 (점심시간 12:00~13:00 제외, {field})"
    notice = analyze_notice(NoticeText(title=TITLE, body=body, posted_date=POSTED))
    assert notice.application_end_at.date() == date(2028, 3, 5)
    assert (
        deadline(Evidence.model_construct(body=body), THU).at
        == notice.application_end_at
    )
    assert select(body, THU, time(10)).end.at == notice.application_end_at
    assert not select(body, THU, time(12))


@pytest.mark.parametrize(
    "tail",
    [
        "면접기간 미정, 접수 기한 미확정",
        "신청 마감일 미정 / 시험기간 미정",
        "면접기간: 미정) (신청기간 변경 예정",
        "심사 후 확정 예정",
    ],
)
def test_real_deadline_warnings_survive_unrelated_fields(tail):
    body = PERIOD + f" (점심시간 12:00~13:00 제외, {tail})"
    with pytest.raises(Uncertain):
        deadline(Evidence.model_construct(body=body), THU)
    with pytest.raises(Uncertain):
        select(body, THU, time(10))


def test_extended_deadline_survives_pending_interview():
    body = PERIOD + " (연장: 3월 7일) (면접기간 미정)"
    assert deadline(Evidence.model_construct(body=body), THU).at.date() == date(
        2028, 3, 7
    )


@pytest.mark.parametrize(
    "update,last",
    [
        ("접수시간: 08:00~18:00", 5),
        ("신청 마감: 2028-03-08\n접수시간: 08:00~18:00", 8),
        ("신청 마감: 2028-03-08\n평일 08:00~18:00\n주말 09:00~15:00", 8),
    ],
)
def test_earlier_opening_applies_on_the_original_first_day(update, last):
    first = date(2028, 3, 1)
    assert not select(WEEKLY, first, time(7, 59, 59), [update])
    assert select(WEEKLY, first, time(8), [update]).ids == (71, 72)
    assert select(WEEKLY, first, time(8, 30), [update])
    assert select(WEEKLY, date(2028, 3, last), time(18), [update])
    assert not select(WEEKLY, date(2028, 3, last), time(18, 0, 1), [update])


def test_correction_does_not_use_posting_date_as_opening_date():
    original = "접수기간: 2028-03-02~2028-03-05 매일 09:00~16:00"
    changed = ["접수시간: 08:00~18:00"]
    assert not select(original, date(2028, 3, 1), time(10), changed)
    assert select(original, THU, time(8), changed)
    assert not select(original, THU, time(8), ["접수시간: 11:00~18:00"])


def test_split_replacement_keeps_the_gap_on_the_first_day():
    changes = ["접수시간: 08:00~12:00, 13:00~18:00"]
    first = date(2028, 3, 1)
    assert select(WEEKLY, first, time(8), changes)
    assert not select(WEEKLY, first, time(12, 30), changes)
    assert select(WEEKLY, first, time(13), changes)


@pytest.mark.parametrize("date_text", ["3월 4일", "3/4", "3.4.(토)", "2028-03-04"])
def test_partial_revision_binds_closure_after_inheriting_start(date_text):
    original = "신청기간: 2028-03-01~2028-03-12 매일 09:00~16:00\n점심시간 12:00~13:00"
    change = "신청 마감: 2028-03-12\n유의사항: " + date_text + " 14:00~15:00 접수 불가"
    assert select(original, SAT, time(11), [change]).ids == (71, 72)
    assert select(original, THU, time(14), [change])
    assert not select(original, SAT, time(12), [change])
    assert not select(original, SAT, time(14), [change])
    assert select(original, SAT, time(15), [change])


def test_yearless_correction_uses_extended_not_original_deadline():
    change = "신청 마감: 2028-03-09 16:00\n3월 8일 11:00~12:00 접수 불가"
    day = date(2028, 3, 8)
    assert not select(PERIOD, day, time(11), [change])
    assert select(PERIOD, day, time(12), [change]).ids == (71, 72)


def test_inherited_window_does_not_guess_ambiguous_year():
    change = "신청 마감: 2029-03-05 16:00\n3월 4일 11:00~12:00 접수 불가"
    with pytest.raises(Uncertain):
        select(PERIOD, SAT, time(11), [change])


@pytest.mark.parametrize(
    "exception",
    [
        "토요일 휴무가 아니지만 신청은 받지 않습니다",
        "토요일 휴무가 아니지만 (14:00~15:00 접수 불가)",
    ],
)
def test_weekday_correction_keeps_lunch_and_other_hours(exception):
    original = "신청기간: 2028-03-01~2028-03-12 매일 09:00~16:00\n점심시간 12:00~13:00\n평일 10:00~11:00 접수 불가"
    correction = "신청 마감: 2028-03-12 16:00\n" + exception
    tue = date(2028, 3, 7)
    assert not select(original, tue, time(12, 30), [correction])
    assert not select(original, tue, time(10, 30), [correction])
    assert select(original, tue, time(13), [correction]).ids == (71, 72)
    assert not select(original, SAT, time(14, 30), [correction])
    assert not select(original, SAT, time(12, 30), [correction])


def test_named_break_revision_only_replaces_specified_days():
    old = availability("점심시간 12:00~13:00\n휴게시간 15:00~15:30")
    updated = old.revised(availability("토요일 점심시간 13:00~14:00"))
    assert updated.allows(THU, time(12, 30)) is False
    assert updated.allows(SAT, time(12, 30)) is True
    assert updated.allows(SAT, time(13, 30)) is False
    assert updated.allows(SAT, time(15, 10)) is False


@pytest.mark.parametrize(
    "old", ["접수 불가 시간: 10:00~11:00", "10:00~11:00 접수 불가"]
)
@pytest.mark.parametrize(
    "new", ["접수 불가 시간: 14:00~15:00", "14:00~15:00 접수 불가"]
)
def test_deadline_revision_moves_recurring_ban_only(old, new):
    original = (
        "신청기간: 2028-03-01~2028-03-12 매일 09:00~16:00\n점심시간 12:00~13:00\n" + old
    )
    change = "신청 마감: 2028-03-12 16:00\n" + new
    assert not select(original, THU, time(10, 30))
    assert select(original, THU, time(10, 30), [change]).ids == (71, 72)
    assert not select(original, THU, time(12, 30), [change])
    assert not select(original, THU, time(14, 30), [change])
    assert select(original, THU, time(15), [change])


@pytest.mark.parametrize(
    "new", ["추가 접수 불가 시간: 14:00~15:00", "접수 불가 시간: 14:00~15:00 추가"]
)
def test_explicit_extra_recurring_ban_preserves_original(new):
    rule = availability("접수 불가 시간: 10:00~11:00").revised(availability(new))
    assert rule.allows(SAT, time(10, 30)) is False
    assert rule.allows(SAT, time(14, 30)) is False
    assert rule.allows(SAT, time(11)) is True


def test_recurring_ban_change_keeps_other_weekdays_and_other_restrictions():
    original = availability(
        "접수 불가 시간: 10:00~11:00\n휴게시간 12:00~13:00\n2028-03-04 15:00~16:00 접수 불가"
    )
    updated = original.revised(availability("토요일 접수 불가 시간: 14:00~15:00"))
    assert updated.allows(SAT, time(10, 30)) is True
    assert updated.allows(SAT, time(12, 30)) is False
    assert updated.allows(SAT, time(14, 30)) is False
    assert updated.allows(SAT, time(15, 30)) is False
    assert updated.allows(THU, time(10, 30)) is False
    assert updated.allows(THU, time(14, 30)) is True


@pytest.mark.parametrize(
    "extra",
    [
        "추가 접수 불가 시간: 14:00~15:00, 15:30~16:00 접수 불가",
        "추가 14:00~15:00 접수 불가, 15:30~16:00 접수 불가",
        "추가 접수 불가 시간: 14:00~15:00, (15:30~16:00 접수 불가)",
        "추가 접수 불가 시간: 14:00~15:00, 접수 불가 시간: 15:30~16:00",
        "14:00~15:00 접수 불가 및 15:30~16:00 접수 불가 추가",
    ],
)
def test_connected_additions_do_not_replace_old_ban(extra):
    old = (
        "신청기간: 2028-03-01~2028-03-12 매일 09:00~16:00\n접수 불가 시간: 10:00~11:00"
    )
    change = "신청 마감: 2028-03-12 16:00\n" + extra
    for at in (time(10, 30), time(14, 30), time(15, 45)):
        assert not select(old, SAT, at, [change])
    assert select(old, SAT, time(15, 10), [change]).ids == (71, 72)


def test_add_marker_stops_before_independent_lunch_change():
    old = availability("접수 불가 시간: 10:00~11:00\n점심시간 12:00~13:00")
    updated = old.revised(
        availability(
            "추가 토요일 14:00~15:00 접수 불가, 15:30~16:00 접수 불가, 점심시간 11:00~12:00"
        )
    )
    assert updated.allows(SAT, time(10, 30)) is False
    assert updated.allows(SAT, time(11, 30)) is False
    assert updated.allows(SAT, time(12, 30)) is True
    assert updated.allows(SAT, time(15, 45)) is False
    assert updated.allows(THU, time(15, 45)) is True
