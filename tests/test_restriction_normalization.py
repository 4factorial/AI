"""Semantic identity of a ban is separate from its time, scope and update mode."""

from datetime import date, time, timedelta
from itertools import product

import pytest

from app.analysis.availability import availability
from app.analysis.dates import application_window
from app.analysis.restrictions import RestrictionKind
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain
from app.reasoning.list_query import parse_list
from app.reasoning.open_list import batch, resolve
from app.retrieval.catalog import Listing

THU = date(2028, 3, 2)
SAT = date(2028, 3, 4)
PERIOD = "신청기간: 2028-03-01~2028-03-12 매일 09:00~17:00"
TITLE = "교내 별빛 공모전"


def select(old, new, hour, day=THU, *, attachment=False):
    query = parse_list(
        ReasonRequest(question="현재 접수 중인 공모전", today=day, at=time(hour, 30))
    )
    assert query
    correction = "신청 마감: 2028-03-12 17:00"
    rows = [
        Listing(51, "general", TITLE, "2028-02-20", PERIOD + "\n" + old, None),
        Listing(
            52,
            "general",
            "[수정] " + TITLE,
            "2028-03-01",
            correction if attachment else correction + "\n" + new,
            new if attachment else None,
        ),
    ]
    return resolve([v for _, v in batch(rows, query)], query)


@pytest.mark.parametrize(
    "wording",
    [
        "신청 불가",
        "접수 불가능",
        "신청 금지",
        "접수는 불가",
        "접수가 불가능합니다",
        "신청을 금지합니다",
        "신청은 받지 않습니다",
        "접수하지 않습니다",
        "신청할 수 없습니다",
        "신청이 가능하지 않습니다",
        "접수 안 됨",
        "접수는 안 됩니다",
    ],
)
@pytest.mark.parametrize("attachment", [True, False])
def test_same_ban_moves_with_different_words(wording, attachment):
    old = "10:00~11:00 접수 불가\n점심시간 12:00~13:00"
    new = "14:00~15:00 " + wording
    assert select(old, new, 10, attachment=attachment).ids == (51, 52)
    assert select(old, new, 12, attachment=attachment) is None
    assert select(old, new, 14, attachment=attachment) is None
    assert select(old, new, 15, attachment=attachment).end.at.time() == time(17)


@pytest.mark.parametrize(
    "old,new,kind",
    [
        ("접수 중단", "신청 중단", RestrictionKind.APPLICATION_SUSPENSION),
        ("점심시간", "중식시간", RestrictionKind.LUNCH_BREAK),
        ("중식시간", "점심시간", RestrictionKind.LUNCH_BREAK),
        ("휴식시간", "휴게시간", RestrictionKind.REST_BREAK),
        ("휴무", "휴관", RestrictionKind.CLOSURE),
        ("접수 불가능 시간:", "신청 금지 시간:", RestrictionKind.APPLICATION_BAN),
    ],
)
def test_heading_keeps_original_daily_hours_and_semantic_kind(old, new, kind):
    rule = old + " 10:00~11:00"
    changed = new + " 14:00~15:00"
    start, end = application_window(PERIOD + "\n" + rule, THU, strict=True)
    assert start.at.time() == time(9) and end.at.time() == time(17)
    assert {b.kind for b in availability(rule).breaks} == {kind}
    assert select(rule, changed, 10)
    assert not select(rule, changed, 14)
    assert not select(rule, changed, 8)


@pytest.mark.parametrize(
    "label",
    [
        "점심시간",
        "중식시간",
        "휴게시간",
        "휴식시간",
        "신청 중단",
        "휴관",
        "이용 금지",
        "운영 중단",
    ],
)
def test_other_kinds_do_not_replace_application_ban(label):
    old = "10:00~11:00 접수 불가"
    new = label + " 14:00~15:00"
    assert not select(old, new, 10)
    assert not select(old, new, 14)
    assert select(old, new, 11)


def test_lunch_label_precedes_its_trailing_application_ban():
    old = "10:00~11:00 접수 불가\n점심시간 12:00~13:00 접수 불가"
    new = "중식시간 13:00~14:00 제외"
    assert not select(old, new, 10)
    assert select(old, new, 12)
    assert not select(old, new, 13)


@pytest.mark.parametrize(
    "extra",
    [
        "추가 14:00~15:00 신청 금지",
        "14:00~15:00 신청이 불가능합니다 (추가)",
        "추가 14:00~15:00 신청 금지, 15:00~16:00 접수 불가",
        "14:00~15:00 접수 금지, 15:00~16:00 신청 불가 추가",
    ],
)
def test_addition_keeps_old_rule_across_synonyms(extra):
    old = "접수 불가 시간: 10:00~11:00"
    assert not select(old, extra, 10)
    assert not select(old, extra, 14)
    assert select(old, extra, 11)


def test_partial_replacement_only_changes_matching_weekdays():
    old = "10:00~11:00 접수 불가\n점심시간 12:00~13:00"
    new = "토요일 14:00~15:00 신청 금지"
    assert select(old, new, 10, SAT)
    assert not select(old, new, 10, THU)
    assert not select(old, new, 12, SAT)
    assert not select(old, new, 14, SAT)
    assert select(old, new, 14, THU)


def test_dated_change_preserves_other_kinds_on_same_day():
    old = "2028-03-04 10:00~11:00 접수 불가\n2028-03-04 점심시간 12:00~13:00"
    new = "2028-03-04 14:00~15:00 신청 금지"
    assert select(old, new, 10, SAT)
    assert not select(old, new, 12, SAT)
    assert not select(old, new, 14, SAT)
    assert select(old, new, 14, THU)


@pytest.mark.parametrize(
    "new",
    [
        "추가 2028-03-04 14:00~15:00 신청 금지",
        "2028-03-04 추가 14:00~15:00 신청 불가",
        "2028-03-04 14:00~15:00 신청 금지 (추가)",
    ],
)
def test_dated_addition_keeps_previous_ban(new):
    old = "2028-03-04 접수 불가 시간: 10:00~11:00"
    assert not select(old, new, 10, SAT)
    assert not select(old, new, 14, SAT)


def test_negated_or_pending_ban_never_replaces_confirmed_hours():
    old = "10:00~11:00 접수 불가"
    new = "14:00~15:00 신청 금지가 아닙니다"
    assert not select(old, new, 10)
    assert select(old, new, 14)
    with pytest.raises(Uncertain):
        select(old, "14:00~15:00 신청 불가 (변경 가능)", 10)


def test_meal_provided_does_not_set_a_lunch_break():
    assert select("10:00~11:00 접수 불가", "안내: 중식 제공", 12)


@pytest.mark.parametrize(
    "scope,days",
    [
        ("", range(7)),
        ("평일", range(5)),
        ("주말", (5, 6)),
        ("토요일", (5,)),
        ("월·수·금", (0, 2, 4)),
    ],
)
def test_replacement_and_addition_matrix(scope, days):
    """Exercise both directions for each pair of accepted phrases."""
    groups = [
        [
            "{} 접수 불가",
            "{} 신청 불가",
            "신청 금지 시간: {}",
            "접수 불가능 시간: {}",
            "{} 접수는 불가",
            "{} 신청이 불가능합니다",
            "{} 신청을 받지 않음",
            "{} 접수 금지",
            "{} 접수가 안 됩니다",
        ],
        ["신청 중단 시간: {}", "{} 접수 중단", "{} 신청을 중단합니다"],
        ["점심시간 {}", "중식시간 {}", "{} 점심시간 제외", "{} 중식시간 제외"],
        ["{} 휴무", "{} 휴관", "휴관 {}", "휴무 {}"],
        ["휴게시간 {}", "휴식시간 {}", "{} 휴식시간 제외", "{} 휴게시간 제외"],
    ]
    cases = [(i, form) for i, group in enumerate(groups) for form in group]
    originals = {form: availability(form.format("10:00~11:00")) for _, form in cases}
    changes = {
        (form, marker): availability(scope + " " + marker + form.format("14:00~15:00"))
        for _, form in cases
        for marker in ("", "추가 ")
    }
    for (old_group, old), (new_group, new), marker in product(
        cases, cases, ("", "추가 ")
    ):
        result = originals[old].revised(changes[new, marker])
        for offset in range(7):
            day = THU + timedelta(days=offset)
            active = day.weekday() in days
            replaces = active and old_group == new_group and not marker
            for at, expected in (
                (time(10, 30), replaces),
                (time(11), True),
                (time(14, 30), not active),
                (time(15), True),
            ):
                assert result.allows(day, at) is expected, (old, marker + new, day, at)


@pytest.mark.parametrize(
    "full,timed",
    [
        ("접수 금지: 2028-03-04 종일", "신청 금지"),
        ("접수 불가일: 2028-03-04", "신청 불가"),
        ("신청 중단일: 2028-03-04", "접수 중단"),
        ("접수 중단: 2028-03-04 하루 종일", "신청 중단"),
        ("신청 불가능일: 2028-03-04", "접수 금지"),
    ],
)
@pytest.mark.parametrize("attachment", [False, True])
def test_all_day_change_in_list_answer(full, timed, attachment):
    change = "2028-03-04 14:00~15:00 " + timed
    assert select(full, change, 10, SAT, attachment=attachment).ids == (51, 52)
    assert not select(full, change, 14, SAT, attachment=attachment)
    assert select(full, change, 15, SAT, attachment=attachment)
    assert not select(change, full, 10, SAT, attachment=attachment)
    assert select(change, full, 10, THU, attachment=attachment)


def test_dated_restriction_matrix():
    """A timed amendment releases the rest of the day only for the same kind."""
    groups = [
        ("신청 금지", ["접수 불가일: {}", "신청 금지: {} 종일", "{} 종일 신청 불가능"]),
        ("접수 중단", ["신청 중단일: {}", "접수 중단: {} 하루 종일"]),
        ("휴무", ["휴관일: {}", "{} 종일 휴무"]),
        ("운영 금지", ["운영 불가일: {}", "운영 금지: {} 종일"]),
        ("운영 중단", ["운영 중단일: {}", "운영 중단: {} 종일"]),
        ("이용 금지", ["이용 금지일: {}", "이용 불가: {} 종일"]),
        ("이용 중단", ["이용 중단일: {}", "이용 중단: {} 종일"]),
    ]
    window = application_window(PERIOD, THU, strict=True)
    originals = [
        (kind, availability(form.format(SAT), window=window))
        for kind, forms in groups
        for form in forms
    ]
    changes = [
        (
            kind,
            marker,
            availability(f"{marker}{SAT} 14:00~15:00 {kind}", inherit_start=True),
        )
        for kind, _ in groups
        for marker in ("", "추가 ")
    ]
    for (old, original), (new, marker, change) in product(originals, changes):
        revised = original.revised(change, window=window)
        assert revised.allows(SAT, time(10)) is (old == new and not marker), (
            old,
            new,
            marker,
        )
        assert revised.allows(SAT, time(14)) is False
        assert revised.allows(THU, time(14)) is True


@pytest.mark.parametrize("heading", ["매일", "일일", "신청 시간:", "접수 시간:"])
@pytest.mark.parametrize("separator", [" / ", ", ", "; ", " · ", " | ", " ", "\n"])
@pytest.mark.parametrize(
    "label",
    [
        "휴무",
        "휴관",
        "접수 불가 시간:",
        "접수 불가 시간대:",
        "신청 중단",
        "점심시간",
        "휴게시간",
    ],
)
def test_daily_hours_then_restriction(heading, separator, label):
    text = f"신청기간: 2028-03-01~2028-03-12\n{heading} 09:00~17:00{separator}{label} 10:00~11:00"
    start, end = application_window(text, THU, strict=True)
    assert start.at.time() == time(9) and end.at.time() == time(17)
    rule = availability(text, window=(start, end))
    assert rule.allows(THU, time(9)) is True
    assert rule.allows(THU, time(10)) is False
    assert rule.allows(THU, time(11)) is True


@pytest.mark.parametrize("marker", ["추가", "추가로", "(추가)", "[추가]", "추가:"])
def test_weekday_addition_scopes_the_entire_list(marker):
    old = "10:00~11:00 접수 불가"
    new = f"토요일 {marker} 14:00~15:00 신청 불가, 15:30~16:00 접수 금지"
    assert not select(old, new, 10, SAT)
    for hour in (14, 15):
        assert not select(old, new, hour, SAT)
        assert select(old, new, hour, THU)


def test_split_sessions_are_preserved_before_a_break():
    text = "신청기간: 2028-03-01~2028-03-12 매일 09:00~12:00 / 13:00~17:00 / 휴무 10:00~11:00"
    start, end = application_window(text, THU, strict=True)
    assert start.sessions == ((time(9), time(12)), (time(13), time(17)))
    assert end.at.time() == time(17)
    assert not availability(text).allows(THU, time(10))


def test_closure_with_redundant_refusal_inside_daily_hours():
    body = PERIOD + " 휴무 10:00~11:00 접수 불가"
    start, end = application_window(body, THU, strict=True)
    assert start.at.time() == time(9) and end.at.time() == time(17)
    rule = availability(body)
    assert rule.allows(THU, time(9)) is True
    assert rule.allows(THU, time(10)) is False
    assert rule.allows(THU, time(11)) is True


def test_adjacent_bans_with_distinct_clocks_remain_closed():
    rule = availability("매일 10:00~11:00 휴무 14:00~15:00 접수 불가")
    assert rule.allows(THU, time(10)) is False
    assert rule.allows(THU, time(12)) is True
    assert rule.allows(THU, time(14)) is False


# The original failure requires a date, an inline weekday marker and
# independently labelled intervals. Verify the list result in both sources.
ADD_MARKERS = ["추가", "추가로", "(추가)", "[추가]", "추가:"]
CONNECTORS = [", ", " / ", " 및 ", " · ", "; "]
BAN_PAIRS = [
    ("접수 불가", "신청 불가", "접수 금지"),
    ("접수 중단", "신청 중단", "접수 중단"),
]


@pytest.mark.parametrize("attachment", [False, True])
@pytest.mark.parametrize("terms", BAN_PAIRS)
@pytest.mark.parametrize("separator", CONNECTORS)
@pytest.mark.parametrize("marker", ADD_MARKERS)
def test_dated_additions_keep_original_in_answer(attachment, terms, separator, marker):
    original, first, second = terms
    old = f"{SAT} 10:00~11:00 {original}"
    new = f"{SAT} 토요일 {marker} 14:00~15:00 {first}{separator}15:30~16:00 {second}"
    for hour in (10, 14, 15):
        assert select(old, new, hour, SAT, attachment=attachment) is None
    assert select(old, new, 11, SAT, attachment=attachment).ids == (51, 52)
    assert select(old, new, 15, SAT + timedelta(days=7), attachment=attachment)


def _updates(dates, weekday, times):
    for word in ADD_MARKERS:
        yield f"{word} {dates} {weekday} {times}", True
        yield f"{dates} {word} {weekday} {times}", True
        yield f"{dates} {weekday} {word} {times}", True
    for suffix in ("추가", "(추가)", "[추가]", "추가함", "추가합니다"):
        yield f"{dates} {weekday} {times} {suffix}", True
    for word in ("", "변경", "교체"):
        yield f"{dates} {weekday} {word} {times}", False


@pytest.mark.parametrize("dates", ["2028-03-04", "2028-03-01~2028-03-06"])
@pytest.mark.parametrize("weekday", ["토요일", "주말", "토·일"])
@pytest.mark.parametrize("terms", BAN_PAIRS)
def test_group_update_matrix(dates, weekday, terms):
    original, first, second = terms
    window = application_window(PERIOD, THU, strict=True)
    old = availability(f"{dates} 10:00~11:00 {original}", window=window)
    checked = 0
    for separator, count in product(CONNECTORS, (2, 3)):
        slots = [
            f"14:00~15:00 {first}",
            f"15:30~16:00 {second}",
            f"16:15~16:30 {first}",
        ]
        for change, added in _updates(dates, weekday, separator.join(slots[:count])):
            delta = availability(change, inherit_start=True)
            assert len(delta.deferred) == count, change
            assert all(rule.added is added for rule in delta.deferred), change
            revised = old.revised(delta, window=window)
            assert revised.allows(SAT, time(10, 30)) is (not added), change
            for at in (time(14), time(15, 30)):
                assert revised.allows(SAT, at) is False, change
            for at in (time(11), time(15), time(16), time(16, 30)):
                assert revised.allows(SAT, at) is True, change
            assert revised.allows(SAT, time(16, 15)) is (count == 2), change
            # A weekday qualifier on a date range must not broaden it.
            assert revised.allows(THU, time(14)) is True, change
            assert revised.allows(SAT + timedelta(days=7), time(15, 30)) is True, change
            sunday_closed = "~" in dates and weekday != "토요일"
            assert revised.allows(SAT + timedelta(days=1), time(15, 30)) is (
                not sunday_closed
            ), change
            checked += 1
    assert checked == 230


@pytest.mark.parametrize("dated", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_addition_stops_at_a_different_kind(dated, reverse):
    prefix = f"{SAT} " if dated else ""
    old = prefix + "10:00~11:00 신청 불가\n" + prefix + "점심시간 12:00~13:00"
    pair = "14:00~15:00 신청 금지, 15:30~16:00 접수 불가"
    lunch = "점심시간 11:30~12:00"
    change = f"{lunch}, {pair} (추가)" if reverse else f"추가 {pair}, {lunch}"
    new = prefix + "토요일 " + change
    for h in (10, 11, 14, 15):
        assert not select(old, new, h, SAT)
    assert select(old, new, 12, SAT)


@pytest.mark.parametrize("prefix", ["", "2028-03-01~2028-03-06 "])
def test_weekday_switch_resets_addition(prefix):
    old = prefix + "10:00~11:00 접수 금지"
    new = prefix + "토요일 추가 14:00~15:00 신청 불가, 일요일 15:30~16:00 접수 금지"
    assert not select(old, new, 10, SAT)
    assert select(old, new, 15, SAT)
    sunday = SAT + timedelta(days=1)
    assert select(old, new, 10, sunday)
    assert not select(old, new, 15, sunday)
    if prefix:
        assert select(old, new, 15, sunday + timedelta(days=7))


@pytest.mark.parametrize("connector", ["토요일", "추가", "토요일 추가"])
def test_repeated_qualifier_does_not_escape_the_date(connector):
    old = f"{SAT} 10:00~11:00 접수 금지"
    new = f"{SAT} 토요일 추가 14:00~15:00 신청 불가, {connector} 15:30~16:00 접수 금지"
    assert not select(old, new, 10, SAT)
    assert not select(old, new, 15, SAT)
    assert select(old, new, 15, SAT + timedelta(days=7))


def test_explicit_change_after_addition_starts_a_new_group():
    change = f"{SAT} 토요일 추가 14:00~15:00 신청 불가, 변경 15:30~16:00 접수 금지"
    rules = availability(change, inherit_start=True).deferred
    assert [rule.added for rule in rules] == [True, False]
    old = f"{SAT} 10:00~11:00 접수 금지"
    assert select(old, change, 10, SAT)
    assert not select(old, change, 14, SAT)
    assert not select(old, change, 15, SAT)
    assert select(old, change, 15, THU)


@pytest.mark.parametrize("connector", [" / ", ", ", " 및 "])
def test_disjoint_recurring_weekdays_after_single_dated_addition(connector):
    old = f"{SAT} 10:00~11:00 접수 금지"
    new = f"{SAT} 토요일 추가 14:00~15:00 신청 불가{connector}평일 12:00~13:00 점심시간"
    assert not select(old, new, 10, SAT)
    assert not select(old, new, 14, SAT)
    assert select(old, new, 12, SAT)
    assert not select(old, new, 12, THU)
    assert select(old, new, 14, THU)


def test_pending_last_slot_never_confirms_a_group():
    new = f"{SAT} 토요일 추가 14:00~15:00 신청 불가, 15:30~16:00 접수 금지 (변경 예정)"
    with pytest.raises(Uncertain):
        select(f"{SAT} 10:00~11:00 접수 금지", new, 11, SAT)
