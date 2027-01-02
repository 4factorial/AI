"""Semantic identity of a ban is separate from its time, scope and update mode."""

from datetime import date, time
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


def test_replacement_and_addition_matrix():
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
        (form, marker): availability(marker + form.format("14:00~15:00"))
        for _, form in cases
        for marker in ("", "추가 ")
    }
    for (old_group, old), (new_group, new), marker in product(
        cases, cases, ("", "추가 ")
    ):
        result = originals[old].revised(changes[new, marker])
        replaces = old_group == new_group and not marker
        for at, expected in (
            (time(10, 30), replaces),
            (time(11), True),
            (time(14, 30), False),
            (time(15), True),
        ):
            assert result.allows(THU, at) is expected, (old, marker + new, at)
