"""A negated closure removes that restriction, not other application rules."""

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

PERIOD = "신청기간: 2028-03-01~2028-03-12 매일 09:00~16:00"
TITLE = "교내 항공 공모전"
SAT = date(2028, 3, 4)
SUN = date(2028, 3, 5)
POSTED = date(2028, 2, 21)


def listed(body, day=SAT, hour=11, attachment=None):
    query = parse_list(
        ReasonRequest(question="현재 접수 중인 공모전", today=day, at=time(hour))
    )
    assert query is not None
    row = Listing(54, "general", TITLE, POSTED.isoformat(), body, attachment)
    return resolve([version for _, version in batch([row], query)], query)


@pytest.mark.parametrize(
    "phrase",
    [
        "휴무가 아닙니다",
        "휴무 아님",
        "휴무가 아닌 정상 운영일입니다",
        "휴무 없이 정상 운영합니다",
        "휴관하지 않습니다",
        "휴관일이 아닙니다",
        "휴관하지 아니합니다",
        "휴무(아님)",
        "접수 중단이 아닙니다",
        "접수를 중단하지 않습니다",
        "신청 금지가 아닙니다",
        "접수 불가가 아닙니다",
        "신청을 금지하지 않습니다",
        "접수가 불가능한 것은 아닙니다",
        "10:00~14:00 접수 불가가 아닙니다",
        "10시~14시 신청 금지 아님",
        "접수 불가 시간: 10:00~14:00 아님",
        "접수하지 않는 것은 아닙니다",
    ],
)
def test_negated_restriction_does_not_change_window(phrase):
    note = "2028-03-04 " + phrase
    body = PERIOD + "\n" + note
    assert listed(body).ids == (54,)
    assert listed(PERIOD, attachment=note).ids == (54,)
    assert not listed(body, hour=17)
    hit = Evidence.model_construct(body=body)
    assert status(hit, SAT, time(11)) == "open"
    end = deadline(hit, SAT).at
    assert end.date() == date(2028, 3, 12) and end.time() == time(16)
    assert (
        analyze_notice(
            NoticeText(title=TITLE, body=body, posted_date=POSTED)
        ).application_end_at
        == end
    )


@pytest.mark.parametrize(
    "phrase",
    [
        "휴무",
        "종일 휴관",
        "접수 중단",
        "신청 불가",
        "접수하지 않습니다",
        "신청을 받지 않습니다",
        "휴무가 아닌 것은 아닙니다",
        "휴관하지 않는 것은 아닙니다",
        "접수 불가가 아닌 것은 아닙니다",
    ],
)
def test_negative_verb_or_double_negation_can_confirm_closure(phrase):
    body = PERIOD + "\n3월 4일 " + phrase
    assert not listed(body)
    assert listed(body, SUN)
    with pytest.raises(Uncertain):
        status(Evidence.model_construct(body=body), SAT, time(11))


@pytest.mark.parametrize(
    "phrase",
    [
        "휴무가 아닐 수 있습니다",
        "휴관하지 않을 수도 있습니다",
        "휴무가 아니라면",
        "휴관일이 아닌 경우",
        "접수 중단이 아닐 예정입니다",
        "휴무가 아닌지 확인 중",
        "휴무 아님, 변경 예정",
        "접수 중단이 아닌 것으로 보입니다",
        "10:00~14:00 접수 불가가 아닐 수 있음",
        "휴무가 아니라고 단정할 수 없습니다",
        "휴무가 아니라는 뜻은 아닙니다",
    ],
)
def test_hypothetical_negation_is_not_an_answer(phrase):
    note = "2028-03-04 " + phrase
    with pytest.raises(Uncertain):
        listed(PERIOD, attachment=note)
    with pytest.raises(Uncertain):
        status(Evidence.model_construct(body=PERIOD + "\n" + note), SAT, time(11))


@pytest.mark.parametrize(
    "link",
    ["휴무는 아니지만", "휴무가 아닙니다. 단,", "휴관은 아니나", "휴무 없이 운영하되"],
)
def test_following_exception_keeps_its_date(link):
    body = PERIOD + f"\n2028-03-04 {link} 10:00~12:00 접수 불가"
    assert not listed(body, hour=10)
    assert listed(body, hour=12)
    assert listed(body, SUN)


@pytest.mark.parametrize("separator", [". ", " / ", "\n"])
@pytest.mark.parametrize("reverse", [True, False])
def test_neighbouring_closure_survives(separator, reverse):
    clauses = ["2028-03-04 휴무가 아닙니다", "2028-03-05 접수 중단"]
    body = PERIOD + "\n" + separator.join(clauses[::-1] if reverse else clauses)
    assert listed(body)
    assert not listed(body, SUN)


def test_negation_does_not_remove_a_separate_weekly_or_lunch_rule():
    body = (
        PERIOD + "\n주말 10:00~11:00 접수 불가\n점심시간 12:00~13:00\n3월 4일 휴무 아님"
    )
    assert not listed(body, hour=10)
    assert listed(body, hour=11)
    assert not listed(body, hour=12)
    assert listed(body, hour=13)


def test_negated_day_or_timed_ban_does_not_create_a_weekly_session():
    note = "주말 10:00~14:00 신청 금지가 아닙니다"
    assert availability(note).allows(SAT, time(11)) is True
    assert listed(PERIOD, attachment=note)
    assert listed(PERIOD, date(2028, 3, 7), attachment=note)


@pytest.mark.parametrize("label", ["매일 ", "접수시간: ", "신청시간: "])
def test_negation_after_opening_hours_keeps_boundaries(label):
    body = f"신청기간: 2028-03-01~2028-03-12 {label}09:00~16:00 (휴무가 아닙니다)"
    assert listed(body)
    assert not listed(body, hour=8)
    assert not listed(body, hour=17)
    assert deadline(Evidence.model_construct(body=body), SAT).at.time() == time(16)


@pytest.mark.parametrize(
    "term",
    [
        "휴무가 아닙니까?",
        "휴관이 아닌가요?",
        "휴무가 아닌 것 같습니다",
        "휴무가 아니라 단축 운영입니다",
    ],
)
def test_question_or_unspecified_reduced_hours_is_not_a_confirmation(term):
    with pytest.raises(Uncertain):
        listed(PERIOD + "\n2028-03-04 " + term)


@pytest.mark.parametrize("term", ["접수가 가능하지 않습니다", "신청할 수 없습니다"])
def test_negative_of_permission_still_closes_applications(term):
    body = PERIOD + "\n2028-03-04 " + term
    assert not listed(body)
    assert listed(body, SUN)
