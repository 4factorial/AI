from datetime import date

import pytest

from app.retrieval.conditions import check, extract
from app.retrieval.policy import SearchRequest
from app.retrieval.understanding import QueryAnalyzer


def evaluate(question, target):
    info = extract(question, "list", True)
    return check(info, "행사", "신청 대상: " + target, date(2027, 3, 1))


@pytest.mark.parametrize(
    "span,expected",
    [
        ("1～4학년", [1, 2, 3, 4]),
        ("2학년 ~ 4학년", [2, 3, 4]),
        ("3학년부터 5학년까지", [3, 4, 5]),
        ("2-3학년", [2, 3]),
        ("1, 3, 5학년", [1, 3, 5]),
        ("1학년과 4학년", [1, 4]),
        ("4학년 이상", [4, 5, 6]),
        ("2학년 이하", [1, 2]),
        ("3학년 미만", [1, 2]),
        ("4학년 초과", [5, 6]),
        ("2학년 이상 및 4학년 이하", [2, 3, 4]),
        ("1~3학년 중 2학년 제외", [1, 3]),
    ],
)
def test_grade_sets_in_both_directions(span, expected):
    info = extract(span, "single", False)
    assert info.grades == expected
    for n in range(1, 7):
        exact = f"{n}학년"
        assert evaluate(span, exact)["grades"] is (n in expected)
        assert evaluate(exact, span)["grades"] is (n in expected)


@pytest.mark.parametrize(
    "suffix",
    [
        "제외",
        "은 신청 금지",
        "은 지원 대상이 아님",
        "의 경우 지원 불가",
        "이 아닌 경우",
        "은 신청할 수 없습니다",
        " 참여 불허",
        "(지원 불가능)",
        "을 빼고",
        " 말고",
    ],
)
def test_exclusion_is_not_a_requirement(suffix):
    phrase = "휴학생" + suffix
    info = extract(phrase, "single", False)
    assert info.enrollment == [] and info.excluded_enrollment == ["휴학생"]
    assert evaluate(phrase, "재학생")["enrollment"] is True
    assert evaluate(phrase, "휴학생")["enrollment"] is False
    assert evaluate("휴학생", phrase)["enrollment"] is False
    assert evaluate("졸업생", phrase)["enrollment"] is None


@pytest.mark.parametrize(
    "question,key",
    [
        ("3학년 미만 4학년 이상", "grades"),
        ("5~1학년", "grades"),
        ("휴학생 제외 대상이 아닌 학생", "enrollment"),
        ("2학년 휴학생 지원 금지", "grades"),
        ("산업공학과 제외 아님", "departments"),
        ("2027년 제외", "years"),
        ("2학기를 제외한 프로그램", "terms"),
    ],
)
def test_unresolved_condition_cannot_demote_a_result(question, key):
    assert evaluate(question, "2학년 재학생 산업공학과")[key] is None


def test_unrelated_constraints_survive_exclusion():
    query = SearchRequest(
        question="2027학년도 하계 2학년 이상 재학생 대상, 졸업생 제외"
    )
    info = QueryAnalyzer("multi", None).analyze(query, None)
    assert info.years == [2027] and info.terms == ["하계"]
    assert info.grades == [2, 3, 4, 5, 6]
    assert info.enrollment == ["재학생"]
    assert info.excluded_enrollment == ["졸업생"]


def test_department_exclusion_and_shared_negation():
    assert evaluate("기계공학과 제외", "기계공학과")["departments"] is False
    assert evaluate("기계공학과 제외", "항공학부")["departments"] is True
    assert evaluate("재학생", "재학생 및 졸업생 제외")["enrollment"] is False
    assert evaluate("휴학생", "재학생 및 졸업생 제외")["enrollment"] is None


def test_conflicting_footnote_does_not_confirm_an_applicant():
    assert evaluate("재학생", "재학생\n※ 재학생 지원 불가")["enrollment"] is None


def test_unlabelled_ban_is_not_positive_evidence():
    info = extract("2학년", "single", True)
    assert check(info, "모집", "2학년 지원 금지", date(2027, 3, 1))["grades"] is False
    assert check(info, "모집", "2학년 참여 후기", date(2027, 3, 1))["grades"] is None


@pytest.mark.parametrize(
    "question,verify",
    [
        ("2학년이 신청할 수 있는 장학금 알려줘", False),
        ("2학년이 지원 가능한 장학금 있나요?", False),
        ("2학년이 신청할 수 있는 프로그램이 있나요?", False),
        ("2학년이 참여할 수 있는 특강 중 어떤 게 있나요?", False),
        ("2학년이 신청할 수 있어?", True),
        ("2학년도 신청 대상인가요?", True),
        ("2학년도 되나요?", True),
        ("가상 장학금 2학년도 신청 가능한가요?", True),
        ("가상 장학금 2학년도 신청 가능한지 알려줘", True),
        ("3학년도 지원 가능한가요", True),
        ("휴학생도 참여 가능한지 알려주세요", True),
        ("2학년도 신청할 수 있는지 알려줘", True),
        ("재학생이 신청 가능한 장학금 알려줘", False),
        ("2학년이 신청 가능한 장학금은 무엇인가요?", False),
        ("2학년이 지원 가능한 공모전 목록 부탁해", False),
    ],
)
def test_eligibility_question_vs_discovery(question, verify):
    for mode in ("conditions", "multi"):
        info = QueryAnalyzer(mode, None).analyze(SearchRequest(question=question), None)
        assert info.verify_eligibility is verify
