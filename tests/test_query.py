import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.retrieval.conditions import check, extract
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.understanding import EXAMPLES, QueryAnalyzer, rule_route
from app.schemas import DIMENSIONS

TODAY = date(2026, 3, 7)


@pytest.mark.parametrize(
    ("text", "route"),
    [
        ("2027년 희망 학교 후보 중 조건에 맞는 곳을 추려 줘", "list"),
        ("지원 가능한 장학금 목록", "list"),
        ("두 학교의 신청 기간을 나란히 보여줘", "compare"),
        ("등록 신청은 언제야? 또 장학 자격은?", "compare"),
        ("PDF의 수업 시각은?", "document"),
        ("비교과 포인트 안내", "single"),
        ("학점을 모두 합치면 몇 점인가요?", "single"),
    ],
)
def test_route(text, route):
    assert rule_route(text) == route


def test_mode_config():
    assert Settings(_env_file=None, query_mode="off").query_mode == "off"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, query_mode="unknown")


def test_multi_plan_and_filters():
    q = SearchRequest(
        question="２０２７년 2학기 항공우주공학과 3학년 재학생이 신청 가능한 장학금 목록과 제출 서류",
        board="academic",
    )
    profile = QueryAnalyzer("multi", None).analyze(q, None)
    assert profile.route == "list"
    assert {"eligibility", "documents"} <= set(profile.intents)
    assert profile.grades == [3] and profile.departments == ["항공우주공학과"]
    assert profile.enrollment == ["재학생"] and profile.category == "장학"
    assert profile.years == [2027] and profile.terms == ["2학기"]
    assert profile.open_only
    assert plan_for(q, profile).limit == 8
    plan = plan_for(q.model_copy(update={"limit": 2, "origin": "notice"}), profile)
    assert (plan.origin, plan.board, plan.limit) == ("notice", "academic", 2)


def test_terms_do_not_create_grade_constraints():
    info = extract("2027학년도 여름과 2026학년도 겨울 2000원", "compare", True)
    assert info.terms == ["동계", "하계"] and info.years == [2026, 2027]
    assert not info.grades
    assert check(info, "2026학년도 동계", "", TODAY) == {"years": True, "terms": True}


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("2학년 재학생", True),
        ("3학년 재학생", False),
        ("모든 학생", None),
        ("2학년 제외", False),
        ("2학년 이상", True),
        ("1~4학년", True),
    ],
)
def test_grade_check(target, expected):
    info = extract("2학년이 신청할 수 있어?", "single", True)
    assert check(info, "장학금", "신청 대상: " + target, TODAY)["grades"] is expected


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        ("2026-03-01 ~ 2026-03-10", True),
        ("2026-03-10 ~ 2026-03-30", False),
        ("2026-03-01 ~ 2026-03-05", False),
        ("2026-03-01 ~ 2026-03-07", None),
        ("3월 1일 ~ 3월 5일", None),
        ("미정", None),
    ],
)
def test_window_check(period, expected):
    info = extract("현재 접수 중인 행사", "list", True)
    assert check(info, "안내", "접수 기간: " + period, TODAY)["open"] is expected


def test_morphology_uses_lemma_and_reuses_kiwi(monkeypatch):
    kiwi = Mock()
    kiwi.tokenize.return_value = [SimpleNamespace(form="모으", tag="VV")]
    factory = Mock(return_value=kiwi)
    monkeypatch.setitem(sys.modules, "kiwipiepy", SimpleNamespace(Kiwi=factory))
    analyzer = QueryAnalyzer("morphology", None)
    for _ in range(2):
        assert analyzer.analyze(SearchRequest(question="찾아 줘"), None).route == "list"
    factory.assert_called_once()


def test_semantic_examples_and_rule_precedence():
    x = [1.0] + [0.0] * (DIMENSIONS - 1)
    y = [0.0, 1.0] + [0.0] * (DIMENSIONS - 2)
    model = Mock()
    model.encode.return_value = [
        x if k == "compare" else y for k, g in EXAMPLES.items() for _ in g
    ]
    request = SearchRequest(question="장학금 목록")
    assert QueryAnalyzer("embedding", model).analyze(request, x).route == "compare"
    hybrid = QueryAnalyzer("hybrid", model)
    assert hybrid.analyze(request, x).route == "list"
    for _ in range(2):
        assert hybrid.analyze(SearchRequest(question="학사 일정"), x).route == "compare"
    assert model.encode.call_count == 2


def test_missing_morphology_uses_rules(monkeypatch):
    monkeypatch.setitem(sys.modules, "kiwipiepy", None)
    info = QueryAnalyzer("morphology", None).analyze(
        SearchRequest(question="공모전 목록"), None
    )
    assert info.rules_fallback and info.route == "list"


def test_invalid_prototypes_are_not_cached(caplog):
    model = Mock()
    model.encode.return_value = [[float("nan")] * DIMENSIONS]
    analyzer = QueryAnalyzer("embedding", model)
    request = SearchRequest(question="개인질문 수강 날짜 비교")
    vector = [1.0] + [0.0] * (DIMENSIONS - 1)
    for _ in range(2):
        info = analyzer.analyze(request, vector)
        assert info.rules_fallback and info.route == "compare"
    assert model.encode.call_count == 2
    assert "개인질문" not in caplog.text


def test_missing_question_vector_does_not_disable_condition_extraction():
    info = QueryAnalyzer("conditions", None).analyze(
        SearchRequest(question="2027년 기숙사 신청"), None
    )
    assert info.rules_fallback and info.years == [2027]
