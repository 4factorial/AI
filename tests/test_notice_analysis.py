from datetime import date

import pytest

from app.analysis.notice import analyze_notice
from app.schemas import NoticeText


def analyze(body, extra=None, title="교내 장학금 안내", posted="2026-12-10"):
    return analyze_notice(
        NoticeText(
            title=title,
            body=body,
            posted_date=date.fromisoformat(posted),
            attachment_text=extra,
        )
    )


@pytest.mark.parametrize(
    ("text", "start", "end", "flags"),
    [
        (
            "신청 기간 : 2026. 12. 21. (월) 09:00 ~ 12. 23.(수) 17:30까지",
            "2026-12-21T09:00",
            "2026-12-23T17:30",
            (True, True),
        ),
        (
            "신청기간 12월 28일부터 1월 4일까지",
            "2026-12-28T00:00",
            "2027-01-04T00:00",
            (False, False),
        ),
        (
            "온라인 접수기간: 2026-12-10 ~ 2026-12-17 16:00",
            "2026-12-10T00:00",
            "2026-12-17T16:00",
            (False, True),
        ),
        ("신청 기한: 1월 2일 오후 3시 30분", None, "2027-01-02T15:30", (False, True)),
        ("신청 시작: 12월 20일 오전 12시", "2026-12-20T00:00", None, (True, False)),
        ("12월 31일 13시 마감", None, "2026-12-31T13:00", (False, True)),
        (
            "(접수기간) 2026.12.14.(월) ~ 12.17.(목) 09:00~16:00",
            "2026-12-14T09:00",
            "2026-12-17T16:00",
            (True, True),
        ),
        (
            "모집기간: 12월 12일~15일 오후 12시",
            "2026-12-12T00:00",
            "2026-12-15T12:00",
            (False, True),
        ),
        (
            "신청기간: 2026/12/18 10:00~14:00",
            "2026-12-18T10:00",
            "2026-12-18T14:00",
            (True, True),
        ),
        (
            "신청기간: 12.21 ~ 12.24\n신청마감: 12.24 17:00",
            "2026-12-21T00:00",
            "2026-12-24T17:00",
            (False, True),
        ),
        ("신청 기한: 2028년 2월 29일", None, "2028-02-29T00:00", (False, False)),
        ("접수 기간: ~ 12.21까지", None, "2026-12-21T00:00", (False, False)),
    ],
)
def test_korean_dates(text, start, end, flags):
    r = analyze(text)
    for actual, expected in zip(
        (r.application_start_at, r.application_end_at), (start, end), strict=True
    ):
        if expected is None:
            assert actual is None
        else:
            assert actual.isoformat() == expected + ":00+09:00"
    assert (r.application_start_has_time, r.application_end_has_time) == flags


@pytest.mark.parametrize(
    "text",
    [
        "행사일시: 2026.12.12. 15:00 / 결과 발표: 12월 20일",
        "추천 공문 제출기한: 12월 12일 12:00",
        "기관 추천 마감: 12.28 15:00",
        "신청기간: 2026.02.29 ~ 2026.03.01",
        "신청기간: 12.30~12.22",
        "신청 마감: 2026-12-18 25:00",
        "신청기한: 12/18 15:75",
        "신청기간: 12월 18일 15:00~14:00",
        "1차 신청기간: 12.10~12.11\n2차 신청기간: 12.15~12.16",
        "신청 마감: 12월 20일 12시 / 접수 마감: 12월 20일 13시",
        "수업기간: 12.1~12.30\n등록금 납부기한: 12.2",
        "접수기간: 추후 공지",
    ],
)
def test_other_and_ambiguous_dates(text):
    r = analyze(text)
    assert r.application_start_at is r.application_end_at is None
    assert not r.application_start_has_time and not r.application_end_has_time


def test_student_deadline_precedes_recommendation_and_course_registration():
    r = analyze(
        "학점교류 신청 대상 및 기한 가. 기한: 12.14 13:00까지\n수강신청기간: 12.17~12.20",
        "대학 추천기한: 12.16 18:00",
        title="학점교류 수강안내",
    )
    assert r.application_end_at.isoformat() == "2026-12-14T13:00:00+09:00"
    assert r.application_start_at is None
    assert r.category == "학점교류"


def test_fields_and_source_priority():
    r = analyze(
        "신청대상: 본교 재학생(휴학생 제외) 신청기간: 12월 31일까지",
        "신청대상: 전체 학생\n신청 방법: 포털 > 비교과 > 신청\n문의: 담당 부서\n접수기한: 1월 7일",
    )
    assert r.target == "본교 재학생(휴학생 제외)"
    assert r.application_method == "포털 > 비교과 > 신청"
    assert r.application_end_at.day == 31
    assert r.category == "장학"


def test_no_cross_source_date_pair():
    r = analyze("신청 시작: 12.12", "접수기한: 12.19")
    assert r.application_start_at.day == 12 and r.application_end_at is None


def test_conflict_does_not_fall_through_to_attachment():
    r = analyze("신청기한: 12.12\n신청기한: 12.20", "신청기한: 12.19")
    assert r.application_end_at is None


def test_attachment_only():
    r = analyze(
        "",
        "신청 자격 : 2학기 이상 이수한 학생\n신청방법: 온라인 접수\n신청기한: 12.31까지",
    )
    assert r.target == "2학기 이상 이수한 학생"
    assert r.application_method == "온라인 접수"
    assert r.application_end_at.day == 31


def test_unknown_does_not_invent_fields():
    r = analyze("문의: 공지 담당자\n제외 대상: 휴학생", title="안내")
    assert r.category is r.target is r.application_method is None


def test_redact_contact_and_stop_at_next_label():
    r = analyze(
        "신청방법: 이메일 제출 team@example.org 또는 010-1234-5678 문의: 행정팀"
    )
    assert r.application_method == "이메일 제출 [비공개] 또는 [비공개]"


def test_title_deadline_and_course_registration():
    r = analyze("수업기간 2027.03.01~06.01", title="수강신청 기간: 2027.02.19~02.23")
    assert r.application_start_at.date() == date(2027, 2, 19)
    assert r.application_end_at.date() == date(2027, 2, 23)


def test_ambiguous_amendment():
    assert analyze("신청 마감: 12.20 → 12.23").application_end_at is None


def test_jsonl_keeps_invalid_row_without_logging_input():
    import json
    from io import StringIO

    from app.analysis.__main__ import run

    data = [
        '{"title":"장학금","posted_date":"2026-12-01","body":"신청대상: 재학생"}',
        '{"title":"private text"}',
        '{"title":"특강","posted_date":"2026-12-01","body":""}',
    ]
    out, err = StringIO(), StringIO()
    assert run(data, out, err) == 1
    first, bad, last = map(json.loads, out.getvalue().splitlines())
    assert first["target"] == "재학생" and bad is None and last["category"] == "행사"
    assert err.getvalue() == "invalid notice on line 2\n"


def test_revised_range_is_not_used_as_old_deadline():
    r = analyze("접수 기간: 2027.1.2~1.7 → 2027.1.2~1.9")
    assert r.application_start_at is r.application_end_at is None


def test_seconds_and_explicit_midnight():
    r = analyze("접수기간: 2027-01-01 00:00:00 ~ 2027-01-10 18:00:30")
    assert r.application_start_has_time and r.application_end_has_time
    assert r.application_end_at.isoformat() == "2027-01-10T18:00:30+09:00"
