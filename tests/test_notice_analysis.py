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


@pytest.mark.parametrize(
    "suffix",
    [
        " / 행사일시: 12.20 14:00",
        ", 행사 일시 12.20 14:00",
        " / 발표일: 12.18",
        ", 대학 추천자 명단 제출기한: 12.20 18:00",
    ],
)
def test_next_schedule_does_not_erase_application(suffix):
    r = analyze("신청기간: 12.10~12.15" + suffix)
    assert r.application_start_at.date() == date(2026, 12, 10)
    assert r.application_end_at.date() == date(2026, 12, 15)
    assert not r.application_end_has_time


@pytest.mark.parametrize(
    "label",
    [
        "대학 추천자 명단 제출기한",
        "추천 대상자 명단 제출 마감",
        "소속대학 추천 공문 제출기한",
        "대학 추천자 명단 공문 제출기한",
    ],
)
def test_recommendation_is_not_a_student_deadline(label):
    admin = label + ": 12.20 18:00"
    assert analyze(admin).application_end_at is None
    r = analyze("학생 신청기간: 12.10~12.15\n" + admin)
    assert r.application_end_at.day == 15


@pytest.mark.parametrize(
    "method",
    [
        "첨부 신청서를 작성하여 이메일 제출",
        "붙임 양식을 작성 후 교무팀 방문 접수",
        "별도 신청 페이지에서 온라인 접수",
    ],
)
def test_complete_method_with_reference(method):
    assert analyze("신청방법: " + method).application_method == method


@pytest.mark.parametrize(
    "reference", ["첨부 참조", "붙임 신청서 참고", "별도 안내", "첨부파일 참조"]
)
def test_reference_only_is_not_a_method(reference):
    assert analyze("접수방법: " + reference).application_method is None
    assert (
        analyze("접수방법: " + reference, "접수방법: 방문 접수").application_method
        == "방문 접수"
    )


@pytest.mark.parametrize(
    "body",
    [
        "신청대상 재학생 신청기간 12월 31일까지",
        "신청대상: 재학생 신청기간 12월 31일까지",
        "신청 대상 재학생 / 신청 기간 12월 31일까지",
    ],
)
def test_heading_boundaries_without_colons(body):
    r = analyze(body)
    assert r.target == "재학생"
    assert r.application_end_at.day == 31


def test_method_stops_at_colonless_heading():
    r = analyze("지원 대상 학부생 신청 방법 포털 접수 문의처 학생지원팀")
    assert r.target == "학부생"
    assert r.application_method == "포털 접수"


@pytest.mark.parametrize(
    ("body", "day", "hour"),
    [
        ("신청기간: 12월 2일 ~ 12월 8일 (12월 10일까지 연장)", 10, 0),
        ("신청 마감: 2026.12.08 17:00 (연장: 2026.12.10 18:00)", 10, 18),
        ("접수기한: 12.08 17:00까지 (연장: 12.10)", 10, 0),
        ("신청기간: 12.20~12.30 (1월 5일까지 연장)", 5, 0),
    ],
)
def test_explicit_extension_replaces_old_deadline(body, day, hour):
    r = analyze(body)
    expected = date(2027, 1, 5) if day == 5 else date(2026, 12, day)
    assert r.application_end_at.date() == expected
    assert r.application_end_at.hour == hour
    assert r.application_end_has_time == bool(hour)
    if "기간" in body:
        assert r.application_start_at.day in (2, 20)


@pytest.mark.parametrize(
    "suffix", ["(연장 예정)", "(연장: 12.06)", "(연장: 12.32)", "(연장: 12.10, 12.12)"]
)
def test_unclear_extension_does_not_restore_old_date(suffix):
    r = analyze("신청기간: 12.02~12.08 " + suffix, "신청기한: 12.08")
    assert r.application_end_at is None


def test_exclusion_does_not_hide_next_method():
    r = analyze("신청 대상: 재학생\n※ 휴학생 제외\n신청 방법: 포털 접수")
    assert r.target == "재학생"
    assert r.application_method == "포털 접수"


def test_multiple_unlabelled_periods_still_conflict():
    r = analyze("신청기간: 12.10~12.15 / 12.20~12.25")
    assert r.application_start_at is r.application_end_at is None


@pytest.mark.parametrize(
    "body",
    [
        "시상 내역: 대상 최우수상 1팀",
        "대상 기간 방법",
        "대상 학생 학번 명단: 별첨 참조",
    ],
)
def test_awards_and_table_headers_are_not_applicants(body):
    assert analyze(body).target is None


def test_explicit_target_after_introductory_sentence():
    r = analyze("학부생 대상 만족도 조사 나. 조사대상: 학부생과 대학원생")
    assert r.target == "학부생과 대학원생"


def test_keep_document_upload_as_part_of_method():
    r = analyze("제출 방법: 포털에서 신청 및 제출 서류 업로드 문의처 학생지원팀")
    assert r.application_method == "포털에서 신청 및 제출 서류 업로드"


def test_new_section_after_eligibility():
    assert analyze("지원 자격 3학년 이상 학점인정 6학점").target == "3학년 이상"
    assert analyze("참가 대상 학부생 진행 방식 온라인").target == "학부생"


def test_unrelated_deadline_after_separator_is_not_a_second_round():
    r = analyze("신청기간: 12.01~12.10, 교육기간: 12.15~12.20")
    assert r.application_end_at.day == 10


@pytest.mark.parametrize("marker", ["1.", "2)", "○", "가.", "-", "■"])
def test_bare_target_after_list_marker(marker):
    assert analyze(f"{marker} 대상 재학생").target == "재학생"


@pytest.mark.parametrize(
    "value",
    [
        "학부생 중 신청기간 내 재학 중인 자",
        "신청 기간 중 휴학하지 않은 학생",
        "접수기간 종료 시점에 재학 중인 학생",
    ],
)
def test_schedule_word_inside_condition(value):
    assert analyze(f"신청대상: {value} 신청기한 12월 31일까지").target == value


@pytest.mark.parametrize(
    "value",
    [
        "첨부파일 참조 바랍니다",
        "붙임 신청서 참고 부탁드립니다.",
        "별도 안내문을 확인해 주세요.",
    ],
)
def test_polite_reference_does_not_override_attachment(value):
    assert analyze(f"신청대상: {value}", "신청대상: 재학생").target == "재학생"


@pytest.mark.parametrize(
    "award", ["1팀 (상금 100만원)", "1명", "300만원", "총장상 및 상장"]
)
def test_award_is_not_a_listed_applicant(award):
    text = f"시상 내역\n1. 대상 {award}"
    assert analyze(text).target is None
    assert analyze(text + "\n신청대상: 재학생").target == "재학생"
    assert analyze(text, "지원 대상: 대학원생").target == "대학원생"


def test_specific_target_precedes_generic_heading():
    assert analyze("○ 대상 외부인\n신청대상: 본교 학생").target == "본교 학생"


@pytest.mark.parametrize(
    "requirement",
    [
        "교내 공모전 우수상 수상자",
        "최우수상 수상자",
        "장려상 이상 수상한 재학생",
        "1인 가구에 속하는 재학생",
        "시상식에 참석 가능한 학생",
    ],
)
def test_prize_mentioned_as_a_requirement(requirement):
    assert analyze("대상: " + requirement).target == requirement
    assert analyze("지원대상: " + requirement).target == requirement


@pytest.mark.parametrize(
    "suffix",
    [
        "또는 12월 10일",
        "(12월 10일까지 연장) 또는 12월 11일",
        "(12월 10일까지 연장 예정)",
    ],
)
def test_conflicting_deadline_is_not_exposed_in_notice_fields(suffix):
    result = analyze("신청 기간: 12월 2일 ~ 12월 8일 " + suffix)
    assert result.application_end_at is None


@pytest.mark.parametrize(
    "extension",
    [
        "(연장: 12월 10일) 또는 12월 11일",
        "[연장: 12월 10일] 혹은 11일",
        "(연장: 12월 10일까지) 아니면 12월 12일",
        "(연장: 12월 10일) (총 9일간) 또는 12월 12일",
        "(연장: 12월 10일) 재연장: 12월 12일",
        "(연장: 12월 10일) (기간 재연장: 12월 12일)",
        "(연장: 12월 10일 12:00) 또는 15:00",
    ],
)
def test_prefix_extension_does_not_hide_an_alternative(extension):
    result = analyze("신청 기간: 12월 2일 ~ 12월 8일 " + extension)
    assert result.application_end_at is None


@pytest.mark.parametrize(
    "extension",
    [
        "(연장: 12월 10일) - 신청방법: 온라인",
        "[연장: 12월 10일] 면접: 12월 12일",
        "(12월 10일로 연장) - 제출처: 교학팀",
    ],
)
def test_next_section_is_not_an_alternative_deadline(extension):
    result = analyze("신청 기간: 12월 2일 ~ 12월 8일 " + extension)
    assert result.application_end_at.date() == date(2026, 12, 10)


@pytest.mark.parametrize(
    "following", ["(면접: 12월 12일)", "[발표: 12월 13일]", "· (시험: 12월 15일)"]
)
def test_extension_keeps_its_date_before_bracketed_next_field(following):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08 (연장: 2026-12-10) {following}")
    assert result.application_end_at.date() == date(2026, 12, 10)


@pytest.mark.parametrize(
    "note",
    [
        "(심사 후 확정 예정)",
        "[면접 후 검토 예정]",
        "(선발 결과에 따라 변경 예정)",
        "(발표 후 확정 예정)",
        "(심사위원회 최종 의결 후 확정 예정)",
        "[심사 결과를 종합적으로 검토한 후 확정 예정]",
    ],
)
def test_conditional_note_is_not_an_independent_field(note):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08 (연장: 2026-12-10) {note}")
    assert result.application_end_at is None


@pytest.mark.parametrize(
    "field",
    [
        "대학 추천기한: 2026-12-12",
        "- 소속대학 추천 마감일: 2026-12-12",
        "(대학 추천자 명단 제출기한: 2026-12-12)",
        "추천 대상자 명단 제출 마감: 2026-12-12",
        "학교 추천 공문 제출기한 2026-12-12",
    ],
)
def test_extended_student_deadline_is_independent_of_admin(field):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08 (연장: 2026-12-10)\n{field}")
    assert result.application_end_at.date() == date(2026, 12, 10)


@pytest.mark.parametrize("label", ["개강일", "수업 종료일", "등록금 납부기한"])
def test_course_or_payment_date_does_not_change_extended_deadline(label):
    result = analyze(
        f"신청기간: 12월 2일 ~ 12월 8일 (연장: 12월 10일)\n{label}: 12월 12일"
    )
    assert result.application_end_at.date() == date(2026, 12, 10)


@pytest.mark.parametrize(
    ("suffix", "clock"),
    [
        ("- 종료일: 2026-12-08", "00:00"),
        ("- 종료일: 2026-12-08 15:30", "15:30"),
        ("- 신청 종료일: 2026-12-08 15:30", "15:30"),
        ("- 시작일: 12월 2일\n- 종료일: 12월 8일", "00:00"),
    ],
)
def test_repeated_application_dates_can_add_a_clock(suffix, clock):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08\n{suffix}")
    assert result.application_start_at.date() == date(2026, 12, 2)
    assert result.application_end_at.isoformat() == f"2026-12-08T{clock}:00+09:00"
    assert result.application_end_has_time == (clock != "00:00")


@pytest.mark.parametrize(
    "suffix",
    [
        "시작일: 2026-12-01",
        "종료일: 12월 9일",
        "종료일: 12월 8일 15:00",
        "종료일: 12월 8일 또는 12월 9일",
    ],
)
def test_conflicting_application_date_or_clock_withheld(suffix):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08 16:00\n- {suffix}")
    assert result.application_end_at is None


@pytest.mark.parametrize(
    "note",
    [
        "수업 종료 후 확정 예정",
        "강의 시작 후 확정 예정",
        "종강 후 검토 예정",
        "면접 일정에 따라 변경 예정",
    ],
)
def test_event_in_condition_does_not_hide_unconfirmed_extension(note):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08 (연장: 2026-12-10) ({note})")
    assert result.application_end_at is None


@pytest.mark.parametrize(
    "schedule",
    ["수업 종료일: 12월 20일", "수업 기간: 12월 12일~12월 20일", "종강: 12월 20일"],
)
def test_following_course_fields_do_not_change_repeated_application_dates(schedule):
    result = analyze(
        f"신청기간: 12월 2일~12월 8일 (연장: 12월 10일)\n- 종료일: 12월 10일\n- {schedule}\n- 종료일: 12월 20일"
    )
    assert result.application_end_at.date() == date(2026, 12, 10)


@pytest.mark.parametrize("marker", ["2.", "3)", "(2)", "가.", "②", "[3]"])
def test_numbered_course_field_preserves_extended_deadline(marker):
    result = analyze(
        f"신청기간: 2026-12-02~2026-12-08 (연장: 12월 10일)\n{marker} 수업기간: 12월 12일~12월 20일"
    )
    assert result.application_end_at.date() == date(2026, 12, 10)


@pytest.mark.parametrize(
    "tail",
    ["2. (수업 종료 후 확정 예정)", "(수업 종료 후 확정 예정)", "또는 12.12", "12.12"],
)
def test_heading_markers_do_not_hide_conditions_or_alternatives(tail):
    result = analyze(f"신청기간: 2026-12-02~2026-12-08 (연장: 12월 10일)\n{tail}")
    assert result.application_end_at is None
