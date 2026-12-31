"""Extract labelled facts from plain notice text. No network or database writes."""

import re
import unicodedata

from app.analysis.dates import EMPTY, application_window, compact
from app.schemas import NoticeAnalysis, NoticeText

CATEGORIES = (
    ("학점교류", r"학점교류|교류수학"),
    ("장학", r"장학"),
    ("수강", r"수강|계절학기|강의평가"),
    ("등록", r"등록금|분할납부"),
    ("생활관", r"생활관|기숙사"),
    ("공모전", r"공모전|경진대회|해커톤"),
    ("취업", r"취업|인턴|채용|현장실습|취창업"),
    ("국제교류", r"교환학생|해외연수|어학연수|해외연구실습"),
    ("봉사", r"봉사"),
    ("설문", r"설문|실태조사"),
    ("행사", r"행사|축제|특강|설명회|박람회|세미나"),
    ("교육", r"교육|프로그램|워크숍|멘토링|특별강좌"),
    ("학사", r"복학|휴학|졸업|전공|성적|학적|재입학|졸업인증"),
)
TARGET = (
    r"(?:(?:신청|지원|참가|참여|모집|접수|조사|교육|수강)\s*)?(?:대상자|대상|자격|요건)"
)
METHOD = r"(?:신청|접수|제출|지원|참가|참여|등록)\s*(?:방법|절차|경로|방식)"
STOP = r"진행방식|학점인정|지원사항|모집일정|접수마감|지원기한|신청시작|문의(?:처|사항)?|제출서류|선발기준|유의사항|장소|모집인원|지원금액|신청기간|접수기간|신청기한|지원기간|신청마감|교육기간|행사일시|수업기간|신청일시|제출기한|일시|주제|내용"


def spaced(pattern: str) -> str:
    return re.sub(r"(?<=[가-힣])(?=[가-힣])", r"\\s*", pattern)


HEADING = re.compile(
    rf"(?P<target>{spaced(TARGET)})|(?P<method>{spaced(METHOD)})|(?P<stop>{spaced(STOP)})"
)
BREAK = re.compile(
    r"\n|[※■▶▪●○•]|\s(?:\d{1,2}|[가나다라마바사아자차카타파하])\s*[.)]\s+(?!\d+월)|\s\|\s"
)
TRIM = " \t\r\n:：-·□○❍▶■▪●•◦|"
SKIP = re.compile(
    r"^(?:및|문의|선발절차|관련|미정|추후|확인불가|없음|공고문|아래참조|상세내용|에해당|입니다|자는|은?다음)"
)


REFERENCE = re.compile(
    r"^(?:첨부|붙임|별도)(?:파일|문서|양식|신청서|자료|안내문|공고문|서식|페이지|링크|\d)*"
    r"(?:을|를)?(?:참고|참조|확인|안내|공지|예정|함)*"
    r"(?:바람|바랍니다|부탁드립니다|하세요|(?:해|하여)?주(?:시기바랍니다|세요|십시오)|입니다)?[.]*$"
)
LIST_MARKER = re.compile(
    r"(?:^|\s)(?:\d{1,2}[.)]|[가나다라마바사아자차카타파하][.)]|[-·□○❍▶■▪●•◦※])\s*$"
)
SCHEDULE_VALUE = re.compile(
    r"^(?:[은는]?[~∼～]?\d|상시|수시|추후|미정|별도|오늘|내일|공고일|게시일|선착순)"
)
FIELD_SEPARATOR = TRIM + "는은)]"


def is_boundary(value: str, heading: re.Match[str], field: str) -> bool:
    after = value[heading.end() :]
    if after.lstrip().startswith((":", "：")):
        return True
    # "신청 및 제출 서류 업로드" is an instruction, not a new section.
    if heading.lastgroup == field or compact(heading[0]) in {
        "제출서류",
        "내용",
        "대상",
        "자격",
        "요건",
    }:
        return False
    if heading.start() and value[heading.start() - 1] not in " \t/|,;":
        return False
    if not after or after[0] not in FIELD_SEPARATOR:
        return False
    # A schedule word can qualify an applicant rather than start a new field.
    if compact(heading[0]).endswith(("기간", "기한", "일시", "일정", "시작", "마감")):
        return bool(SCHEDULE_VALUE.match(compact(after.lstrip(TRIM))))
    return True


CONTACT = re.compile(
    r"(?<!\d)(?:01[016789][- .]?\d{3,4}[- .]?\d{4}|\d{6}[- ]?[1-8]\d{6})(?!\d)"
    r"|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
)
METHOD_HINT = re.compile(
    r"신청|제출|접수|방문|온라인|오프라인|메일|포털|홈페이지|우편|QR|폼|시스템|링크|등록|https?://|현장|송부|별도|업로드|누리집|클릭|인터넷|접속|선착순",
    re.IGNORECASE,
)


# Only reject prize rows, not requirements that mention a prize or winner.
PRIZE_ROW = re.compile(
    r"^(?:"
    r"[(\[]?\d[\d,]*(?:팀|명|인|작품|편|점|건|개팀|개작품|만?원)"
    r"(?=$|[()\],/·:+]|상금|상장|상품권|시상|부상|총장상|최우수상|우수상|장려상)"
    r"|(?:상금|상장|총장상|최우수상|우수상|장려상|상품권)(?=$|[:(,/·+]|\d|및상장)"
    r")"
)


def fields(text: str) -> dict[str, str]:
    output = {}
    generic_target = None
    for m in HEADING.finditer(text):
        key = m.lastgroup
        if key == "stop" or key in output:
            continue
        prefix = text[max(0, m.start() - 32) : m.start()].split("\n")[-1]
        before = compact(prefix)
        if key == "target" and before.endswith(
            ("제외", "제한", "비", "선발제외", "제외되는", "평가")
        ):
            continue
        part = text[m.end() : m.end() + 512]
        if not part or part[0] not in FIELD_SEPARATOR:
            continue
        # Bare 대상 also occurs in award tables and prose. Require a delimiter
        # for that short label unless it starts a line.
        if (
            compact(m[0]) in {"대상", "대상자", "자격", "요건"}
            and before
            and not LIST_MARKER.search(prefix)
            and not part.lstrip(" \t").startswith((":", ")", "]", "\n"))
        ):
            continue
        value = part.lstrip(TRIM + ")]")
        if value.startswith(("은 ", "는 ")):
            value = value[2:].lstrip(TRIM)

        value = BREAK.split(value, maxsplit=1)[0]
        for heading in HEADING.finditer(value):
            if is_boundary(value, heading, key):
                value = value[: heading.start()]
                break
        value = " ".join(value.strip(TRIM).removesuffix(" /").split())
        if key == "target" and re.search(r"학번명단|^기간방법", compact(value)):
            continue
        if key == "method" and not METHOD_HINT.search(value):
            continue
        if (
            not 2 <= len(value) <= 350
            or SKIP.match(compact(value))
            or REFERENCE.fullmatch(compact(value))
        ):
            continue
        # 대상 can mean a grand prize. Prefer an explicit applicant label
        # anywhere in this source over the first generic heading.
        if key == "target" and compact(m[0]) == "대상":
            if generic_target is None and not PRIZE_ROW.match(compact(value)):
                generic_target = CONTACT.sub("[비공개]", value)
            continue
        output[key] = CONTACT.sub("[비공개]", value)
    if generic_target and "target" not in output:
        output["target"] = generic_target
    return output


def analyze_notice(notice: NoticeText) -> NoticeAnalysis:
    title, body, extra = (
        unicodedata.normalize("NFKC", x)
        for x in (notice.title, notice.body, notice.attachment_text or "")
    )
    normalized_title = compact(title)
    category = next(
        (name for name, regex in CATEGORIES if re.search(regex, normalized_title)), None
    )
    data = fields(body)
    if extra and len(data) < 2:
        data = fields(extra) | data
    start, end = EMPTY
    for source in (body, title, extra):
        window = application_window(
            source, notice.posted_date, course_registration=category == "수강"
        )
        if window is not None:
            start, end = window
            break
    return NoticeAnalysis(
        category=category,
        application_start_at=start.at if start else None,
        application_start_has_time=bool(start and start.timed),
        application_end_at=end.at if end else None,
        application_end_has_time=bool(end and end.timed),
        target=data.get("target"),
        application_method=data.get("method"),
    )
