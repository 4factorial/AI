"""Bounded, labelled facts from one retrieved chunk. No generated expressions."""

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from fractions import Fraction

from app.analysis.availability import availability
from app.analysis.dates import (
    KST,
    Point,
    Window,
    application_window,
    merge_bound,
    parse_window,
)
from app.analysis.dates import compact as date_text
from app.analysis.dates import resolve as resolve_point
from app.retrieval.store import Evidence

type Value = int | str | bool


class Uncertain(ValueError):
    """A required fact is missing, contradictory, or not precise enough."""


def compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def window(hit: Evidence, today: date) -> Window:
    # Without publication metadata do not invent the year of a bare month/day.
    body = unicodedata.normalize("NFKC", hit.body)
    body = re.sub(r"신청\s*대상\s*및\s*기한", "신청기한", body)
    if not re.search(
        r"(?:신청|접수|지원|제출|모집|등록|설문|조사)(?:기간|기한|마감일시|마감일|마감|일정|일시|시작일|시작|종료일|종료)[:：-]?20\d\d[년./-]",
        compact(body),
    ):
        raise Uncertain
    result = application_window(body, today, strict=True)
    if not result or not any(result):
        raise Uncertain
    return result


# Split explicit date headings before parsing the course range. Unlike an
# unrelated field, a repeated start/end must agree with the range itself.
SCHEDULE_FIELD = re.compile(
    r"[-–—•▪●○▶■(\[]?(?:(?P<subject>수업|교육|강의|수학|신청|지원|접수|제출|등록|모집)|(?<![가-힣]))"
    r"(?P<which>기간|시작|개강|개시|종료|종강|끝)(?:일시|일자|일|날짜|시각|시간)?(?:[:：]|(?=\d))"
)


def course(hit: Evidence, today: date) -> tuple[Point, Point]:
    # Course dates and application dates are independent fields.
    starts, ends = set(), set()
    text = date_text(hit.body)
    # Course notices can append a teaching-day count after the weekday.
    # Require a numbered field next, so a bare "/ 15일" stays ambiguous.
    text = re.sub(
        r"(?<=[월화수목금토일]\))/\d{1,3}일(?=\d{1,2}[.)][가-힣]+:)", "", text
    )
    fields = list(SCHEDULE_FIELD.finditer(text))
    repeated = []
    in_course = False
    try:
        for i, field in enumerate(fields):
            if field["subject"]:
                in_course = field["subject"] in ("수업", "교육", "강의", "수학")
            elif field["which"] == "기간":
                in_course = (
                    False  # A bare period may belong to registration or payment.
                )
            elif field["which"] in ("개강", "종강"):
                in_course = True
            if not in_course:
                continue
            stop = fields[i + 1].start() if i + 1 < len(fields) else len(text)
            value = text[field.end() : min(stop, field.end() + 100)]
            if field["which"] != "기간":
                repeated.append((field["which"], value))
                continue
            if not re.match(r"20\d{2}[./년-]", value):
                continue
            start, end = parse_window("기간", value, today, strict=True)
            if not start or not end:
                raise Uncertain
            starts.add(start)
            ends.add(end)
        start, end = resolve_point(starts), resolve_point(ends)
        if not start or not end:
            raise Uncertain
        for which, value in repeated:
            if which in ("시작", "개강", "개시"):
                start = merge_bound(start, value)
            else:
                end = merge_bound(end, value)
        if start.timed and end.timed and start.at > end.at:
            raise Uncertain
        return start, end
    except ValueError as exc:
        raise Uncertain from exc


def deadline(hit: Evidence, today: date) -> Point:
    _, end = window(hit, today)
    if end is None:
        raise Uncertain
    return end


def status(hit: Evidence, today: date, at: time | None) -> str:
    start, end = window(hit, today)
    now = datetime.combine(today, at or time(), tzinfo=KST)
    if start and (today < start.at.date() or (at and start.timed and now < start.at)):
        return "upcoming"
    if end and (today > end.at.date() or (at and end.timed and now > end.at)):
        return "closed"
    if not start or not end:
        raise Uncertain
    if any(p.at.date() == today and (not p.timed or at is None) for p in (start, end)):
        raise Uncertain
    if not availability(hit.body, window=(start, end)).allows(
        today, at
    ) or not start.within_hours(at):
        # Off-hours do not mean the whole application period has expired.
        raise Uncertain
    return "open"


def relative(q: str, today: date, end: date) -> bool:
    delta = (end - today).days
    for key, offset in [("다음주", 1), ("이번주", 0), ("지난주", -1)]:
        if key in q:
            return (delta + today.weekday()) // 7 == offset
    for key, offset in [("어제", -1), ("오늘", 0), ("내일", 1), ("모레", 2)]:
        if key in q:
            return delta == offset
    raise Uncertain


STAMP = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})[ T]?(\d{1,2}):(\d{2})(?![:\d])")


def reference(text: str) -> datetime | None:
    stamps = STAMP.findall(text)
    if not stamps:
        return None
    if len(stamps) != 1:
        raise Uncertain
    day, h, m = stamps[0]
    try:
        return datetime.combine(
            date.fromisoformat(day), time(int(h), int(m)), tzinfo=KST
        )
    except ValueError as exc:
        raise Uncertain from exc


DAY_OFFSETS = {"어제": -1, "오늘": 0, "내일": 1, "모레": 2}
CLOCK = re.compile(
    r"(?<![\d:])(오전|오후)?(\d{1,2})(?::(\d{2})|시(?:(\d{1,2})분|(반))?)(?![\d:간반분초])"
)


def availability_reference(
    q: str, today: date, at: time | None
) -> tuple[date, time | None]:
    """Use the requested KST day. Do not transfer today's clock to another day."""
    stamp = reference(q)
    offsets = {delta for key, delta in DAY_OFFSETS.items() if key in q}
    if len(offsets) > 1 or (stamp and offsets) or re.search("이번주|다음주|지난주", q):
        raise Uncertain
    if stamp:
        return stamp.date(), stamp.time()
    offset = next(iter(offsets), 0)
    try:
        target = today + timedelta(days=offset)
    except OverflowError as exc:
        raise Uncertain from exc
    clocks = CLOCK.findall(q)
    if not clocks:
        if re.search(r"\d+:|\d+시(?!간)", q):
            raise Uncertain
        return target, None if offset else at
    if len(clocks) != 1:
        raise Uncertain
    ampm, h, minute, korean, half = clocks[0]
    hour = int(h)
    if ampm:
        if not 1 <= hour <= 12:
            raise Uncertain
        hour = hour % 12 + (12 if ampm == "오후" else 0)
    try:
        return target, time(hour, 30 if half else int(minute or korean or 0))
    except ValueError as exc:
        raise Uncertain from exc


SCHEDULE = re.compile(
    r"(신청|접수|등록|모집|지원|제출|수업|강의|수학|교육)(?:기간)?(?:의|이|을|가)?"
    r"(?=시작|개시|마감|기한|시한|종료|끝|기간)"
)
OPENING = re.compile("시작|개강|개시")
CLOSING = re.compile("마감|기한|시한|종료|종강|끝|지각")


def _is_course(fragment: str, default: bool = False) -> bool:
    # A topic such as "교육 프로그램" cannot override "지원 마감".
    if re.search("개강|종강", fragment):
        return True
    labels = SCHEDULE.findall(fragment)
    if labels:
        return labels[-1] in {"수업", "강의", "수학", "교육"}
    if re.search("마감|기한|시한|지각", fragment):
        return False
    # For "수업 전체 기간", use the last schedule noun when modifiers
    # separate it from the period. An explicit deadline above takes precedence.
    nouns = re.findall("신청|접수|등록|모집|지원|제출|수업|강의|수학|교육", fragment)
    if nouns:
        return nouns[-1] in {"수업", "강의", "교육", "수학"}
    return default


def _endpoint(
    q: str, hit: Evidence, today: date, *, default_course: bool = False
) -> Point:
    opening = bool(OPENING.search(q))
    closing = bool(CLOSING.search(q))
    if opening == closing:
        raise Uncertain
    lookup = course if _is_course(q, default_course) else window
    point = lookup(hit, today)[0 if opening else 1]
    if point is None:
        raise Uncertain
    return point


@dataclass(frozen=True)
class Period:
    text: str
    endpoints: tuple[str, str] | None
    bounds: bool
    qualifiers: frozenset[str]


def _reference_start(left: str) -> bool:
    # "15:30부터" starts a countdown. In "15:30 기준 신청 시작부터"
    # the explicit event after the timestamp supplies the start instead.
    if left.endswith(("오늘", "지금", "현재")):
        return True
    stamp = STAMP.search(left)
    return stamp is not None and left[stamp.end() :] in ("", "기준", "기준으로", "시점")


def period_query(q: str) -> Period | None:
    """Share interval semantics between day calculation and answer rendering."""
    qualifiers = frozenset(
        re.findall(r"양끝(?:날짜|날)?(?:을|은|도|를)?(제외|포함)", q)
    )
    if len(qualifiers) > 1:
        raise Uncertain
    text = re.sub(r"양끝(?:날짜|날)?(?:을|은|도|를)?(?:제외|포함)?", "", q)
    bounds = re.search(r"(.+?)(?:부터|[~∼])(.+?)까지", text)
    between = re.search(
        r"(.+?(?:마감|기한|종강|종료|시작|개강)(?:일|날짜)?(?:다음날)?)(?:과|와)(.+?)사이",
        text,
    )
    pair = bounds or between
    if pair:
        left, right = pair.groups()
        if not qualifiers and _reference_start(left):
            return None
        return Period(text, (left, right), bool(bounds), qualifiers)
    if "기간" in text and not (
        OPENING.search(text) or CLOSING.search(text) or "까지" in text
    ):
        return Period(text, None, True, qualifiers)
    return None


def _period_value(
    period: Period, q: str, hit: Evidence, today: date
) -> tuple[int, str]:
    qualifiers = period.qualifiers
    excluded = 0
    if period.endpoints:
        left, right = period.endpoints
        if _reference_start(left):
            start = Point(datetime.combine(today, time(), tzinfo=KST), False)
        else:
            start = _endpoint(left, hit, today)
        end = _endpoint(right, hit, today, default_course=_is_course(left))
        excluded = int("다음날" in left) + int("전날" in right)
    else:
        start, end = (course if _is_course(period.text) else window)(hit, today)
    include_default = period.bounds or excluded > 0
    if not start or not end or end.at.date() < start.at.date():
        raise Uncertain
    if start.timed and end.timed and end.at < start.at:
        raise Uncertain
    if "몇분" in q or "몇시간" in q:
        if (
            qualifiers
            or excluded
            or not start.timed
            or not end.timed
            or start.daily_close is not None
            or end.daily_close is not None
        ):
            raise Uncertain
        return _elapsed(q, start.at, end.at)
    # Count relative to the named dates, honoring explicit inclusion first.
    if "제외" in qualifiers or (not qualifiers and not include_default):
        excluded = 2
    return max(0, (end.at.date() - start.at.date()).days + 1 - excluded), "일"


def _elapsed(q: str, start: datetime, end: datetime) -> tuple[int, str]:
    seconds = (end - start) // timedelta(seconds=1)
    size, unit = (3600, "시간") if "몇시간" in q and "몇분" not in q else (60, "분")
    if seconds % size:
        raise Uncertain
    return seconds // size, unit


def temporal(
    q: str, hit: Evidence, today: date, at: time | None
) -> tuple[Value, str | None]:
    ref = reference(q)
    if ref is not None:
        today, at = ref.date(), ref.time()
    # An explicit timestamp sets the clock. Only a difference question without
    # a requested unit defaults to minutes (including signed late submissions).
    difference = ref is not None and re.search(
        "차이|지각|초과한시간|얼마나남|남은시간", q
    )
    if re.search("며칠|몇일|몇분|몇시간", q) or difference:
        period = period_query(q)
        if period is not None:
            return _period_value(period, q, hit, today)
        point = _endpoint(q, hit, today)
        if re.search("며칠|몇일", q):
            return (point.at.date() - today).days, "일"
        if not point.timed or at is None:
            raise Uncertain
        return _elapsed(q, datetime.combine(today, at, tzinfo=KST), point.at)
    if (
        re.search("어제|내일|모레|이번주|다음주|지난주|오늘마감", q)
        and "마감" in q
        and not re.search("언제|몇시|마감시각", q)
    ):
        return relative(q, today, deadline(hit, today).at.date()), None
    if re.search("언제|마감일|마감날짜|마감시각|몇시|개강|종강", q):
        point = _endpoint(q, hit, today)
        if not point.timed and re.search("몇시|시각", q):
            raise Uncertain
        return (
            point.at.isoformat() if point.timed else point.at.date().isoformat()
        ), None
    return status(hit, *availability_reference(q, today, at)), None


NUMBER = r"(?:\d{1,3}(?:,\d{3}){1,3}|\d{1,9})"
MONEY = rf"({NUMBER})(만|천)?원"
LABELS = {
    "money": (r"지원금|장학금|지급액", MONEY),
    "monthly": (r"월지원금|월장학금|월지급액", MONEY),
    "person": (r"(?:1인당|인당|한명당)(?:지원금|장학금|지급액)", MONEY),
    "hourly": (r"시간당요금|시간당이용료", MONEY),
    "months": (r"지급기간|지원기간", rf"({NUMBER})개월"),
    "people": (r"모집인원|정원|선발인원", rf"({NUMBER})명"),
    "enrolled": (r"신청인원|접수인원", rf"({NUMBER})명"),
    "credits": (r"최대학점|수강한도|신청한도|최대신청학점", rf"({NUMBER})학점"),
    "minutes": (
        r"활동시간|소요시간|강의시간|실습시간",
        rf"({NUMBER})(시간|분)(?:(\d{{1,2}})분)?",
    ),
}


def amount(hit: Evidence, field: str) -> int:
    label, pattern = LABELS[field]
    total = 0
    seen = set()
    for line in hit.body.splitlines():
        row = compact(line).lstrip("-•※■○*")
        match = re.fullmatch(rf"(?P<label>{label})[:：]?{pattern}[.]?", row)
        if not match:
            if re.match(rf"(?:{label})[:：]", row):
                raise Uncertain
            continue
        name, number, *units = match.groups()
        if name in seen or (seen and field != "minutes"):
            raise Uncertain
        seen.add(name)
        n = int(number.replace(",", ""))
        if field == "minutes":
            extra = int(units[1] or 0)
            if extra >= 60 or (units[0] == "분" and units[1]):
                raise Uncertain
            n = n * 60 + extra if units[0] == "시간" else n
        elif units:
            n *= {None: 1, "만": 10000, "천": 1000}[units[0]]
        total += n
    if not seen or (
        field == "minutes" and len(seen) > 1 and seen != {"강의시간", "실습시간"}
    ):
        raise Uncertain
    return total


def operand(q: str, unit: str) -> int:
    matches = re.findall(rf"(?<![\d.,+-])({NUMBER}){unit}", q)
    if len(matches) != 1:
        raise Uncertain
    return int(matches[0].replace(",", ""))


DURATION = re.compile(
    r"(?<![\d.,+\-])(?:(\d{1,6}(?:\.\d{1,6})?)시간(?:(\d{1,2})분)?|(\d{1,6})분)"
)


def hourly_cost(q: str, hit: Evidence) -> int:
    durations = list(DURATION.finditer(q))
    if len(durations) != 1:
        raise Uncertain
    match = durations[0]
    hours, part, standalone = match.groups()
    rest = q[: match.start()] + q[match.end() :]
    if re.search(r"시간(?!당)|분|초|일간|반|개월", rest):
        raise Uncertain
    if part and ("." in hours or int(part) >= 60):
        raise Uncertain
    minutes = Fraction(hours or 0) * 60 + int(part or standalone or 0)
    if minutes.denominator != 1 or minutes <= 0:
        raise Uncertain
    if minutes % 60 and re.search(
        r"올림|절사|최소|단위|추가요금|기본요금|할인", compact(hit.body)
    ):
        raise Uncertain
    cost = amount(hit, "hourly") * minutes / 60
    if cost.denominator != 1:
        raise Uncertain
    return int(cost)


def payment(q: str, hit: Evidence) -> int:
    monthly = bool(re.search(r"매월|월별|월당|한달|월(?:지원금|장학금|지급액)", q))
    person = bool(re.search(r"1인당|인당|한명당|개인별|개인당|한사람당", q))
    total = bool(re.search("총액|합계|총얼마|총몇원|전체|누적", q))
    if monthly and person:
        raise Uncertain
    if not total:
        if person:
            return amount(hit, "person")
        if monthly:
            return amount(hit, "monthly")
        return amount(hit, "money")
    if person and not re.search("전체인원|모든인원", q):
        # An individual total is not the total for all recipients.
        if "누적" in q or "개월" in q:
            raise Uncertain
        return amount(hit, "person")
    factors = []
    for price, count in [("monthly", "months"), ("person", "people")]:
        try:
            factors.append(amount(hit, price) * amount(hit, count))
        except Uncertain:
            continue
    if len(factors) != 1:
        raise Uncertain
    return factors[0]


def arithmetic(q: str, hit: Evidence) -> tuple[int, str]:
    if "학점" in q:
        delta = amount(hit, "credits") - operand(q, "학점")
        if re.search(r"초과|줄여|빼야", q):
            return max(0, -delta), "학점"
        if re.search(r"잔여|남", q):
            return max(0, delta), "학점"
        raise Uncertain
    if re.search(r"남은인원|잔여인원|몇명남", q):
        return max(0, amount(hit, "people") - amount(hit, "enrolled")), "명"
    if "몇분" in q:
        return amount(hit, "minutes"), "분"
    if re.search("시간|분", q) and re.search("비용|요금|이용료|총얼마", q):
        return hourly_cost(q, hit), "원"
    if re.search("장학|지원금|지급액", q):
        return payment(q, hit), "원"
    raise Uncertain
