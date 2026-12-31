"""Bounded, labelled facts from one retrieved chunk. No generated expressions."""

import re
import unicodedata
from datetime import date, datetime, time, timedelta

from app.analysis.dates import KST, Point, Window, application_window, parse_window
from app.analysis.dates import compact as date_text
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
    result = application_window(body, today)
    if not result or not any(result):
        raise Uncertain
    return result


def course(hit: Evidence, today: date) -> tuple[Point, Point]:
    # Course dates and application dates are independent fields.
    rows = set()
    text = date_text(hit.body)
    for m in re.finditer(r"(?:수업|강의|수학|교육)기간[:：]?(?=20\d{2}[./년-])", text):
        try:
            start, end = parse_window("기간", text[m.end() : m.end() + 100], today)
        except ValueError as exc:
            raise Uncertain from exc
        if not start or not end:
            raise Uncertain
        rows.add((start, end))
    if len(rows) != 1:
        raise Uncertain
    return rows.pop()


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


def temporal(
    q: str, hit: Evidence, today: date, at: time | None
) -> tuple[Value, str | None]:
    ref = reference(q)
    if ref and re.search("마감|시한|지각", q):
        end = deadline(hit, today)
        if not end.timed or end.at.second:
            raise Uncertain
        return (end.at - ref) // timedelta(minutes=1), "분"
    if "개강" in q and "마감" in q and "며칠" in q:
        start, _ = course(hit, today)
        days = (start.at.date() - deadline(hit, today).at.date()).days
        if days < 0:
            raise Uncertain
        return max(0, days - 1), "일"
    if re.search("수업기간|강의기간|수학기간|개강|종강", q):
        first, last = course(hit, today)
        if "며칠" in q and "기간" in q:
            return (last.at.date() - first.at.date()).days + 1, "일"
        if re.search("시작|개강|종강|끝", q):
            chosen = first if re.search("시작|개강", q) else last
            return chosen.at.date().isoformat(), None
        raise Uncertain
    if "며칠" in q or "몇일" in q:
        if "기간" in q:
            start, end = window(hit, today)
            if start is None or end is None:
                raise Uncertain
            span = (end.at.date() - start.at.date()).days
            return (max(0, span - 1) if "양끝제외" in q else span + 1), "일"
        return (deadline(hit, today).at.date() - today).days, "일"
    if "몇분" in q or "몇시간" in q:
        end = deadline(hit, today)
        if not end.timed or at is None:
            raise Uncertain
        seconds = (end.at - datetime.combine(today, at, tzinfo=KST)) // timedelta(
            seconds=1
        )
        size, unit = (3600, "시간") if "몇시간" in q else (60, "분")
        if seconds % size:
            raise Uncertain
        return seconds // size, unit
    if (
        re.search("어제|내일|모레|이번주|다음주|지난주|오늘마감", q)
        and "마감" in q
        and not re.search("언제|몇시|마감시각", q)
    ):
        return relative(q, today, deadline(hit, today).at.date()), None
    if re.search("언제|마감일|마감시각|몇시", q):
        if "시작" in q:
            end, _ = window(hit, today)
            if not end:
                raise Uncertain
        elif "마감" in q or "기한" in q or "시한" in q:
            end = deadline(hit, today)
        else:
            raise Uncertain
        if not end.timed and re.search("몇시|시각", q):
            raise Uncertain
        return (end.at.isoformat() if end.timed else end.at.date().isoformat()), None
    return status(hit, today, at), None


NUMBER = r"(?:\d{1,3}(?:,\d{3}){1,3}|\d{1,9})"
MONEY = rf"({NUMBER})(만|천)?원"
LABELS = {
    "money": (r"지원금|장학금|지급액", MONEY),
    "monthly": (r"월지원금|월장학금|월지급액", MONEY),
    "person": (r"1인당지원금|인당지원금", MONEY),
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
    if "시간" in q and re.search("비용|요금|이용료|총얼마", q):
        return operand(q, "시간") * amount(hit, "hourly"), "원"
    if not re.search("장학|지원금|지급액", q):
        raise Uncertain
    factors = []
    for price, count in [("monthly", "months"), ("person", "people")]:
        try:
            factors.append(amount(hit, price) * amount(hit, count))
        except Uncertain:
            continue
    if len(factors) != 1:
        raise Uncertain
    return factors[0], "원"
