"""Parse Korean student application windows without guessing a missing clock."""

import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone

from app.analysis.closure_dates import ALTERNATIVE_DATES, CALENDAR, ClosureRule
from app.analysis.closure_polarity import PENDING_CHANGE, Polarity, read_polarity
from app.analysis.restrictions import (
    ACTION,
    ADDITION,
    ADDITION_AFTER,
    ADDITION_MARKER,
    BREAK_LABEL,
    DENIAL,
    PARTICLE,
    REFUSAL,
    REPLACEMENT,
    REPLACEMENT_MARKER,
    RestrictionKind,
    restriction_kind,
)

KST = timezone(timedelta(hours=9))
LABEL = re.compile(
    r"(?:(?:신청|접수|지원|제출|모집|등록|신청접수|신청및접수|참가신청|원서접수)"
    r"(?:기간|기한|마감일시|마감일|마감|일정|일시|시작일|시작|종료일|종료)"
    r"|신청대상및기한(?:가[.]기한)?|입사신청|사전접수|참가등록|설문기간|조사기간)"
)
OTHER = re.compile(
    r"추천(?:공문)?|대학별추천|공문|기관추천|발표|수업|행사|교육|납부|선발|합격자"
)
DAY = re.compile(
    r"(?:(?P<year>20\d{2})(?:년|[./-]))?"
    r"(?P<month>\d{1,2})(?:월|[./-])(?P<day>\d{1,2})(?!\d)"
    # In "03-12 일일 09:00" both syllables belong to the daily label.
    r"(?:일(?!일[:：]?(?:오전|오후)?\d{1,2}[:시])|\.(?!\d{4}))?(?:\([월화수목금토일](?:요일)?\))?"
)
SHORT_DAY = re.compile(r"(?P<day>\d{1,2})일(?:\([월화수목금토일]\))?")
CLOCK = re.compile(
    r"(오전|오후)?(\d{1,2})(?::(\d{2})(?::(\d{2}))?|시(?:(\d{1,2})분)?)(?!\d)"
)
CLOCK_SPAN = rf"{CLOCK.pattern}[~∼～–—-]{CLOCK.pattern}"
RANGE_SEPARATOR = r"(?:[,/·、;]|및|그리고)"
CLOCK_SERIES = rf"{CLOCK_SPAN}(?:{RANGE_SEPARATOR}{CLOCK_SPAN})*"

DASH = re.compile(r"(?:부터)?(?:[~∼～–—-]|부터)")
PREFIX = re.compile(
    r"^[)\]]?(?:은|는|이|가)?(?:[:：·▶○-])?(?:연장|변경후|온라인)?[:：~∼～]?"
)
END_ONLY = re.compile(
    r"(?:까지)?(?:신청|접수|제출|지원)?마감(?:일|입니다|$|[.。]|(?=[(]))"
)


# A single missing year is resolved against the posting, not the system clock.
@dataclass(frozen=True)
class Point:
    at: datetime
    timed: bool
    # Set only on the opening point of a recurring application window.
    daily_close: time | None = None
    # Only populated for a split schedule. The gap is never an open interval.
    sessions: tuple[tuple[time, time], ...] = ()

    def within_hours(self, at: time | None) -> bool | None:
        if self.daily_close is None:
            return True
        if at is None:
            return None
        if self.sessions:
            return any(begin <= at <= end for begin, end in self.sessions)
        return self.at.time() <= at <= self.daily_close


Window = tuple[Point | None, Point | None]
EMPTY: Window = (None, None)


# Preserve a separator between two wall clocks, including Korean "13시 14시".
# A date followed by a clock must keep its own date/time delimiter.
CLOCK_GAP = re.compile(
    r"(?:(?<=:\d\d)|(?<=\d[시분]))[^\S\r\n]+(?=(?:오전|오후)?\s*\d{1,2}\s*[:시])"
)


def compact(text: str) -> str:
    text = CLOCK_GAP.sub(",", text)
    # Preserve the boundary between a numeric date and its clock.
    return re.sub(r"\s+", "", re.sub(r"(?<=\d)\s+(?=\d)", "T", text))


def point(s: str, posted: date, first: Point | None = None) -> tuple[Point, str]:
    m = DAY.match(s)
    if m:
        month, day = int(m["month"]), int(m["day"])
        year = int(m["year"] or (first.at.year if first else posted.year))
        if not m["year"]:
            if first and month < first.at.month:
                if first.at.month < 10 or month > 3:
                    raise ValueError("ambiguous reverse range")
                year += 1
            elif not first and posted.month >= 11 and month <= 2:
                year += 1
        at = datetime(year, month, day, tzinfo=KST)
        s = s[m.end() :]
    elif first and (m := SHORT_DAY.match(s)):
        at = first.at.replace(day=int(m["day"]), hour=0, minute=0, second=0)
        s = s[m.end() :]
    elif first and first.timed and CLOCK.match(s):
        at = first.at.replace(hour=0, minute=0)
    else:
        raise ValueError("missing date")
    s = s.removeprefix("T")
    clock = CLOCK.match(s)
    if not clock:
        if re.match(r"(?:오전|오후|\d{1,2}:)", s):
            raise ValueError("malformed time")
        return Point(at, False), s
    ampm, h, minute, second, korean_minute = clock.groups()
    if s[clock.end() :].startswith(":"):
        raise ValueError("malformed time")
    hour = int(h)
    if ampm:
        if not 1 <= hour <= 12:
            raise ValueError("invalid 12-hour clock")
        hour = hour % 12 + (12 if ampm == "오후" else 0)
    at = at.replace(
        hour=hour, minute=int(minute or korean_minute or 0), second=int(second or 0)
    )
    return Point(at, True), s[clock.end() :]


AMENDMENT = re.compile(r"^(?:까지)?(?:→|=>|->|변경후|에서\d|[(]?(?:연장|변경|정정)전)")


ADMIN_PREFIX = re.compile(
    r"(?:추천|공문|서류보완|선발자|합격자|상담|취소|변경)"
    r"(?:대상자|서류|명단|공문|대학|서|자|[()·:/])*$"
)
# Whitespace is removed before parsing. A noun alone (e.g. "심사" in
# "심사 후 확정 예정") is not enough to end a deadline field.
# Use the marker only for heading recognition. Never strip a numeric
# prefix from the text that is checked for a second date or a condition.
FIELD_PREFIX = (
    r"^(?:까지)?[.,/·;:※]*[-–—•▪●○▶■]?"
    r"(?:(?:\d{1,2}|[가나다라마바사아자차카타파하])[.)]|[(\[]\d{1,2}[)\]]|[①-⑳]|"
    r"\d{1,2}(?=수업|교육|강의|면접|시험|발표|심사|행사))?[(\[]?"
)
FIELD = re.compile(FIELD_PREFIX + r"(?P<label>[가-힣A-Za-z·]{1,24})[:：]")
# Administrative submissions have a separate deadline from student applications.
ADMIN_SCHEDULE = re.compile(
    FIELD_PREFIX + r"(?:(?:소속|각)?대학(?:별)?|학교|기관|학과)?"
    r"(?:추천|공문)(?:자|대상자|명단|공문|서류|대학|서|제출|발송|회신)*"
    r"(?:마감|기한|기간|일시|일자)(?:일시|일)?(?=[:：]|\d)"
)
NEXT_SECTION = re.compile(
    FIELD_PREFIX + r"(?:"
    r"(?:행사|교육|강의|수업|발표|면접|심사|시험|납부|발대식|선발|결과|합격자|합격)"
    r"(?:일시|일정|일자|일|기간|발표)?(?=[:：]|\d)"
    r"|(?:개강|종강|(?:수업|교육|강의|수학)(?:시작|종료)|(?:등록금)?납부기한)"
    r"(?:일시|일자|일|시간|시각)?(?=[:：]|\d)"
    r"|신청방법|접수방법|제출처|신청양식|제출양식|문의|장소|유의사항|담당교수|강의실)"
)
# An unqualified bound belongs to its own schedule, not the next one.
REPEATED_BOUND = re.compile(
    r"[-–—•▪●○▶■(\[]?(?:(?<![가-힣])|(?:접수|신청)(?=(?:시작|종료)(?:시간|시각|일시)))"
    r"(?P<which>시작|개시|종료|끝)"
    r"(?:일시|일자|일|날짜|시각|시간)?(?:[:：]|(?=\d))"
)
OTHER_SCHEDULE = re.compile(
    r"(?:(?:수업|교육|수학|강의|시험|행사|면접)(?:시작|종료|기간|일정)|개강|종강)"
    r"(?:일시|일자|일|날짜|시각|시간)?(?=[:：]|\d)"
)
EXTENSION = re.compile(
    r"^(?:까지)?[,./※]*(?:[(\[])?(?:기한|기간|마감일)?(?:연장(?:후|기한|마감)?[:：]?|"
    r"(?=\d[^()\]]{0,32}?(?:까지|로|로서)연장))"
)


def _next_section(tail: str) -> bool:
    heading = re.sub(FIELD_PREFIX, "", tail, count=1)
    if (
        FIELD_BOUNDARY.match(tail)
        or ADMIN_SCHEDULE.match(tail)
        or LABEL.match(heading)
        or OTHER_SCHEDULE.match(heading)
    ):
        return True
    if NEXT_SECTION.match(tail):
        return True
    field = FIELD.match(tail)
    if not field or re.search(
        r"또는|혹은|아니면|대안|연장|변경|정정|미정|취소|검토|확정|예정|마감|기한|시작|개강|개시|종료|종강|끝",
        field["label"],
    ):
        return False
    # Unknown metadata fields may follow a bullet, but a date or time in an
    # unrecognized field is not sufficient evidence of a separate schedule.
    value = tail[field.end() :]
    return not (DAY.match(value) or SHORT_DAY.match(value) or CLOCK.match(value))


def _skip_date_notes(tail: str) -> str:
    """Skip closing delimiters and duration notes, never a following date."""
    note = re.compile(
        r"^(?:까지)?(?:[)\]]+|[.,/·;:※]*[(\[]?(?:총)?\d+일간[)\]]?[.,/·;:※]*)"
    )
    while match := note.match(tail):
        tail = tail[match.end() :]
    return tail


def _check_closing_tail(tail: str) -> None:
    """Do not select a date if its own field still offers alternatives."""
    # Consume only the break itself. A following alternative date or
    # qualification still belongs to the deadline, even in the same note.
    after_break = False
    while pause := BREAK_FIELD.match(tail):
        after_break = True
        tail = tail[pause.end() :].lstrip(".,/·;:※)]】")
    tail = without_event_updates(tail).lstrip(".,/·;:※)]】")
    # An application heading can itself be the warning ("신청 기한 미정").
    if PENDING_DEADLINE.match(tail):
        raise ValueError("conditional deadline")
    if _next_section(tail):
        return
    if DEADLINE_WARNING.search(re.split(r"[)\]】]", tail, maxsplit=1)[0]):
        raise ValueError("conditional deadline")
    # Check the entire qualifying note, stopping before another field.
    prefix = re.match(FIELD_PREFIX, tail)
    if (
        prefix
        and (after_break or prefix[0].endswith(("(", "[")))
        and re.search(
            r"후확정|(?:변경|확정|연장|취소|검토)예정|미확정|연장검토|기한미정",
            re.split(r"[()\[\]]", tail[prefix.end() :], maxsplit=1)[0],
        )
    ):
        raise ValueError("conditional deadline")
    rest = tail.removeprefix("까지").lstrip(".,/·;:([※")
    if (
        re.match(
            r"또는|혹은|및(?=\d)|아니면|미정|변경예정|(?:기한|기간|마감일)?재연장|or(?=\d)",
            rest,
            re.IGNORECASE,
        )
        or EXTENSION.match(rest)
        or AMENDMENT.match(rest)
        or DASH.match(rest)
        or DAY.match(rest)
        or SHORT_DAY.match(rest)
        or CLOCK.match(rest)
    ):
        raise ValueError("ambiguous closing date")


def updated_deadline(old: Point, tail: str, *, strict: bool = False) -> Point:
    """Only an explicit, later replacement can supersede a deadline."""
    if strict:
        tail = _skip_date_notes(tail)
    if AMENDMENT.match(tail):
        raise ValueError("ambiguous amendment")
    marker = EXTENSION.match(tail)
    if not marker:
        if strict:
            _check_closing_tail(tail)
        return old
    value = tail[marker.end() :]
    if not DAY.match(value) and not SHORT_DAY.match(value):
        raise ValueError("missing extension date")
    new, remaining = point(value, old.at.date(), old)
    if strict:
        # In "(1월 5일까지 연장)" the suffix completes the replacement date.
        remaining = re.sub(r"^(?:까지|로서|로)연장", "", remaining)
        remaining = without_event_updates(_skip_date_notes(remaining))
        _check_closing_tail(remaining)
    if new.at.date() < old.at.date() or (
        new.at.date() == old.at.date()
        and not (new.timed and old.timed and new.at > old.at)
    ):
        raise ValueError("extension must be later")
    if not _next_section(remaining) and (
        DAY.search(remaining.split(")", 1)[0][:32])
        or re.search(r"예정|검토|미정|취소|불가", remaining[:12])
    ):
        raise ValueError("ambiguous extension")
    return new


HOURS_LABEL = r"(?:접수|신청)시간[:：]?(?:매일)?"
DAILY = re.compile(rf"^[-,·•]?[(\[]?(?:매일|일일|{HOURS_LABEL})[:：]?")
HOURS_LINE = re.compile(rf"^{HOURS_LABEL}[:：]?")
LINE_PREFIX = re.compile(r"^(?:[-–—•·ㆍᆞ※▶■●○*\[(【〈<]|\d{1,2}[.)](?=[가-힣]))+")
DAY_NAME = r"[월화수목금토일](?:요일)?"
DAY_GROUP = (
    rf"평일|주말|{DAY_NAME}(?:[~∼–-]{DAY_NAME}|(?:(?:[·ㆍᆞ,・/]|및){DAY_NAME})+)"
    r"|[월화수목금토일]요일"
)
WEEK = "월화수목금토일"
ALL_DAYS = frozenset(range(7))
BREAK_SCOPE = rf"(?:매일|{DAY_GROUP})(?:에만|만|한정|에는|은|는|에)?"
# Match the same hours heading and optional weekday before reading the
# clocks, whether extracting a break or checking what follows it.
_TIME_HEADING = r"시간대?"
_TIME_QUALIFIER = rf"[:：]?[(\[]?(?:(?P<inner>{BREAK_SCOPE})[)\]]?[:：]?)?"
_TIME_SUFFIX = rf"(?:[(\[](?P<suffix>{BREAK_SCOPE})[)\]])?"
_BAN_LABEL = rf"(?:접수|신청|운영|이용){PARTICLE}(?:불가(?:능)?|중단|금지)"
# A clock with its own explicit ban starts a new clause, even after a
# labelled lunch. Bare clocks still share the preceding heading.
_LABELLED_SERIES = (
    rf"{CLOCK_SPAN}(?:{RANGE_SEPARATOR}{CLOCK_SPAN}(?!(?:에는|은|는|에)?{_BAN_LABEL}))*"
)
# Treat local prohibitions as pauses. Match the complete clause before
# extracting weekday sessions, including when the restriction comes last.
BREAK_CLAUSE = re.compile(
    rf"(?:{HOURS_LABEL})?(?:(?P<scope>{BREAK_SCOPE})[:：]?"
    rf"(?:(?P<addition>{ADDITION_MARKER})|(?P<replacement>{REPLACEMENT_MARKER}))?"
    rf")?(?:{HOURS_LABEL})?(?:"
    rf"(?:{BREAK_LABEL}|{DENIAL}(?:{_TIME_HEADING})?){_TIME_QUALIFIER}"
    rf"(?P<after>{_LABELLED_SERIES})|"
    rf"(?P<before>{CLOCK_SERIES})(?:[:：]?{BREAK_LABEL}(?=접수|신청|제외|불가|중단|휴무|[)\],;/]|$)"
    rf"|[)\]]?(?:에는|은|는|에)?[:：/·,;]?[(\[]?{DENIAL}))"
    rf"(?:(?:접수|신청)?(?:제외|불가|중단|휴무))?"
    rf"{_TIME_SUFFIX}"
)
EXTRA_CLOCK = re.compile(
    r"^(?:[^\w\s]|및|그리고|또는|혹은|T)*(?=오전|오후|\d{1,2}[:시])"
)
# Unparsed restrictions cannot be taken as evidence of positive hours.
UNCLEAR_HOURS = re.compile(
    rf"{CLOCK_SPAN}[^,;|/·\d]*?"
    rf"(?:{ACTION}(?:제한|불확실|하지못|안되|불가|중단|금지|미운영|미접수|하지않))"
)
BREAK_FIELD = re.compile(rf"^[-•·※▶,;/|]*(?:및|그리고)?[(\[【]?{BREAK_CLAUSE.pattern}")
DEADLINE_LABEL = (
    r"(?:신청|접수|모집|지원)?(?:기간|기한|마감(?:일시|일)?)(?:이|은|는|가)?[:：]?"
)
DEADLINE_WARNING = re.compile(DEADLINE_LABEL + PENDING_CHANGE)
PENDING_DEADLINE = re.compile(
    rf"^[(\[【]?(?:단,?)?(?:{DEADLINE_LABEL})?{PENDING_CHANGE}"
)


# A named, separate schedule may be undecided. Remove just that field so
# a subsequent application warning in the same note still takes effect.
EVENT_UPDATE = re.compile(
    r"(?:면접|필기시험|시험|심사|결과발표|합격자발표|발표|교육|수업|강의|행사)"
    rf"(?:기간|일시|일정|일자|일|시간)(?:이|은|는|가)?[:：]?{PENDING_CHANGE}"
)


def without_event_updates(text: str) -> str:
    return EVENT_UPDATE.sub("", text)


def weekdays(value: str) -> frozenset[int]:
    if value == "평일":
        return frozenset(range(5))
    if value == "주말":
        return frozenset((5, 6))
    days = [WEEK.index(c) for c in value.replace("요일", "") if c in WEEK]
    if re.search("[~∼–-]", value):
        first, last = days
        return frozenset((first + i) % 7 for i in range((last - first) % 7 + 1))
    return frozenset(days)


DAY_ANY = re.compile(DAY_GROUP)
DAY_PREFIX = re.compile(rf"^(?:{DAY_GROUP})(?:에만|만|한정|에는|은|는)?")


def _hours_value(text: str) -> str:
    # Handle both "(평일만) 09:00~16:00" and "평일만 (09:00~16:00)".
    value = DAY_PREFIX.sub("", text.lstrip("([【"), count=1)
    value = HOURS_LINE.sub("", value, count=1)
    return value.lstrip(")]】[:：(【")


# Weekday and clock pairs can be the entire attachment, without an hours
# heading. Both the clock parser and the weekday parser must recognize them.
OTHER_FIELD = r"(?:면접|시험|상담|문의|전화|행사|교육|수업|강의)"
OTHER_HOURS = re.compile("^" + OTHER_FIELD)


FIELD_BOUNDARY = re.compile(
    rf"[,/·;|–—-](?={OTHER_FIELD}(?:시간|일정|일시|기간|장소|방법)[:：]?)"
)


# Split fields before applying any application-specific calendar rules.
SCHEDULE_BOUNDARY = re.compile(
    rf"[,/·;|–—-](?=(?:{OTHER_FIELD}|신청|접수)(?:시간|일정|일시|기간|장소|방법)"
    r"|(?:신청|접수)(?:중단|불가|금지)시간(?:대)?[:：])"
)


def schedule_fields(raw: str) -> list[str]:
    """Keep repeated ban labels in a connected list within the same field."""
    line = schedule_line(raw)
    start = 0
    fields = []
    for separator in SCHEDULE_BOUNDARY.finditer(line):
        field = line[start : separator.start()]
        if (
            not OTHER_HOURS.match(field)
            and BREAK_CLAUSE.match(line, separator.end())
            and BREAK_CLAUSE.search(field)
        ):
            continue
        fields.append(field)
        start = separator.end()
    fields.append(line[start:])
    return fields


def weekday_clock(line: str) -> str | None:
    if not DAY_PREFIX.match(line) or BREAK_FIELD.match(line):
        return None
    value = _hours_value(line)
    return value if CLOCK.match(value) else None


_CLOSURE_WORD = re.compile(rf"{BREAK_LABEL}|{DENIAL}")
_OPENING_BREAK = re.compile(
    rf"(?P<hours>(?:매일|일일|{HOURS_LABEL}|{DAY_GROUP})[:：]?(?P<slots>{CLOCK_SERIES}))"
    rf"(?P<sep>[,;/·]?)(?={_CLOSURE_WORD.pattern})"
)


def _separate_hours(line: str) -> str:
    """Keep '매일 09~17 / 휴무 10~11' distinct from repeated suffix bans."""

    def boundary(match: re.Match[str]) -> str:
        following = BREAK_CLAUSE.match(line, match.end())
        if not following or not following["after"]:
            return match[0]
        # In "주말 10~11 불가 12~13 불가" each clock already has a
        # suffix. Do not turn the first restriction into opening hours.
        if not match["sep"] and _CLOSURE_WORD.match(line, following.end("after")):
            # "매일 09~17 휴무 10~11 접수불가" instead describes one
            # break inside the daily window. Never infer this for peers.
            if not DAILY.match(match["hours"]) or not line.startswith(
                ("휴무", "휴관"), match.end()
            ):
                return match[0]
            try:
                opening, closing, extra = clock_range(match["slots"], date.min)
                begin, end, more = clock_range(following["after"], date.min)
            except ValueError:
                # The caller still has to check whether this is an event field.
                return match[0]
            if extra or more or not opening < begin < end < closing:
                return match[0]
        return match["hours"] + "|"

    return _OPENING_BREAK.sub(boundary, line)


def schedule_line(raw: str) -> str:
    line = LINE_PREFIX.sub("", compact(unicodedata.normalize("NFKC", raw)))
    return _separate_hours(line)


def clock_range(value: str, day: date) -> tuple[time, time, str]:
    if not CLOCK.match(value):
        raise ValueError("missing daily opening time")
    anchor = Point(datetime.combine(day, time(), tzinfo=KST), True)
    opening, tail = point(value, day, anchor)
    sep = DASH.match(tail)
    if not sep or not CLOCK.match(tail[sep.end() :]):
        raise ValueError("missing daily closing time")
    closing, tail = point(tail[sep.end() :], day, anchor)
    return opening.at.time(), closing.at.time(), tail


def clock_ranges(
    day: date, opening: time, closing: time, tail: str
) -> tuple[tuple[tuple[time, time], ...], str]:
    slots = [(opening, closing)]
    while separator := re.match(
        rf"^{RANGE_SEPARATOR}(?=오전|오후|\d{{1,2}}[:시])", tail
    ):
        begin, finish, tail = clock_range(tail[separator.end() :], day)
        if begin <= closing:
            raise ValueError("overlapping application hours")
        slots.append((begin, finish))
        closing = finish
    if any(right < left for left, right in slots):
        raise ValueError("overnight office hours")
    return tuple(slots), tail


type Slots = tuple[tuple[time, time], ...]
type Week = tuple[Slots, ...]

# Split explicit weekly alternatives before the daily parser sees them as
# contradictory copies of the same clock. Keep restrictions and other fields.
WEEKLY_CLOCK = re.compile(
    rf"(?:{HOURS_LABEL})?[(\[]?(?P<days>{DAY_GROUP})(?:에만|만|한정|에는|은|는)?"
    rf"(?:{HOURS_LABEL})?[:：]?[(\[]?(?P<times>{CLOCK_SERIES})"
)


def break_weekdays(
    clause: re.Match[str], fallback: frozenset[int] = ALL_DAYS
) -> frozenset[int]:
    """Intersect explicit qualifiers; only an unqualified row inherits days."""
    scopes = [clause[key] for key in ("scope", "inner", "suffix") if clause[key]]
    if not scopes:
        return fallback
    days = ALL_DAYS
    for scope in scopes:
        if match := DAY_ANY.match(scope):
            days &= weekdays(match[0])
    return days


_CLAUSE_LINK = re.compile(
    rf"{RANGE_SEPARATOR}(?:{ADDITION_MARKER}|{REPLACEMENT_MARKER})?"
)


def continues_break(previous_end: int | None, clause: re.Match[str]) -> bool:
    """A compacted line can have adjacent exclusions without a delimiter."""
    if previous_end is None:
        return False
    gap = clause.string[previous_end : clause.start()].lstrip(")]】").rstrip("([【")
    return not gap or _CLAUSE_LINK.fullmatch(gap) is not None


@dataclass
class BreakGroup:
    """Only connected clauses of one kind and weekday scope share an update."""

    clauses: list[re.Match[str]]
    days: frozenset[int]
    kind: RestrictionKind
    added: bool


def break_groups(
    matches: Iterable[re.Match[str]], *, leading_addition: bool = False
) -> Iterator[BreakGroup]:
    """Resolve prefix, inline and trailing markers before splitting into slots."""
    group = None
    for clause in matches:
        line = clause.string
        connected = group is not None and continues_break(
            group.clauses[-1].end(), clause
        )
        # A lunch following a Saturday ban can inherit Saturday, but not
        # the instruction to add the ban instead of replacing it.
        days = break_weekdays(clause, group.days if group and connected else ALL_DAYS)
        kind = restriction_kind(clause[0])
        add = clause["addition"] or ADDITION.search(line, 0, clause.start())
        change = clause["replacement"] or REPLACEMENT.search(line, 0, clause.start())
        if (
            group is None
            or not connected
            or group.days != days
            or group.kind != kind
            or add
            or change
        ):
            if group is not None:
                yield group
            group = BreakGroup([], days, kind, bool(add or leading_addition))
            leading_addition = False
        group.clauses.append(clause)
        if ADDITION_AFTER.match(line[clause.end() : clause.endpos]):
            group.added = True
    if group is not None:
        yield group


def _scope_breaks(text: str, days: str) -> str:
    """A break inherits its preceding weekday row unless explicitly scoped."""

    previous_end = None

    def scope_break(clause: re.Match[str]) -> str:
        nonlocal previous_end
        # Let availability inherit the preceding exclusion's actual days
        # (including inner/suffix qualifiers) before applying any row default.
        continued = continues_break(previous_end, clause)
        previous_end = clause.end()
        if continued or any(clause[name] for name in ("scope", "inner", "suffix")):
            return clause[0]
        return days + clause[0]

    return BREAK_CLAUSE.sub(scope_break, text)


# Pull dated exceptions out before extracting operating hours. Otherwise
# an exception date can look like another deadline or lose its date entirely.
_CLOSURE_START = re.compile(
    r"(?:에한해|에만|에는|한정|만|은|는|에)?[)\]】]?[:：T-]?[(\[【]?"
    r"(?:(?:시스템|서버)?점검(?:으로|시간)?[:：]?)?"
)
_BARE_DAY = re.compile(r"(?<![\d월./-])\d{1,2}일(?:\([월화수목금토일]\))?T?$")
_DATE_HEADING = re.compile(
    rf"^(?:유의사항|공지|안내|점검일|일시|접수중단일)?[:：]?{CALENDAR.pattern}[:：]?$"
)
_POSITIVE_TIME = re.compile(rf"{CLOCK_SPAN}(?:신청|접수|운영)가능")
# Refuse malformed clock restrictions locally. A later eligibility or
# refund paragraph on the same line does not qualify the preceding clock.
_UNPARSED_CLOSURE = re.compile(
    rf"(?:{CLOCK.pattern}|(?:오전|오후)?\d{{1,2}}(?=[~∼～–—-]))"
    rf"(?:(?:부터|[~∼～–—-])(?:{CLOCK.pattern}|\d{{1,2}})?)?"
    rf"(?:까지|이후|이전|동안)?[:：]?(?:{DENIAL}|{BREAK_LABEL})"
)
_BAN_LEAD = re.compile(rf"{_BAN_LABEL}(?:{_TIME_HEADING})?[:：]?")
_BAN_PREFIX = re.compile(_BAN_LEAD.pattern + "$")
_INCOMPLETE_BAN = re.compile(rf"{_BAN_LABEL}시간")
_BAN_RANGES = re.compile(CLOCK_SERIES)
_CLOSED_DAYS = re.compile(rf"(?:휴무|휴관|{_BAN_LABEL})일[:：]?$")
_WHOLE_DAY = re.compile(r"(?:하루)?종일(?=$|[),.;/·、|(:：])")
_ALL_DAY = re.compile(rf"(?:종일|전일|하루종일)?{DENIAL}(?!시간)")
_DATE_SUFFIX = re.compile(
    rf"[(\[【](?P<calendar>{CALENDAR.pattern})(?:만|에만)?[)\]】]"
)
_UNSETTLED = re.compile(
    rf"^[)\]】,.;:/·、|：–—-]*[(\[【]?(?:여부|예정|가능|{PENDING_CHANGE}|→|->|=>|변경전|변경후|취소|철회|해제)"
)


def _check_closure_tail(rest: str) -> None:
    if (
        _UNSETTLED.match(rest)
        or EXTRA_CLOCK.match(rest)
        or re.match(r"^[)\]】,.;:/·、|：]*[(\[【]?(?:아니|아님|아닌|아닙|아닐)", rest)
    ):
        raise ValueError("unclear dated restriction")


def _collect_breaks(
    line: str,
    clause: re.Match[str],
    dates: str | None,
    days: frozenset[int] | None = None,
    limit: int | None = None,
    *,
    leading_addition: bool = False,
) -> tuple[int, list[ClosureRule]]:
    """Bind connected clauses to the date before emitting individual rules."""
    clauses = [clause]
    stop = clause.end()
    while more := BREAK_CLAUSE.search(
        line, stop, len(line) if limit is None else limit
    ):
        if not continues_break(stop, more):
            break
        # A date range can contain multiple weekday rows. A weekday
        # incompatible with a single date starts a separate schedule.
        if any(more[name] for name in ("scope", "inner", "suffix")):
            if not any(clause[name] for name in ("scope", "inner", "suffix")):
                break
            if (
                dates
                and DAY.fullmatch(dates)
                and break_weekdays(more).isdisjoint(break_weekdays(clause))
            ):
                break
        clauses.append(more)
        stop = more.end()
    rules = [
        ClosureRule(
            dates,
            item[0],
            group.days if days is None else group.days & days,
            kind=group.kind,
            added=group.added,
        )
        for group in break_groups(clauses, leading_addition=leading_addition)
        for item in group.clauses
    ]
    return stop, rules


def _dated_line(line: str) -> tuple[str, list[ClosureRule]]:
    if ALTERNATIVE_DATES.search(line):
        raise ValueError("alternative closure dates")
    closures = []
    pieces = []
    offset = 0
    ban_label = None
    for marker in CALENDAR.finditer(line):
        if marker.start() < offset:
            continue
        prefix = line[offset : marker.start()]
        # Leave the application's own bounds and unrelated fields intact.
        if re.search(rf"{LABEL.pattern}[:：]?$", prefix):
            continue
        cursor = _CLOSURE_START.match(line, marker.end()).end()
        add_marker = re.match(ADDITION_MARKER, line[cursor:])
        update = add_marker or re.match(REPLACEMENT_MARKER, line[cursor:])
        if update:
            cursor += update.end()
        clause = BREAK_CLAUSE.match(line, cursor)
        ban = _BAN_PREFIX.search(prefix)
        if ban:
            ban_label = ban[0].rstrip(":：").removesuffix("시간대").removesuffix("시간")
            prefix = prefix[: ban.start()]
        elif not re.fullmatch(RANGE_SEPARATOR, prefix):
            ban_label = None
        leading = bool(add_marker or ADDITION.search(prefix))
        if clause:
            stop, rules = _collect_breaks(
                line, clause, marker[0], leading_addition=leading
            )
        elif _INCOMPLETE_BAN.match(line, cursor):
            raise ValueError("incomplete dated closure hours")
        elif full := _ALL_DAY.match(line, cursor):
            rules = [ClosureRule(marker[0], None, kind=restriction_kind(full[0]))]
            stop = full.end()
        elif ban_label and (full := _WHOLE_DAY.match(line, cursor)):
            # The leading ban supplies the action in "운영 중단: <date> 종일".
            rules = [ClosureRule(marker[0], None, kind=restriction_kind(ban_label))]
            stop = full.end()
        elif ban_label:
            clocks = _BAN_RANGES.match(line, cursor)
            if not clocks:
                raise ValueError("missing dated closure hours")
            rules = [ClosureRule(marker[0], clocks[0] + ban_label)]
            stop = clocks.end()
        elif heading := _CLOSED_DAYS.search(prefix):
            prefix = prefix[: heading.start()]
            rules = [ClosureRule(marker[0], None, kind=restriction_kind(heading[0]))]
            stop = marker.end()
        else:
            tail = line[cursor:]
            if _POSITIVE_TIME.match(tail):
                raise ValueError("date-specific opening hours require confirmation")
            # An incomplete or unrecognized dated exception must never
            # fall through and become a recurring break.
            next_date = CALENDAR.search(tail)
            detail = tail[: next_date.start()] if next_date else tail
            if _UNPARSED_CLOSURE.match(detail) or (
                not LABEL.search(detail) and BREAK_CLAUSE.search(detail)
            ):
                raise ValueError("unparsed dated restriction")
            continue
        _check_closure_tail(line[stop:])
        if not clause and (leading or ADDITION_AFTER.match(line[stop:])):
            rules = [replace(rule, added=True) for rule in rules]
        pieces.append(prefix)
        closures.extend(rules)
        offset = stop
    pieces.append(line[offset:])
    remaining = "".join(pieces)

    def suffix(match: re.Match[str]) -> str:
        _check_closure_tail(remaining[match.end() :])
        added = bool(
            ADDITION.search(remaining, 0, match.start())
            or ADDITION_AFTER.match(remaining[match.end() :])
        )
        closures.append(ClosureRule(match["calendar"], match["ban"], added=added))
        return ""

    if "(" in remaining or "[" in remaining or "【" in remaining:
        remaining = _SUFFIXED_BREAK.sub(suffix, remaining)
    return remaining, closures


_SUFFIXED_BREAK = re.compile(rf"(?P<ban>{BREAK_CLAUSE.pattern}){_DATE_SUFFIX.pattern}")


_RESTRICTION = re.compile(
    rf"(?:{_BAN_LABEL}{_TIME_HEADING}{_TIME_QUALIFIER}{CLOCK_SERIES}{_TIME_SUFFIX}[)\]]?)|"
    r"(?:종일|하루종일)?(?:휴무|휴관|미운영|미접수|"
    rf"(?:신청|접수|운영|이용)(?:이|가|은|는|을|를)?(?:불가(?:능)?|금지|중단|하지않|{REFUSAL}))"
)
_CONDITION_CLOCK = re.compile(rf"{CLOCK_SERIES}(?:에는|은|는|에)?$")
_CONDITION_SCOPE = re.compile(
    rf"(?:(?P<dates>{CALENDAR.pattern})|(?P<days>{BREAK_SCOPE}))(?:에만|에는|만|은|는|에)?[:：T]?(?:{ADDITION_MARKER}|{REPLACEMENT_MARKER})?$"
)
_OPENING_LABEL = re.compile(rf"(?:매일|일일|{HOURS_LABEL})[:：]?$")
_EXCEPTION_LINK = re.compile(
    r"[)\]】,;·:.]*(?:(?:정상)?운영하되|에도|(?:단|다만)[,;:]?)?"
    r"(?:당일(?:에는|은|에)?)?[(\[【]?"
)


@dataclass(frozen=True)
class _Condition:
    """Offsets in the unmodified field. Opening hours never belong to this span."""

    start: int
    end: int
    predicate: str
    polarity: Polarity
    dates: str | None = None
    weekdays: str | None = None


def _condition(line: str, match: re.Match[str], lower: int) -> _Condition | None:
    polarity, length = read_polarity(line[match.end() :])
    if polarity is Polarity.UNCERTAIN:
        raise ValueError("uncertain closure")
    if not length:
        return None

    start = match.start()
    end = match.end() + length
    bracket = start > lower and line[start - 1] in "([【"
    if bracket:
        start -= 1
        if line[end : end + 1] in (")", "]", "】"):
            end += 1
    if polarity is Polarity.ASSERTED:
        return _Condition(start, end, match[0], polarity)

    # Bind only the clock of a restriction. A parenthetical annotation
    # after the notice's own range or weekday row is a separate condition.
    clock = _CONDITION_CLOCK.search(line, lower, start)
    if clock:
        prefix = line[lower : clock.start()]
        qualifier = _CONDITION_SCOPE.search(prefix)
        note = bracket or match[0].startswith(("휴무", "휴관"))
        if _OPENING_LABEL.search(prefix) or (
            note
            and (
                not qualifier
                or qualifier["days"]
                or LABEL.search(prefix[: qualifier.start()])
            )
        ):
            return _Condition(start, end, match[0], polarity)
        start = clock.start()

    scope = _CONDITION_SCOPE.search(line, lower, start)
    if not scope or re.search(rf"{LABEL.pattern}[:：]?$", line[lower : scope.start()]):
        return _Condition(start, end, match[0], polarity)
    return _Condition(
        scope.start(), end, match[0], polarity, scope["dates"], scope["days"]
    )


def _schedule_conditions(line: str) -> tuple[str, list[ClosureRule]]:
    """Classify predicates first, then project the base schedule and its exceptions."""
    conditions = []
    boundary = 0
    for match in _RESTRICTION.finditer(line):
        condition = _condition(line, match, boundary)
        if condition:
            conditions.append(condition)
            boundary = condition.end
    if not conditions:
        return line, []

    opening = []
    exceptions = []
    offset = 0
    for index, condition in enumerate(conditions):
        limit = (
            conditions[index + 1].start if index + 1 < len(conditions) else len(line)
        )
        opening.append(line[offset : condition.start])
        offset = condition.end
        if condition.polarity is Polarity.ASSERTED:
            opening.append(condition.predicate)
            continue
        # "휴무는 아니지만 (10~12 접수 불가)" denies only the closure.
        # A separate all-day refusal ("신청은 받지 않습니다") also survives.
        after = _EXCEPTION_LINK.match(line, offset, limit).end()
        timed = BREAK_CLAUSE.match(line, after, limit)
        all_day = _ALL_DAY.match(line, after, limit)
        if not timed and not all_day:
            continue
        if (
            not (condition.dates or condition.weekdays)
            and "중단" in line[after:limit]
            and not timed
        ):
            # A separate notice-wide suspension still requires confirmation.
            continue
        day = DAY_ANY.match(condition.weekdays or "")
        days = weekdays(day[0]) if day else None
        # Record the exception directly. Leave the next clause to
        # its own predicate, including when it also contains a negation.
        if timed:
            stop, rules = _collect_breaks(line, timed, condition.dates, days, limit)
            exceptions.extend(rules)
        else:
            stop = all_day.end()
            exceptions.append(
                ClosureRule(
                    condition.dates, None, days, kind=restriction_kind(all_day[0])
                )
            )
        _check_closure_tail(line[stop:limit])
        offset = stop
    opening.append(line[offset:])
    return "".join(opening), exceptions


def _separate_closures(source: str) -> tuple[str, list[ClosureRule]]:
    if not _CLOSURE_WORD.search(compact(source)):
        return source, []
    cleaned = []
    closures = []
    heading = None
    unrelated = False
    modified = False
    fields = (part for raw in source.splitlines() for part in schedule_fields(raw))
    for line in fields:
        if not line:
            continue
        if LABEL.search(line) or HOURS_LINE.match(line):
            unrelated = False
        elif OTHER_HOURS.match(line):
            unrelated = True
        elif re.search(r"(?:접수|신청)(?:불가|중단|금지)|휴무일|휴관일", line):
            unrelated = False
        if unrelated:
            heading = None
            cleaned.append(line)
            continue
        # A new date, independent field or recurring schedule ends the block.
        if heading is not None:
            cursor = _CLOSURE_START.match(line).end()
            first = bool(cleaned and cleaned[-1].rstrip(":：") == heading)
            if DAILY.match(line) or DAY_PREFIX.match(line) or CALENDAR.search(line):
                heading = None
            elif CLOCK.match(line, cursor) or (
                first
                and (BREAK_CLAUSE.match(line, cursor) or _ALL_DAY.match(line, cursor))
            ):
                if (
                    not BREAK_CLAUSE.match(line, cursor)
                    and not _ALL_DAY.match(line, cursor)
                    and not _BAN_LEAD.match(heading)
                ):
                    raise ValueError("unlabelled clock in dated closure")
                line = heading + "T" + line
                if first:
                    cleaned.pop()
            else:
                heading = None
        if (
            cleaned
            and _BAN_PREFIX.fullmatch(cleaned[-1])
            and CALENDAR.match(line)
            and ("시간" in cleaned[-1] or cleaned[-1].endswith((":", "：")))
        ):
            line = cleaned.pop() + line
        opening, exceptions = _schedule_conditions(line)
        if exceptions and exceptions[-1].dates and exceptions[-1].hours:
            heading = exceptions[-1].dates
        if opening != line or exceptions:
            modified = True
            closures.extend(exceptions)
            line = opening.strip(")]】,. ;")
            if not line:
                continue
        date_label = _BAN_LEAD.match(line)
        if _DATE_HEADING.fullmatch(line[date_label.end() if date_label else 0 :]):
            heading = line.rstrip(":：")
            cleaned.append(line)
            continue
        if not _CLOSURE_WORD.search(line) and not _POSITIVE_TIME.search(line):
            cleaned.append(line)
            continue
        if not CALENDAR.search(line):
            if (
                _INCOMPLETE_BAN.match(line)
                and not BREAK_CLAUSE.match(line)
                and not _BAN_PREFIX.fullmatch(line)
            ):
                raise ValueError("incomplete closure hours")
            if any(
                _BARE_DAY.search(line[: m.start()]) for m in BREAK_CLAUSE.finditer(line)
            ):
                raise ValueError("incomplete closure date")
            cleaned.append(line)
            continue
        remaining, found = _dated_line(line)
        if found and found[-1].hours:
            # The first clock can share a line with the date. A following
            # bare clock still belongs to that date and any leading ban label.
            heading = (date_label[0] if date_label else "") + found[-1].dates
        elif not exceptions and heading is not None:
            heading = None
        cleaned.append(remaining.strip(" ,;/·") if found else line)
        closures.extend(found)
    return ("\n".join(cleaned) if modified or closures else source), closures


def weekly_schedule(*sources: str) -> tuple[tuple[str, ...], Week, list[ClosureRule]]:
    cleaned = []
    closures = []
    for source in sources:
        text, found = _separate_closures(source)
        cleaned.append(text)
        closures.extend(found)
    remaining, week = _weekly_hours(*cleaned)
    return remaining, week, closures


def _weekly_hours(*sources: str) -> tuple[tuple[str, ...], Week]:
    """Collect disjoint weekday clocks across the notice and its attachment."""
    if sum(len(DAY_ANY.findall(compact(source))) for source in sources) < 2:
        return sources, ()
    entries = []
    cleaned = []
    for source in sources:
        lines = []
        unrelated = False
        for raw in source.splitlines():
            line = schedule_line(raw)
            if LABEL.search(line) or HOURS_LINE.match(line):
                unrelated = False
            elif OTHER_HOURS.match(line):
                unrelated = True
            if unrelated:
                lines.append(raw)
                continue
            # A range qualifying a break is not a session.
            pieces = []
            # Mask break spans without shifting offsets in the original line.
            scan = BREAK_CLAUSE.sub(lambda m: " " * len(m[0]), line)
            scan = FIELD_BOUNDARY.split(scan, maxsplit=1)[0]
            if UNCLEAR_HOURS.search(scan):
                raise ValueError("ambiguous weekday restrictions")
            day_clocks = list(WEEKLY_CLOCK.finditer(scan))
            if not day_clocks:
                lines.append(raw)
                continue
            pieces.append(line[: day_clocks[0].start()])
            for index, match in enumerate(day_clocks):
                if EXTRA_CLOCK.match(scan[match.end() :]):
                    raise ValueError("unclear weekday hours")
                entries.append((match["days"], match["times"]))
                # A row owns the text up to the next schedule on this line.
                stop = (
                    day_clocks[index + 1].start()
                    if index + 1 < len(day_clocks)
                    else len(line)
                )
                pieces.append(_scope_breaks(line[match.end() : stop], match["days"]))
            lines.append("".join(pieces).strip(" ,·/;()[]"))
        cleaned.append("\n".join(lines))
    # A second weekday can describe a prohibition. Keep the one positive
    # row scoped too, so its closing time cannot become a weekend deadline.
    if not entries:
        return sources, ()
    week: list[Slots] = [()] * 7
    for names, value in entries:
        slots, rest = clock_ranges(date.min, *clock_range(value, date.min))
        if rest:
            raise ValueError("invalid weekday hours")
        for day in weekdays(names):
            if week[day] and week[day] != slots:
                raise ValueError("conflicting weekday hours")
            week[day] = slots
    return tuple(cleaned), tuple(week)


def weekly_bounds(window: Window, week: Week) -> Window:
    """Use the first and last day's own clocks; never borrow another day's hours."""
    if not week:
        return window

    def bound(point: Point | None, opening: bool) -> Point | None:
        if not point:
            return None
        slots = week[point.at.weekday()]
        if not slots:
            return point
        at = slots[0][0] if opening else slots[-1][1]
        if (point.timed and point.at.time() != at) or point.daily_close is not None:
            raise ValueError("inconsistent weekly bounds")
        return Point(datetime.combine(point.at.date(), at, KST), True)

    return bound(window[0], True), bound(window[1], False)


def _with_hours(
    start: Point, end: Point, opening: time, closing: time, tail: str
) -> tuple[Point, Point, str]:
    slots, tail = clock_ranges(end.at.date(), opening, closing, tail)
    closing = slots[-1][1]
    sessions = slots if len(slots) > 1 else ()
    if (
        (start.timed and start.at.time() != opening)
        or (end.timed and end.at.time() != closing)
        or (
            start.daily_close is not None
            and (start.daily_close != closing or start.sessions != sessions)
        )
    ):
        raise ValueError("conflicting daily hours")
    return (
        Point(datetime.combine(start.at.date(), opening, KST), True, closing, sessions),
        Point(datetime.combine(end.at.date(), closing, KST), True),
        tail,
    )


def _daily_range(
    start: Point, end: Point, tail: str, posted: date
) -> tuple[Point, Point, str]:
    # An unlabelled "3.1 ~ 3.5 09:00~16:00" leaves 09:00 on the end date.
    # Do not infer daily hours from two fully timestamped endpoints alone.
    sep = DASH.match(tail)
    if end.timed and not start.timed and sep and CLOCK.match(tail[sep.end() :]):
        closing, tail = point(tail[sep.end() :], posted, end)
        start, end, tail = _with_hours(
            start, Point(end.at, False), end.at.time(), closing.at.time(), tail
        )

    while True:
        rest = tail.lstrip(")]")
        marker = DAILY.match(rest)
        if BREAK_FIELD.match(rest):
            break
        if marker:
            value = _hours_value(rest[marker.end() :])
        elif weekday_value := weekday_clock(schedule_line(rest)):
            value = weekday_value
        elif rest.startswith("(") and not end.timed:
            value = rest[1:]
        else:
            break
        if not CLOCK.match(value):
            if marker and (CLOCK.search(value) or "시간" in marker[0]):
                raise ValueError("unclear daily hours")
            break
        start, end, tail = _with_hours(start, end, *clock_range(value, end.at.date()))
    return start, end, tail


def with_labelled_hours(window: Window, text: str) -> Window:
    """Apply separately labelled application hours, not unrelated event times."""
    start, end = window
    if not start or not end:
        return window
    unrelated = False
    for raw in text.splitlines():
        line = schedule_line(raw)
        marker = HOURS_LINE.match(line)
        if BREAK_FIELD.match(line):
            continue
        if marker:
            unrelated = False
            value = _hours_value(line[marker.end() :])
        elif OTHER_HOURS.match(line):
            unrelated = True
            continue
        else:
            if LABEL.search(line):
                unrelated = False
            if unrelated or not (value := weekday_clock(line)):
                continue
        if not CLOCK.match(value):
            raise ValueError("unclear application hours")
        start, end, tail = _with_hours(start, end, *clock_range(value, end.at.date()))
        _check_closing_tail(_skip_date_notes(tail))
    return start, end


def parse_window(
    label: str, value: str, posted: date, *, strict: bool = False
) -> Window:
    raw = _separate_hours(PREFIX.sub("", value, count=1))
    if not DAY.match(raw):
        return EMPTY
    start, tail = point(raw, posted)
    if AMENDMENT.match(tail):
        raise ValueError("ambiguous amendment")
    sep = DASH.match(tail)
    if sep and re.match(r"(?:오전|오후|\d)", tail[sep.end() :]):
        end, rest = point(tail[sep.end() :], posted, start)
        start, end, rest = _daily_range(start, end, rest, posted)
        end = updated_deadline(end, rest, strict=strict)
        if end.at.date() < start.at.date() or (
            start.timed and end.timed and end.at < start.at
        ):
            raise ValueError("reverse range")
        if (
            not _next_section(rest)
            and re.match(r"[,/]|및\d|[~∼～]\d", rest)
            and DAY.search(rest[:16])
            and not EXTENSION.match(rest)
        ):
            raise ValueError("multiple ranges")
        return start, end
    if tail.startswith(("부터", "~", "∼", "～")) and DAY.search(tail[1:18]):
        raise ValueError("ambiguous end date")
    if "시작" in label or tail.startswith("부터") or tail in ("~", "∼", "～"):
        return start, None
    if (
        ("기간" in label or "일정" in label)
        and not tail.startswith(("까지", "마감"))
        and not re.search("[~∼～]", value[:3])
    ):
        return EMPTY
    return None, updated_deadline(start, tail, strict=strict)


def resolve(points: set[Point]) -> Point | None:
    if not points:
        return None
    dated = {p.at.date() for p in points}
    clocks = {p.at.time() for p in points if p.timed}
    closes = {(p.daily_close, p.sessions) for p in points if p.daily_close is not None}
    if len(dated) != 1 or len(clocks) > 1 or len(closes) > 1:
        raise ValueError("conflicting application dates")
    # A repeated start need not repeat the daily closing restriction.
    return max(points, key=lambda p: (p.timed, p.daily_close is not None))


def merge_bound(expected: Point, value: str) -> Point:
    """A matching label may add a clock, but cannot replace a known date/time."""
    if CLOCK.match(value) or SHORT_DAY.match(value):
        actual, tail = point(value, expected.at.date(), Point(expected.at, True))
        _check_closing_tail(_skip_date_notes(tail))
    else:
        _, actual = parse_window("마감", value, expected.at.date(), strict=True)
    if actual is None:
        raise ValueError("missing repeated endpoint")
    merged = resolve({expected, actual})
    assert merged is not None
    return merged


def _split_bounds(value: str) -> tuple[str, list[tuple[str, str]]]:
    # Limit only the scope of repeated labels. The parser still needs the
    # full tail to distinguish a separate event from a conditional extension.
    other = OTHER_SCHEDULE.search(value)
    limit = other.start() if other else len(value)
    fields = list(REPEATED_BOUND.finditer(value, 0, limit))
    if not fields:
        return value, []
    details = []
    for i, field in enumerate(fields):
        stop = fields[i + 1].start() if i + 1 < len(fields) else len(value)
        details.append((field["which"], value[field.end() : stop]))
    return value[: fields[0].start()], details


def application_window(
    text: str, posted: date, *, course_registration: bool = False, strict: bool = False
) -> Window | None:
    """None permits another source. EMPTY indicates conflicting/invalid evidence."""
    starts, ends = set(), set()
    repeated: list[tuple[str, str]] = []
    try:
        if strict:
            (text,), week, _ = weekly_schedule(text)
        s = compact(text)
        for m in LABEL.finditer(s):
            before = s[max(0, m.start() - 20) : m.start()]
            if ADMIN_PREFIX.search(before):
                continue
            if not course_registration and re.search(
                r"수강(?:[(]장바구니[)])?$", before
            ):
                continue
            value = s[m.end() : m.end() + 100]
            if strict:
                value, details = _split_bounds(value)
                repeated.extend(details)
            start, end = parse_window(m[0], value, posted, strict=strict)
            if start:
                starts.add(start)
            if end:
                ends.add(end)
        if not starts and not ends:
            for m in DAY.finditer(s):
                before = s[max(0, m.start() - 16) : m.start()]
                if OTHER.search(before) or before.endswith(("학년도", "~", "∼", "～")):
                    continue
                tail = s[m.end() : m.end() + 30]
                if "마감" not in tail or re.search(r"\d$", before):
                    continue
                end, rest = point(s[m.start() : m.end() + 30], posted)
                if marker := END_ONLY.match(rest):
                    ends.add(updated_deadline(end, rest[marker.end() :], strict=strict))
        if not starts and not ends:
            return None
        start, end = resolve(starts), resolve(ends)
        # A repeated start label may be followed by a closing label that
        # belongs to the full window, not to that start alone.
        for which, detail in repeated:
            if which in ("시작", "개시"):
                if start is None:
                    raise ValueError("missing opening date")
                start = merge_bound(start, detail)
            else:
                if end is None:
                    raise ValueError("missing closing date")
                end = merge_bound(end, detail)
        if strict:
            start, end = with_labelled_hours((start, end), text)
            start, end = weekly_bounds((start, end), week)
    except ValueError:
        return EMPTY
    if (
        start
        and end
        and start.at > end.at
        and (start.at.date() != end.at.date() or end.timed)
    ):
        return EMPTY
    return start, end
