"""Restrictions on application hours, evaluated in Korean local time."""

import re
from dataclasses import dataclass, replace
from datetime import date, time

from app.analysis.closure_dates import ClosureRule, date_spans
from app.analysis.closure_polarity import PENDING_CHANGE
from app.analysis.dates import (
    ALL_DAYS,
    BREAK_CLAUSE,
    BREAK_LABEL,
    DAILY,
    DAY_GROUP,
    DENIAL,
    EXTRA_CLOCK,
    HOURS_LINE,
    LABEL,
    OTHER_HOURS,
    UNCLEAR_HOURS,
    Week,
    Window,
    break_weekdays,
    clock_range,
    clock_ranges,
    continues_break,
    schedule_fields,
    schedule_line,
    weekday_clock,
    weekdays,
    weekly_schedule,
)

DAYS = re.compile(
    rf"(?P<days>{DAY_GROUP})(?:에는|은|는|에|을|를)?[:：]?"
    r"(?P<modifier>포함|제외|휴무|휴관|휴업|미운영|쉽니다|쉬는날|"
    r"(?:신청|접수|운영)?(?:불가|중단|하지않|하지못|안함))?"
)
# Weekdays in date annotations describe the date, not the admission policy.
DATE_NOTE = re.compile(
    r"\d{1,2}(?:월|[./-])\d{1,2}(?:일|\.)?\([월화수목금토일](?:요일)?\)"
)
BREAK = re.compile(BREAK_LABEL)
BAN = re.compile(DENIAL)
ADDITION = re.compile(r"추가(?:로|된)?[:：]?$")

PENDING_BREAK = re.compile(
    rf"^[)\]】]*[:：]?[(\[【]?(?:여부|예정|가능|{PENDING_CHANGE})"
)
SUSPENSION = re.compile(
    r"(?:모집|신청|접수)(?:기간|일정|마감)?(?:이|가|을|를|은|는)?(?:잠정)?중단"
)
UNSUPPORTED = re.compile(r"공휴일|법정휴일|요일별|격주")


@dataclass(frozen=True)
class Break:
    days: frozenset[int]
    start: time
    end: time | None
    span: tuple[date, date] | None = None
    label: str | None = None
    added: bool = False


def _revised_breaks(
    original: frozenset[Break], changes: frozenset[Break]
) -> frozenset[Break]:
    if not changes:
        return original
    # Date-specific corrections replace their span. A recurring correction
    # replaces only matching days of the same rule, unless marked as added.
    replaced = {
        item.span for item in changes if item.span is not None and not item.added
    }
    changed_days: dict[str, set[int]] = {}
    for item in changes:
        if item.span is None and item.label and not item.added:
            changed_days.setdefault(item.label, set()).update(item.days)

    merged = set(changes)
    for item in original:
        if item.span in replaced:
            continue
        if item.span is None and item.label and item.label in changed_days:
            days = item.days - changed_days[item.label]
            if days:
                merged.add(replace(item, days=days))
        else:
            merged.add(item)
    return frozenset(merged)


@dataclass(frozen=True)
class Availability:
    weekdays: frozenset[int] = ALL_DAYS
    breaks: frozenset[Break] = frozenset()
    unknown: bool = False
    days_specified: bool = False
    weekly: Week = ()
    deferred: tuple[ClosureRule, ...] = ()

    def revised(
        self,
        change: "Availability",
        *,
        replaces_clock: bool = False,
        window: Window = (None, None),
    ) -> "Availability":
        """Carry over only the constraints a partial revision does not replace."""
        # Only now do we know the original start and the revised deadline.
        try:
            incoming = change.breaks | _closure_breaks(change.deferred, window)
        except ValueError:
            return Availability(unknown=True)
        return Availability(
            weekdays=change.weekdays if change.days_specified else self.weekdays,
            breaks=_revised_breaks(self.breaks, incoming),
            unknown=self.unknown or change.unknown,
            days_specified=self.days_specified or change.days_specified,
            weekly=change.weekly if replaces_clock or change.weekly else self.weekly,
        )

    def allows(self, day: date, at: time | None) -> bool | None:
        if self.unknown or self.deferred:
            return None
        if day.weekday() not in self.weekdays:
            return False
        relevant = [
            pause
            for pause in self.breaks
            if day.weekday() in pause.days
            and (pause.span is None or pause.span[0] <= day <= pause.span[1])
        ]
        # All-day closures are conclusive even without a query clock.
        if any(pause.end is None for pause in relevant):
            return False
        if self.weekly:
            slots = self.weekly[day.weekday()]
            if not slots:
                return False
            if at is None:
                return None
            if not any(begin <= at <= end for begin, end in slots):
                return False
        for pause in relevant:
            if at is None:
                return None
            if pause.end is not None and pause.start <= at < pause.end:
                return False
        return True


def _breaks(line: str) -> tuple[str, set[Break]]:
    """Separate admission weekdays from day qualifiers on individual breaks."""
    pauses = set()
    group: list[Break] = []
    previous_end = None
    previous_days = ALL_DAYS
    for clause in BREAK_CLAUSE.finditer(line):
        continued = continues_break(previous_end, clause)
        fallback = previous_days if continued else ALL_DAYS
        days = break_weekdays(clause, fallback)
        value = clause["before"] or clause["after"]
        slots, tail = clock_ranges(date.min, *clock_range(value, date.min))
        if not days or tail or any(a >= b for a, b in slots):
            raise ValueError("ambiguous break")
        # An unparsed following range is not proof that later hours are open.
        rest = line[clause.end() :]
        if PENDING_BREAK.match(rest):
            raise ValueError("uncertain exclusion")
        if (extra := EXTRA_CLOCK.match(rest)) and not BREAK_CLAUSE.match(
            rest[extra.end() :]
        ):
            raise ValueError("incomplete break")
        # "접수 불가 시간: 10~11" and "10~11 접수 불가" name the same
        # recurring restriction. A lunch break marked "제외" stays lunch.
        label = BREAK.search(clause[0]) or BAN.search(clause[0])
        name = label[0].removesuffix("시간") if label else None
        # An addition marker qualifies the connected group on either side.
        # Finish that group before a separate field or different restriction.
        if group and (not continued or group[-1].label != name):
            pauses.update(group)
            group = []
        added = bool(group and group[0].added) or bool(
            ADDITION.search(line, 0, clause.start())
        )
        if rest.startswith("추가"):
            group = [replace(item, added=True) for item in group]
            added = True
        group.extend(Break(days, a, b, label=name, added=added) for a, b in slots)
        previous_days, previous_end = days, clause.end()
    pauses.update(group)
    remaining = BREAK_CLAUSE.sub("", line)
    if BREAK.search(remaining) or UNCLEAR_HOURS.search(remaining):
        raise ValueError("unspecified break")
    return remaining, pauses


def _suspended(source: str) -> bool:
    """A time on the preceding line cannot qualify a separate suspension."""
    if not re.search(r"중\s*단", source):
        return False
    # Join after removing timed pauses so a wrapped "접수" + "중단" survives.
    remaining = "".join(
        BREAK_CLAUSE.sub("", schedule_line(line)) for line in source.splitlines()
    )
    return bool(SUSPENSION.search(remaining))


def _closure_breaks(
    closures: list[ClosureRule] | tuple[ClosureRule, ...], window: Window
) -> set[Break]:
    start, end = window
    pauses = set()
    for closure in closures:
        spans = (
            date_spans(
                closure.dates,
                start.at.date() if start else None,
                end.at.date() if end else None,
            )
            if closure.dates
            else [None]
        )
        if closure.hours is None:
            parts = {Break(ALL_DAYS, time.min, None)}
        else:
            remaining, parts = _breaks(closure.hours)
            if remaining.strip(",/·、;") or not parts:
                raise ValueError("ambiguous dated break")
        for span in spans:
            for part in parts:
                days = (
                    part.days
                    if closure.weekdays is None
                    else part.days & closure.weekdays
                )
                if not days or (
                    span and span[0] == span[1] and span[0].weekday() not in days
                ):
                    raise ValueError("inconsistent day qualifier")
                pauses.add(replace(part, days=days, span=span))
    return pauses


def availability(
    *sources: str, window: Window = (None, None), inherit_start: bool = False
) -> Availability:
    try:
        sources, week, closures = weekly_schedule(*sources)
        if any(_suspended(source) for source in sources):
            return Availability(unknown=True)
        deferred = tuple(closures) if inherit_start else ()
        pauses = set() if deferred else _closure_breaks(closures, window)
    except ValueError:
        return Availability(unknown=True)
    days = ALL_DAYS
    days_specified = bool(week)
    for text in sources:
        active = False
        previous_break = False
        unrelated = False
        # Split only on labelled section boundaries. A comma followed by
        # another time range is still part of the current break.
        lines = (part for raw in text.splitlines() for part in schedule_fields(raw))
        for line in lines:
            if not line:
                continue
            if (
                previous_break
                and EXTRA_CLOCK.match(line)
                and not BREAK_CLAUSE.match(line)
            ):
                return Availability(unknown=True)
            previous_break = False
            if HOURS_LINE.match(line) or LABEL.search(line) or DAILY.match(line):
                active = True
                unrelated = False
            elif OTHER_HOURS.match(line):
                active = False
                unrelated = True
                continue
            elif not active:
                # A separate attachment can consist solely of a restriction.
                day_rule = DAYS.match(line)
                explicit_day = day_rule and (
                    weekday_clock(line)
                    or day_rule["modifier"]
                    or line[day_rule.end() :].startswith(("만", "한정", "에만"))
                    or not line[day_rule.end() :].strip(")]】")
                )
                if unrelated or not (
                    BREAK.match(line)
                    or BREAK_CLAUSE.match(line)
                    or (line.startswith("추가") and BREAK_CLAUSE.search(line))
                    or explicit_day
                    or UNCLEAR_HOURS.search(line)
                ):
                    continue
                active = True
            elif not (
                BREAK.search(line)
                or BREAK_CLAUSE.search(line)
                or DAYS.search(line)
                or UNSUPPORTED.search(line)
                or UNCLEAR_HOURS.search(line)
            ):
                active = False
                continue
            if UNSUPPORTED.search(line):
                return Availability(unknown=True)
            try:
                day_text, breaks = _breaks(DATE_NOTE.sub("", line))
            except ValueError:
                return Availability(unknown=True)
            previous_break = bool(breaks)
            pauses.update(breaks)
            if "매일" in day_text:
                days_specified = True
            for match in DAYS.finditer(day_text):
                days_specified = True
                if match["modifier"] == "포함":
                    continue
                if not match["modifier"] and re.match(
                    r"(?:접수|신청|운영)?(?:안|불|제한|하지|없|취소|쉬|휴|중단)",
                    day_text[match.end() :],
                ):
                    return Availability(unknown=True)
                allowed = weekdays(match["days"])
                days &= ALL_DAYS - allowed if match["modifier"] else allowed
    return Availability(
        days, frozenset(pauses), not days, days_specified, week, deferred
    )
