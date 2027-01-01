"""Restrictions on application hours, evaluated in Korean local time."""

import re
from dataclasses import dataclass
from datetime import date, time

from app.analysis.dates import (
    BREAK_LABEL,
    CLOCK,
    CLOCK_SERIES,
    DAILY,
    DAY_GROUP,
    HOURS_LINE,
    LABEL,
    OTHER_FIELD,
    OTHER_HOURS,
    clock_range,
    clock_ranges,
    schedule_line,
    weekday_clock,
)

WEEK = "월화수목금토일"
ALL_DAYS = frozenset(range(7))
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
BREAK_BEFORE = re.compile(rf"{CLOCK_SERIES}$")
BREAK_SUSPENSION = re.compile(rf"{BREAK_LABEL}[:：]?{CLOCK_SERIES}접수중단")
UNSUPPORTED = re.compile(r"공휴일|법정휴일|요일별|격주")
FIELD_BOUNDARY = re.compile(
    rf"[,/·;|–—-](?=(?:{OTHER_FIELD}|신청|접수)(?:시간|일정|일시|기간|장소|방법)[:：]?)"
)


@dataclass(frozen=True)
class Availability:
    weekdays: frozenset[int] = ALL_DAYS
    breaks: frozenset[tuple[time, time]] = frozenset()
    unknown: bool = False
    days_specified: bool = False

    def revised(self, change: "Availability") -> "Availability":
        """Carry over only the constraints a partial revision does not replace."""
        return Availability(
            weekdays=change.weekdays if change.days_specified else self.weekdays,
            breaks=change.breaks or self.breaks,
            unknown=self.unknown or change.unknown,
            days_specified=self.days_specified or change.days_specified,
        )

    def allows(self, day: date, at: time | None) -> bool | None:
        if self.unknown:
            return None
        if day.weekday() not in self.weekdays:
            return False
        if at is None:
            return None if self.breaks else True
        # Application bounds are inclusive. A break ends at the reopening time.
        return not any(start <= at < end for start, end in self.breaks)


def _days(value: str) -> frozenset[int]:
    if value == "평일":
        return frozenset(range(5))
    if value == "주말":
        return frozenset((5, 6))
    days = [WEEK.index(c) for c in value.replace("요일", "") if c in WEEK]
    if re.search("[~∼–-]", value):
        first, last = days
        return frozenset((first + i) % 7 for i in range((last - first) % 7 + 1))
    return frozenset(days)


def _break_intervals(line: str, marker: re.Match[str]) -> tuple[tuple[time, time], ...]:
    after = line[marker.end() :].lstrip(":：([")
    if not CLOCK.match(after):
        before = line[: marker.start()]
        # Require the interval immediately before the break label, not the
        # application's own hours followed by "(점심시간 제외)".
        left = before.rstrip(":：")
        match = BREAK_BEFORE.search(left)
        if not match:
            raise ValueError("unspecified break")
        after = match[0]
    slots, tail = clock_ranges(date.min, *clock_range(after, date.min))
    if any(a >= b for a, b in slots) or CLOCK.search(
        re.split(rf"[)\]]|{BREAK_LABEL}", tail, maxsplit=1)[0]
    ):
        raise ValueError("ambiguous break")
    return slots


def availability(*sources: str) -> Availability:
    days = ALL_DAYS
    days_specified = False
    pauses = set()
    for text in sources:
        active = False
        unrelated = False
        # Split only on labelled section boundaries. A comma followed by
        # another time range is still part of the current break.
        lines = (
            part
            for raw in text.splitlines()
            for part in FIELD_BOUNDARY.split(schedule_line(raw))
        )
        for line in lines:
            if not line:
                continue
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
                if unrelated or not (BREAK.match(line) or explicit_day):
                    continue
                active = True
            elif not (
                BREAK.search(line) or DAYS.search(line) or UNSUPPORTED.search(line)
            ):
                active = False
                continue
            if UNSUPPORTED.search(line):
                return Availability(unknown=True)
            day_text = DATE_NOTE.sub("", line)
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
                allowed = _days(match["days"])
                days &= ALL_DAYS - allowed if match["modifier"] else allowed
            for note in BREAK.finditer(line):
                try:
                    pauses.update(_break_intervals(line, note))
                except ValueError:
                    return Availability(unknown=True)
    return Availability(days, frozenset(pauses), not days, days_specified)
