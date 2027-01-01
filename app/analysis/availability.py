"""Restrictions on application hours, evaluated in Korean local time."""

import re
from dataclasses import dataclass
from datetime import date, time

from app.analysis.dates import (
    BREAK_LABEL,
    CLOCK,
    CLOCK_SPAN,
    DAILY,
    DAY_GROUP,
    HOURS_LINE,
    LABEL,
    clock_range,
    schedule_line,
)

WEEK = "월화수목금토일"
ALL_DAYS = frozenset(range(7))
DAYS = re.compile(rf"(?P<days>{DAY_GROUP})(?P<modifier>은?제외|휴무|불가|미운영|포함)?")
# Weekdays in date annotations describe the date, not the admission policy.
DATE_NOTE = re.compile(
    r"\d{1,2}(?:월|[./-])\d{1,2}(?:일|\.)?\([월화수목금토일](?:요일)?\)"
)
BREAK = re.compile(BREAK_LABEL)
BREAK_BEFORE = re.compile(rf"{CLOCK_SPAN}$")
BREAK_SUSPENSION = re.compile(rf"{BREAK_LABEL}[:：]?{CLOCK_SPAN}접수중단")
UNSUPPORTED = re.compile(r"공휴일|법정휴일|요일별|격주")
OTHER_HOURS = re.compile(r"^(?:면접|시험|상담|문의|전화|행사|교육|수업|강의)")


@dataclass(frozen=True)
class Availability:
    weekdays: frozenset[int] = ALL_DAYS
    breaks: frozenset[tuple[time, time]] = frozenset()
    unknown: bool = False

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


def _break_interval(line: str, marker: re.Match[str]) -> tuple[time, time]:
    after = line[marker.end() :].lstrip(":：([")
    if CLOCK.match(after):
        start, end, _ = clock_range(after, date.min)
    else:
        before = line[: marker.start()]
        # Require the interval immediately before the break label, not the
        # application's own hours followed by "(점심시간 제외)".
        left = before.rstrip(":：")
        match = BREAK_BEFORE.search(left)
        if not match:
            raise ValueError("unspecified break")
        start, end, _ = clock_range(match[0], date.min)
    if start >= end:
        raise ValueError("invalid break")
    return start, end


def availability(*sources: str) -> Availability:
    days = ALL_DAYS
    pauses = set()
    for text in sources:
        active = False
        unrelated = False
        for raw in text.splitlines():
            line = schedule_line(raw)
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
                # A separate attachment may contain only an exception note.
                if unrelated or not (
                    BREAK.match(line)
                    or (
                        raw.lstrip().startswith(("(", "[", "（", "【"))
                        and DAYS.match(line)
                    )
                ):
                    continue
                active = True
            elif not (
                BREAK.search(line) or DAYS.search(line) or UNSUPPORTED.search(line)
            ):
                active = False
                continue
            if UNSUPPORTED.search(line):
                return Availability(unknown=True)
            for match in DAYS.finditer(DATE_NOTE.sub("", line)):
                if match["modifier"] == "포함":
                    continue
                allowed = _days(match["days"])
                days &= ALL_DAYS - allowed if match["modifier"] else allowed
            for note in BREAK.finditer(line):
                try:
                    pauses.add(_break_interval(line, note))
                except ValueError:
                    return Availability(unknown=True)
    return Availability(days, frozenset(pauses), not days)
