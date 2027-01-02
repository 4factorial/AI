"""Calendar qualifiers on a notice's exceptions, independent of query time."""

import re
from dataclasses import dataclass
from datetime import date

from app.analysis.restrictions import RestrictionKind

# Do not match the minutes and hour on either side of a clock separator.
_DAY = (
    r"(?:\d{4}(?:년|[./-]))?\d{1,2}(?:월|[./-])\d{1,2}(?!\d|:\d{2}(?!:))"
    r"(?:일|\.)?(?:\([월화수목금토일](?:요일)?\))?"
)
_RANGE = r"[~∼～–—-]"
_CONNECTOR = r"(?:[,·、/;](?:그리고|및)?|그리고|및|와|과)"
_DATE_SET = rf"{_DAY}(?:(?:{_CONNECTOR}|{_RANGE}){_DAY})*"
ALTERNATIVE_DATES = re.compile(rf"{_DAY}(?:또는|혹은|아니면|내지|중){_DAY}")
CALENDAR = re.compile(rf"(?<!\d)(?<!\d:){_DATE_SET}")
_DAY_TOKEN = re.compile(_DAY)


@dataclass(frozen=True)
class ClosureRule:
    """An exception to the opening schedule, scoped by dates and/or weekdays."""

    dates: str | None
    hours: str | None  # None denotes an explicit all-day closure.
    weekdays: frozenset[int] | None = None
    kind: RestrictionKind = RestrictionKind.CLOSURE
    added: bool = False


def _resolve_day(token: str, start: date | None, end: date | None) -> date:
    numbers = [int(n) for n in re.findall(r"\d+", token)]
    if len(numbers) == 3:
        result = date(*numbers)
    else:
        if not start or not end or end.year - start.year > 1:
            raise ValueError("no unique application year")
        possible = []
        for year in range(start.year, end.year + 1):
            try:
                candidate = date(year, *numbers)
            except ValueError:  # Feb 29 may exist in only one candidate year.
                continue
            if start <= candidate <= end:
                possible.append(candidate)
        if len(possible) != 1:
            raise ValueError("ambiguous closure date")
        result = possible[0]
    if (
        "(" in token
        and token.partition("(")[2][0] != "월화수목금토일"[result.weekday()]
    ):
        raise ValueError("closure weekday disagrees with date")
    return result


def date_spans(
    dates: str, start: date | None, end: date | None
) -> list[tuple[date, date]]:
    """Resolve a list or an inclusive range without expanding it into days."""
    spans = []
    last = 0
    for token in _DAY_TOKEN.finditer(dates):
        day = _resolve_day(token[0], start, end)
        if re.fullmatch(_RANGE, dates[last : token.start()]):
            first, previous = spans.pop()
            if first != previous or first > day:
                raise ValueError("ambiguous closure range")
            spans.append((first, day))
        else:
            spans.append((day, day))
        last = token.end()
    return spans
