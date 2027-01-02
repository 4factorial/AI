"""Resolve versions before deciding whether each recruitment is open in KST."""

import asyncio
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from itertools import groupby

from app.analysis.availability import SUSPENSION, Availability, availability
from app.analysis.dates import (
    CLOCK_SERIES,
    EMPTY,
    HOURS_LABEL,
    KST,
    Point,
    Window,
    application_window,
    weekly_bounds,
    weekly_schedule,
    with_labelled_hours,
    without_event_updates,
)
from app.analysis.dates import resolve as resolve_points
from app.analysis.notice import fields
from app.privacy import mask_text
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain, compact
from app.reasoning.list_query import ListQuery, parse_list
from app.retrieval.catalog import Listing, catalog
from app.retrieval.service import Retriever
from app.schemas import RagResult

# A pure clock correction may reuse an earlier period. Do not infer a
# date from a partial, malformed or explicitly unsettled new schedule.
CLOCK_UPDATE = re.compile(rf"{HOURS_LABEL}[:：]?{CLOCK_SERIES}")
REVISION = re.compile(
    r"(?:접수|모집|신청)?(?:기간|기한|마감일)?(?:연장|정정|수정|변경|취소|철회|조기마감)"
)
CANCEL = re.compile(r"취소|철회|조기마감|모집중단|접수종료")
# Strip the notice noun only when it belongs to a change label. The rest
# of the title, including year, host, and round, is still required to match.
CHANGE_LABEL = re.compile(
    rf"(?:{REVISION.pattern}|{CANCEL.pattern})(?:안내|공지|공고|알림)?"
)
WITHDRAWAL = re.compile(
    r"(?:참가|수강|참여)?신청(?:을|의)?취소"
    r"(?=(?:방법|절차|기한|기간|버튼|메뉴|가능|불가|시에는|하려|하고자|"
    r"(?:를)?원하|(?:및|또는)(?:변경|수정)|(?:는|는요|할수).{0,16}(?:마이페이지|포털|직접|문의|가능|불가)))"
)
STOP = re.compile(
    r"(?:모집|접수)(?:을|를)?(?:취소합니다|철회합니다|조기마감되었습니다)"
)
PENDING = re.compile(
    r"(?:모집|신청|접수)(?:기간|일정|마감)?(?:이|가|을|를)?(?:잠정)?(?:연기|취소|추후공지)"
)
BENEFIT = re.compile(
    r"선착순\d+명(?:에게)?(?:음료|커피|모바일)?(?:쿠폰|기프티콘|경품)(?:증정|제공|지급)"
)
LIMIT = re.compile(r"선착순|예산소진|조기종료|조기마감|변경예정")
OTHER = re.compile(
    r"결과발표|선발결과|선정결과|수상자|수상작발표|시상식|참관자|합격자|심사결과"
)
CAMPUS = re.compile(
    r"한국항공대(?:학교)?(?:에서|주최|주관)|(?:주최|주관)[:：|]?(?:본교|한국항공대|KAU)|"
    r"본교(?:에서|가|주최|주관)|^(?:20\d{2}(?:년도?)?)?(?:교내(?!외)|학내|KAU)|\dKAU|"
    r"(?:미래교육혁신원|교수학습센터|학생지원팀|국제교류팀)(?:에서는|에서|주최|주관)"
)
OUTSIDE = re.compile(
    r"교외|외부기관|타기관|외부공모|(?:주최|주관)[:：|](?!한국항공대|본교|KAU)"
)


@dataclass(frozen=True)
class Version:
    posted: date
    title: str = field(compare=False)
    source: int | None = field(compare=False)
    revised: bool
    cancelled: bool
    campus: bool | None
    start: Point | None
    end: Point | None
    method: str | None
    invalid: bool
    until_only: bool
    hours: Availability
    clock_only: Point | None


def _schedule(
    text: str, attachment: str, title: str, posted: date
) -> tuple[Window, str]:
    """Keep a daily schedule from either source, never join conflicting intervals."""
    if posted == date.min:
        return EMPTY, ""
    try:
        (text, attachment), week, _ = weekly_schedule(text, attachment)
    except ValueError:
        return EMPTY, ""
    windows = []
    for part in (text, attachment):
        if not part:
            continue
        parsed = application_window(part, posted, strict=True)
        if parsed == EMPTY:
            return EMPTY, ""
        if parsed:
            windows.append((parsed, compact(part)))
    if not windows:
        windows.append(
            (application_window(title, posted, strict=True) or EMPTY, compact(title))
        )
    try:
        start = resolve_points({a for (a, _), _ in windows if a})
        end = resolve_points({b for (_, b), _ in windows if b})
        # Even a source with only one date can supply the clock for both.
        for part in (text, attachment):
            start, end = with_labelled_hours((start, end), part)
        start, end = weekly_bounds((start, end), week)
    except ValueError:
        return EMPTY, ""
    return (start, end), " ".join(part for _, part in windows)


def extract(row: Listing, query: ListQuery) -> tuple[tuple[str, str], Version] | None:
    title = compact(row.title)
    if OTHER.search(title):
        return None
    try:
        posted = date.fromisoformat(
            (row.published or "").strip().replace(".", "-").rstrip("-")
        )
    except ValueError:
        posted = date.min
    if posted > query.day:
        return None
    heading = WITHDRAWAL.sub("", title)
    revised = bool(CHANGE_LABEL.search(heading))
    key = re.sub(r"[^가-힣a-z0-9]", "", CHANGE_LABEL.sub("", heading).lower())
    key = re.sub(r"(?:참가자|참여자)?(?:모집|공고|공지|안내)+$", "", key)
    text, attachment = row.body or "", row.attachment or ""
    # Check restrictions independently, even if another source supplied dates.
    # A field at the end of one source must not consume the next source.
    descriptions = [compact(part) for part in (text, attachment) if part]
    sources = [heading, *(WITHDRAWAL.sub("", x) for x in descriptions)]
    campus = None
    if any(OUTSIDE.search(x) for x in sources):
        campus = False
    elif (
        CAMPUS.search(title)
        or re.search(r"교내(?!외)|학내", title)
        or any(CAMPUS.search(x[:800]) for x in descriptions)
    ):
        campus = True
    cancelled = bool(CANCEL.search(heading) or any(STOP.search(x) for x in sources))
    # A timed pause does not cancel the rest of the application window.
    pending_change = SUSPENSION.search(heading) or any(
        PENDING.search(x) for x in sources
    )
    limited = any(
        LIMIT.search(without_event_updates(BENEFIT.sub("", x))) for x in sources
    )
    (start, end), period = _schedule(text, attachment, row.title, posted)
    hours = availability(
        text, attachment, window=(start, end), inherit_start=revised and start is None
    )
    until_only = bool(
        not start
        and not revised
        and re.search(r"(?:신청|접수|모집|지원|설문|조사)기간[:：]?[~∼～]\d", period)
        and re.search(
            r"모집|참여안내|참여부탁|신청방법|제출방법|참여방법", title + period
        )
        and not re.search(r"신청예정|접수예정|개시예정|부터접수|부터신청", period)
    )
    # Without a new start date, parse the wall clock independently. The
    # anchor used for a clock-only correction must never become its deadline.
    clock_only = None
    pure_clock = (
        revised
        and not start
        and not end
        and bool(descriptions)
        and all(CLOCK_UPDATE.fullmatch(part) for part in descriptions)
    )
    if pure_clock or (
        end and not start and not hours.weekly and (until_only or revised)
    ):
        anchor = end or Point(datetime.combine(posted, time.min, KST), False)
        limit = Point(anchor.at, False)
        try:
            for part in (text, attachment):
                limit, anchor = with_labelled_hours((limit, anchor), part)
            if limit.daily_close is not None:
                clock_only = limit
                if not pure_clock:
                    end = anchor
        except ValueError:
            end = None
    invalid = (
        posted == date.min
        or bool(pending_change)
        or row.truncated
        or row.body is None
        or not row.analysis_id
        or row.analysis_id < 1
        or (not end and not clock_only)
        or limited
    )
    method = None
    if query.method:
        method = fields(text).get("method") or fields(attachment).get("method")
    return (row.board, key), Version(
        posted,
        row.title,
        row.analysis_id,
        revised,
        cancelled,
        campus,
        start,
        end,
        method,
        invalid,
        until_only,
        hours,
        clock_only,
    )


def batch(rows: list[Listing], query: ListQuery):
    return [item for r in rows if (item := extract(r, query)) is not None]


@dataclass(frozen=True)
class Match:
    title: str
    end: Point
    method: str | None
    ids: tuple[int, ...]
    until_only: bool


def resolve(versions: list[Version], query: ListQuery) -> Match | None:
    """Keep only the operative revision. Never fall back to a superseded closing."""
    if not versions or any(v.posted == date.min for v in versions):
        raise Uncertain
    start = end = campus = method = None
    until_only = False
    sources = []
    clock = None
    rule = Availability()
    ambiguous = False

    # Same-day originals precede explicitly marked changes. Ignore conflicting
    # changes without a publication time rather than ordering them by source ID.
    def order(v: Version):
        return (v.posted, v.revised)

    for _, group in groupby(sorted(versions, key=order), key=order):
        choices = list(group)
        v = choices[0]
        same = all(w == v for w in choices)
        if not same or (not v.revised and sources and (v.start, v.end) != (start, end)):
            ambiguous = True
        if v.revised and v.start and v.end:
            ambiguous = not same
        if v.invalid and not v.cancelled:
            ambiguous = True
        if v.cancelled and same:
            start = end = campus = method = None
            clock = None
            rule = Availability()
            until_only = False
            sources = []
            continue
        if not v.revised or (
            v.start
            and (not query.campus or v.campus is not None)
            and (not query.method or v.method)
        ):
            sources = []
        if not v.revised or v.start:
            start = v.start
            clock = v.clock_only or v.start
            rule = v.hours
            until_only = v.until_only
        else:
            # Replace both the daily filter and the absolute opening bound.
            # The correction's posting date is never the start of the period.
            if v.hours.weekly:
                clock = None
                if start:
                    start, _ = weekly_bounds(
                        (Point(start.at, False), None), v.hours.weekly
                    )
            elif v.clock_only:
                clock = v.clock_only
                if start:
                    start = replace(
                        clock,
                        at=datetime.combine(start.at.date(), clock.at.time(), KST),
                    )
            rule = rule.revised(
                v.hours,
                replaces_clock=v.clock_only is not None,
                window=(start, v.end or end),
            )
        if v.end is not None:
            end = v.end
        elif v.clock_only and v.clock_only.daily_close is not None and end:
            # The date is inherited only when both the old date and the
            # replacement wall clock are known. Never extend a date by guess.
            end = Point(
                datetime.combine(end.at.date(), v.clock_only.daily_close, KST), True
            )
        else:
            ambiguous = True
        campus = v.campus if v.campus is not None or not v.revised else campus
        method = v.method or (method if v.revised else None)
        if v.source:
            sources.append(v.source)
    if v.cancelled and not ambiguous:
        return None
    if ambiguous or v.invalid or not end or not sources:
        raise Uncertain
    if query.campus and campus is False:
        return None
    day = query.day
    if day > end.at.date() or (start and day < start.at.date()):
        return None
    if (
        (not start and not until_only)
        or (query.campus and not campus)
        or (start and start.at > end.at)
    ):
        raise Uncertain
    allowed = rule.allows(day, query.at)
    if allowed is None:
        raise Uncertain
    if not allowed:
        return None
    for mark in (start, end):
        if mark and day == mark.at.date() and (not mark.timed or query.at is None):
            raise Uncertain
    if clock:
        within = clock.within_hours(query.at)
        if within is None:
            raise Uncertain
        if not within:
            return None
    if query.at:
        now = datetime.combine(day, query.at, KST)
        if (start and now < start.at) or now > end.at:
            return None
    return Match(v.title, end, method, tuple(sources), until_only)


def render(items: list[Match], unknown: int, query: ListQuery) -> RagResult:
    stamp = query.day.isoformat()
    if query.at:
        stamp += query.at.strftime(" %H:%M:%S" if query.at.second else " %H:%M")
    lines = [f"{stamp} 한국 시각 기준, 접수 기간을 확인한 공지입니다."]
    ids = []
    for item in sorted(items, key=lambda m: (m.end.at, m.title, m.ids)):
        title = mask_text(" ".join(item.title.split()))
        deadline = item.end.at.strftime(
            "%Y-%m-%d %H:%M" if item.end.timed else "%Y-%m-%d (시각 미기재)"
        )
        if item.end.timed and item.end.at.second:
            deadline += item.end.at.strftime(":%S")
        line = f"- {title} · 마감 {deadline}"
        if item.until_only:
            line += " (시작일 미기재)"
        if query.method:
            line += " · 신청 방법 " + (item.method or "원문 확인 필요")
        lines.append(line)
        ids.extend(item.ids)
    if not items:
        lines = [f"{stamp} 한국 시각 기준, 접수 중으로 확인된 공지가 없습니다."]
    if unknown:
        lines.append(f"조건을 확정할 수 없는 후보 {unknown}건은 제외했습니다.")
    return RagResult(answer="\n".join(lines), notice_ids=list(dict.fromkeys(ids)))


async def answer_list(retriever: Retriever, req: ReasonRequest) -> RagResult | None:
    try:
        query = parse_list(req)
    except Uncertain:
        return RagResult(
            answer="게시판과 기준 날짜·시각을 하나씩 확인해 주세요.", notice_ids=[]
        )
    if not query:
        return None
    groups = defaultdict(list)
    async with retriever.database.repository() as repo:
        async for rows in catalog(repo, query.board, query.topics):
            for key, version in await asyncio.to_thread(batch, rows, query):
                groups[key].append(version)
    items = []
    unknown = 0
    for versions in groups.values():
        try:
            if item := resolve(versions, query):
                items.append(item)
        except Uncertain:
            unknown += 1
    return render(items, unknown, query)
