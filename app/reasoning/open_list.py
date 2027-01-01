"""Resolve versions before deciding whether each recruitment is open in KST."""

import asyncio
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import groupby

from app.analysis.dates import KST, Point, application_window
from app.analysis.notice import CONTACT, fields
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain, compact
from app.reasoning.list_query import ListQuery, parse_list
from app.retrieval.catalog import Listing, catalog
from app.retrieval.service import Retriever
from app.schemas import RagResult

REVISION = re.compile(
    r"(?:접수|모집|신청)?(?:기간|기한|마감일)?(?:연장|정정|수정|변경|취소|철회|조기마감)"
)
CANCEL = re.compile(r"취소|철회|조기마감|모집중단|접수종료")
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
    revised = bool(REVISION.search(title) or CANCEL.search(title))
    # Do not fuzzy-merge different departments, rounds, years or boards.
    key = re.sub(r"[^가-힣a-z0-9]", "", CANCEL.sub("", REVISION.sub("", title)).lower())
    key = re.sub(r"(?:참가자|참여자)?(?:모집|공고|안내)+$", "", key)
    text = row.body or ""
    description = compact(text or row.attachment or "")
    label = title + " " + description[:800]
    campus = None
    if OUTSIDE.search(title) or OUTSIDE.search(description):
        campus = False
    elif CAMPUS.search(label) or re.search(r"(?:교내(?!외)|학내)", title):
        campus = True
    cancelled = bool(
        CANCEL.search(title)
        or re.search(
            r"(?:모집|접수)(?:을|를)?(?:취소합니다|철회합니다|조기마감되었습니다)",
            compact(text),
        )
    )
    window = None
    period = ""
    for part in (text, row.attachment, row.title):
        if part and posted != date.min:
            window = application_window(part, posted, strict=True)
            if window is not None:
                period = compact(part)
                break
    start, end = window or (None, None)
    # An explicit postponement without a replacement must not reuse the old date.
    pending_change = re.search(
        r"(?:모집|신청|접수)(?:기간|일정|마감)?(?:이|가|을|를)?(?:잠정)?(?:연기|중단|취소|추후공지)",
        description,
    )
    # A benefit for early respondents does not limit enrollment.
    limits = re.sub(
        r"선착순\d+명(?:에게)?(?:음료|커피|모바일)?(?:쿠폰|기프티콘|경품)(?:증정|제공|지급)",
        "",
        description + title,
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
    invalid = (
        posted == date.min
        or bool(pending_change)
        or row.body is None
        or not row.analysis_id
        or row.analysis_id < 1
        or not end
        or bool(
            re.search(
                r"선착순|예산소진|조기종료|조기마감|변경예정",
                limits,
            )
        )
    )
    method = (
        fields(text or row.attachment or "").get("method") if query.method else None
    )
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
            until_only = v.until_only
        start = v.start or (start if v.revised else None)
        end = v.end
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
    for mark in (start, end):
        if mark and day == mark.at.date() and (not mark.timed or query.at is None):
            raise Uncertain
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
        title = CONTACT.sub("[비공개]", " ".join(item.title.split()))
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
