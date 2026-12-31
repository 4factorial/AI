"""Retry unresolved operations against evidence from the same eligible notices."""

import asyncio
import re
from collections.abc import Sequence
from datetime import date

from app.analysis.dates import DASH, DAY, parse_window, point
from app.analysis.dates import compact as date_text
from app.analysis.notice import CONTACT
from app.config import RecoveryMode
from app.reasoning.context import Context, Passage, adjacent, read_context
from app.reasoning.engine import (
    QUOTED,
    Features,
    ReasonRequest,
    ReasonResult,
    RecoverySource,
    compute,
)
from app.reasoning.facts import compact
from app.reasoning.recovery_dates import normalize
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence

# Formal names and abbreviations used in Korean university notices.
ALIASES = {"숙명여대": "숙대", "서울과학기술대": "서울과기대", "한국항공대": "항공대"}


def season(value: str) -> str:
    return re.sub(
        "여름(?:계절)?학기|겨울(?:계절)?학기|여름|겨울",
        lambda m: "동계" if m[0].startswith("겨울") else "하계",
        value,
    )


def canonical(value: str) -> str:
    value = season(value).casefold().replace("대학교", "대").replace("여자대", "여대")
    for full, short in ALIASES.items():
        value = value.replace(full, short)
    return value


def _join(parts: Sequence[Passage], title: str) -> str:
    body = ""
    for p in parts:
        text = p.body.removeprefix(title + "\n")
        if body and len(text) >= 100 and body.endswith(text[:100]):
            body += text[100:]
        else:
            body += "\n" + text
    return body.strip()


def _parts(hit: Evidence, ctx: Context, step: str, origin: str | None) -> list[Passage]:
    if step == "adjacent":
        parts = adjacent(hit, ctx)
        return parts if len(parts) > 1 else []
    if step == "parent":
        if origin == "attachment" or not ctx.parent:
            return []
        if (
            hit.origin == "notice"
            and hit.body.removeprefix(hit.title + "\n") not in ctx.parent
        ):
            return []
        return [Passage("", "notice", hit.notice_url, "body", ctx.parent)]
    if step == "attachment":
        return [p for p in ctx.chunks if p.origin == "attachment"]
    return [p for p in ctx.chunks if p.chunk_id == hit.chunk_id]


def _source(
    hit: Evidence, step: str, part: Passage, notes: list[str], question: str
) -> RecoverySource:
    if RECOMMEND.search(question):
        pattern = RECOMMEND.pattern
    elif re.search(
        "지원금|장학금|지급액|잔여인원|남은인원|활동시간", compact(question)
    ):
        pattern = (
            r"(?:지급|지원)\s*기간|모집\s*인원|신청\s*인원|지원금|장학금|활동\s*시간"
        )
    elif re.search("개강|종강|수업|강의", question):
        pattern = r"(?:수업|강의|수학|운영|교육)\s*기간"
    else:
        pattern = r"(?:신청|지원|접수|제출)\s*(?:기간|기한|마감|대상\s*및\s*기한)"
    match = re.search(pattern, part.body) or re.search(r"20\d\d[./-]", part.body)
    offset = max(0, match.start() - 20) if match else 0
    return RecoverySource(
        analysis_id=hit.analysis_id,
        method=step,
        chunk_id=part.chunk_id or None,
        origin=part.origin,
        source_url=part.source_url,
        locator=part.locator,
        excerpt=CONTACT.sub("[비공개]", part.body[offset : offset + 220]),
        inferred_dates=notes,
    )


def _expand(
    hit: Evidence,
    ctx: Context,
    step: str,
    mode: RecoveryMode,
    req: ReasonRequest,
) -> tuple[Evidence, list[RecoverySource]]:
    parts = _parts(hit, ctx, step, req.origin)
    if not parts:
        return hit, []
    flexible = mode in ("flexible", "adaptive")
    years = mode in ("year", "adaptive")
    notes = []
    if step == "attachment":
        # Never concatenate independent files into one synthetic deadline.
        if re.search(
            "지원금|장학금|지급액|잔여인원|남은인원|활동시간", compact(req.question)
        ):
            parts = [
                p
                for p in parts
                if re.search(
                    "지급기간|지원기간|선발인원|모집인원|신청인원|지원금|장학금|활동시간",
                    compact(p.body),
                )
            ]
        elif re.search("개강|종강|수업|강의", req.question):
            parts = [
                p
                for p in parts
                if re.search("(?:강의|수업|수학|교육)기간", compact(p.body))
            ]
        else:
            parts = [
                p
                for p in parts
                if re.search("(?:신청|접수|지원)(?:기간|마감|기한)", compact(p.body))
            ]
        if len(parts) != 1:
            return hit, []
    if step == "attachment" and req.origin is None:
        # Combine labelled facts, never stitch two different files together.
        parent = (
            ctx.parent
            if mode == "adaptive"
            else (hit.body if hit.origin == "notice" else "")
        )
        if parent:
            parts = [Passage("", "notice", hit.notice_url, "body", parent), *parts]
    raw = _join(parts, hit.title)
    body, notes = normalize(
        raw, hit.title, ctx.published, years=years, flexible=flexible
    )
    if step == "chunk" and body == raw:
        return hit, []
    traces = [
        _source(
            hit,
            step,
            p,
            [n for n in notes if n.split(" → ")[0] in compact(p.body)],
            req.question,
        )
        for p in parts
    ]
    return hit.model_copy(update={"body": body}), traces


def _retry(
    req: ReasonRequest,
    result: ReasonResult,
    contexts: dict[int, Context],
    features: Features,
    mode: RecoveryMode,
    checked: list[Evidence] | None = None,
) -> ReasonResult:
    stages = {
        "adjacent": ["adjacent"],
        "parent": ["parent"],
        "year": ["chunk"],
        "flexible": ["chunk", "attachment"],
        "adaptive": ["chunk", "adjacent", "parent", "attachment"],
    }
    steps = stages[mode]
    if (
        mode == "adaptive"
        and req.origin is None
        and any(h.origin == "attachment" for h in result.evidence)
    ):
        # The host university's deadline takes precedence over the partner PDF.
        steps = ["parent", "chunk", "adjacent", "attachment"]
    original = result.evidence
    working = checked if checked is not None else list(original)
    recovered = list(result.recovery)
    for step in steps:
        hits = []
        traces = []
        for hit in working:
            ctx = contexts.get(hit.analysis_id)
            if not ctx or hit.analysis_id not in result.unresolved_ids:
                hits.append(hit)
                continue
            expanded, used = _expand(hit, ctx, step, mode, req)
            hits.append(expanded)
            traces.extend(used)
        if not traces:
            continue
        attempt = compute(
            req,
            hits,
            named=result.scope == "targets",
            missing=result.missing,
            features=features,
        )
        if attempt.status == "computed":
            attempt.evidence = original
            attempt.recovery = recovered + traces
            return attempt
        if (attempt.status == "partial" or attempt.operation == "compare") and set(
            attempt.unresolved_ids
        ) < set(result.unresolved_ids):
            pending = set(attempt.unresolved_ids)
            recovered.extend(t for t in traces if t.analysis_id not in pending)
            working = [
                prior if prior.analysis_id in pending else current
                for prior, current in zip(working, hits, strict=True)
            ]
            attempt.evidence = original
            attempt.recovery = list(recovered)
            result = attempt
    return result


RECOMMEND = re.compile(r"추천\s*(?:마감(?:일시|일)?|기한)")


def _recommendation_sources(
    hit: Evidence, ctx: Context, req: ReasonRequest
) -> list[Passage]:
    # Use the parent once, rather than counting overlapping copies as votes.
    allowed = [p for p in ctx.chunks if not req.origin or p.origin == req.origin]
    if ctx.parent and req.origin != "attachment":
        if any(
            p.origin == "notice"
            and RECOMMEND.search(p.body)
            and compact(p.body.removeprefix(hit.title + "\n"))
            not in compact(ctx.parent)
            for p in allowed
        ):
            return []
        allowed = [p for p in allowed if p.origin != "notice"]
        allowed.append(Passage("", "notice", hit.notice_url, "body", ctx.parent))
    return [p for p in allowed if RECOMMEND.search(p.body)]


def _recommendation_body(
    hit: Evidence, ctx: Context, req: ReasonRequest, mode: RecoveryMode
) -> tuple[str, list[RecoverySource]]:
    sources = _recommendation_sources(hit, ctx, req)
    if not sources:
        return "", []
    # A table may repeat the same date as the body. Require consensus across
    # every labelled value, including time precision, before using the date.
    values = set()
    traces = []
    for source in sources:
        found = False
        notes = []
        for raw in RECOMMEND.split(source.body)[1:]:
            raw = raw.strip(" :：")
            if re.match(r"(?:이후|이전|엄수|준수)", raw):
                continue
            raw = re.split(
                r"(?:신청|접수|등록|지원|수업|강의)\s*(?:마감|기한|기간|일정)", raw, 1
            )[0]
            value, inferred = normalize(
                "신청마감:" + raw,
                hit.title,
                ctx.published,
                years=mode == "adaptive",
                flexible=True,
            )
            field = date_text(value.split(":", 1)[1])
            if not re.match(r"20\d{2}[./년-]", field):
                return "", []
            try:
                posted = date(int(field[:4]), 1, 1)
                first, tail = point(field, posted)
                _, end = parse_window("마감", field, posted)
            except ValueError:
                return "", []
            if end is None or (
                end == first
                and (
                    DAY.match(tail.lstrip(".,/또는및"))
                    or re.match("미정|변경예정", tail)
                    or (
                        DASH.match(tail)
                        and not re.match(
                            r"(?:오전|오후|\d)", DASH.sub("", tail, count=1)
                        )
                    )
                )
            ):
                return "", []
            values.add(end)
            if len(values) > 1:
                return "", []
            found = True
            notes.extend(inferred)
        if found:
            method = (
                "attachment"
                if source.origin == "attachment"
                else "parent"
                if not source.chunk_id
                else "chunk"
            )
            traces.append(_source(hit, method, source, notes, req.question))
    if not values:
        return "", []
    end = values.pop()
    return "신청마감: " + end.at.strftime(
        "%Y-%m-%d %H:%M:%S" if end.timed else "%Y-%m-%d"
    ), traces


def _recommendations(
    req: ReasonRequest,
    result: ReasonResult,
    contexts: dict[int, Context],
    features: Features,
    mode: RecoveryMode,
) -> ReasonResult:
    # Use a closed set of role-specific facts: no applicant deadline may fill
    # an unknown recommendation, including in comparisons and partial lists.
    hits = []
    traces = []
    for hit in result.evidence:
        body = ""
        ctx = contexts.get(hit.analysis_id)
        if ctx:
            body, used = _recommendation_body(hit, ctx, req, mode)
            traces.extend(used)
        hits.append(hit.model_copy(update={"body": body}))
    attempt = compute(
        req.model_copy(update={"question": RECOMMEND.sub("추천마감", req.question)}),
        hits,
        named=result.scope == "targets",
        missing=result.missing,
        features=features,
        list_facts={h.analysis_id: h for h in result.evidence},
    )
    attempt.evidence = result.evidence
    attempt.recovery = traces
    return attempt


async def recover(
    retriever: Retriever,
    req: ReasonRequest,
    result: ReasonResult,
    features: Features,
    mode: RecoveryMode,
) -> ReasonResult:
    if not result.evidence or result.status == "unsupported":
        return result
    question = QUOTED.sub("", req.question)
    recommendation = bool(RECOMMEND.search(question))
    if recommendation and re.search(r"(?:신청|지원|접수)\s*(?:기한|마감)", question):
        return ReasonResult(
            operation=result.operation,
            scope=result.scope,
            status="insufficient",
            evidence=result.evidence,
            missing=result.missing,
            unresolved_ids=[h.analysis_id for h in result.evidence],
        )
    if recommendation and mode not in ("adaptive", "flexible"):
        # Disabled modes can use the retrieved chunk only.
        contexts = {
            h.analysis_id: Context(
                None,
                "",
                [Passage(h.chunk_id, h.origin, h.source_url, h.locator, h.body)],
            )
            for h in result.evidence
        }
        attempt = _recommendations(req, result, contexts, features, mode)
        attempt.recovery = []
        return attempt
    if mode in ("off", "aliases"):
        return result
    if recommendation:
        pending = {h.analysis_id for h in result.evidence}
    else:
        pending = set(result.unresolved_ids)
    # A partner attachment may have its own application date. For host
    # deadlines explicitly requested without an origin filter, check the notice.
    prefer_parent = (
        mode == "adaptive"
        and req.origin is None
        and re.search(r"(?:신청|지원|접수)\s*(?:기한|마감)", question)
    )
    if prefer_parent:
        pending.update(
            h.analysis_id for h in result.evidence if h.origin == "attachment"
        )
    if not pending:
        return result
    contexts = {}
    async with retriever.database.repository() as repo:
        for hit in result.evidence:
            if hit.analysis_id in pending:
                ctx = await read_context(repo, hit, req.origin)
                if ctx:
                    contexts[hit.analysis_id] = ctx
    if recommendation:
        return await asyncio.to_thread(
            _recommendations, req, result, contexts, features, mode
        )
    if prefer_parent:
        checked = []
        traces = []
        for hit in result.evidence:
            if hit.origin == "attachment" and hit.analysis_id in contexts:
                parent, used = _expand(
                    hit, contexts[hit.analysis_id], "parent", mode, req
                )
                if used and re.search(
                    r"(신청|지원|접수)(마감|기한|기간)", compact(parent.body)
                ):
                    traces.extend(used)
                    hit = parent
            checked.append(hit)
        if traces:
            attempt = compute(
                req,
                checked,
                named=result.scope == "targets",
                missing=result.missing,
                features=features,
            )
            attempt.evidence = result.evidence
            attempt.recovery = traces
            if attempt.status == "computed" or result.status == "computed":
                return attempt
            # Keep corrected host dates while other notices still need recovery.
            return await asyncio.to_thread(
                _retry, req, attempt, contexts, features, mode, checked
            )
    return await asyncio.to_thread(_retry, req, result, contexts, features, mode)
