"""Retry unresolved operations against evidence from the same eligible notices."""

import asyncio
import re
from collections.abc import Sequence

from app.analysis.notice import CONTACT
from app.config import RecoveryMode
from app.reasoning.context import Context, Passage, adjacent, read_context
from app.reasoning.engine import (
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


def canonical(value: str) -> str:
    value = value.casefold().replace("대학교", "대").replace("여자대", "여대")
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
    if "추천마감" in compact(question):
        pattern = r"추천\s*마감"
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
    recommendation: bool,
) -> tuple[Evidence, list[RecoverySource]]:
    parts = _parts(hit, ctx, step, req.origin)
    if not parts:
        return hit, []
    flexible = mode in ("flexible", "adaptive")
    years = mode in ("year", "adaptive")
    notes = []
    if step == "attachment":
        # Never concatenate independent files into one synthetic deadline.
        if recommendation:
            parts = [p for p in parts if "추천마감" in compact(p.body)]
        elif re.search(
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
    if step == "attachment" and not recommendation and req.origin is None:
        # Combine labelled facts, never stitch two different files together.
        parent = (
            ctx.parent
            if mode == "adaptive"
            else (hit.body if hit.origin == "notice" else "")
        )
        if parent:
            parts = [Passage("", "notice", hit.notice_url, "body", parent), *parts]
    raw = _join(parts, hit.title)
    if recommendation:
        # Keep the institution's deadline separate from the applicant's deadline.
        if compact(raw).count("추천마감") != 1:
            return hit, []
        matches = re.findall(
            r"추천\s*마감(?:일시|일)?\s*[:：]?\s*(20\d\d[./년-][^\n]{1,55})", raw
        )
        if len(matches) != 1:
            return hit, []
        raw = "신청마감: " + matches[0]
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
    recommendation: bool,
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
    if recommendation:
        steps = ["attachment"]
    original = result.evidence
    working = list(original)
    recovered = []
    for step in steps:
        hits = []
        traces = []
        for hit in working:
            ctx = contexts.get(hit.analysis_id)
            if not ctx or hit.analysis_id not in result.unresolved_ids:
                hits.append(hit)
                continue
            expanded, used = _expand(hit, ctx, step, mode, req, recommendation)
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
        if attempt.status == "partial" and set(attempt.unresolved_ids) < set(
            result.unresolved_ids
        ):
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


async def recover(
    retriever: Retriever,
    req: ReasonRequest,
    result: ReasonResult,
    features: Features,
    mode: RecoveryMode,
) -> ReasonResult:
    if mode in ("off", "aliases") or not result.evidence:
        return result
    recommendation = bool(re.search(r"추천마감", compact(req.question))) and mode in (
        "adaptive",
        "flexible",
    )
    if (
        recommendation
        and result.operation == "date"
        and len(result.evidence) == 1
        and not result.missing
    ):
        result = ReasonResult(
            operation=result.operation,
            scope=result.scope,
            status="insufficient",
            evidence=result.evidence,
            unresolved_ids=[result.evidence[0].analysis_id],
        )
    else:
        recommendation = False
    if result.status not in ("partial", "insufficient") or not result.unresolved_ids:
        return result
    contexts = {}
    async with retriever.database.repository() as repo:
        for hit in result.evidence:
            if hit.analysis_id in result.unresolved_ids:
                ctx = await read_context(repo, hit, req.origin)
                if ctx:
                    contexts[hit.analysis_id] = ctx
    return await asyncio.to_thread(
        _retry, req, result, contexts, features, mode, recommendation
    )
