"""Retrieve named subjects with the same filters and KST reference date."""

import asyncio
import re
from collections.abc import Sequence

from app.reasoning.engine import (
    MAX_TARGETS,
    QUOTED,
    Features,
    ReasonRequest,
    ReasonResult,
    compute,
    operation,
)
from app.reasoning.facts import compact
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence

ALL_FEATURES = Features()
SCHOOL = re.compile(
    r"(?<![가-힣])([가-힣]{1,12}대(?:학교)?)(?:\(([^()]{1,24})\))?(?=와|과|의|에|로|[,.?!·:;]|\s|$)"
)
YEAR = re.compile(r"20\d{2}(?=\s*(?:학년도|년))")
TERM = re.compile(r"[12]학기|하계|동계")


def targets(req: ReasonRequest) -> list[str]:
    if req.targets:
        return req.targets
    names = [m[0][1:-1].strip() for m in QUOTED.finditer(req.question)]
    if names:
        return names
    q = req.question
    if "교류" in q or (YEAR.search(q) and TERM.search(q)):
        year = term = ""
        offset = 0
        for match in SCHOOL.finditer(q):
            prefix = q[offset : match.start()]
            if years := YEAR.findall(prefix):
                year = years[-1]
                term = ""
            if terms := TERM.findall(prefix):
                term = terms[-1]
            school, track = match.groups()
            names.append(" ".join(filter(None, [year, term, school, track])))
            offset = match.end()
    if not names and operation(compact(q)) == "compare":
        # Plain "A와 B 중 ..." is accepted only when both titles resolve.
        pair = re.fullmatch(r"(.{2,80}?)(?:와|과|랑| 및) (.{2,80}?) 중 .+", q)
        if pair:
            names = list(pair.groups())
    return names


def resolve(name: str, hits: Sequence[Evidence]) -> Evidence | None:
    key = compact(name).casefold()
    exact = [h for h in hits if compact(h.title).casefold() == key]
    if exact:
        return exact[0] if len(exact) == 1 else None
    terms = name.casefold().split()
    matches = [h for h in hits if all(t in compact(h.title).casefold() for t in terms)]
    return matches[0] if len(matches) == 1 else None


async def reason(
    retriever: Retriever,
    req: ReasonRequest,
    features: Features = ALL_FEATURES,
    *,
    initial: Sequence[Evidence] | None = None,
) -> ReasonResult:
    base = SearchRequest(
        question=req.question, board=req.board, origin=req.origin, limit=req.limit
    )
    if initial is None:
        initial = (await retriever.search(base, today=req.today)).hits

    def with_candidates(result: ReasonResult) -> ReasonResult:
        result.candidate_ids = [h.analysis_id for h in initial] + result.added_ids
        return result

    names = targets(req)
    if not names:
        hits = list(initial)
        if operation(compact(req.question)) in ("date", "number"):
            # Avoid computing with an unrelated top hit for an ambiguous question.
            hits = [h for h in hits if compact(h.title) in compact(req.question)]
        return with_candidates(
            compute(req, hits, named=False, missing=[], added=[], features=features)
        )
    if len(names) > MAX_TARGETS or any(
        not 2 <= len(n) <= 120 or not re.search(r"[가-힣a-zA-Z0-9]", n) for n in names
    ):
        return with_candidates(
            ReasonResult(
                operation="unsupported", status="insufficient", scope="targets"
            )
        )

    candidates = {h.analysis_id: h for h in initial}
    if features.supplement:
        queries = [
            SearchRequest(
                question=n, board=plan_for(base).board, origin=base.origin, limit=10
            )
            for n in dict.fromkeys(names)
            if resolve(n, initial) is None
        ]
        results = await asyncio.gather(
            *(retriever.search(query, today=req.today) for query in queries)
        )
        for result in results:
            for hit in result.hits:
                candidates.setdefault(hit.analysis_id, hit)

    chosen = {}
    missing = []
    for name in names:
        hit = resolve(name, list(candidates.values()))
        if hit is None or hit.analysis_id in chosen:
            missing.append(name)
        else:
            chosen[hit.analysis_id] = hit
    old = {h.analysis_id for h in initial}
    return with_candidates(
        compute(
            req,
            list(chosen.values()),
            named=True,
            missing=missing,
            added=[n for n in chosen if n not in old],
            features=features,
        )
    )
