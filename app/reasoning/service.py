"""Retrieve named subjects with the same filters and KST reference date."""

import asyncio
import re
from collections.abc import Sequence
from datetime import date

from app.config import LinkingMode, RecoveryMode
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
from app.reasoning.linking import compound_evidence, link
from app.reasoning.recovery import canonical, recover, season
from app.reasoning.scope import clauses, scoped
from app.retrieval.policy import SearchRequest, plan_for
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence

ALL_FEATURES = Features()
SCHOOL_NAME = r"(?<![가-힣])([가-힣]{1,12}대(?:학교)?)(?:\(([^()]{1,24})\))?"
SCHOOL_END = r"와|과|의|에|로|[,.?!·:;]|\s|$"
SCHOOL = re.compile(SCHOOL_NAME + rf"(?={SCHOOL_END})")
SCHOOL_WITH_PARTICLES = re.compile(SCHOOL_NAME + rf"(?={SCHOOL_END}|[가는를](?=\s))")
YEAR = re.compile(r"20\d{2}(?=\s*(?:학년도|년))")
TERM = re.compile(r"[12]학기|하계|동계")


def targets(req: ReasonRequest, *, aliases: bool = False) -> list[str]:
    if req.targets:
        return req.targets
    names = [m[0][1:-1].strip() for m in QUOTED.finditer(req.question)]
    if names:
        return names
    q = req.question
    if aliases:
        q = season(q)
    if "교류" in q or (YEAR.search(q) and TERM.search(q)):
        schools = SCHOOL_WITH_PARTICLES if aliases else SCHOOL
        all_years = set(YEAR.findall(q)) if aliases else set()
        all_terms = set(TERM.findall(q)) if aliases else set()
        shared_term = next(iter(all_terms)) if len(all_terms) == 1 else ""
        year = next(iter(all_years)) if len(all_years) == 1 else ""
        term = shared_term
        offset = 0
        for match in schools.finditer(q):
            prefix = q[offset : match.start()]
            if years := YEAR.findall(prefix):
                year = years[-1]
                term = shared_term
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


def resolve(
    name: str, hits: Sequence[Evidence], aliases: bool = False
) -> Evidence | None:
    key = compact(name).casefold()
    exact = [h for h in hits if compact(h.title).casefold() == key]
    if exact:
        return exact[0] if len(exact) == 1 else None
    if aliases:
        name = canonical(name)
    terms = name.casefold().split()
    matches = [
        h
        for h in hits
        if all(
            t
            in (canonical(compact(h.title)) if aliases else compact(h.title).casefold())
            for t in terms
        )
    ]
    return matches[0] if len(matches) == 1 else None


async def supplement(
    retriever: Retriever,
    base: SearchRequest,
    today: date,
    names: Sequence[str],
    initial: Sequence[Evidence],
    aliases: bool,
) -> dict[int, Evidence]:
    """Search once per missing title without widening the caller's filters."""
    board = plan_for(base).board
    queries = [
        SearchRequest(question=title, board=board, origin=base.origin, limit=10)
        for title in dict.fromkeys(
            canonical(n) if aliases else n
            for n in names
            if resolve(n, initial, aliases) is None
        )
    ]
    results = await asyncio.gather(
        *(retriever.search(query, today=today) for query in queries)
    )
    seen = {h.analysis_id for h in initial}
    added = {}
    for batch in results:
        for hit in batch.hits:
            if (
                hit.analysis_id in seen
                or board not in (None, hit.board)
                or base.origin not in (None, hit.origin)
            ):
                continue
            added.setdefault(hit.analysis_id, hit)
    return added


async def reason(
    retriever: Retriever,
    req: ReasonRequest,
    features: Features = ALL_FEATURES,
    *,
    initial: Sequence[Evidence] | None = None,
    recovery: RecoveryMode = "off",
    linking: LinkingMode = "off",
) -> ReasonResult:
    base = SearchRequest(
        question=req.question, board=req.board, origin=req.origin, limit=req.limit
    )
    if initial is None:
        initial = (await retriever.search(base, today=req.today)).hits
    else:
        # Reused candidates must obey the same scope as a fresh search.
        board = plan_for(base).board
        initial = [
            hit
            for hit in initial
            if (board is None or hit.board == board)
            and (req.origin is None or hit.origin == req.origin)
        ]

    candidates = {h.analysis_id: h for h in initial}
    original = set(candidates)

    aliases = recovery in ("aliases", "adaptive")

    async def with_candidates(result: ReasonResult) -> ReasonResult:
        result = await recover(retriever, req, result, features, recovery)
        # Public comparison failures identify the whole comparison group.
        # Per-operand retry state is only meaningful during recovery.
        if result.operation == "compare" and result.unresolved_ids:
            result.unresolved_ids = [h.analysis_id for h in result.evidence]
        result.candidate_ids = list(candidates)
        result.added_ids = [n for n in candidates if n not in original]
        return result

    names = targets(req, aliases=aliases)
    if recovery in ("flexible", "adaptive"):
        # Without a token boundary, "1학기 한국..." contains a spurious 기한.
        req = req.model_copy(
            update={"question": re.sub(r"학기\s*(?=한)", "학기·", req.question)}
        )
    op = operation(compact(QUOTED.sub("", req.question)))
    single = op in ("date", "number")
    if linking != "off" and single:
        pieces = clauses(
            base.question,
            one_target=len(names) == 1,
            titles=[*names, *(h.title for h in initial)],
        )
        if len(pieces) > 1:
            # Run before exact-title matching: a single match cannot satisfy
            # the other clause, even when its title is quoted.
            evidence = compound_evidence(pieces, list(candidates.values()))
            return ReasonResult(
                operation=op,
                status="insufficient",
                scope="targets" if names else "retrieved",
                evidence=evidence,
                candidate_ids=list(candidates),
                unresolved_ids=[h.analysis_id for h in evidence],
                link_method=linking if evidence else None,
            )
    if not names:
        hits = list(initial)
        linked = False
        if single:
            if linking != "off":
                hits = scoped(base.question, hits)
            exact = [h for h in hits if compact(h.title) in compact(req.question)]
            if not exact and linking != "off":
                hits = await link(retriever, base.question, hits, linking)
                linked = bool(hits)
            else:
                hits = exact
        result = await with_candidates(
            compute(req, hits, named=False, missing=[], features=features)
        )
        if linked:
            result.link_method = linking
        return result
    if len(names) > MAX_TARGETS or any(
        not 2 <= len(n) <= 120 or not re.search(r"[가-힣a-zA-Z0-9]", n) for n in names
    ):
        return await with_candidates(
            ReasonResult(
                operation="unsupported", status="insufficient", scope="targets"
            )
        )

    if features.supplement:
        candidates.update(
            await supplement(retriever, base, req.today, names, initial, aliases)
        )

    pool = list(candidates.values())
    if single and linking != "off":
        pool = scoped(base.question, pool)
    chosen = {}
    missing = []
    for name in names:
        hit = resolve(name, pool, aliases)
        if hit is None or hit.analysis_id in chosen:
            missing.append(name)
        else:
            chosen[hit.analysis_id] = hit
    return await with_candidates(
        compute(
            req,
            list(chosen.values()),
            named=True,
            missing=missing,
            features=features,
        )
    )
