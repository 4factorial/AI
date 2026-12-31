"""Select calculation subjects only from the retrieved shortlist."""

import asyncio
import re
from collections import Counter
from collections.abc import Sequence
from math import isfinite

from app.config import LinkingMode
from app.reasoning.facts import compact
from app.reasoning.recovery import canonical
from app.retrieval.service import Retriever
from app.retrieval.store import Evidence

STOP = {
    "안내",
    "모집",
    "공지",
    "신청",
    "접수",
    "마감",
    "기한",
    "기간",
    "날짜",
    "며칠",
    "언제",
    "기준",
    "관련",
    "참여자",
    "참가자",
    "학생",
    "지원",
    "센터",
    "과정",
}
LABELS = re.compile(r"참여자|참가자|모집|안내|공지사항|신청|접수|프로그램")
DIMENSIONS = (
    re.compile(r"(?<!\d)20\d\d(?!\d)"),
    re.compile(r"(?<!\d)[12]학기|하계|동계"),
    re.compile("학부생|대학원생"),
    re.compile("기초|심화"),
)
SPLIT = re.compile(r"[?？]\s*(?:또한?|그리고)?\s*|(?<!\d)[,，]")
REQUEST = re.compile(r"(?:신청|접수|지원)?(?:마감|기한)|관련해서|기준으로|며칠")
AGENCY = re.compile(r"^\s*\[([^]\n]{2,40})\]")


def normalize(text: str) -> str:
    value = canonical(compact(text))
    return re.sub(r"[^가-힣a-z0-9]", "", value)


def subject(text: str) -> str:
    cleaned = normalize(AGENCY.sub("", text))
    return LABELS.sub("", REQUEST.split(cleaned, maxsplit=1)[0])


def topic(text: str) -> str:
    value = re.sub(r"20\d\d(?:학년도|년)?", "", subject(text))
    for pattern in DIMENSIONS[1:]:
        value = pattern.sub("", value)
    return value


def compatible(question: str, title: str) -> bool:
    for pattern in DIMENSIONS:
        required = set(pattern.findall(question))
        present = set(pattern.findall(title))
        if required and present and required.isdisjoint(present):
            return False
    return True


def grams(text: str, size: int = 2) -> set[str]:
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def overlap(left: set[str], right: set[str]) -> float:
    return len(left & right) / max(1, min(len(left), len(right)))


def winner(scores: Sequence[float], minimum: float, margin: float) -> int | None:
    if not scores or not all(isfinite(s) for s in scores):
        return None
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    top = order[0]
    if scores[top] < minimum or (
        len(order) > 1 and scores[top] - scores[order[1]] < margin
    ):
        return None
    return top


def lexical(retriever: Retriever, question: str, titles: list[str]) -> list[float]:
    nouns = retriever.analyzer.nouns
    try:
        terms = nouns(question) - STOP
        return [overlap(terms, nouns(t) - STOP) for t in titles]
    except (ImportError, RuntimeError, OSError, ValueError):
        return []


def choose(
    question: str,
    hits: list[Evidence],
    mode: LinkingMode,
    keywords: list[float],
    logits: list[float],
) -> Evidence | None:
    q = normalize(question)
    titles = [normalize(h.title) for h in hits]
    subjects = [topic(h.title) for h in hits]
    parts = grams(subject(question))
    fuzzy = [overlap(parts, grams(subject(h.title))) for h in hits]
    semantic = [h.similarity if h.similarity is not None else -1.0 for h in hits]
    picks = {
        "keywords": winner(keywords, 0.50, 0.13),
        "fuzzy": winner(fuzzy, 0.45, 0.10),
        "semantic": winner(semantic, 0.50, 0.05),
        "reranker": winner(logits, -5.0, 1.0),
    }
    if mode in picks:
        idx = picks[mode]
        return hits[idx] if idx is not None else None

    # Equal topics across cohorts need a distinguishing constraint. Do not
    # break such ties using popularity, retrieval order or a model score.
    eligible = [i for i, t in enumerate(titles) if compatible(q, t)]
    if not eligible:
        return None
    agencies = [AGENCY.match(h.title) for h in hits]
    explicit = [
        i
        for i, m in enumerate(agencies)
        if m and normalize(m[1]) and normalize(m[1]) in q
    ]
    if explicit:
        eligible = [i for i in eligible if i in explicit]
    counts = Counter(subjects[i] for i in eligible)
    query_parts = grams(topic(question))
    metadata = [
        overlap(query_parts, grams(s)) if i in eligible else 0.0
        for i, s in enumerate(subjects)
    ]
    exact = winner(metadata, 0.75, 0.15)
    if mode == "metadata":
        idx = exact
    else:
        votes = Counter(i for i in picks.values() if i is not None and i in eligible)
        if exact is not None:
            votes[exact] += 1
        idx = winner([votes[i] for i in range(len(hits))], 2, 1)
        if idx is None and len(votes) <= 1:
            # Two weaker but independent model scores may agree on a paraphrase.
            dense = winner(semantic, 0.45, 0.025)
            cross = winner(logits, -7.0, 1.5)
            if dense is not None and dense in eligible and dense == cross:
                idx = dense
            elif exact is not None:
                idx = exact
            elif not votes.keys() - {picks["semantic"]}:
                idx = winner(semantic, 0.64, 0.10)
    if (
        idx is None
        or idx not in eligible
        or not subjects[idx]
        or counts[subjects[idx]] > 1
    ):
        return None
    return hits[idx]


async def link(
    retriever: Retriever, question: str, hits: list[Evidence], mode: LinkingMode
) -> list[Evidence]:
    if not hits or mode == "off" or len(topic(question)) < 2:
        return []
    # Retain separate subjects for downstream use. Never calculate a single
    # deadline for a question containing multiple independent requests.
    if mode == "adaptive":
        if re.search(r"말고|제외|빼고|아닌", question):
            return []
        pieces = [p.strip() for p in SPLIT.split(question) if p.strip()]
        if len(pieces) > 6:
            return []
        if len(pieces) > 1:
            selected = {}
            for piece in pieces:
                choice = choose(piece, hits, "metadata", [], [])
                if choice is None:
                    # Long clauses can dilute the title overlap. Keep a unique
                    # phrase as evidence only when another subject also matches.
                    phrases = grams(topic(piece), 5)
                    matches = [
                        h
                        for h in hits
                        if compatible(normalize(piece), normalize(h.title))
                        and phrases.intersection(grams(topic(h.title), 5))
                    ]
                    if len(matches) == 1:
                        choice = matches[0]
                if choice is not None:
                    selected[choice.analysis_id] = choice
            if len(selected) > 1:
                return list(selected.values())
            return []
    keywords = []
    logits = []
    if mode in ("adaptive", "keywords"):
        keywords = await asyncio.to_thread(
            lexical, retriever, question, [h.title for h in hits]
        )
    if mode in ("adaptive", "reranker"):
        logits = await retriever.link_scores(question, hits)

    choice = choose(question, hits, mode, keywords, logits)
    return [choice] if choice else []
