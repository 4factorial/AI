"""Grade saved outputs, keeping text, exact citations and role-aware citations apart."""

from dataclasses import dataclass
from typing import Literal

from .records import Item, Response
from .rules import compact, facts, hard_conflict, keywords, normalized_match

METHODS = "ABCDEFG"
SIMILARITY_THRESHOLD = 0.70


@dataclass(frozen=True)
class Decision:
    method: str
    text_ok: bool
    source_ok: bool

    @property
    def passed(self) -> bool:
        return self.text_ok and self.source_ok


def citation(
    item: Item, r: Response
) -> Literal["exact", "support", "unexpected", "missing", "over", "partial", "wrong"]:
    gold = set(item.required_ids)
    got = set(r.ids)
    if got == gold:
        return "exact"
    if not gold:
        return "unexpected"
    if not got:
        return "missing"
    if got < gold:
        return "partial"
    if gold < got:
        # Only independently listed comparisons may add supporting sources.
        # The answer must name each of those schools and keep every required citation.
        extra = got - gold
        if extra <= item.support.keys() and all(
            compact(item.support[n]).strip().replace("(", "").replace(")", "")
            in compact(r.answer).replace("_", "").replace("(", "").replace(")", "")
            for n in extra
        ):
            return "support"
        return "over"
    return "wrong"


def hybrid(
    item: Item,
    answer: str,
    *,
    normal: bool,
    lexical: bool,
    semantic: bool,
    structured: bool,
    judge: bool,
) -> bool:
    if item.support:
        return structured
    if item.kind in (
        "value",
        "number",
        "remaining",
        "clock",
        "list",
        "winner",
        "empty",
        "abstain",
        "condition",
        "eligible",
        "elig",
        "threshold",
    ):
        return structured
    if hard_conflict(item, answer):
        return False
    if item.kind == "process" and "면접 필수" in item.reference:
        return structured
    if item.kind in ("method", "process", "text"):
        return structured or (judge and semantic)
    return structured or normal or (judge and (lexical or semantic))


def evaluate(item: Item, r: Response, similarity: float, judge: bool) -> list[Decision]:
    if item.case != r.case:
        raise ValueError("Response does not belong to item")
    if not -1 <= similarity <= 1:
        raise ValueError("Invalid cosine")
    match = citation(item, r)
    if not r.valid or not r.answer.strip():
        return [Decision(m, False, match == "exact") for m in METHODS]
    b = normalized_match(item, r.answer)
    c = keywords(item, r.answer)
    d = similarity >= SIMILARITY_THRESHOLD
    e = facts(item, r.answer)
    g = hybrid(
        item, r.answer, normal=b, lexical=c, semantic=d, structured=e, judge=judge
    )
    return [
        Decision(m, ok, match == "exact" or (m == "G" and match == "support"))
        for m, ok in zip(METHODS, [r.baseline_text, b, c, d, e, judge, g], strict=True)
    ]
