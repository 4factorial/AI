"""Explicit constraints on a single calculation subject, before ranking."""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from app.reasoning.engine import QUOTED
from app.reasoning.facts import STAMP, compact
from app.reasoning.recovery import canonical
from app.retrieval.store import Evidence

AGENCY = re.compile(r"^\s*\[([^\]\n]{2,40})\]")
# Recognize a named organization even if it is missing from every candidate.
ORGANIZATION = re.compile(
    r"(?<![가-힣a-z0-9])([가-힣a-z0-9]{0,24}?"
    r"(?:박물관|과학관|미술관|도서관|문화원|연구원|연구소|재단|지원단|사업단|"
    r"센터|본부|행정실|교무처|학생처|교류처|지원실|지원팀|교육원|교육관|회관|진흥원|관리처|사무국))"
    r"(?=에서|주관|의|이|가|은|는|쪽|\W|$)"
)
YEAR = re.compile(r"(?<!\d)(20\d{2}|\d{2}(?=\s*(?:학년도|년|[12]\s*학기)))(?!\d)")
TERM = re.compile(r"(?<!\d)([12])\s*학기|하계|동계|여름|겨울")
ROUND = re.compile(r"(?<!\d)(?:제\s*)?(\d{1,3})\s*차(?!량|원|시|세대)")
KIND = re.compile(r"(추가|정기|수시|재)\s*모집")
# Split only at clause boundaries. A conjunction inside a program name is
# not sufficient to turn a single question into two requests.
BOUNDARY = re.compile(
    r"[?？]\s*(?:또한?|그리고)?\s*|(?<!\d)[,，]|(?<!\S)(?:그리고|또한?|및)(?=\s)"
)
ASK = re.compile(
    r"마감|기한|며칠|언제|얼마|몇\s*(?:명|시|원|분)|남았|총액|합계|기간|시한"
    r"|알려|궁금|어디|어떻게|무엇|뭐|방법|절차|접수처|장소|자격|서류|문의처"
)
FOLLOW_UP = re.compile(
    r"^(?:몇\s*(?:분|시간|일|원|명)|며칠|(?:개강|종강|신청|접수|마감)\s*(?:후|전|다음|이후|이전))"
)


# Only a short field request with no other subject can refer back to the
# same notice. Preserve the boundary when another event is named.
SAME_SUBJECT = re.compile(
    r"(?:신청|지원|접수|제출)?(?:방법|절차|경로|링크|주소|장소|서류|면접|조건|자격|대상)"
    r"(?:은|는|이|가|도|을|를)?(?:뭐야|뭔가요|어떻게돼|어떻게되나요|궁금해|알려줘|알려주세요|필수야)?[.?？!]*"
)


def _mask_titles(question: str, titles: Iterable[str]) -> str:
    """Mask literal spans while preserving the offsets used to slice the request."""
    masked = list(QUOTED.sub(lambda m: "X" * len(m[0]), question))
    # SearchRequest already normalizes Unicode. Match titles across spaces,
    # just like the exact-title branch in reason().
    offsets = [i for i, char in enumerate(question) if not char.isspace()]
    text = "".join(question[i] for i in offsets)
    for title in titles:
        key = compact(title)
        if not key:
            continue
        start = text.find(key)
        while start >= 0:
            lo = offsets[start]
            hi = offsets[start + len(key) - 1] + 1
            masked[lo:hi] = ["X"] * (hi - lo)
            start = text.find(key, start + len(key))
    return "".join(masked)


def clauses(question: str, *, one_target: bool, titles: Iterable[str]) -> list[str]:
    masked = _mask_titles(question, titles)
    parts = []
    start = 0
    for boundary in BOUNDARY.finditer(masked):
        left = masked[start : boundary.start()].strip()
        right = masked[boundary.end() :].strip()
        if not left or not right:
            continue
        if one_target and SAME_SUBJECT.fullmatch(compact(right)):
            continue
        mark = boundary[0].strip()
        if mark in (",", "，"):
            # A title or introductory phrase can precede a comma. An
            # enumeration after a question, however, can add more subjects.
            enumerating = bool(parts) and not one_target
            if not enumerating and (
                not ASK.search(left) or not ASK.search(right) or FOLLOW_UP.match(right)
            ):
                continue
        elif mark in ("?", "？"):
            if one_target and FOLLOW_UP.match(right):
                continue
        elif not ASK.search(left) and (
            mark == "및" or not re.search(r"신청|접수|문의|설명|확인|해줘", left)
        ):
            # A conjunction between two nouns is not a separate request.
            continue
        parts.append(question[start : boundary.start()].strip())
        start = boundary.end()
    parts.append(question[start:].strip())
    return parts


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


@dataclass(frozen=True)
class Scope:
    years: frozenset[int]
    terms: frozenset[str]
    rounds: frozenset[int]
    kinds: frozenset[str]

    @classmethod
    def parse(cls, text: str) -> "Scope":
        # Preserve the space in '2028 1학기' until the numbers are extracted.
        text = normalized(text)
        return cls(
            frozenset(2000 + int(y) % 100 for y in YEAR.findall(text)),
            frozenset(
                m[1] + "학기" if m[1] else canonical(m[0]) for m in TERM.finditer(text)
            ),
            frozenset(int(n) for n in ROUND.findall(text)),
            frozenset(KIND.findall(text)),
        )

    def accepts(self, title: "Scope") -> bool:
        # A yearless title can still refer to the requested publication year.
        # A specific round or recruitment type must be positively identified.
        if self.years and title.years and self.years != title.years:
            return False
        return all(
            not required or required == actual
            for required, actual in (
                (self.terms, title.terms),
                (self.rounds, title.rounds),
                (self.kinds, title.kinds),
            )
        )


def scoped(question: str, hits: list[Evidence]) -> list[Evidence]:
    q = normalized(question)
    requested = Scope.parse(STAMP.sub(" ", question))
    label = AGENCY.match(q)
    names = {compact(label[1])} if label else set(ORGANIZATION.findall(q))
    # A bracketed title also supplies organization names outside our suffixes.
    labels = [AGENCY.match(normalized(h.title)) for h in hits]
    if not names:
        names = {compact(m[1]) for m in labels if m and compact(m[1]) in compact(q)}
    result = []
    for hit, org in zip(hits, labels, strict=True):
        if not requested.accepts(Scope.parse(hit.title)):
            continue
        if names:
            named = compact(org[1]) if org else None
            # "도서관" must not match "[중앙도서관]" by suffix alone.
            # An untagged topic, e.g. "항공 박물관 견학", can also name the site.
            if label:
                if named not in names:
                    continue
            elif named not in names or len(names) != 1:
                body = normalized(AGENCY.sub("", hit.title))
                if not names.issubset(ORGANIZATION.findall(body)):
                    continue
        result.append(hit)
    return result
