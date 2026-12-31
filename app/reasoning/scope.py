"""Explicit constraints on a single calculation subject, before ranking."""

import re
import unicodedata
from dataclasses import dataclass

from app.reasoning.facts import compact
from app.reasoning.recovery import canonical
from app.retrieval.store import Evidence

AGENCY = re.compile(r"^\s*\[([^\]\n]{2,40})\]")
# Recognize a named organization even if it is missing from every candidate.
ORGANIZATION = re.compile(
    r"(?<![가-힣a-z0-9])([가-힣a-z0-9]{0,24}?"
    r"(?:박물관|과학관|미술관|도서관|문화원|연구원|연구소|재단|지원단|사업단|"
    r"센터|본부|행정실|교무처|학생처|교류처|지원실|지원팀|교육원|교육관|회관|진흥원|관리처|사무국))"
    r"(?=에서|주관|에서의|의|이|가|은|는|쪽|\W|$)"
)
YEAR = re.compile(r"(?<!\d)(20\d{2}|\d{2}(?=\s*(?:학년도|년|[12]\s*학기)))(?!\d)")
TERM = re.compile(r"(?<!\d)([12])\s*학기|하계|동계|여름|겨울")
ROUND = re.compile(r"(?<!\d)(?:제\s*)?(\d{1,3})\s*차(?!량|원|시|세대)")
KIND = re.compile(r"(추가|정기|수시|재)\s*모집")
# Split only at clause boundaries. A conjunction inside a program name is
# not sufficient to turn a single question into two requests.
JOIN = re.compile(r"(?<!\S)(?:그리고|또한?|및)(?=\s)")
ASK = re.compile(
    r"마감|기한|며칠|언제|얼마|몇\s*(?:명|시|원|분)|남았|총액|합계|기간|신청|접수"
)
PUNCT = re.compile(r"[?？]\s*(?:또한?|그리고)?\s*|(?<!\d)[,，]")


FOLLOW_UP = re.compile(
    r"^(?:몇\s*(?:분|시간|일|원|명)|며칠|(?:개강|종강|신청|접수|마감)\s*(?:후|전|다음|이후|이전))"
)


def clauses(question: str, *, one_target: bool) -> list[str]:
    parts = []
    for piece in PUNCT.split(question):
        start = 0
        for m in JOIN.finditer(piece):
            left = piece[start : m.start()].strip()
            if ASK.search(left) and piece[m.end() :].strip():
                parts.append(left)
                start = m.end()
        if tail := piece[start:].strip():
            parts.append(tail)
    # A second sentence can clarify the unit or timing of the same request.
    if (
        one_target
        and len(parts) == 2
        and FOLLOW_UP.match(parts[1])
        and not JOIN.search(question)
    ):
        return [question]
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
    requested = Scope.parse(q)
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
