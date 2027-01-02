"""Read the local predicate of an application restriction in compact Korean."""

import re
from enum import Enum, auto

PENDING_CHANGE = r"(?:(?:변경|변동|조정|연장)(?:예정|가능|될수|검토)|확정예정|미확정|미정|추후공지|추후확정)"


class Polarity(Enum):
    ASSERTED = auto()
    NEGATED = auto()
    UNCERTAIN = auto()


# The caller has already matched the restriction. In "접수하지 않습니다"
# the negative verb is the restriction itself, unlike "휴관하지 않습니다".
_PARTICLE = r"(?:일자|일|한날)?(?:은|는|이|가|을|를|도)?[:：]?[(\[【]?"
_NOT = r"(?:아닙니다|아니에요|아니다|아님|아니지만|아니며|아니나|아니라|아닌|아니므로|아니어서|아니기에|아니기때문에|아니고|아니니|아니오)"
_WITHOUT = r"(?:없이|없습니다|없음|없다)"
_NOT_VERB = r"(?:하|되|이)지(?:는)?(?:않(?:습니다|음|다|는|지만|고|으며|으므로|아서|아도|으니|기에|아)|아니합니다)"
_NEGATED = re.compile(
    rf"{_PARTICLE}(?:{_NOT}|{_WITHOUT}|{_NOT_VERB}|(?:인|한|는)것(?:은|이)?{_NOT})"
)
_DOUBLE = re.compile(rf"{_PARTICLE}(?:아닌|(?:하|되)지않는)것(?:은|이)?{_NOT}")
_POSSIBLE = re.compile(
    rf"{_PARTICLE}(?:아닐|아닙니까|아닌가|아닌지|아니냐|아니라면|아니면|아니라는|아니라고|(?:하|되)지(?:는)?않(?:을|는지)|"
    r"을수|을예정|을경우|일수|일예정|없을|여부|인가|인지|아닌듯)"
)
_QUALIFIED = re.compile(
    rf"^[.,;:/·、|()\[\]【】–—-]*(?:(?:단|다만)[,;:]?)?(?:{PENDING_CHANGE}|검토|확인중|예정|"
    r"것으로(?:보|추정|예상)|것같|단축운영|가능성|경우|지여부|수있|면|다면|\?)"
)


def read_polarity(tail: str) -> tuple[Polarity, int]:
    """Consume only an immediate modifier, never a later sentence's negation."""
    if _POSSIBLE.match(tail):
        return Polarity.UNCERTAIN, 0
    for pattern, result in ((_DOUBLE, Polarity.ASSERTED), (_NEGATED, Polarity.NEGATED)):
        if match := pattern.match(tail):
            rest = tail[match.end() :]
            if _QUALIFIED.match(rest) or rest.startswith(
                ("것은", "것이", "건", "지않")
            ):
                return Polarity.UNCERTAIN, 0
            return result, match.end()
    return Polarity.ASSERTED, 0
