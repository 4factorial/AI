"""Shared masking for Korean notice text, queries and hosted model inputs."""

import re

MASK = "[비공개]"
# Only fold one-to-one characters for matching. Preserve the original text
# (including math symbols, punctuation and whitespace) in the returned value.
_FOLD = str.maketrans(
    "０１２３４５６７８９＋（）．－‐‑‒–—−",
    "0123456789+().-------",
)
_SPACE = r"[^\S\r\n]"
_GAP = rf"{_SPACE}*(?:[.-]{_SPACE}*)?"
_MOBILE = rf"""
    (?:
        01[016789] | \(01[016789]\)
        | (?:\+82|\(\+82\)|0082|82){_GAP}
          (?:\(0\){_GAP})?(?:0?1[016789]|\(0?1[016789]\))
    )
    {_GAP}\d{{3,4}}{_GAP}\d{{4}}
"""
_EMAIL = r"(?<![a-zA-Z0-9._%+-])[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
_NATIONAL_ID = rf"\d{{6}}{_GAP}[1-8]\d{{6}}"
CONTACT = re.compile(rf"{_EMAIL}|(?<!\d)(?:{_MOBILE}|{_NATIONAL_ID})(?!\d)", re.VERBOSE)

# Four-digit entry year, followed by six digits. Support a separator after
# the year and one optional split within the suffix, not an arbitrary run
# of numbers spanning a date, time and another field.
_SEP = rf"(?:{_SPACE}*[.-]{_SPACE}*|{_SPACE}+)"
_SUFFIX = "|".join([r"\d{6}"] + [rf"\d{{{n}}}{_SEP}\d{{{6 - n}}}" for n in range(1, 6)])
_STUDENT = re.compile(rf"(?<!\d)20\d{{2}}(?:{_SEP})?(?:{_SUFFIX})(?!\d)")
_PUBLIC_ID = re.compile(
    r"(?:공지(?:사항)?\s*(?:번호|ID)|[?&]seq)\s*[:=#]?\s*$", re.IGNORECASE
)
_STUDENT_LABEL = re.compile(r"학번(?:은|이)?\s*[:=#]?\s*$")
_MONEY = re.compile(
    r"\s*(?:만|억)?원(?=$|[\s.,!?)\x22\x27\]}]|까지|이상|이하|입니다|을|의|만큼)"
)
_HOUR = re.compile(r"\s*(?:시(?=$|[\s.,!?)\x22\x27\]}]|까지|부터|에|\d)|:[0-5]\d)")
_TIMESTAMP = re.compile(
    r"20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:[01]\d|2[0-3])"
)
_PRIVATE = re.compile(
    rf"(?:{CONTACT.pattern})|(?P<student>{_STUDENT.pattern})", re.VERBOSE
)


def mask_text(text: str) -> str:
    """Mask before clipping or serializing a field. Also safe on a complete prompt."""
    folded = text.translate(_FOLD)
    pieces: list[str] = []
    pos = 0
    for match in _PRIVATE.finditer(folded):
        if match.lastgroup == "student":
            prefix = folded[max(0, match.start() - 32) : match.start()]
            # A unit must stand on its own. For example, "원합니다" and
            # "시작" are not currency and clock markers after a student ID.
            if not _STUDENT_LABEL.search(prefix) and (
                _PUBLIC_ID.search(prefix)
                or _MONEY.match(folded, match.end())
                or (_TIMESTAMP.fullmatch(match[0]) and _HOUR.match(folded, match.end()))
            ):
                continue
        pieces.extend((text[pos : match.start()], MASK))
        pos = match.end()
    pieces.append(text[pos:])
    return "".join(pieces)


def mask_texts(texts: list[str]) -> list[str]:
    """Keep order and cardinality for embedding batches and rerank candidates."""
    return [mask_text(text) for text in texts]
