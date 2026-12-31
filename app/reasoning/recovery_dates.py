"""Recover labelled schedule dates only when the publication context supports them."""

import re
import unicodedata
from datetime import date

from app.analysis.dates import DAY

LABEL = re.compile(
    r"(?<!수강)(?<!취소)(?<!환불)(?:신청대상및기한|(?:신청|지원|접수|제출|등록|모집)(?:기한|마감일시|마감일|마감|기간|시작일|종료일)|(?:수업|강의|수학|교육|운영)기간)[:：-]?"
)
WEEKDAY = "월화수목금토일"


def infer_year(raw: str, posted: str | None, title: str) -> int | None:
    """Require a unique plausible year; never use today's year."""
    m = DAY.fullmatch(raw)
    if not m or m["year"] or not posted:
        return None
    try:
        published = date.fromisoformat(posted.strip().replace(".", "-").rstrip("-"))
    except ValueError:
        return None
    years = set(re.findall(r"(20\d\d)\s*학년도", title))
    if len(years) > 1:
        return None
    day = re.search(r"\(([월화수목금토일])", raw)
    candidates = []
    for year in (published.year - 1, published.year, published.year + 1):
        try:
            dt = date(year, int(m["month"]), int(m["day"]))
        except ValueError:
            continue
        if not -7 <= (dt - published).days <= 150:
            continue
        if day and WEEKDAY[dt.weekday()] != day[1]:
            continue
        if years and abs(year - int(next(iter(years)))) > 1:
            continue
        candidates.append(year)
    return candidates[0] if len(candidates) == 1 else None


def normalize(
    text: str, title: str, published: str | None, *, years: bool, flexible: bool
) -> tuple[str, list[str]]:
    if flexible:
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[\x00-\x08\x0b-\x1f|]", " ", text)
        text = re.sub(r"오후\s*(?=(?:1[3-9]|2[0-3])\s*(?:시|:))", "", text)
        text = re.sub(r"(?:신청|지원)\s*대상\s*및\s*기한\s*[:：]", "신청기한:", text)
        text = re.sub(r"운영\s*기간\s*[:：]", "수업기간:", text)
        # A bare closing day with weekday follows a full start date ("~ 26(화)").
        text = re.sub(
            r"([~∼～]\s*\d{1,2})\s*(?=\(\s*[월화수목금토일]\s*\))", r"\1일", text
        )
    notes = []
    if not years:
        return text, notes
    # Keep all source punctuation and whitespace except inserted year prefixes.
    # Preserve one offset for each character, including date/time boundaries.
    indices = []
    chars = []
    for m in re.finditer(r"(?<=\d)\s+(?=\d)|\S", text):
        indices.append(m.start())
        chars.append("T" if m[0].isspace() else m[0])
    compact = "".join(chars)
    inserts = []
    for label in LABEL.finditer(compact):
        pos = label.end()
        m = DAY.match(compact, pos)
        if not m or m["year"]:
            continue
        year = infer_year(m[0], published, title)
        if year is not None:
            inserts.append((indices[pos], str(year) + ("년" if "월" in m[0] else ".")))
            notes.append(f"{m[0]} → {year}년 (게시일 {published})")
    for pos, prefix in reversed(inserts):
        text = text[:pos] + prefix + text[pos:]
    return text, notes
