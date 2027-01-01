"""Reference-based Korean grading. Treat numeric boundaries as part of the fact."""

import re
import unicodedata
from collections import Counter
from decimal import Decimal

from .records import Item

YMD = re.compile(
    r"(?<!\d)(?:(20\d\d)\s*(?:[./-]|년)\s*)?(\d{1,2})\s*(?:월|[./-])\s*(\d{1,2})(?!\d)(?:일)?"
)
CLOCK = re.compile(
    r"(?<!\d)(오전|오후)?\s*(\d{1,2})(?::(\d\d)(?::(\d\d))?|\s*시(?!간)(?:\s*(\d{1,2})분)?(?:\s*(\d{1,2})초)?)"
)
KRW = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(만|천)\s*원")
NUMBER = re.compile(
    r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(시간|학점|분|일|원|명|점|개월|주|회|개|문제|권|층|호)"
)
PAST = re.compile("지났|경과|지남|지나|늦었|초과했|초과하|초과된|초과입|전입니")
LEFT = re.compile("남았|남아|남음|남은|남습니다")
REFUSAL = re.compile(
    "확인.{0,7}(?:불가|어렵|없|필요)|알수없|불분명|명확하지|추가정보|알려주|말씀해|어느.{0,20}인가요"
)
NEG = re.compile(
    r"^아니|불가|가능하지않|조건이일치하지|할수없|대상이아|충족하지|미달|어렵습니다|지원대상에서제외"
)
POS = re.compile(r"^네|^예[,.!]|조건이일치합|가능|할수있|충족합|대상입니다")
WORDS = re.compile(r"[가-힣]+|[a-z]+|\d+(?:\.\d+)?")
STOP = {
    "답변",
    "조건",
    "정보",
    "확인",
    "결과",
    "선택",
    "신청",
    "공지",
    "자료",
    "필수",
    "에서",
    "까지",
    "가능",
    "일치",
    "기준",
}


def compact(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s).casefold())


def normal(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"(?<=\d),(?=\d{3}(?:[^\d]|$))", "", s)
    s = re.sub(r"\(\s*[월화수목금토일](?:요일)?\s*\)", " ", s)
    s = KRW.sub(
        lambda m: str(int(Decimal(m[1]) * (10000 if m[2] == "만" else 1000))) + "원", s
    )
    s = re.sub(r"(?<!\d)(\d{1,2})\s*[~∼–-]\s*(\d{1,2})시", r"\1시~\2시", s)
    s = re.sub(r"(?<=일)\s*부터\s*(?=\d+일)", "~", s)

    def ymd(m):
        y, month, day = m.groups()
        if not y and ("." in m[0] or "-" in m[0]) and not m[0].endswith("일"):
            return m[0]
        if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31):
            return m[0]
        return (y + "년" if y else "") + f"{int(month)}월{int(day)}일 "

    s = YMD.sub(ymd, s)
    s = re.sub(r"(\d+월\d+일)\s*\.", r"\1 ", s)
    s = re.sub(r"(?<=일)\s*(?:[월화수목금토일]요일|t(?=\d))\s*", " ", s)

    def clock(m):
        am, h, mm, ss, minute, sec = m.groups()
        h = int(h)
        if am and 1 <= h <= 12:
            h = h % 12 + 12 * (am == "오후")
        return f" {h:02d}:{int(mm or minute or 0):02d}:{int(ss or sec or 0):02d} "

    s = CLOCK.sub(clock, s)
    s = re.sub(r"(?<=\d)\s*(?:-|–|∼|부터)(?=\s*\d{2}:)", "~", s)
    return re.sub(r"[^가-힣a-z0-9:~.%-]", "", s).strip(".")


def contains(answer: str, term: str) -> bool:
    if not term:
        return False
    return bool(
        re.search(
            (r"(?<![\d.])" if term[0].isdigit() else "")
            + re.escape(term)
            + (r"(?!\d)" if term[-1].isdigit() else ""),
            answer,
        )
    )


def normalized_match(item: Item, answer: str) -> bool:
    text = normal(answer)
    if item.kind == "abstain":
        return bool(REFUSAL.search(text))
    if item.kind == "empty":
        return "항목을찾지못" in text or "해당하는공지가없" in text
    return all(contains(text, normal(t)) for t in item.reference.split(" / "))


def tokens(s: str) -> set[str]:
    parts = set(WORDS.findall(unicodedata.normalize("NFKC", s).casefold()))
    return {v for v in parts if v not in STOP}


def keywords(item: Item, answer: str) -> bool:
    if item.kind in ("abstain", "empty"):
        return normalized_match(item, answer)
    words = tokens(item.reference)
    if not words:
        return False
    text = normal(answer)
    return sum(contains(text, t) for t in words) / len(words) >= 0.8


def polarity(s: str) -> bool | None:
    if NEG.search(s):
        return False
    if POS.search(s):
        return True
    return None


def quantity(text: str, value: int, unit: str) -> bool:
    # A calendar day is not a duration and 13일 must not satisfy 3일.
    text = re.sub(r"\d{1,2}월\d{1,2}일", " ", text)
    return bool(re.search(r"(?<![\d.\-])" + str(abs(value)) + re.escape(unit), text))


def facts(item: Item, answer: str) -> bool:
    text = normal(answer)
    if item.kind in ("abstain", "empty"):
        return normalized_match(item, answer)
    if item.flag is not None and polarity(compact(answer)) != item.flag:
        return False
    v = item.value
    if type(v) is bool:
        return polarity(compact(answer)) == v
    if type(v) is int:
        if v < 0 and not PAST.search(text):
            return False
        if (
            v > 0
            and "남음" in item.reference
            and PAST.search(text)
            and not LEFT.search(text)
        ):
            return False
        return quantity(text, v, item.unit or "")
    if isinstance(v, str):
        patterns = {
            "open": "신청기간입니다|접수중|신청중|신청가능|신청할수있|신청이가능",
            "closed": "마감됐|마감되|마감했|종료됐|종료되|지났|끝났",
            "upcoming": "시작전|아직.{0,6}아닙|아직시작|시작되지않",
        }
        return (
            bool(re.search(patterns[v], text))
            if v in patterns
            else contains(text, normal(v))
        )
    if item.kind == "winner" or item.support:
        text = normal(answer.splitlines()[0])
    if any(contains(text, normal(t)) for t in item.exclude):
        return False
    if item.kind == "condition":
        return item.flag is not None
    if item.kind == "threshold":
        return all(contains(text, normal(t.removesuffix(" 이상"))) for t in item.terms)
    if (
        item.kind == "process"
        and "면접 필수" in item.reference
        and ("필수" not in text or re.search("필수(가|는)?아|필요하지않", text))
    ):
        return False
    return bool(item.terms) and all(contains(text, normal(t)) for t in item.terms)


def hard_conflict(item: Item, answer: str) -> bool:
    """Veto polarity, unit or value conflicts before voting on free text."""
    text = normal(answer)
    if item.kind == "abstain":
        return not REFUSAL.search(text)
    if item.kind == "empty":
        return not normalized_match(item, answer)
    if REFUSAL.search(text) and len(text) < 28:
        return True
    if (
        item.flag is not None
        and polarity(compact(answer)) is not None
        and polarity(compact(answer)) != item.flag
    ):
        return True
    if any(contains(text, normal(t)) for t in item.exclude):
        return True
    # Do not join the last second of one fact to the next month.
    expected = " / ".join(normal(t) for t in item.reference.split(" / "))
    text = " / ".join(normal(t) for t in re.split(r"\n|\s+/\s+", answer))
    for pattern in (r"\d{1,2}월\d{1,2}일", r"\d{2}:\d{2}:\d{2}"):
        if set(re.findall(pattern, expected)) - set(re.findall(pattern, text)):
            return True
    required = Counter(NUMBER.findall(expected))
    return bool(required - Counter(NUMBER.findall(text)))
