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
PAST = re.compile(
    "지났|경과|지남|지나|늦었|늦게|초과했|초과하|초과된|초과입|전입니|지각(?!이?아)"
)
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


DENIED = re.compile(
    r"^(?:이|가|은|는|도|이란|이라는|인것)?(?:아니|아닌|아닙|아님|말고|대신|안되|맞지않)"
)
RESULT = re.compile(
    r"(?:차이|합계|합산|합하면|합치면|합은|정답|결과|최종(?:인원|금액)?|총액)"
    r"(?:은|는|가|이|로)?(?::)?(?:총|약)?$"
)


# An explanation inherits its antecedent's role. Require a direct
# connection so an intervening subject or a different unit breaks the link.
CLAIM_END = r"(?:이|가|은|는)?(?:차이)?(?:입니다|이에요|예요|이며|이고|으로|로|이다|남았습니다|남음|됩니다|납니다)?[.:]*"
CONNECTOR = r"(?:즉|다시말해|다시말하면):?(?:약)?"
RESTATEMENT = re.compile(CLAIM_END + CONNECTOR)
SUMMARY = re.compile(CONNECTOR + "$")


# Only a direction attached to the quantity can supply its sign. A past
# event in another clause says nothing about the current deadline.
ELAPSED_PREFIX = re.compile(
    r"(?:(?:경과|초과|지각)(?:한|된|한지|된지|한후|되어|해서)?|지난|지난지|지나간)"
    r"(?:시간|기간|일수|분수)?(?:은|는|이|가)?(?::)?(?:약|총|벌써|이미)?$"
    r"|(?:접수|마감|종료)(?:일|시각)?(?:후|이후)(?:로)?$"
    r"|지각(?:입니다\.|하였으며|하여)?마감(?:시각|시간)?기준(?:과의)?차이(?:는|가)?$"
)
REMAINING_PREFIX = re.compile(
    r"(?:남은|남아있는|잔여)(?:시간|기간|일수|분수)?(?:은|는|이|가|:)?$"
)


def quantity(answer: str, value: int, unit: str) -> bool:
    """Prefer explicit totals/differences over operands in the explanation."""
    if not unit.strip():
        return False
    unit = unit.strip()
    claims = set()
    remaining = set()
    summaries = set()
    conclusions = set()
    operands = 0
    previous = None
    for line in answer.splitlines():
        # Keep sentence punctuation distinct from a fractional value.
        line = re.sub(r"(?<!\d)\.\s+(?=\d)", ": ", line)
        text = re.sub(r"\d{1,2}월\d{1,2}일", " ", normal(line))
        offset = 0
        if not text:
            continue
        for m in re.finditer(r"(?<![\d.])(-?\d+(?:\.\d+)?)" + re.escape(unit), text):
            link = text[offset : m.start()]
            offset = m.end()
            antecedent = previous if RESTATEMENT.fullmatch(link) else None
            previous = None
            before, after = text[: m.start()], text[m.end() :]
            if DENIED.match(after) or re.match(r"^(?:이|가)?되지않", after):
                continue
            direction = re.sub(r"^(?:이|가|은|는|을|를)", "", after)
            if direction.startswith(
                ("남은게아니", "남은것이아니", "남지않", "지나지않")
            ) or (direction.startswith("차이") and DENIED.match(direction[2:])):
                continue
            amount = Decimal(m[1])
            # A signed negative literal is not a positive count.
            if amount < 0:
                return False
            if unit in {"일", "시간", "분"} and (
                PAST.match(direction)
                or (ELAPSED_PREFIX.search(before) and not direction.startswith("남"))
            ):
                amount = -amount
            # Operands may each have a direction of their own. Never put
            # them in the same set as the arithmetic result.
            if (
                RESULT.search(before)
                or after.startswith("차이")
                or antecedent is conclusions
            ):
                previous = conclusions
            elif (
                operands >= 2
                and SUMMARY.search(before)
                and not after.startswith(("이고", "이며", "로서", "으로서"))
            ):
                # After two inputs, a summary can state the result without
                # repeating the word "difference". Explicit results take
                # priority over explanations of intermediate operands.
                previous = summaries
            elif antecedent is not None and antecedent is not claims:
                previous = antecedent
            elif REMAINING_PREFIX.search(before) or direction.startswith(
                ("남았", "남음", "남아", "남은")
            ):
                previous = remaining
            else:
                previous = claims
            if (previous is claims or previous is remaining) and antecedent is None:
                operands += 1
            previous.add(amount)
        if not offset or not re.fullmatch(CLAIM_END, text[offset:]):
            previous = None
    return (conclusions or summaries or remaining or claims) == {value}


BOUNDARY = re.compile(
    r"(\d+(?:\.\d+)?(?:점|시간|학점|명|일|원|회|개|%))(이상|이하|초과|미만)"
)


def threshold(terms: list[str], text: str) -> bool:
    if not terms:
        return False
    bounds = set()
    for m in BOUNDARY.finditer(text):
        if not DENIED.match(text[m.end() :]):
            bounds.add(m.groups())
    for term in terms:
        expected = normal(term)
        match = BOUNDARY.fullmatch(expected)
        if not match:
            if not contains(text, expected):
                return False
        elif {op for amount, op in bounds if amount == match[1]} != {match[2]}:
            return False
    return True


def choice(item: Item, answer: str) -> bool:
    """Read the selected set across lines, not from the position of a name.

    In '동관보다 서관이 먼저입니다' only 서관 is selected. A heading
    may precede this statement, and the evidence may name both options.
    """
    required = {normal(t) for t in item.terms}
    if not required or "" in required:
        return False
    other = {normal(t) for t in (*item.support.values(), *item.exclude)}
    for title in re.findall(r"「([^」]+)」", item.question):
        if not any(t in normal(title) for t in required):
            other.add(normal(title))
    names = sorted(required | (other - {""}), key=len, reverse=True)
    candidate = re.compile("|".join(map(re.escape, names)))
    selected = set()
    question = compact(item.question)
    for line in answer.splitlines():
        if re.match(r"^\s*[-*•]\s+.+[·|]", line):
            continue
        # Parenthesized dates/quantities can intervene between a name and 보다.
        text = normal(re.sub(r"\(\s*\d[^()]*\)\s*(?=보다)", "", line))
        if text.endswith(("비교", "비교결과", "비교:", "비교결과:")):
            continue
        # A comparison can name the reference before or after its subject.
        # "A보다 B" and "B가 A보다" both select B.
        subjects = set()
        operands = set()
        for m in candidate.finditer(text):
            tail = text[m.end() :]
            if DENIED.match(tail):
                continue
            if re.match(
                r"^(?:의?[\d년월일시분원명점학시간:.]+)?(?:보다|에비해|대비)", tail
            ):
                operands.add(m[0])
                continue
            if re.match(r"^(?:은|는)(?:그)?(?:다음날|그이후|이후|차순위)", tail):
                continue
            if re.match(r"^(?:이|가|은|는)?(?:먼저|가장먼저|더빠른곳이)아니", tail):
                continue
            subjects.add(m[0])
        if not subjects:
            continue
        # "A is later than B" selects B when the question asks for the earliest.
        early, late = r"빠른|빠르|빠릅|먼저|이른", r"늦은|늦습|늦게|늦다|나중"
        opposite = (re.search(early, question) and re.search(late, text)) or (
            re.search(late, question) and re.search(early, text)
        )
        if opposite:
            if not operands:
                return False
            selected.update(operands)
        else:
            selected.update(subjects)
    return selected == required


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
        return quantity(answer, v, item.unit or "")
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
        return choice(item, answer)
    if any(contains(text, normal(t)) for t in item.exclude):
        return False
    if item.kind == "condition":
        return item.flag is not None
    if item.kind == "threshold":
        return threshold(item.terms, text)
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
