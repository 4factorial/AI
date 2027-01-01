"""Conservative routing for open application lists. Keep named comparisons in RAG."""

import re
from dataclasses import dataclass
from datetime import date, time

from app.analysis.dates import point
from app.reasoning.engine import ReasonRequest
from app.reasoning.facts import Uncertain, availability_reference, compact
from app.schemas import Board

TOPICS = {
    "공모전": ("공모전", "경진대회", "해커톤", "아이디어톤"),
    "장학금": ("장학",),
    "학점교류": ("학점교류", "교류수학"),
    "해외연구실습": ("해외연구실습",),
    "설문": ("설문", "실태조사", "요구조사", "만족도조사"),
    "특강": ("특강",),
    "교육프로그램": ("교육프로그램", "워크숍", "멘토링"),
    "행사": ("행사", "축제", "설명회", "박람회", "세미나"),
}
AVAILABILITY = re.compile(
    r"(?:신청|지원|참가|접수|등록|참여)(?:이|가|을|를)?(?:가능(?:한|해|하)?|할?수있(?:는|어)?|받는)"
    r"|(?:모집|접수|신청)(?:을|를)?중(?:인|이야)?|마감전(?:인)?|(?:신청|접수|지원)받고있는"
)
# Only consume known filler. An unparsed title, exclusion, qualification or
# second predicate must never silently turn into a wider catalog query.
FILLER = re.compile(
    r"기준으로|기준|현재|지금|시점|아직|전체|모두|전부|빠짐없이|목록|리스트|나열|"
    r"알려(?:주세요|줘요|줘|줄래|줄수있어)|보여(?:주세요|줘요|줘|줄래)|"
    r"찾아(?:주세요|줘|봐)|부탁해|정리해(?:주세요|줘)|추천해줘|해줘|해주세요|뭐가있어|"
    r"어떤|뭐야|뭐가있나요|뭐가있지|있어|있나요|공지사항|공지|에서|중에|있는|것들|관련|으로|"
    r"[을를은는이가는만에도들의좀,?!。.]"
)
DATE = re.compile(r"(?:(?:20\d{2})(?:년|[./-]))?\d{1,2}(?:월|[./-])\d{1,2}일?")
CLOCK = re.compile(r"(?:오전|오후)?\d{1,2}(?::\d{2}|시(?:\d{1,2}분|반)?)")


@dataclass(frozen=True)
class ListQuery:
    topics: tuple[str, ...]
    board: Board | None
    day: date
    at: time | None
    campus: bool
    method: bool


def parse_list(req: ReasonRequest) -> ListQuery | None:
    # Preserve the digit boundary in spaced ISO dates followed by wall time.
    q = compact(re.sub(r"(?<=\d)\s+(?=\d{1,2}[:시])", "에", req.question))
    if re.search(r"제외|빼고|아닌|말고|마감전까지|아니|않은", q):
        return None
    if req.targets or req.origin or not AVAILABILITY.search(q):
        return None
    boards = [
        b for key, b in (("일반공지", "general"), ("학사공지", "academic")) if key in q
    ]
    if len(boards) > 1:
        return None
    board = boards[0] if boards else req.board
    q = re.sub(r"(일반|학사)공지(?:사항)?(?:에서|의|중|만)?", "", q)
    campus = "교내" in q or "학내" in q
    method = bool(
        re.search(
            r"(?:신청|접수|지원)방법|마감(?:일시|일|시간|시각|기한)?(?:과|및|,)방법", q
        )
    )
    q = AVAILABILITY.sub("", q)
    # A request for today's closing list is different from an open window.
    if re.search(r"(?:오늘|내일|어제|모레|\d일|\d시|\d분)에?마감", q):
        return None
    if method:
        q = re.sub(r"(?:신청|접수|지원)?방법", "", q)
    q = re.sub(
        r"교내|학내|(?:신청|접수)?마감(?:일시|일|시각|시간|기한)?|및|함께|같이|[와과랑]",
        "",
        q,
    )
    topics = None
    for name, words in TOPICS.items():
        for word in dict.fromkeys((name, *words)):
            if word in q:
                if topics:
                    return None
                topics = words if word == name else (word,)
                q = q.replace(word, "", 1)
                break
    if not topics:
        return None
    if FILLER.sub(
        "", re.sub(r"오늘|어제|내일|모레|정오", "", CLOCK.sub("", DATE.sub("", q)))
    ):
        return None
    if req.board and board != req.board:
        raise Uncertain
    dates = DATE.findall(q)
    if len(dates) > 1 or (dates and re.search("오늘|어제|내일|모레", q)):
        raise Uncertain
    today, at = req.today, req.at
    if dates:
        try:
            stamp = dates[0]
            if not re.match(r"20\d{2}[년./-]", stamp):
                stamp = f"{req.today.year}년{stamp}"
            today = point(stamp, req.today)[0].at.date()
        except ValueError as exc:
            raise Uncertain from exc
        q = DATE.sub("", q)
        if today != req.today:
            at = None
    q = q.replace("정오", "12:00")
    if len(CLOCK.findall(q)) > 1:
        raise Uncertain
    day, at = availability_reference(q, today, at)
    return ListQuery(topics, board, day, at, campus, method)
