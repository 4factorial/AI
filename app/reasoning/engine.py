"""Deterministic operations over retrieved evidence, never code from a prompt."""

import re
from dataclasses import dataclass
from datetime import date, time
from typing import Annotated, Literal

from pydantic import Field, field_validator

from app.analysis.dates import Point
from app.config import LinkingMode
from app.reasoning.facts import (
    MONEY,
    NUMBER,
    STAMP,
    Uncertain,
    Value,
    amount,
    arithmetic,
    availability_reference,
    compact,
    course,
    deadline,
    reference,
    relative,
    status,
    temporal,
)
from app.retrieval.conditions import check, extract
from app.retrieval.policy import SearchRequest
from app.retrieval.store import Evidence
from app.retrieval.understanding import rule_route
from app.schemas import Contract, Text

type Operation = Literal["date", "number", "compare", "list", "unsupported"]
type Subject = Annotated[Text, Field(min_length=2, max_length=120)]
MAX_TARGETS = 6
QUOTED = re.compile(r'「([^」]+)」|“([^”]+)”|"([^"]+)"')


class ReasonRequest(SearchRequest):
    today: date
    at: time | None = None
    targets: list[Subject] = Field(default_factory=list, max_length=MAX_TARGETS)

    @field_validator("at")
    @classmethod
    def local_time(cls, value: time | None) -> time | None:
        if value is not None and (value.tzinfo or value.microsecond):
            raise ValueError("KST wall time required")
        return value


class RecoverySource(Contract):
    analysis_id: int
    method: str
    chunk_id: str | None
    origin: str
    source_url: str
    locator: str
    excerpt: str
    inferred_dates: list[str]


class ReasonResult(Contract):
    link_method: LinkingMode | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    recovery: list[RecoverySource] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    operation: Operation
    status: Literal["computed", "partial", "insufficient", "unsupported"]
    scope: Literal["targets", "retrieved"]
    value: Value | None = None
    unit: str | None = None
    operands: dict[int, Value] = Field(default_factory=dict)
    selected_ids: list[int] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    unresolved_ids: list[int] = Field(default_factory=list)
    candidate_ids: list[int] = Field(default_factory=list)
    added_ids: list[int] = Field(default_factory=list)


@dataclass(frozen=True)
class Features:
    dates: bool = True
    numbers: bool = True
    supplement: bool = True
    comparisons: bool = True
    lists: bool = True


def operation(q: str) -> Operation:
    if re.search("가장(?:빠른|늦은|많은|적은|큰|작은)", q):
        return "compare"
    if (
        STAMP.search(q)
        and re.search("시한|지각|초과한시간|마감까지", q)
        and "후보" not in q
    ):
        return "date"
    if "마감" in q and "며칠" in q and "개강" in q:
        return "date"
    if re.search(
        r"비교(?!과)|차이|더(?:빠른|늦은|많은|큰|적은|작은)|어느쪽|각각|나란히|더긴", q
    ):
        return "compare"
    if re.search(
        r"(?:신청|접수|등록|지원|모집|제출|수업|강의|교육|수학)(?:기간)?(?:시작|종료|개시)",
        q,
    ) and re.search("며칠|몇일|몇분|몇시간|언제|몇시", q):
        return "date"
    if rule_route(q) == "list" or re.search(
        r"중.+(?:(?:곳|사업|학교|공지|행사|대상)만|목록)|마감되는곳", q
    ):
        return "list"
    if re.search("얼마|몇원", q) and re.search(
        "장학금|지원금|지급액|요금|비용|이용료", q
    ):
        return "number"
    if re.search(
        r"(?:(?<!기)초과|초과(?!정))|잔여|남은인원|몇명남|줄여|총액|합계|총비용|총요금|몇학점남|총몇분|총얼마|얼마씩|총몇원",
        q,
    ):
        return "number"
    if re.search(
        r"마감|추천기한|접수중|(?:신청|지원|접수)(?:가능|할수있)|기간.{0,12}며칠|시한|개강|종강|수업기간|강의기간|교육기간|신청시작|접수시작",
        q,
    ):
        return "date"
    return "unsupported"


def _operand(q: str, hit: Evidence, today: date) -> tuple[Point | int, str]:
    if re.search("마감|기한|접수시각|신청시각", q):
        point = deadline(hit, today)
    elif re.search(
        r"개강|종강|수업|(?:강의|수학|교육)(?:기간|일수)|교류.{0,20}(?:시작|끝)", q
    ):
        first, last = course(hit, today)
        if re.search("긴과정|짧은과정|일수|시작부터끝까지", q) or (
            "기간" in q and not re.search("시작|종료|개강|종강|끝", q)
        ):
            return (last.at.date() - first.at.date()).days + 1, "일"
        if not re.search("개강|시작|종강|끝|종료", q):
            raise Uncertain
        point = first if re.search("시작|개강", q) else last
    else:
        fields = [
            (key, unit)
            for pattern, key, unit in [
                ("인원|정원|몇명", "people", "명"),
                ("지원금|장학금|지급액", "money", "원"),
                ("활동시간|소요시간", "minutes", "분"),
            ]
            if re.search(pattern, q)
        ]
        if len(fields) != 1:
            raise Uncertain
        key, unit = fields[0]
        return amount(hit, key), unit
    if "며칠" in q or "몇일" in q:
        return point, "일"
    if not point.timed and re.search("시각|몇시간|몇분", q):
        raise Uncertain
    return point, "초"


def _comparison(
    q: str, hits: list[Evidence], today: date, result: ReasonResult
) -> None:
    if len(hits) < 2:
        raise Uncertain
    # Only retry operands that failed. A valid operand must survive a later
    # stage even if the other notices are still missing their own evidence.
    operands = {}
    for hit in hits:
        try:
            value, unit = _operand(q, hit, today)
            operands[hit.analysis_id] = value
        except Uncertain:
            result.unresolved_ids.append(hit.analysis_id)
    if result.unresolved_ids:
        raise Uncertain
    ids = list(operands)
    points = [p for p in operands.values() if isinstance(p, Point)]
    if not points:
        _compare_values(q, ids, list(operands.values()), unit, result)
        return
    if unit == "초" and len({p.timed for p in points}) > 1:
        result.unresolved_ids = [n for n, p in operands.items() if not p.timed]
        raise Uncertain
    values = [
        p.at.date().toordinal() if unit == "일" else int(p.at.timestamp())
        for p in points
    ]
    _compare_values(q, ids, values, unit, result)
    result.operands = {
        i: p.at.isoformat() if p.timed else p.at.date().isoformat()
        for i, p in zip(ids, points, strict=True)
    }


def _compare_values(
    q: str, ids: list[int], values: list[int], unit: str, result: ReasonResult
) -> None:
    if "차이" in q:
        if len(values) != 2:
            raise Uncertain
        delta = abs(values[0] - values[1])
        if unit == "초" and re.search("몇분|몇시간", q):
            divisor, unit = (60, "분") if "몇분" in q else (3600, "시간")
            if delta % divisor:
                raise Uncertain
            delta //= divisor
        result.value = delta
        result.selected_ids = ids
    else:
        low = bool(re.search("빠른|먼저|적은|작은|낮은|짧은", q))
        high = bool(re.search("늦은|많은|큰|높은|더긴", q))
        if low and high:
            raise Uncertain
        if not low and not high:
            if not re.search("각각|나란히|비교", q):
                raise Uncertain
            result.selected_ids = ids
        else:
            winner = (min if low else max)(values)
            result.selected_ids = [
                n for n, v in zip(ids, values, strict=True) if v == winner
            ]
    result.operands = dict(zip(ids, values, strict=True))
    if unit != "초" or result.value is not None:
        result.unit = unit


def _matches(q: str, hit: Evidence, req: ReasonRequest, facts: Evidence) -> bool:
    # The schedule can be role-specific. Keep all unrelated filter inputs.
    info = extract(q, "list", True)
    checks = check(info, facts.title, facts.body, req.today)
    checks.pop("category", None)
    checks.pop("open", None)
    if "마감" in q and re.search("지나지않|넘지않", q):
        end = deadline(hit, req.today)
        ref = reference(q)
        if ref is None or not end.timed:
            raise Uncertain
        checks["deadline"] = ref <= end.at
    elif (
        re.search(
            "현재|지금|아직|모집중|접수중|신청기간중|마감전|마감된|마감한|접수종료", q
        )
        or info.open_only
        or re.search(r"(?:신청|지원|접수)(?:가능|할수있)", q)
    ):
        if False in checks.values():
            return False
        state = status(hit, *availability_reference(q, req.today, req.at))
        checks["state"] = state == (
            "closed" if re.search("마감된|마감한|접수종료", q) else "open"
        )
    if "마감" in q and re.search("이번주|다음주|지난주|내일|오늘|모레|어제", q):
        checks["relative"] = relative(q, req.today, deadline(hit, req.today).at.date())
    if "마감" in q and "시각" in q and "deadline" not in checks:
        clocks = re.findall(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", q)
        end = deadline(hit, req.today)
        if len(clocks) != 1 or not end.timed:
            raise Uncertain
        try:
            expected = time(*map(int, clocks[0]))
        except ValueError as exc:
            raise Uncertain from exc
        checks["clock"] = end.at.time() == expected
    if re.search("수업마지막|종강일", q):
        dates = re.findall(r"20\d\d-\d\d-\d\d", q)
        if len(dates) != 1:
            raise Uncertain
        try:
            day = date.fromisoformat(dates[0])
        except ValueError as exc:
            raise Uncertain from exc
        checks["course_end"] = course(facts, req.today)[1].at.date() == day
    if re.search("가장|최초|최종|동률", q):
        raise Uncertain
    if re.search("또는|혹은", q):
        raise Uncertain
    for key, pattern in [("people", rf"({NUMBER})명"), ("money", MONEY)]:
        limits = list(re.finditer(rf"(?<![\d.,+-]){pattern}(이상|이하|초과|미만)", q))
        for i, m in enumerate(limits):
            n = int(m[1].replace(",", ""))
            if key == "money":
                n *= {None: 1, "만": 10000, "천": 1000}[m[2]]
            actual = amount(facts, key)
            checks[f"{key}{i}"] = {
                "이상": actual >= n,
                "이하": actual <= n,
                "초과": actual > n,
                "미만": actual < n,
            }[m.groups()[-1]]
    if re.search("수강|학점", q) and re.search(r"\d+학점(?:이상|이하|초과|미만)", q):
        raise Uncertain
    if False in checks.values():
        return False
    if (
        not checks
        or None in checks.values()
        or (
            set(checks) <= {"years", "terms"}
            and re.search("조건|기준|마감|개강|종강|시작|종료|며칠|기간", q)
        )
    ):
        raise Uncertain
    return True


def compute(
    req: ReasonRequest,
    hits: list[Evidence],
    *,
    named: bool,
    missing: list[str],
    features: Features,
    list_facts: dict[int, Evidence] | None = None,
) -> ReasonResult:
    q = compact(QUOTED.sub("", req.question))
    op = operation(q)
    result = ReasonResult(
        operation=op,
        status="insufficient",
        scope="targets" if named else "retrieved",
        missing=missing,
        evidence=hits,
    )
    if not {
        "date": features.dates,
        "number": features.numbers,
        "compare": features.comparisons,
        "list": features.lists,
        "unsupported": False,
    }[op]:
        result.status = "unsupported"
        return result
    if not hits:
        return result
    if op == "list":
        for h in hits:
            try:
                facts = list_facts[h.analysis_id] if list_facts is not None else h
                if _matches(q, h, req, facts):
                    result.selected_ids.append(h.analysis_id)
            except Uncertain:
                result.unresolved_ids.append(h.analysis_id)
        result.status = "partial" if missing or result.unresolved_ids else "computed"
        return result
    if missing:
        return result
    try:
        if op == "compare":
            if not named:
                raise Uncertain
            _comparison(q, hits, req.today, result)
        else:
            if len(hits) != 1:
                raise Uncertain
            hit = hits[0]
            # A calendar window alone does not establish a student's eligibility.
            if (
                op == "date"
                and re.search(
                    r"(?<!\d)[1-6]학년|학과|학부|재학생|휴학생|신입생|졸업생|자격", q
                )
                and not re.search("기한|마감|기간|시한|개강|종강", q)
            ):
                raise Uncertain
            result.value, result.unit = (
                temporal(q, hit, req.today, req.at)
                if op == "date"
                else arithmetic(q, hit)
            )
            result.selected_ids = [hit.analysis_id]
        result.status = "computed"
    except Uncertain:
        if not result.unresolved_ids:
            result.unresolved_ids = [h.analysis_id for h in hits]
    return result
