"""Explicit search constraints. A missing field is not a negative match."""

import re
import unicodedata
from datetime import date
from typing import Literal

from pydantic import Field

from app.analysis.availability import availability
from app.analysis.dates import application_window
from app.analysis.notice import CATEGORIES, fields
from app.retrieval.eligibility import RESTRICTION, Eligibility, Selection, parse
from app.schemas import Contract

Route = Literal["single", "list", "compare", "document"]


class QueryInfo(Contract):
    route: Route
    rules_fallback: bool = False
    intents: list[str]
    years: list[int] = Field(default_factory=list)
    terms: list[str] = Field(default_factory=list)
    grades: list[int] = Field(default_factory=list)
    departments: list[str] = Field(default_factory=list)
    enrollment: list[str] = Field(default_factory=list)
    excluded_grades: list[int] = Field(default_factory=list)
    excluded_departments: list[str] = Field(default_factory=list)
    excluded_enrollment: list[str] = Field(default_factory=list)
    verify_eligibility: bool = False
    undecided: list[str] = Field(default_factory=list)
    category: str | None = None
    open_only: bool = False


INTENTS = {
    "schedule": r"일정|기간|언제|며칠|몇시|마감|시작|날짜|종강|기한",
    "eligibility": r"자격|대상|학년(?!도)|재학생|휴학생|지원가능|조건",
    "method": r"어떻게|방법|절차|경로",
    "documents": r"제출서류|준비물|지참물|구비서류",
    "attachment": r"첨부|붙임|PDF|HWP|계획서",
    "quantity": r"얼마|몇명|몇학점|합계|계산|금액",
}


def _years(q: str) -> list[int]:
    return sorted(
        {
            int(y) if len(y) == 4 else 2000 + int(y)
            for y in re.findall(
                r"(?<!\d)(20\d{2}(?!원|명|시간|학점|번|호)|[1-6]\d(?=년))(?!\d)", q
            )
        }
    )


def _terms(q: str) -> list[str]:
    q = re.sub(r"([12]) +학기", r"\1학기", q)
    q = q.replace("여름", "하계").replace("겨울", "동계")
    return sorted(set(re.findall(r"(?<!\d)[12]학기|하계|동계", q)))


def _calendar(text: str):
    """Do not turn date endpoints or negated semesters into exact filters."""
    years, terms = _years(text), _terms(text)
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    unknown = []
    if re.search(
        r"(?:20\d{2}(?:학년도|년도|년)?|[12]학기|하계|동계|여름|겨울)(?:[은는을를이가])?(?:부터|까지|이상|이하|초과|미만|[~∼–]|제외|빼고|말고|아닌|이외)",
        compact,
    ):
        if years:
            unknown.append("years")
        if terms:
            unknown.append("terms")
        return [], [], unknown
    return years, terms, unknown


def _asks_eligibility(q: str) -> bool:
    # Split the predicate off before looking for noun modifiers: "가능한가요"
    # and "가능한지 알려줘" must not be mistaken for "가능한 장학금".
    ending = re.search(
        r"(?:되나|되니|돼|되겠어|됩니까|가능할까|가능한가|가능해|가능하니|가능한지|"
        r"가능하나|가능합니까|대상인가|대상이야|대상인지|"
        r"(?:자격이|할수)있(?:어|나|을까|는지|습니까)|가능\?)"
        r"(?:요)?(?:알려줘|알려주세요)?[?!.]*$",
        q,
    )
    if ending is None:
        return False
    return not re.search(
        r"목록|리스트|모두|전부|골라|추려|나열|모아|찾아|추천|뭐뭐|어떤|무엇|어떻게|"
        r"(?:신청|지원|참여|접수)(?:가능한|할수있는)",
        q[: ending.start()],
    )


def extract(text: str, route: Route, multi: bool) -> QueryInfo:
    q = text.replace(" ", "")
    tags = [
        tag for tag, pattern in INTENTS.items() if re.search(pattern, q, re.IGNORECASE)
    ]
    if multi and route == "single" and re.search(r"[?？].+[?？]|두군데|양쪽|각학교", q):
        route = "compare"
    criteria = parse(text)
    slots = {}
    years, terms, undecided = _calendar(text)
    for key, selection in vars(criteria).items():
        if selection.unknown:
            undecided.append(key)
        elif selection.included or selection.excluded:
            slots[key] = sorted(selection.included)
            slots["excluded_" + key] = sorted(selection.excluded)
    verify = bool(slots) and _asks_eligibility(q)
    return QueryInfo(
        route=route,
        intents=[route, *tags] if multi else [route],
        years=years,
        terms=terms,
        **slots,
        undecided=undecided,
        verify_eligibility=verify,
        category=next((k for k, v in CATEGORIES if re.search(v, q)), None),
        open_only=bool(
            re.search(
                r"(?:아직|지금|현재).{0,16}(?:신청|지원|접수)|모집중|접수중|마감전|신청가능",
                q,
            )
        ),
    )


def _target(body: str) -> Eligibility:
    label = fields(body).get("target", "")
    target = parse(label)
    # Examine restrictions outside the extracted field too. In particular,
    # an exception line can repeat the exact words of the positive target.
    remainder = body.replace(label, "", 1) if label else body
    for line in remainder.splitlines():
        if not RESTRICTION.search("".join(line.split())):
            continue
        for key, restriction in vars(parse(line)).items():
            slot = getattr(target, key)
            if restriction.unknown or slot.included.intersection(restriction.excluded):
                slot.unknown = True
            else:
                slot.excluded.update(restriction.excluded)
    return target


def check(
    info: QueryInfo, title: str, body: str, today: date
) -> dict[str, bool | None]:
    checks = {}

    def compare(key, requested, found):
        if requested:
            checks[key] = bool(set(requested).intersection(found)) if found else None

    heading = title.replace(" ", "")
    years, terms, _ = _calendar(title)
    compare("years", info.years, years)
    compare("terms", info.terms, terms)
    if info.category:
        checks["category"] = (
            True
            if any(k == info.category and re.search(v, heading) for k, v in CATEGORIES)
            else None
        )
    for key in info.undecided:
        checks[key] = None
    target = None
    for key in ("grades", "departments", "enrollment"):
        include = getattr(info, key)
        exclude = getattr(info, "excluded_" + key)
        if include or exclude:
            if target is None:
                target = _target(body)
            checks[key] = Selection(set(include), set(exclude)).compare(
                getattr(target, key)
            )
    if info.open_only:
        checks["open"] = None
        # Never infer the posting year from the server clock.
        if re.search(
            r"(?:신청|접수|지원)\s*(?:기간|기한|마감)\s*[:：]?\s*20\d\d", body
        ):
            start, end = application_window(body, today, strict=True) or (None, None)
            if (start and start.at.date() > today) or (end and end.at.date() < today):
                checks["open"] = False
            elif (
                start
                and end
                and start.daily_close is None
                and availability(body, window=(start, end)).allows(today, None) is True
                and start.at.date() < today < end.at.date()
            ):
                checks["open"] = True
    return checks
