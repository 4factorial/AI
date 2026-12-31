"""Explicit search constraints. A missing field is not a negative match."""

import re
from datetime import date
from typing import Literal

from pydantic import Field

from app.analysis.dates import application_window
from app.analysis.notice import CATEGORIES, fields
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


def _grades(q: str) -> list[int]:
    return sorted({int(x) for x in re.findall(r"(?<!\d)([1-6])학년(?!도)", q)})


def _departments(text: str) -> list[str]:
    return sorted(
        set(re.findall(r"(?<![가-힣])([가-힣]{2,16}(?:학과|학부))(?!목)", text))
    )


def _enrollment(q: str) -> list[str]:
    return sorted(set(re.findall(r"재학생|휴학생|졸업생|신입생", q)))


def extract(text: str, route: Route, multi: bool) -> QueryInfo:
    q = text.replace(" ", "")
    tags = [
        tag for tag, pattern in INTENTS.items() if re.search(pattern, q, re.IGNORECASE)
    ]
    if multi and route == "single" and re.search(r"[?？].+[?？]|두군데|양쪽|각학교", q):
        route = "compare"
    return QueryInfo(
        route=route,
        intents=[route, *tags] if multi else [route],
        years=_years(text),
        terms=_terms(text),
        grades=_grades(q),
        departments=_departments(text),
        enrollment=_enrollment(q),
        category=next((k for k, v in CATEGORIES if re.search(v, q)), None),
        open_only=bool(
            re.search(
                r"(?:아직|지금|현재).{0,16}(?:신청|지원|접수)|모집중|접수중|마감전|신청가능",
                q,
            )
        ),
    )


def check(
    info: QueryInfo, title: str, body: str, today: date
) -> dict[str, bool | None]:
    checks = {}

    def compare(key, requested, found):
        if requested:
            checks[key] = bool(set(requested).intersection(found)) if found else None

    heading = title.replace(" ", "")
    compare("years", info.years, _years(title))
    compare("terms", info.terms, _terms(title))
    if info.category:
        checks["category"] = (
            True
            if any(k == info.category and re.search(v, heading) for k, v in CATEGORIES)
            else None
        )
    if info.grades or info.departments or info.enrollment:
        target = fields(body).get("target", "")
        # Ranges, exceptions and negative requirements need separate reasoning.
        if re.search(
            r"이상|이하|미만|제외|불가|이외|아닌|[~∼～,·/\-]|부터|까지", target
        ):
            target = ""
        compare("grades", info.grades, _grades(target.replace(" ", "")))
        compare("departments", info.departments, _departments(target))
        compare("enrollment", info.enrollment, _enrollment(target))
    if info.open_only:
        checks["open"] = None
        # Never infer the posting year from the server clock.
        if re.search(
            r"(?:신청|접수|지원)\s*(?:기간|기한|마감)\s*[:：]?\s*20\d\d", body
        ):
            start, end = application_window(body, today) or (None, None)
            if (start and start.at.date() > today) or (end and end.at.date() < today):
                checks["open"] = False
            elif start and end and start.at.date() < today < end.at.date():
                checks["open"] = True
    return checks
