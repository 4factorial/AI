"""Question-only retrieval policy. No assessment labels or answer generation."""

import re
import unicodedata
from typing import Literal

from pydantic import Field, field_validator

from app.retrieval.conditions import QueryInfo
from app.schemas import Contract, Text


class SearchRequest(Contract):
    question: Text = Field(max_length=1000)
    board: Literal["general", "academic"] | None = None
    origin: Literal["notice", "attachment"] | None = None
    limit: int | None = Field(default=None, ge=1, le=20, strict=True)

    @field_validator("question")
    @classmethod
    def normalize(cls, value: str) -> str:
        value = " ".join(unicodedata.normalize("NFKC", value).split())
        if len(value) > 1000 or not re.search("[가-힣a-zA-Z0-9]", value):
            raise ValueError("Invalid search question")
        return value


class Plan(Contract):
    strategy: Literal["general", "specific", "list", "compare", "document"]
    limit: int
    bm25_weight: float
    prefer_attachment: bool
    board: Literal["general", "academic"] | None
    origin: Literal["notice", "attachment"] | None


COMPARE = re.compile(r"각각|비교(?!과)|둘다|차이|어느쪽|중.{0,25}(?:더|먼저|빠른|늦은)")
LIST = re.compile(
    r"모두|전부|빠짐없이|목록|나열|골라|리스트|한꺼번에|"
    r"(?:신청가능한|지원가능한|모집중인|접수중인|신청할수있는).{0,12}(?:공모전|장학금|행사|프로그램|공지)|"
    r"(?:대학|학교|것|행사|프로그램|항목|공지|파견처)만|중.{0,20}(?:남은|마감전|접수중|진행중)"
)
DOCUMENT = re.compile(
    r"PDF|HWP|수업계획서|강의계획서|시간표|학수코드|첨부|붙임|신청서|양식",
    re.IGNORECASE,
)


def plan_for(request: SearchRequest, info: QueryInfo | None = None) -> Plan:
    question = request.question.replace(" ", "")
    document = bool(DOCUMENT.search(question)) or request.origin == "attachment"
    specific = bool(re.search(r"[0-9]|[A-Z]{2,}", request.question))
    if info is not None:
        strategy = (
            info.route
            if info.route != "single"
            else ("specific" if specific else "general")
        )
        count = {"list": 7, "compare": 5, "document": 5}.get(strategy, 3)
        if len(info.intents) > 1 and strategy in ("list", "compare"):
            count += 1
    elif COMPARE.search(question):
        strategy, count = "compare", 5
    elif LIST.search(question):
        strategy, count = "list", 7
    elif document:
        strategy, count = "document", 5
    elif specific:
        strategy, count = "specific", 3
    else:
        strategy, count = "general", 3
    weight = 0.05 if strategy in ("list", "compare") else (0.25 if specific else 0.12)
    board = request.board
    if board is None:
        # Infer scope only for explicit directions, not incidental mentions.
        general = "일반공지" in question
        academic = "학사공지" in question
        if general != academic:
            if re.search(r"일반공지(?:사항)?(?:에서|만|중)", question):
                board = "general"
            elif re.search(r"학사공지(?:사항)?(?:에서|만|중)", question):
                board = "academic"
    return Plan(
        board=board,
        origin=request.origin,
        strategy=strategy,
        limit=request.limit or count,
        bm25_weight=weight,
        prefer_attachment=document and request.origin is None,
    )
