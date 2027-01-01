"""Query routing independent of the evaluation corpus and answer keys."""

import asyncio
import logging
import re
from math import hypot, sumprod
from threading import Lock

from app.config import QueryMode
from app.db.repository import vector_literal
from app.providers import Encoder, run_serialized
from app.retrieval.conditions import QueryInfo, Route, extract
from app.retrieval.openrouter import OpenRouterEncoder
from app.retrieval.policy import COMPARE, DOCUMENT, LIST, SearchRequest

logger = logging.getLogger("uvicorn.error")

EXAMPLES: dict[Route, tuple[str, ...]] = {
    "single": (
        "동아리방은 어디서 예약하나요?",
        "신입생도 지원할 수 있는지 궁금해요",
        "학생증 신청 마감까지 몇 시간 남았나요?",
        "졸업 요건을 알려 주세요",
    ),
    "list": (
        "올해 참여 가능한 대회를 모아 주세요",
        "이번 달 접수 중인 행사에는 어떤 것들이 있나요?",
        "여러 후보 중 조건에 맞는 곳을 찾아줘",
        "봄 학기 모집 프로그램 목록이 필요해요",
    ),
    "compare": (
        "두 학교의 전형 일정을 대조해 주세요",
        "장학금과 생활비 지원 금액은 각각 얼마인가요?",
        "독서실과 도서관 중 어디가 늦게 닫나요?",
        "첫 공지의 일정과 다른 공지의 자격이 궁금해요",
    ),
    "document": (
        "첨부 문서를 보고 준비물을 알려줘",
        "붙임 파일의 내용을 요약해 주세요",
        "PDF에 나온 과제 기준은?",
        "강의계획서에서 출결 비중을 찾아 줘",
    ),
}


LABELED = [(label, text) for label, items in EXAMPLES.items() for text in items]


def rule_route(text: str) -> Route:
    q = text.replace(" ", "")
    if (
        LIST.search(q)
        or re.search(
            r"후보(?:는|가|중)|추려|추리기|모아|뭐뭐|한눈에|나열|어떤것들|어떤곳들|조건에맞는|여러개|(?:곳|학교|과정|사업)만",
            q,
        )
    ) and not re.search(r"모두합|전부합|모두포함", q):
        return "list"
    if COMPARE.search(q) or re.search(
        r"나란히|두(?:가지|학교|공지|프로그램)|대조|[?？].*(?:또|그리고|다른)|한편|각공지",
        q,
    ):
        return "compare"
    return "document" if DOCUMENT.search(q) else "single"


class QueryAnalyzer:
    def __init__(
        self,
        mode: QueryMode,
        encoder: Encoder | OpenRouterEncoder | None,
        *,
        encoder_slot: asyncio.Semaphore | None = None,
    ):
        self._encoder_slot = encoder_slot or asyncio.Semaphore(1)
        self.mode = mode
        self.encoder = encoder
        self._lock = Lock()
        self._remote_lock = asyncio.Lock()
        self._kiwi = None
        self._examples: list[tuple[Route, list[float]]] = []

    def _tokens(self, text: str):
        with self._lock:
            if self._kiwi is None:
                from kiwipiepy import Kiwi

                self._kiwi = Kiwi(num_workers=1)
            return self._kiwi.tokenize(text)

    def nouns(self, text: str) -> set[str]:
        return {
            t.form.casefold()
            for t in self._tokens(text)
            if t.tag.startswith(("NN", "SL", "SN"))
        }

    def _morphology(self, text: str) -> Route:
        tokens = self._tokens(text)
        stems = {t.form for t in tokens if not t.tag.startswith(("J", "E"))}
        if stems & {
            "목록",
            "나열",
            "모두",
            "전부",
            "모으",
            "추리",
            "고르",
            "후보",
            "리스트",
            "한꺼번에",
            "빠짐없이",
        }:
            return "list"
        if stems & {"비교", "차이", "각각", "나란히", "대조", "둘", "또"}:
            return "compare"
        return "document" if DOCUMENT.search(text.replace(" ", "")) else "single"

    def _nearest(self, vector: list[float]) -> tuple[Route, float]:
        if not self._examples:
            self._load_examples()
        scores: dict[Route, float] = {}
        norm = hypot(*vector)
        for label, v in self._examples:
            similarity = sumprod(vector, v) / (norm * hypot(*v))
            scores[label] = max(scores.get(label, -1.0), similarity)
        a, b, *_ = sorted(scores, key=scores.get, reverse=True)
        return a, scores[a] - scores[b]

    def _load_examples(self) -> None:
        with self._lock:
            if not self._examples:
                if self.encoder is None or isinstance(self.encoder, OpenRouterEncoder):
                    raise ValueError("Query embeddings required")
                self._store_examples(self.encoder.encode([t for _, t in LABELED]))

    def _store_examples(self, vectors: list[list[float]]) -> None:
        for v in vectors:
            vector_literal(v)
        self._examples = [
            (label, v) for (label, _), v in zip(LABELED, vectors, strict=True)
        ]

    def _uses_examples(self, route: Route) -> bool:
        return self.mode == "embedding" or (
            self.mode not in ("morphology", "rules", "off") and route == "single"
        )

    async def analyze_async(
        self, request: SearchRequest, vector: list[float] | None
    ) -> QueryInfo:
        if (
            self.encoder is not None
            and vector is not None
            and not self._examples
            and self._uses_examples(rule_route(request.question))
        ):
            try:
                if isinstance(self.encoder, OpenRouterEncoder):
                    budget = self.encoder.api.settings.retrieval_timeout_seconds
                    async with asyncio.timeout(budget), self._remote_lock:
                        if not self._examples:
                            self._store_examples(
                                await self.encoder.encode([t for _, t in LABELED])
                            )
                else:
                    await run_serialized(self._encoder_slot, self._load_examples)
            except (ImportError, RuntimeError, OSError, ValueError, TypeError):
                vector = None
        return await asyncio.to_thread(self.analyze, request, vector)

    def _classify(self, text: str, vector: list[float] | None) -> Route:
        if self.mode == "morphology":
            return self._morphology(text)
        route = rule_route(text)
        if not self._uses_examples(route):
            return route
        if vector is None:
            raise ValueError("No question embedding")
        nearest, margin = self._nearest(vector)
        return nearest if self.mode == "embedding" or margin >= 0.05 else route

    def analyze(self, request: SearchRequest, vector: list[float] | None) -> QueryInfo:
        text = request.question
        fallback = False
        try:
            route = self._classify(text, vector)
        except (ImportError, RuntimeError, OSError, ValueError, TypeError) as exc:
            logger.warning("Query classifier unavailable type=%s", type(exc).__name__)
            route = rule_route(text)
            fallback = True
        if request.origin == "attachment" and route == "single":
            route = "document"
        if self.mode in ("conditions", "multi"):
            info = extract(text, route, self.mode == "multi")
            if info.verify_eligibility and rule_route(text) == "list":
                info.verify_eligibility = False
        else:
            info = QueryInfo(route=route, intents=[route])
        if fallback:
            info.rules_fallback = True
        return info
