import asyncio
import logging
from datetime import date, datetime
from math import isfinite
from time import monotonic
from typing import Literal

from app.analysis.dates import KST
from app.config import QueryMode
from app.db.pool import Database
from app.db.repository import vector_literal
from app.providers import Encoder, run_serialized
from app.retrieval.bm25 import BM25
from app.retrieval.conditions import QueryInfo, check
from app.retrieval.openrouter import (
    OpenRouterEncoder,
    OpenRouterReranker,
    RetrievalError,
    encode_texts,
)
from app.retrieval.policy import Plan, SearchRequest, plan_for
from app.retrieval.reranker import Reranker
from app.retrieval.store import Evidence, index_chunks, rank
from app.retrieval.understanding import QueryAnalyzer
from app.schemas import Contract

logger = logging.getLogger("uvicorn.error")


class SearchResponse(Contract):
    plan: Plan
    query_embedded: bool
    hits: list[Evidence]
    understanding: QueryInfo | None = None
    rerank_status: Literal["applied", "skipped", "fallback"] | None = None


class InvalidQueryVector(ValueError):
    pass


class Retriever:
    def __init__(
        self,
        database: Database,
        encoder: Encoder | OpenRouterEncoder | None,
        ttl: float = 60,
        *,
        reranker: Reranker | OpenRouterReranker | None = None,
        mode: Literal["off", "fixed", "adaptive"] = "off",
        candidates: int = 20,
        query_mode: QueryMode = "off",
        adaptive_candidates: int | None = None,
        encoder_slot: asyncio.Semaphore | None = None,
    ):
        self._encoder_slot = encoder_slot or asyncio.Semaphore(1)
        self.analyzer = QueryAnalyzer(
            query_mode, encoder, encoder_slot=self._encoder_slot
        )
        self.reranker = reranker
        self.mode = mode
        self.candidates = candidates
        self.adaptive_candidates = adaptive_candidates
        self.database = database
        self.encoder = encoder
        self.ttl = ttl
        self._building: asyncio.Task[BM25] | None = None
        self._rerank_slot = asyncio.Semaphore(1)
        self._index: BM25 | None = None
        self._expires = 0.0

    async def _build_index(self) -> BM25:
        async with self.database.repository() as repo:
            chunks = await index_chunks(repo)
        index = await asyncio.to_thread(BM25, chunks)
        self._index = index
        self._expires = monotonic() + self.ttl
        return index

    def _build_finished(self, task: asyncio.Task[BM25]) -> None:
        if self._building is task:
            self._building = None
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning("BM25 build failed type=%s", type(error).__name__)

    async def _keywords(self) -> BM25:
        if self._index is not None and monotonic() < self._expires:
            return self._index
        # No await between checking and publishing the task. A request timeout
        # must not cancel the shared load, construction or cache publication.
        if self._building is None or self._building.done():
            self._building = asyncio.create_task(self._build_index())
            self._building.add_done_callback(self._build_finished)
        return await asyncio.shield(self._building)

    async def search(
        self, request: SearchRequest, *, today: date | None = None
    ) -> SearchResponse:
        index = await self._keywords()
        vector = None
        if self.encoder is not None:
            try:
                vectors = await encode_texts(
                    self.encoder, [request.question], slot=self._encoder_slot
                )
                (vector,) = vectors
                vector_literal(vector)
            except RetrievalError:
                logger.warning("Hosted query embedding unavailable, using BM25")
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidQueryVector from exc
        info = None
        if self.analyzer.mode != "off":
            info = await self.analyzer.analyze_async(request, vector)
        plan = plan_for(request, info)
        if vector is None:
            plan = plan.model_copy(update={"bm25_weight": 1.0})
        scores = await asyncio.to_thread(index.scores, request.question)
        depth = self.candidate_limit(plan)
        selection = plan.model_copy(update={"limit": depth})
        async with self.database.repository() as repo:
            hits = await rank(repo, selection, vector, scores)

        response = SearchResponse(
            plan=plan, query_embedded=vector is not None, hits=hits[: plan.limit]
        )
        if info is not None:
            response.understanding = info
        if self.analyzer.mode in ("conditions", "multi") and info is not None:
            hits = await asyncio.to_thread(
                _checked, info, hits, today or datetime.now(KST).date()
            )
            response.hits = _prioritize(hits, info)[: plan.limit]
        if self.mode == "off":
            return response
        if not self._enabled(plan) or len(hits) < 2:
            response.rerank_status = "skipped"
            return response

        # Release the database connection before cross-encoder inference.
        try:
            logits = await self._score_candidates(request.question, hits)
            if (
                not isinstance(logits, list)
                or len(logits) != len(hits)
                or not all(
                    type(value) in (float, int) and isfinite(value) for value in logits
                )
            ):
                raise ValueError("Invalid reranker output")
            # Stable sort retains the first-stage order on ties.
            ordered = sorted(
                zip(hits, logits, strict=True), key=lambda pair: pair[1], reverse=True
            )
            rescored = [
                hit.model_copy(update={"rerank_score": float(value)})
                for hit, value in ordered
            ]
            response.hits = _prioritize(rescored, info)[: plan.limit]
            response.rerank_status = "applied"
        except Exception as exc:  # noqa: BLE001 - isolate optional model failures
            logger.warning("Reranking failed type=%s", type(exc).__name__)
            response.rerank_status = "fallback"
        return response

    async def link_scores(self, question: str, hits: list[Evidence]) -> list[float]:
        """Reuse scores for the same search, or score the entire shortlist."""
        # Entity linking uses raw BGE logit thresholds. Do not treat hosted
        # relevance scores as logits or rerank skipped queries a second time.
        if isinstance(self.reranker, OpenRouterReranker):
            return []
        if all(h.rerank_score is not None for h in hits):
            return [h.rerank_score for h in hits]
        if self.reranker is None:
            return []
        try:
            scores = await self._score_candidates(question, hits)
            if len(scores) == len(hits) and all(
                type(s) in (int, float) and isfinite(s) for s in scores
            ):
                return scores
        except Exception as exc:  # noqa: BLE001 - optional provider
            logger.warning("Link reranking unavailable type=%s", type(exc).__name__)
        return []

    async def _score_candidates(
        self, question: str, hits: list[Evidence]
    ) -> list[float]:
        if self.reranker is None:
            raise RuntimeError("Missing reranker")
        if isinstance(self.reranker, OpenRouterReranker):
            budget = self.reranker.api.settings.retrieval_timeout_seconds
            async with asyncio.timeout(budget), self._rerank_slot:
                return await self.reranker.score(question, [h.body for h in hits])
        return await run_serialized(
            self._rerank_slot, self.reranker.score, question, [h.body for h in hits]
        )

    def _enabled(self, plan: Plan) -> bool:
        return self.mode == "fixed" or (
            self.mode == "adaptive" and plan.strategy in {"list", "compare"}
        )

    def candidate_limit(self, plan: Plan) -> int:
        # Condition ranking still needs candidates before the final cutoff,
        # even when BGE is disabled (especially for a requested limit of one).
        if not self._enabled(plan) and not (
            self.analyzer.mode in {"conditions", "multi"}
            and plan.strategy in {"list", "compare"}
        ):
            return plan.limit
        depth = (
            self.candidates
            if self.mode == "fixed"
            else (self.adaptive_candidates or (30 if plan.strategy == "list" else 20))
        )
        return max(plan.limit, depth)


def _checked(info: QueryInfo, hits: list[Evidence], today: date) -> list[Evidence]:
    return [
        h.model_copy(update={"condition_checks": check(info, h.title, h.body, today)})
        for h in hits
    ]


def _prioritize(hits: list[Evidence], info: QueryInfo | None) -> list[Evidence]:
    if info is None:
        return hits

    def conflict(hit: Evidence) -> bool:
        return any(
            value is False
            and not (
                info.verify_eligibility
                and key in {"grades", "departments", "enrollment"}
            )
            for key, value in (hit.condition_checks or {}).items()
        )

    return sorted(hits, key=conflict)
